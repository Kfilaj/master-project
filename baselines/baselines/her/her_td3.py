import os
import sys
import json
import tempfile
import subprocess
from subprocess import CalledProcessError

import click
import numpy as np
from mpi4py import MPI

from baselines import logger
from baselines.common import set_global_seeds, tf_util
from baselines.common.mpi_moments import mpi_moments
from baselines.common.mpi_util import mpi_fork
import baselines.her.experiment.config_td3 as config
from baselines.her.rollout import RolloutWorker

def mpi_average(value):
    if not isinstance(value, list):
        value = [value]
    if not any(value):
        value = [0.]
    return mpi_moments(np.array(value))[0]


def train(*, policy, rollout_worker, evaluator,
          n_epochs, n_test_rollouts, n_cycles, n_batches, policy_save_interval,
          save_path, demo_file, **kwargs):
    rank = MPI.COMM_WORLD.Get_rank()

    if save_path:
        latest_policy_path = os.path.join(save_path, 'policy_latest.pkl')
        best_policy_path = os.path.join(save_path, 'policy_best.pkl')
        periodic_policy_path = os.path.join(save_path, 'policy_{}.pkl')

    logger.info("Training...")
    best_success_rate = -1

    if policy.bc_loss == 1: policy.init_demo_buffer(demo_file) #initialize demo buffer if training with demonstrations

    # num_timesteps = n_epochs * n_cycles * rollout_length * number of rollout workers
    for epoch in range(n_epochs):
        # train
        rollout_worker.clear_history()
        for _ in range(n_cycles):
            episode = rollout_worker.generate_rollouts()
            policy.store_episode(episode)
            for _ in range(n_batches):
                train_result = policy.train()
                # TD3 may return None for actor loss on non-delayed steps
                if len(train_result) == 3 and train_result[2] is not None:
                    critic1_loss, critic2_loss, actor_loss = train_result
                else:
                    critic1_loss, critic2_loss = train_result[:2]
            # Note: TD3 updates target networks inside train() method on delayed steps

        # test
        evaluator.clear_history()
        for _ in range(n_test_rollouts):
            evaluator.generate_rollouts()

        # record logs
        logger.record_tabular('epoch', epoch)
        for key, val in evaluator.logs('test'):
            logger.record_tabular(key, mpi_average(val))
        for key, val in rollout_worker.logs('train'):
            logger.record_tabular(key, mpi_average(val))
        for key, val in policy.logs():
            logger.record_tabular(key, mpi_average(val))

        if rank == 0:
            logger.dump_tabular()

        # save the policy if it's better than the previous ones
        success_rate = mpi_average(evaluator.current_success_rate())
        if rank == 0 and success_rate >= best_success_rate and save_path:
            best_success_rate = success_rate
            logger.info('New best success rate: {}. Saving policy to {} ...'.format(best_success_rate, best_policy_path))
            evaluator.save_policy(best_policy_path)
            evaluator.save_policy(latest_policy_path)
        if rank == 0 and policy_save_interval > 0 and epoch % policy_save_interval == 0 and save_path:
            policy_path = periodic_policy_path.format(epoch)
            logger.info('Saving periodic policy to {} ...'.format(policy_path))
            evaluator.save_policy(policy_path)

        # make sure that different threads have different seeds
        local_uniform = np.random.uniform(size=(1,))
        root_uniform = local_uniform.copy()
        MPI.COMM_WORLD.Bcast(root_uniform, root=0)
        if rank != 0:
            assert local_uniform[0] != root_uniform[0]


def launch(
    env_name, logdir, n_epochs, num_cpu, seed, replay_strategy, policy_save_interval, clip_return,
    demo_file, bc_loss, q_filter, num_demo, demo_batch_size, prm_loss_weight, aux_loss_weight,
    override_params={}, save_path=None
):

    # Fork for multi-CPU MPI implementation.
    if num_cpu > 1:
        try:
            whoami = mpi_fork(num_cpu, ['--bind-to', 'core'])
        except CalledProcessError:
            # fancy version of mpi call failed, try simple version
            whoami = mpi_fork(num_cpu)

        if whoami == 'parent':
            sys.exit(0)
        import baselines.common.tf_util as U
        U.single_threaded_session().__enter__()
        rank = MPI.COMM_WORLD.Get_rank()
        set_global_seeds(seed + 10000 * rank)

    # Configure logging
    if rank == 0:
        if logdir or logger.get_dir() is None:
            logger.configure(dir=logdir)
    else:
        logger.set_level(logger.DISABLED)

    # Load and update default parameters
    params = config.DEFAULT_PARAMS_TD3
    params['env_name'] = env_name
    params['replay_strategy'] = replay_strategy
    if 'network_class' not in override_params:
        params['network_class'] = 'baselines.her.actor_critic_td3:ActorCriticTD3'
    
    # Demo-related parameters
    params['bc_loss'] = bc_loss
    params['q_filter'] = q_filter
    params['num_demo'] = num_demo
    params['demo_batch_size'] = demo_batch_size
    params['prm_loss_weight'] = prm_loss_weight
    params['aux_loss_weight'] = aux_loss_weight

    if env_name in config.DEFAULT_ENV_PARAMS:
        params.update(config.DEFAULT_ENV_PARAMS[env_name])  # merge env-specific parameters in
    params.update(**override_params)  # makes it possible to override any parameter
    with open(os.path.join(logger.get_dir(), 'params.json'), 'w') as f:
        json.dump(params, f, cls=config.convert_json)
    params = config.prepare_params_td3(params)
    config.log_params(params, logger=logger)

    if num_cpu == 1:
        logger.warn()
        logger.warn('*** Warning ***')
        logger.warn(
            'You are running HER+TD3 with just a single MPI worker. This will work, but the '
            'experiments that were used to produce the results in Plappert et al. (2018, https://arxiv.org/abs/1802.09477) '
            'were run with multiple MPI workers.')
        logger.warn()

    dims = config.configure_dims(params)
    policy = config.configure_td3(dims=dims, params=params, clip_return=clip_return)

    rollout_params = {
        'exploit': False,
        'use_target_net': False,
        'use_demo_states': True,
        'compute_Q': False,
        'T': params['T'],
    }

    eval_params = {
        'exploit': True,
        'use_target_net': params['test_with_polyak'],
        'use_demo_states': False,
        'compute_Q': True,
        'T': params['T'],
    }

    for name in ['T', 'rollout_batch_size', 'gamma', 'noise_eps', 'random_eps']:
        rollout_params[name] = params[name]
        eval_params[name] = params[name]

    rollout_worker = RolloutWorker(params['make_env'], policy, dims, logger, **rollout_params)
    evaluator = RolloutWorker(params['make_env'], policy, dims, logger, **eval_params)

    train(
        logdir=logdir, policy=policy, rollout_worker=rollout_worker, evaluator=evaluator,
        n_epochs=n_epochs, n_test_rollouts=params['n_test_rollouts'], n_cycles=params['n_cycles'],
        n_batches=params['n_batches'], policy_save_interval=policy_save_interval, save_path=save_path,
        demo_file=demo_file
    )


@click.command()
@click.option('--env_name', type=str, default='FetchReach-v1', help='the name of the OpenAI Gym environment that you want to train on')
@click.option('--logdir', type=str, default=None, help='the path to where logs and policy pickles should go. If not specified, a folder logs/TD3-<env_name>-<current_time> will be created')
@click.option('--n_epochs', type=int, default=200, help='the number of training epochs to run')
@click.option('--num_cpu', type=int, default=1, help='the number of CPU cores to use (using MPI)')
@click.option('--seed', type=int, default=0, help='the random seed used to seed both the environment and the training code')
@click.option('--policy_save_interval', type=int, default=5, help='the interval with which policy pickles are saved. If set to 0, only the best and latest policy will be pickled.')
@click.option('--replay_strategy', type=click.Choice(['future', 'none']), default='future', help='the HER replay strategy to be used. "future" uses HER, "none" disables HER.')
@click.option('--clip_return', type=int, default=1, help='whether or not returns should be clipped')
@click.option('--demo_file', type=str, default = 'PATH/TO/DEMO/DATA/FILE.npz', help='demo data file path')
@click.option('--bc_loss', type=int, default=0, help='whether or not to use the behavior cloning loss as an auxilliary loss')
@click.option('--q_filter', type=int, default=0, help='whether or not a Q value filter should be used on the Actor outputs')
@click.option('--num_demo', type=int, default=100, help='number of expert demo episodes')
@click.option('--demo_batch_size', type=int, default=128, help='number of samples to be used from the demonstrations buffer, per mpi thread')
@click.option('--prm_loss_weight', type=float, default=0.001, help='Weight corresponding to the primary loss')
@click.option('--aux_loss_weight', type=float, default=0.0078, help='Weight corresponding to the auxilliary loss also called the cloning loss')
def main(**kwargs):
    launch(**kwargs)


if __name__ == '__main__':
    main()
