import os
import json
from baselines.her.experiment import config_td3
from baselines.common import set_global_seeds, tf_util
from baselines import logger
from baselines.her.rollout import RolloutWorker

try:
    from mpi4py import MPI
except ImportError:
    MPI = None


def learn(*, network, env, total_timesteps,
    seed=None,
    eval_env=None,
    replay_strategy='future',
    policy_save_interval=5,
    clip_return=True,
    demo_file=None,
    override_params=None,
    load_path=None,
    save_path=None,
    **kwargs
):
    """
    Learn function for TD3+HER that integrates with baselines.run
    
    Args:
        network: Network architecture (ignored, uses TD3 network)
        env: Environment
        total_timesteps: Total training steps
        seed: Random seed
        eval_env: Evaluation environment (optional)
        replay_strategy: HER replay strategy ('future', 'none')
        policy_save_interval: How often to save policy
        clip_return: Whether to clip returns
        demo_file: Demonstration file path
        override_params: Parameters to override defaults
        load_path: Path to load model from
        save_path: Path to save model to
        **kwargs: Additional arguments
    """
    
    override_params = override_params or {}
    
    if MPI is not None:
        rank = MPI.COMM_WORLD.Get_rank()
        num_cpu = MPI.COMM_WORLD.Get_size()
    else:
        rank = 0
        num_cpu = 1

    # Seed everything.
    rank_seed = seed + 1000000 * rank if seed is not None else None
    set_global_seeds(rank_seed)

    # Prepare params.
    params = config_td3.DEFAULT_PARAMS_TD3.copy()
    env_name = env.spec.id
    params['env_name'] = env_name
    params['replay_strategy'] = replay_strategy
    
    # Force TD3 network class
    params['network_class'] = 'baselines.her.actor_critic_td3:ActorCriticTD3'
    params['scope'] = 'td3_her'
    
    # Set up environment maker
    params['make_env'] = lambda: env.envs[0] if hasattr(env, 'envs') else env
    
    # Configure basic environment properties
    params['T'] = env.spec.max_episode_steps
    params['gamma'] = 1. - 1. / params['T']
    
    if env_name in config_td3.DEFAULT_ENV_PARAMS:
        params.update(config_td3.DEFAULT_ENV_PARAMS[env_name])
        
    params.update(**override_params)  # Override with any custom parameters
    
    # Save parameters
    with open(os.path.join(logger.get_dir(), 'params.json'), 'w') as f:
        json.dump(params, f, default=str)
        
    params = config_td3.prepare_params_td3(params)
    params['rollout_batch_size'] = env.num_envs

    if demo_file is not None:
        params['bc_loss'] = 1
        params['demo_file'] = demo_file

    config_td3.log_params(params, logger=logger)

    dims = config_td3.configure_dims(params)

    policy = config_td3.configure_td3(dims=dims, params=params, clip_return=clip_return)
    
    if load_path is not None:
        tf_util.load_variables(load_path)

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

    # Calculate n_epochs from total_timesteps
    n_epochs = total_timesteps // (params['n_cycles'] * params['T'] * params['rollout_batch_size'])
    n_epochs = max(1, n_epochs)  # Ensure at least 1 epoch

    # Import and use the train function from her_td3
    from baselines.her.her_td3 import train
    
    train(
        policy=policy, 
        rollout_worker=rollout_worker, 
        evaluator=evaluator,
        n_epochs=n_epochs, 
        n_test_rollouts=params['n_test_rollouts'], 
        n_cycles=params['n_cycles'],
        n_batches=params['n_batches'], 
        policy_save_interval=policy_save_interval, 
        save_path=save_path,
        demo_file=demo_file
    )

    return policy
