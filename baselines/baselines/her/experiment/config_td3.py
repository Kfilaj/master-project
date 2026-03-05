"""
Configuration for HER + TD3.

Mirrors the structure of config.py (DDPG) but wired to the TD3 policy class
and includes TD3-specific hyperparameters (policy_noise, noise_clip, policy_delay).
"""
import os
import json
import numpy as np
import gym

from baselines import logger
from baselines.her.td3 import TD3
from baselines.her.her_sampler import make_sample_her_transitions
from baselines.bench.monitor import Monitor


# ---------------------------------------------------------------------------
# Per-environment overrides (same pattern as config.py)
# ---------------------------------------------------------------------------
DEFAULT_ENV_PARAMS = {
    'FetchReach-v1': {
        'n_cycles': 10,
    },
}

# ---------------------------------------------------------------------------
# Default hyperparameters for HER + TD3
# ---------------------------------------------------------------------------
DEFAULT_PARAMS_TD3 = {
    # env
    'max_u': 1.,                   # max absolute value of actions
    # network
    'layers': 3,
    'hidden': 256,
    'network_class': 'baselines.her.actor_critic_td3:ActorCriticTD3',
    'Q_lr': 0.001,                 # critic learning rate
    'pi_lr': 0.001,                # actor learning rate
    'buffer_size': int(1E6),
    'polyak': 0.95,                # Polyak averaging coefficient
    'action_l2': 1.0,
    'clip_obs': 200.,
    'scope': 'td3',
    'relative_goals': False,
    # TD3-specific
    'policy_noise': 0.2,           # std of target policy smoothing noise
    'noise_clip': 0.5,             # clipping range for target smoothing noise
    'policy_delay': 2,             # actor/target update every N critic steps
    # training
    'n_cycles': 50,
    'rollout_batch_size': 2,
    'n_batches': 40,
    'batch_size': 256,
    'n_test_rollouts': 10,
    'test_with_polyak': False,
    # exploration
    'random_eps': 0.3,
    'noise_eps': 0.2,
    # HER
    'replay_strategy': 'future',
    'replay_k': 4,
    # normalisation
    'norm_eps': 0.01,
    'norm_clip': 5,
    # demo / BC loss (disabled by default)
    'bc_loss': 0,
    'q_filter': 0,
    'num_demo': 100,
    'demo_batch_size': 128,
    'prm_loss_weight': 0.001,
    'aux_loss_weight': 0.0078,
}

# ---------------------------------------------------------------------------
# Environment cache (avoids re-creating envs just to read dims)
# ---------------------------------------------------------------------------
CACHED_ENVS = {}


def cached_make_env(make_env):
    if make_env not in CACHED_ENVS:
        env = make_env()
        CACHED_ENVS[make_env] = env
    return CACHED_ENVS[make_env]


# ---------------------------------------------------------------------------
# JSON serialisation helper (needed for params.json dump)
# ---------------------------------------------------------------------------
class convert_json(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if callable(obj):
            return str(obj)
        return super().default(obj)


# ---------------------------------------------------------------------------
# Utility
# ---------------------------------------------------------------------------
def log_params(params, logger=logger):
    for key in sorted(params.keys()):
        logger.info('{}: {}'.format(key, params[key]))


def simple_goal_subtract(a, b):
    assert a.shape == b.shape
    return a - b


# ---------------------------------------------------------------------------
# HER transition sampler
# ---------------------------------------------------------------------------
def configure_her(params):
    env = cached_make_env(params['make_env'])
    env.reset()

    def reward_fun(ag_2, g, info):
        return env.compute_reward(achieved_goal=ag_2, desired_goal=g, info=info)

    her_params = {'reward_fun': reward_fun}
    for name in ['replay_strategy', 'replay_k']:
        her_params[name] = params[name]
        params['_' + name] = her_params[name]
        del params[name]

    sample_her_transitions = make_sample_her_transitions(**her_params)
    return sample_her_transitions


# ---------------------------------------------------------------------------
# Observation / action dimension inference
# ---------------------------------------------------------------------------
def configure_dims(params):
    env = cached_make_env(params['make_env'])
    env.reset()
    obs, _, _, info = env.step(env.action_space.sample())

    dims = {
        'o': obs['observation'].shape[0],
        'u': env.action_space.shape[0],
        'g': obs['desired_goal'].shape[0],
    }
    for key, value in info.items():
        value = np.array(value)
        if value.ndim == 0:
            value = value.reshape(1)
        dims['info_{}'.format(key)] = value.shape[0]
    return dims


# ---------------------------------------------------------------------------
# Param preparation — mirrors prepare_params() in config.py for DDPG
# ---------------------------------------------------------------------------
def prepare_params_td3(kwargs):
    td3_params = dict()
    env_name = kwargs['env_name']

    def make_env(subrank=None):
        env = gym.make(env_name)
        if subrank is not None and logger.get_dir() is not None:
            try:
                from mpi4py import MPI
                mpi_rank = MPI.COMM_WORLD.Get_rank()
            except ImportError:
                MPI = None
                mpi_rank = 0
                logger.warn(
                    'Running with a single MPI process. This should work, but '
                    'results may differ from multi-worker runs.')
            max_episode_steps = env._max_episode_steps
            env = Monitor(env,
                          os.path.join(logger.get_dir(),
                                       str(mpi_rank) + '.' + str(subrank)),
                          allow_early_resets=True)
            env = gym.wrappers.TimeLimit(env, max_episode_steps=max_episode_steps)
        return env

    kwargs['make_env'] = make_env
    tmp_env = cached_make_env(kwargs['make_env'])
    assert hasattr(tmp_env, '_max_episode_steps')
    kwargs['T'] = tmp_env._max_episode_steps
    kwargs['max_u'] = (np.array(kwargs['max_u'])
                       if isinstance(kwargs['max_u'], list)
                       else kwargs['max_u'])
    kwargs['gamma'] = 1. - 1. / kwargs['T']

    if 'lr' in kwargs:
        kwargs['pi_lr'] = kwargs['lr']
        kwargs['Q_lr'] = kwargs['lr']
        del kwargs['lr']

    # Extract params that go directly into the TD3 constructor.
    for name in ['buffer_size', 'hidden', 'layers',
                 'network_class', 'polyak',
                 'batch_size', 'Q_lr', 'pi_lr',
                 'norm_eps', 'norm_clip', 'max_u',
                 'action_l2', 'clip_obs', 'scope', 'relative_goals',
                 'policy_noise', 'noise_clip', 'policy_delay']:
        td3_params[name] = kwargs[name]
        kwargs['_' + name] = kwargs[name]
        del kwargs[name]

    kwargs['td3_params'] = td3_params
    return kwargs


# ---------------------------------------------------------------------------
# TD3 policy construction
# ---------------------------------------------------------------------------
def configure_td3(dims, params, reuse=False, use_mpi=True, clip_return=True):
    sample_her_transitions = configure_her(params)

    gamma = params['gamma']
    rollout_batch_size = params['rollout_batch_size']
    td3_params = params['td3_params']

    input_dims = dims.copy()

    env = cached_make_env(params['make_env'])
    env.reset()

    td3_params.update({
        'input_dims': input_dims,
        'T': params['T'],
        'clip_pos_returns': True,
        'clip_return': (1. / (1. - gamma)) if clip_return else np.inf,
        'rollout_batch_size': rollout_batch_size,
        'subtract_goals': simple_goal_subtract,
        'sample_transitions': sample_her_transitions,
        'gamma': gamma,
        'bc_loss': params['bc_loss'],
        'q_filter': params['q_filter'],
        'num_demo': params['num_demo'],
        'demo_batch_size': params['demo_batch_size'],
        'prm_loss_weight': params['prm_loss_weight'],
        'aux_loss_weight': params['aux_loss_weight'],
    })
    td3_params['info'] = {'env_name': params['env_name']}

    policy = TD3(reuse=reuse, **td3_params, use_mpi=use_mpi)
    return policy
