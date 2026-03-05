"""
Configuration for HER + SAC.

Mirrors the structure of config.py (DDPG) but wired to the SAC policy class
and includes SAC-specific hyperparameters (alpha, automatic_entropy_tuning).
"""
import os
import json
import numpy as np
import gym

from baselines import logger
from baselines.her.sac import SAC
from baselines.her.her_sampler import make_sample_her_transitions
from baselines.bench.monitor import Monitor


# ---------------------------------------------------------------------------
# Per-environment overrides
# ---------------------------------------------------------------------------
DEFAULT_ENV_PARAMS = {
    'FetchReach-v1': {
        'n_cycles': 10,
    },
}

# ---------------------------------------------------------------------------
# Default hyperparameters for HER + SAC
# ---------------------------------------------------------------------------
DEFAULT_PARAMS_SAC = {
    # env
    'max_u': 1.,
    # network
    'layers': 3,
    'hidden': 256,
    'network_class': 'baselines.her.actor_critic_sac:ActorCriticSAC',
    'Q_lr': 0.001,
    'pi_lr': 0.001,
    'buffer_size': int(1E6),
    'polyak': 0.995,               # SAC typically uses a slower target update
    'action_l2': 0.0,              # SAC does not typically penalise action magnitude
    'clip_obs': 200.,
    'scope': 'sac',
    'relative_goals': False,
    # SAC-specific
    'alpha': 0.2,                  # entropy temperature
    'automatic_entropy_tuning': True,   # auto-tune alpha
    'target_entropy': None,        # defaults to -action_dim inside SAC.__init__
    # training
    'n_cycles': 50,
    'rollout_batch_size': 2,
    'n_batches': 40,
    'batch_size': 256,
    'n_test_rollouts': 10,
    'test_with_polyak': False,
    # exploration (SAC is stochastic; eps-greedy less relevant but kept for API compat)
    'random_eps': 0.0,
    'noise_eps': 0.0,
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
# Environment cache
# ---------------------------------------------------------------------------
CACHED_ENVS = {}


def cached_make_env(make_env):
    if make_env not in CACHED_ENVS:
        env = make_env()
        CACHED_ENVS[make_env] = env
    return CACHED_ENVS[make_env]


# ---------------------------------------------------------------------------
# JSON serialisation helper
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
# Param preparation
# ---------------------------------------------------------------------------
def prepare_params_sac(kwargs):
    sac_params = dict()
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

    # Extract params that go directly into the SAC constructor.
    for name in ['buffer_size', 'hidden', 'layers',
                 'network_class', 'polyak',
                 'batch_size', 'Q_lr', 'pi_lr',
                 'norm_eps', 'norm_clip', 'max_u',
                 'action_l2', 'clip_obs', 'scope', 'relative_goals',
                 'alpha', 'automatic_entropy_tuning', 'target_entropy']:
        sac_params[name] = kwargs[name]
        kwargs['_' + name] = kwargs[name]
        del kwargs[name]

    kwargs['sac_params'] = sac_params
    return kwargs


# ---------------------------------------------------------------------------
# SAC policy construction
# ---------------------------------------------------------------------------
def configure_sac(dims, params, reuse=False, use_mpi=True, clip_return=True):
    sample_her_transitions = configure_her(params)

    gamma = params['gamma']
    rollout_batch_size = params['rollout_batch_size']
    sac_params = params['sac_params']

    input_dims = dims.copy()

    env = cached_make_env(params['make_env'])
    env.reset()

    sac_params.update({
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
    sac_params['info'] = {'env_name': params['env_name']}

    policy = SAC(reuse=reuse, **sac_params, use_mpi=use_mpi)
    return policy
