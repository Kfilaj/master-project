from collections import OrderedDict

import numpy as np
import tensorflow as tf
from tensorflow.contrib.staging import StagingArea

from baselines import logger
from baselines.her.util import (
    import_function, store_args, flatten_grads, transitions_in_episode_batch, convert_episode_to_batch_major)
from baselines.her.normalizer import Normalizer
from baselines.her.replay_buffer import ReplayBuffer
from baselines.common.mpi_adam import MpiAdam
from baselines.common import tf_util


def dims_to_shapes(input_dims):
    return {key: tuple([val]) if val > 0 else tuple() for key, val in input_dims.items()}


global DEMO_BUFFER #buffer for demonstrations

class SAC(object):
    @store_args
    def __init__(self, input_dims, buffer_size, hidden, layers, network_class, polyak, batch_size,
                 Q_lr, pi_lr, norm_eps, norm_clip, max_u, action_l2, clip_obs, scope, T,
                 rollout_batch_size, subtract_goals, relative_goals, clip_pos_returns, clip_return,
                 bc_loss, q_filter, num_demo, demo_batch_size, prm_loss_weight, aux_loss_weight,
                 sample_transitions, gamma, alpha=0.2, automatic_entropy_tuning=True, target_entropy=None,
                 reuse=False, **kwargs):
        """Implementation of SAC that is used in combination with Hindsight Experience Replay (HER).
            Added functionality to use demonstrations for training to Overcome exploration problem.

        Args:
            input_dims (dict of ints): dimensions for the observation (o), the goal (g), and the
                actions (u)
            buffer_size (int): number of transitions that are stored in the replay buffer
            hidden (int): number of units in the hidden layers
            layers (int): number of hidden layers
            network_class (str): the network class that should be used (e.g. 'baselines.her.ActorCriticSAC')
            polyak (float): coefficient for Polyak-averaging of the target network
            batch_size (int): batch size for training
            Q_lr (float): learning rate for the Q (critic) networks
            pi_lr (float): learning rate for the pi (actor) network
            norm_eps (float): a small value used in the normalizer to avoid numerical instabilities
            norm_clip (float): normalized inputs are clipped to be in [-norm_clip, norm_clip]
            max_u (float): maximum action magnitude, i.e. actions are in [-max_u, max_u]
            action_l2 (float): coefficient for L2 penalty on the actions
            clip_obs (float): clip observations before normalization to be in [-clip_obs, clip_obs]
            scope (str): the scope used for the TensorFlow graph
            T (int): the time horizon for rollouts
            rollout_batch_size (int): number of parallel rollouts per DDPG agent
            subtract_goals (function): function that subtracts goals from each other
            relative_goals (boolean): whether or not relative goals should be fed into the network
            clip_pos_returns (boolean): whether or not positive returns should be clipped
            clip_return (float): clip returns to be in [-clip_return, clip_return]
            bc_loss: whether or not the behavior cloning loss should be used as an auxiliary loss
            q_filter: whether or not a filter on the q value update should be used when behavioral cloning loss is used
            num_demo: number of expert demo episodes
            demo_batch_size: number of samples to be used from the demonstrations buffer, per mpi thread 128/1024 or 32/256
            prm_loss_weight: Weight corresponding to the primary loss
            aux_loss_weight: Weight corresponding to the auxiliary loss also called the cloning loss
            sample_transitions (function): a function that samples from the replay buffer
            gamma (float): the discount factor
            alpha (float): temperature parameter for entropy regularization
            automatic_entropy_tuning (bool): whether to automatically tune the temperature parameter
            target_entropy (float): target entropy for automatic tuning (default: -action_dim)
            reuse (boolean): whether or not the networks should be reused
        """
        if self.clip_return is None:
            self.clip_return = np.inf
        if target_entropy is None:
            self.target_entropy = -np.prod(input_dims['u'])

        self.create_actor_critic = import_function(self.network_class)

        input_shapes = dims_to_shapes(self.input_dims)
        self.dimo = self.input_dims['o']
        self.dimg = self.input_dims['g']
        self.dimu = self.input_dims['u']

        # Prepare staging area for feeding data to the model.
        stage_shapes = OrderedDict()
        for key in sorted(self.input_dims.keys()):
            if key.startswith('info_'):
                continue
            stage_shapes[key] = (None, *input_shapes[key])
        for key in ['o', 'g']:
            stage_shapes[key + '_2'] = stage_shapes[key]
        stage_shapes['r'] = (None,)
        self.stage_shapes = stage_shapes

        # Create network.
        with tf.variable_scope(self.scope):
            self.staging_tf = StagingArea(
                dtypes=[tf.float32 for _ in self.stage_shapes.keys()],
                shapes=list(self.stage_shapes.values()))
            self.buffer_ph_tf = [
                tf.placeholder(tf.float32, shape=shape) for shape in self.stage_shapes.values()]
            self.stage_op = self.staging_tf.put(self.buffer_ph_tf)

            self._create_network(reuse=reuse)

        # Configure the replay buffer.
        buffer_shapes = {key: (self.T if key != 'o' else self.T+1, *input_shapes[key])
                         for key, val in input_shapes.items()}
        buffer_shapes['g'] = (buffer_shapes['g'][0], self.dimg)
        buffer_shapes['ag'] = (self.T+1, self.dimg)

        buffer_size = (self.buffer_size // self.rollout_batch_size) * self.rollout_batch_size
        self.buffer = ReplayBuffer(buffer_shapes, buffer_size, self.T, self.sample_transitions)

        global DEMO_BUFFER
        DEMO_BUFFER = ReplayBuffer(buffer_shapes, buffer_size, self.T, self.sample_transitions) #initialize demo buffer

    def _random_action(self, n):
        return np.random.uniform(low=-self.max_u, high=self.max_u, size=(n, self.dimu))

    def _preprocess_og(self, o, ag, g):
        if self.relative_goals:
            g_shape = g.shape
            g = g.reshape(-1, self.dimg)
            ag = ag.reshape(-1, self.dimg)
            g = self.subtract_goals(g, ag)
            g = g.reshape(*g_shape)
        o = np.clip(o, -self.clip_obs, self.clip_obs)
        g = np.clip(g, -self.clip_obs, self.clip_obs)
        return o, g

    def step(self, obs):
        actions = self.get_actions(obs['observation'], obs['achieved_goal'], obs['desired_goal'])
        return actions, None, None, None

    def get_actions(self, o, ag, g, noise_eps=0., random_eps=0., use_target_net=False,
                    compute_Q=False):
        o, g = self._preprocess_og(o, ag, g)
        policy = self.target if use_target_net else self.main
        # vals = [policy.pi_tf]
        vals = [policy.pi_deterministic_tf]  # Use deterministic policy for evaluation
        if compute_Q:
            vals += [policy.Q_pi_tf]

        feed = {
            policy.o_tf: o.reshape(-1, self.dimo),
            policy.g_tf: g.reshape(-1, self.dimg),
        }

        ret = tf.get_default_session().run(vals, feed_dict=feed)
        # action, Q = ret[0], ret[1]
        u = ret[0]
        if compute_Q:
            Q = ret[1]

        if noise_eps > 0:
            u += noise_eps * np.random.randn(*u.shape)  # gaussian noise
        u = np.clip(u, -self.max_u, self.max_u)
        u += np.random.binomial(1, random_eps, u.shape[0]).reshape(-1, 1) * (self._random_action(u.shape[0]) - u)

        if u.shape[0] == 1:
            u = u[0]
        u = u.copy()
        if compute_Q:
            return u, Q
        else:
            return u

    def init_demo_buffer(self, demoDataFile, update_stats=True):
        demoData = np.load(demoDataFile) #load demo data from file
        info_keys = [key.replace('info_', '') for key in demoData.keys() if key.startswith('info_')]
        info = {key: demoData['info_{}'.format(key)] for key in info_keys}

        demo_data_obs = demoData['obs']
        demo_data_acs = demoData['acs']
        demo_data_info = info

        demo_data_obs = demo_data_obs.reshape((demo_data_obs.shape[0],demo_data_obs.shape[1]+demo_data_obs.shape[2])) # reshape to be d1 by (d2*d3)
        demo_data_acs = demo_data_acs.reshape((demo_data_acs.shape[0],demo_data_acs.shape[1]+demo_data_acs.shape[2])) # reshape to be d1 by (d2*d3)

        demo_data_obs, demo_data_acs = demo_data_obs.reshape(-1, self.input_dims['o']), demo_data_acs.reshape(-1, self.input_dims['u'])

        ret = sample_demo_transitions(demo_data_obs, demo_data_acs, demo_data_info, self.input_dims)

        if update_stats:
            # add transitions to normalizer to normalize the demo data as well
            self.o_stats.update(ret['o'])
            self.g_stats.update(ret['g'])
            self.o_stats.recompute_stats()
            self.g_stats.recompute_stats()
        global DEMO_BUFFER
        DEMO_BUFFER.store_episode(ret)

        logger.info("Demo buffer size currently ", DEMO_BUFFER.get_current_size())

    def store_episode(self, episode_batch, update_stats=True):
        """
        episode_batch: array of batch_size x (T or T+1) x dim_key
                       'o' is of size T+1, others are of size T
        """

        if update_stats:
            # add transitions to normalizer
            episode_batch['o_2'] = episode_batch['o'][:, 1:, :]
            episode_batch['ag_2'] = episode_batch['ag'][:, 1:, :]
            num_normalizing_transitions = transitions_in_episode_batch(episode_batch)
            transitions = self.sample_transitions(episode_batch, num_normalizing_transitions)

            o, o_2, g, ag = transitions['o'], transitions['o_2'], transitions['g'], transitions['ag']
            transitions['o'], transitions['g'] = self._preprocess_og(o, ag, g)
            # No need to preprocess the o_2 and g_2 since this is only used for stats

            self.o_stats.update(transitions['o'])
            self.g_stats.update(transitions['g'])

            self.o_stats.recompute_stats()
            self.g_stats.recompute_stats()

        self.buffer.store_episode(episode_batch)

    def get_current_buffer_size(self):
        return self.buffer.get_current_size()

    def _sync_optimizers(self):
        self.Q1_adam.sync()
        self.Q2_adam.sync()
        self.pi_adam.sync()
        if self.automatic_entropy_tuning:
            self.alpha_adam.sync()

    def _grads(self):
        # Avoid feed_dict here for performance!
        critic1_loss, critic2_loss, actor_loss, Q1_grad, Q2_grad, pi_grad = tf.get_default_session().run([
            self.Q1_loss_tf,
            self.Q2_loss_tf,
            self.pi_loss_tf,
            self.Q1_grads_tf,
            self.Q2_grads_tf,
            self.pi_grads_tf,
        ])
        if self.automatic_entropy_tuning:
            alpha_loss, alpha_grad = tf.get_default_session().run([
                self.alpha_loss_tf,
                self.alpha_grads_tf,
            ])
            return critic1_loss, critic2_loss, actor_loss, alpha_loss, Q1_grad, Q2_grad, pi_grad, alpha_grad
        return critic1_loss, critic2_loss, actor_loss, Q1_grad, Q2_grad, pi_grad

    def _update(self, Q1_grad, Q2_grad, pi_grad, alpha_grad=None):
        self.Q1_adam.update(Q1_grad, self.Q_lr)
        self.Q2_adam.update(Q2_grad, self.Q_lr)
        self.pi_adam.update(pi_grad, self.pi_lr)
        if self.automatic_entropy_tuning and alpha_grad is not None:
            self.alpha_adam.update(alpha_grad, self.alpha_lr)

    def sample_batch(self):
        transitions = self.buffer.sample(self.batch_size)
        global DEMO_BUFFER
        transitions_demo = DEMO_BUFFER.sample(self.demo_batch_size) #sample from demo buffer
        o, o_2, g = transitions['o'], transitions['o_2'], transitions['g']
        ag, ag_2 = transitions['ag'], transitions['ag_2']
        r = transitions['r']
        u = transitions['u']

        o_demo, o_2_demo, g_demo = transitions_demo['o'], transitions_demo['o_2'], transitions_demo['g']
        ag_demo, ag_2_demo = transitions_demo['ag'], transitions_demo['ag_2']
        r_demo = transitions_demo['r']
        u_demo = transitions_demo['u']

        o, g = self._preprocess_og(o, ag, g)
        o_2, g_2 = self._preprocess_og(o_2, ag_2, g)

        o_demo, g_demo = self._preprocess_og(o_demo, ag_demo, g_demo)
        o_2_demo, g_2_demo = self._preprocess_og(o_2_demo, ag_2_demo, g_demo)

        # concatenate all transitions
        o = np.concatenate((o, o_demo), axis=0)
        o_2 = np.concatenate((o_2, o_2_demo), axis=0)
        g = np.concatenate((g, g_demo), axis=0)
        g_2 = np.concatenate((g_2, g_2_demo), axis=0)
        r = np.concatenate((r, r_demo), axis=0)
        u = np.concatenate((u, u_demo), axis=0)

        transitions = {
            'o': o,
            'o_2': o_2,
            'g': g,
            'g_2': g_2,
            'r': r,
            'u': u,
        }
        return transitions

    def stage_batch(self, batch=None):
        if batch is None:
            batch = self.sample_batch()
        assert len(self.buffer_ph_tf) == len(batch.keys())
        values = list(batch.values())
        tf.get_default_session().run(self.stage_op, feed_dict=dict(zip(self.buffer_ph_tf, values)))

    def train(self, stage=True):
        if stage:
            self.stage_batch()
        if self.automatic_entropy_tuning:
            critic1_loss, critic2_loss, actor_loss, alpha_loss, Q1_grad, Q2_grad, pi_grad, alpha_grad = self._grads()
            self._update(Q1_grad, Q2_grad, pi_grad, alpha_grad)
            return critic1_loss, critic2_loss, actor_loss, alpha_loss
        else:
            critic1_loss, critic2_loss, actor_loss, Q1_grad, Q2_grad, pi_grad = self._grads()
            self._update(Q1_grad, Q2_grad, pi_grad)
            return critic1_loss, critic2_loss, actor_loss

    def _init_target_net(self):
        self.target.load(self.main, polyak=0.)

    def update_target_net(self):
        self.target.load(self.main, polyak=self.polyak)

    def clear_buffer(self):
        self.buffer.clear_buffer()

    def _vars(self, scope):
        res = tf.get_collection(tf.GraphKeys.TRAINABLE_VARIABLES, scope=scope)
        assert len(res) > 0
        return res

    def _global_vars(self, scope):
        res = tf.get_collection(tf.GraphKeys.GLOBAL_VARIABLES, scope=scope)
        return res

    def _create_network(self, reuse=False):
        logger.info("Creating a SAC agent with action space %d x %s..." % (self.dimu, self.max_u))

        self.sess = tf.get_default_session()

        # running averages
        with tf.variable_scope('o_stats') as vs:
            if reuse:
                vs.reuse_variables()
            self.o_stats = Normalizer(self.dimo, self.norm_eps, self.norm_clip, sess=self.sess)
        with tf.variable_scope('g_stats') as vs:
            if reuse:
                vs.reuse_variables()
            self.g_stats = Normalizer(self.dimg, self.norm_eps, self.norm_clip, sess=self.sess)

        # mini-batch sampling.
        batch = self.staging_tf.get()
        batch_tf = OrderedDict([(key, batch[i])
                               for i, key in enumerate(self.stage_shapes.keys())])
        batch_tf['r'] = tf.reshape(batch_tf['r'], [-1, 1])

        # Temperature parameter
        if self.automatic_entropy_tuning:
            self.log_alpha = tf.get_variable('log_alpha', dtype=tf.float32, initializer=0.)
            self.alpha_tf = tf.exp(self.log_alpha)
        else:
            self.alpha_tf = self.alpha

        # networks
        with tf.variable_scope('main') as vs:
            if reuse:
                vs.reuse_variables()
            self.main = self.create_actor_critic(batch_tf, net_type='main', **self.__dict__)
            vs.reuse_variables()
        with tf.variable_scope('target') as vs:
            if reuse:
                vs.reuse_variables()
            target_batch_tf = batch_tf.copy()
            target_batch_tf['o'] = batch_tf['o_2']
            target_batch_tf['g'] = batch_tf['g_2']
            self.target = self.create_actor_critic(
                target_batch_tf, net_type='target', **self.__dict__)

        # loss functions
        target_Q1_pi_tf = self.target.Q1_pi_tf
        target_Q2_pi_tf = self.target.Q2_pi_tf
        target_Q_pi_tf = tf.minimum(target_Q1_pi_tf, target_Q2_pi_tf)
        
        # Target value with entropy regularization
        target_V_tf = target_Q_pi_tf - self.alpha_tf * self.target.log_prob_tf
        
        clip_range = (-self.clip_return, 0. if self.clip_pos_returns else np.inf)
        target_tf = tf.clip_by_value(batch_tf['r'] + self.gamma * target_V_tf, *clip_range)

        # Twin critic losses
        self.Q1_loss_tf = tf.reduce_mean(tf.square(tf.stop_gradient(target_tf) - self.main.Q1_tf))
        self.Q2_loss_tf = tf.reduce_mean(tf.square(tf.stop_gradient(target_tf) - self.main.Q2_tf))

        if self.bc_loss ==1 and self.q_filter == 1:
            maskMain = tf.reshape(tf.to_float(self.main.Q_pi_tf > self.main.Q_tf), [-1, 1])
            self.cloning_loss_tf = tf.reduce_mean(maskMain*tf.square(self.main.pi_tf - batch_tf['u']))
            self.pi_loss_tf = -self.prm_loss_weight * tf.reduce_mean(self.main.Q_pi_tf - self.alpha_tf * self.main.log_prob_tf) # primary loss
            self.pi_loss_tf += self.aux_loss_weight * self.cloning_loss_tf # auxiliary loss
        elif self.bc_loss == 1 and self.q_filter == 0:
            self.cloning_loss_tf = tf.reduce_mean(tf.square(self.main.pi_tf - batch_tf['u']))
            self.pi_loss_tf = -self.prm_loss_weight * tf.reduce_mean(self.main.Q_pi_tf - self.alpha_tf * self.main.log_prob_tf) # primary loss
            self.pi_loss_tf += self.aux_loss_weight * self.cloning_loss_tf # auxiliary loss
        else:
            self.pi_loss_tf = -tf.reduce_mean(self.main.Q_pi_tf - self.alpha_tf * self.main.log_prob_tf)

        if self.action_l2 > 0:
            action_l2 = self.action_l2 * tf.reduce_mean(tf.square(self.main.pi_tf / self.max_u))
            self.pi_loss_tf += action_l2

        # Entropy loss for automatic temperature tuning
        if self.automatic_entropy_tuning:
            self.alpha_loss_tf = -tf.reduce_mean(self.log_alpha * tf.stop_gradient(self.main.log_prob_tf + self.target_entropy))

        Q1_grads_tf = tf.gradients(self.Q1_loss_tf, self._vars('main/Q1'))
        Q2_grads_tf = tf.gradients(self.Q2_loss_tf, self._vars('main/Q2'))
        pi_grads_tf = tf.gradients(self.pi_loss_tf, self._vars('main/pi'))
        assert len(self._vars('main/Q1')) == len(Q1_grads_tf)
        assert len(self._vars('main/Q2')) == len(Q2_grads_tf)
        assert len(self._vars('main/pi')) == len(pi_grads_tf)
        self.Q1_grads_vars_tf = list(zip(Q1_grads_tf, self._vars('main/Q1')))
        self.Q2_grads_vars_tf = list(zip(Q2_grads_tf, self._vars('main/Q2')))
        self.pi_grads_vars_tf = list(zip(pi_grads_tf, self._vars('main/pi')))
        self.Q1_grads_tf = flatten_grads(grads=Q1_grads_tf, var_list=self._vars('main/Q1'))
        self.Q2_grads_tf = flatten_grads(grads=Q2_grads_tf, var_list=self._vars('main/Q2'))
        self.pi_grads_tf = flatten_grads(grads=pi_grads_tf, var_list=self._vars('main/pi'))

        if self.automatic_entropy_tuning:
            alpha_grads_tf = tf.gradients(self.alpha_loss_tf, [self.log_alpha])
            self.alpha_grads_tf = flatten_grads(grads=alpha_grads_tf, var_list=[self.log_alpha])

        # optimizers
        self.Q1_adam = MpiAdam(self._vars('main/Q1'), scale_grad_by_procs=False)
        self.Q2_adam = MpiAdam(self._vars('main/Q2'), scale_grad_by_procs=False)
        self.pi_adam = MpiAdam(self._vars('main/pi'), scale_grad_by_procs=False)
        if self.automatic_entropy_tuning:
            self.alpha_lr = 3e-4
            self.alpha_adam = MpiAdam([self.log_alpha], scale_grad_by_procs=False)

        # polyak averaging
        self.main_vars = self._vars('main/Q1') + self._vars('main/Q2') + self._vars('main/pi')
        self.target_vars = self._vars('target/Q1') + self._vars('target/Q2') + self._vars('target/pi')
        self.stats_vars = self._global_vars('o_stats') + self._global_vars('g_stats')
        self.init_target_net_op = list(
            map(lambda v: v[0].assign(v[1]), zip(self.target_vars, self.main_vars)))
        self.update_target_net_op = list(
            map(lambda v: v[0].assign(self.polyak * v[0] + (1. - self.polyak) * v[1]), zip(self.target_vars, self.main_vars)))

        # initialize all variables
        tf.variables_initializer(self._global_vars('')).run()
        self._sync_optimizers()
        self._init_target_net()

    def logs(self, prefix=''):
        logs = []
        logs += [('stats_o/mean', np.mean(self.sess.run([self.o_stats.mean])))]
        logs += [('stats_o/std', np.mean(self.sess.run([self.o_stats.std])))]
        logs += [('stats_g/mean', np.mean(self.sess.run([self.g_stats.mean])))]
        logs += [('stats_g/std', np.mean(self.sess.run([self.g_stats.std])))]

        if prefix is not '' and not prefix.endswith('/'):
            return [(prefix + '/' + key, val) for key, val in logs]
        else:
            return logs

    def __getstate__(self):
        """Our policies can be loaded from pkl, but after unpickling you cannot continue training.
        """
        excluded_subnames = ['_tf', '_op', '_vars', '_adam', 'buffer', 'sess', '_stats',
                             'main', 'target', 'lock', 'env', 'sample_transitions',
                             'stage_shapes', 'create_actor_critic']

        state = {k: v for k, v in self.__dict__.items() if all([not subname in k for subname in excluded_subnames])}
        state['buffer_size'] = self.buffer_size
        state['tf'] = self.sess.run([x for x in self._global_vars('') if 'buffer' not in x.name])
        return state

    def __setstate__(self, state):
        if 'sample_transitions' not in state:
            # We don't need this for playing the policy.
            state['sample_transitions'] = None

        self.__dict__.update(state)
        self.create_actor_critic = import_function(self.network_class)


def sample_demo_transitions(obs, actions, info, input_dims):
    """
    obs, actions of shape (N*T, dim)
    info['g'] has the goal.
    info['ag'] has the achieved goal
    """
    T = obs.shape[0]
    rollout_batch_size = 1
    batch = {'o': obs.copy(),
             'u': actions.copy(),
             'g': info['g'].copy(),
             'ag': info['ag'].copy(),
             'o_2': obs.copy(),
             'ag_2': info['ag'].copy(),
             'r': np.ones([T]),}

    episode_idxs = info['episode_idxs']

    episode_batch = {key: val.reshape([rollout_batch_size, -1] + list(val.shape[1:]))
                     for key, val in batch.items()}

    batch_size = episode_batch['u'].shape[1]

    episode_batch['o'] = episode_batch['o'][:, :batch_size, :]
    episode_batch['ag'] = episode_batch['ag'][:, :batch_size, :]
    episode_batch['o_2'] = episode_batch['o_2'][:, :batch_size, :]
    episode_batch['ag_2'] = episode_batch['ag_2'][:, :batch_size, :]

    episode_batch['r'] = np.zeros([rollout_batch_size, batch_size, 1])

    return episode_batch
