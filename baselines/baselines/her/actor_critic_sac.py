import tensorflow as tf
import numpy as np
from baselines.her.util import store_args, nn


class ActorCriticSAC:
    @store_args
    def __init__(self, inputs_tf, dimo, dimg, dimu, max_u, o_stats, g_stats, hidden, layers,
                 **kwargs):
        """The SAC actor-critic network with twin critics and stochastic policy.

        Args:
            inputs_tf (dict of tensors): all necessary inputs for the network: the
                observation (o), the goal (g), and the action (u)
            dimo (int): the dimension of the observations
            dimg (int): the dimension of the goals
            dimu (int): the dimension of the actions
            max_u (float): the maximum magnitude of actions; action outputs will be scaled
                accordingly
            o_stats (baselines.her.Normalizer): normalizer for observations
            g_stats (baselines.her.Normalizer): normalizer for goals
            hidden (int): number of hidden units that should be used in hidden layers
            layers (int): number of hidden layers
        """
        self.o_tf = inputs_tf['o']
        self.g_tf = inputs_tf['g']
        self.u_tf = inputs_tf['u']

        # Prepare inputs for actor and critics.
        o = self.o_stats.normalize(self.o_tf)
        g = self.g_stats.normalize(self.g_tf)
        input_pi = tf.concat(axis=1, values=[o, g])  # for actor

        # Stochastic actor network (Gaussian policy)
        with tf.variable_scope('pi'):
            # Shared layers for policy
            pi_hidden = nn(input_pi, [self.hidden] * self.layers)
            
            # Mean and log std outputs
            self.mu_tf = nn(pi_hidden, [self.dimu], activation=None)
            # Clip log std to prevent numerical instabilities
            self.log_std_tf = tf.clip_by_value(
                nn(pi_hidden, [self.dimu], activation=None), -20, 2)
            self.std_tf = tf.exp(self.log_std_tf)
            
            # Sample actions using reparameterization trick
            eps = tf.random_normal(tf.shape(self.mu_tf))
            self.pi_sample_tf = self.mu_tf + self.std_tf * eps
            
            # Apply tanh squashing and scale to action bounds
            self.pi_tf = self.max_u * tf.tanh(self.pi_sample_tf)
            
            # Compute log probability with tanh correction
            log_prob = tf.reduce_sum(
                -0.5 * ((self.pi_sample_tf - self.mu_tf) / self.std_tf) ** 2
                - 0.5 * np.log(2 * np.pi) - self.log_std_tf, axis=1, keepdims=True)
            
            # Tanh correction for bounded actions
            self.log_prob_tf = log_prob - tf.reduce_sum(
                tf.log(1 - tf.tanh(self.pi_sample_tf) ** 2 + 1e-6), axis=1, keepdims=True)
            
            # Deterministic policy for evaluation
            self.pi_deterministic_tf = self.max_u * tf.tanh(self.mu_tf)

        # Twin critic networks (Q1 and Q2)
        with tf.variable_scope('Q1'):
            # for policy training with Q1
            input_Q1_pi = tf.concat(axis=1, values=[o, g, self.pi_tf / self.max_u])
            self.Q1_pi_tf = nn(input_Q1_pi, [self.hidden] * self.layers + [1])
            # for critic training with Q1
            input_Q1 = tf.concat(axis=1, values=[o, g, self.u_tf / self.max_u])
            self._input_Q1 = input_Q1  # exposed for tests
            self.Q1_tf = nn(input_Q1, [self.hidden] * self.layers + [1], reuse=True)

        with tf.variable_scope('Q2'):
            # for policy training with Q2
            input_Q2_pi = tf.concat(axis=1, values=[o, g, self.pi_tf / self.max_u])
            self.Q2_pi_tf = nn(input_Q2_pi, [self.hidden] * self.layers + [1])
            # for critic training with Q2
            input_Q2 = tf.concat(axis=1, values=[o, g, self.u_tf / self.max_u])
            self._input_Q2 = input_Q2  # exposed for tests
            self.Q2_tf = nn(input_Q2, [self.hidden] * self.layers + [1], reuse=True)

        # Minimum Q-value for policy training (clipped double Q-learning)
        self.Q_pi_tf = tf.minimum(self.Q1_pi_tf, self.Q2_pi_tf)
