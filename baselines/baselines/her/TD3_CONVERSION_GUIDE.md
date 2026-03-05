# HER+DDPG to HER+TD3 Conversion Guide

This document provides the complete implementation for converting HER+DDPG to HER+TD3 based on your checklist.

## Files Created/Modified

### 1. New TD3 Actor-Critic Network (`actor_critic_td3.py`)
- **Location**: `/baselines/her/actor_critic_td3.py`
- **Purpose**: Implements twin critics (Q1, Q2) for TD3
- **Key Features**:
  - Twin independent critics with separate variable scopes
  - Actor network remains the same as DDPG
  - Provides `Q_pi_tf` as minimum of both critics for compatibility

### 2. TD3 Algorithm Implementation (`td3.py`)
- **Location**: `/baselines/her/td3.py`
- **Purpose**: Main TD3 algorithm with HER support
- **Key Changes from DDPG**:
  - **Target Policy Smoothing**: Adds noise to target actions and clips them
  - **Clipped Double Q-Learning**: Uses minimum of two target Q-values
  - **Delayed Policy Updates**: Updates actor every `policy_delay` steps
  - **Twin Critic Losses**: Separate losses for Q1 and Q2
  - **Three Optimizers**: Separate for Q1, Q2, and actor
  - **Modified Training Loop**: Handles delayed updates properly

### 3. TD3 Configuration (`config_td3.py`)
- **Location**: `/baselines/her/experiment/config_td3.py`
- **Purpose**: Configuration management for TD3+HER
- **New Parameters**:
  - `policy_noise`: 0.2 (target policy smoothing noise std)
  - `noise_clip`: 0.5 (noise clipping range)
  - `policy_delay`: 2 (actor update frequency)
  - `network_class`: Points to TD3 actor-critic

### 4. TD3 Main Training Script (`her_td3.py`)
- **Location**: `/baselines/her/her_td3.py`
- **Purpose**: Command-line interface for TD3+HER training
- **Features**: Similar to original HER script but adapted for TD3

### 5. Simple Example (`example_td3.py`)
- **Location**: `/baselines/her/example_td3.py`
- **Purpose**: Demonstrates basic TD3+HER setup

## Key Implementation Details

### TD3 Specific Changes

#### 1. Twin Critics
```python
# In ActorCriticTD3
with tf.variable_scope('Q1'):
    # Q1 network implementation
with tf.variable_scope('Q2'):
    # Q2 network implementation
```

#### 2. Target Policy Smoothing
```python
# In TD3._create_network()
target_noise = tf.random_normal(tf.shape(self.target.pi_tf), stddev=self.policy_noise)
target_noise = tf.clip_by_value(target_noise, -self.noise_clip, self.noise_clip)
target_action = self.target.pi_tf + target_noise
target_action = tf.clip_by_value(target_action, -self.max_u, self.max_u)
```

#### 3. Clipped Double Q-Learning
```python
# Use minimum of two target Q-values
target_Q_tf = tf.minimum(target_Q1_tf, target_Q2_tf)
```

#### 4. Delayed Policy Updates
```python
# In TD3.train()
self.train_step_counter += 1
if self.train_step_counter % self.policy_delay == 0:
    # Update actor and target networks
    actor_loss, pi_grad = self.sess.run([...])
    self.update_target_net()
```

#### 5. Separate Optimizers
```python
# Three separate Adam optimizers
self.Q1_adam = MpiAdam(self._vars('main/Q1'), scale_grad_by_procs=False)
self.Q2_adam = MpiAdam(self._vars('main/Q2'), scale_grad_by_procs=False)
self.pi_adam = MpiAdam(self._vars('main/pi'), scale_grad_by_procs=False)
```

### Demonstration Support (BC Loss & Q-Filter)

TD3 maintains full compatibility with the demonstration features:

```python
# Q-filter uses minimum Q-value for comparison
if self.bc_loss == 1 and self.q_filter == 1:
    maskMain = tf.reshape(tf.boolean_mask(self.main.Q_tf > self.main.Q_pi_tf, mask), [-1])
    # Apply behavior cloning loss only to filtered samples
```

### HER Integration

All HER functionality remains unchanged:
- Goal relabeling strategy
- Replay buffer structure
- Reward recomputation
- Episode processing

## Usage Examples

### Basic Usage
```python
from baselines.her.experiment.config_td3 import configure_td3, configure_dims, DEFAULT_PARAMS_TD3

# Configure for TD3+HER
params = DEFAULT_PARAMS_TD3.copy()
params.update({
    'env_name': 'FetchReach-v1',
    'network_class': 'baselines.her.actor_critic_td3:ActorCriticTD3',
    'policy_noise': 0.2,
    'noise_clip': 0.5,
    'policy_delay': 2,
})

dims = configure_dims(params)
policy = configure_td3(dims=dims, params=params)
```

### Command Line Training
```bash
python -m baselines.her.her_td3 --env_name FetchReach-v1 --n_epochs 200
```

### With Demonstrations
```bash
python -m baselines.her.her_td3 --env_name FetchReach-v1 \
    --bc_loss 1 --q_filter 1 --demo_file path/to/demos.npz \
    --num_demo 100 --demo_batch_size 128
```

## Key Differences from DDPG

1. **Network Architecture**: Twin critics instead of single critic
2. **Target Updates**: Only on delayed steps, not every step
3. **Target Computation**: Policy smoothing + clipped double Q
4. **Training Frequency**: Critics updated every step, actor every `policy_delay` steps
5. **Optimizers**: Three separate optimizers instead of two
6. **Variable Scopes**: `main/Q1`, `main/Q2`, `main/pi` instead of `main/Q`, `main/pi`

## Hyperparameter Recommendations

Based on TD3 paper and common practice:

- `policy_noise`: 0.2 (20% of action range)
- `noise_clip`: 0.5 (50% of action range)  
- `policy_delay`: 2 (update actor every 2 critic updates)
- `polyak`: 0.995 (slightly higher than DDPG's 0.95)

## Validation Checklist

✅ Twin critics with separate variable scopes
✅ Target policy smoothing implemented
✅ Clipped double Q-learning
✅ Delayed policy updates
✅ Three separate optimizers
✅ Demonstration support maintained
✅ HER replay strategy unchanged
✅ Action selection API compatible
✅ Logging includes TD3-specific metrics

## Notes

- The implementation maintains backward compatibility with existing HER infrastructure
- Rollout workers and environment handling remain unchanged
- All existing HER strategies (future, episode, etc.) work with TD3
- Demonstration buffer and behavior cloning features are preserved
- The TD3 paper recommends slightly different hyperparameters than DDPG, which are reflected in the defaults
