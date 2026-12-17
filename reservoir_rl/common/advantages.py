"""HAPPO advantage preprocessing shared by the optimizer and its diagnostics."""
import numpy as np

LEARNING_REWARD_SOURCES = ('individual_mixed', 'system')
SYSTEM_BY_RESERVOIR = 'system_by_reservoir'


def critic_reward_vector(transition, layout):
    """Route the environment's reward to the stored critic channels."""
    if layout == SYSTEM_BY_RESERVOIR:
        return np.full_like(transition['mixed_rewards'], transition['system_reward'], dtype=np.float64)
    if layout == 'system_reward':
        return [transition['system_reward']]
    return transition['mixed_rewards']


NORMALIZATION_LABELS = {
    'all_rows': 'per_reservoir_over_common_rollout_rows',
    'active_rows': 'per_reservoir_over_controllable_rows',
    'none': 'none',
}


def advantage_mode(settings, *, legacy_all_rows=False):
    """Read the explicit mode or resolve a historical boolean setting."""
    mode = settings.get('advantage_normalization')
    if 'advantage_normalization' not in settings:
        return 'all_rows' if settings.get('normalize_shared_advantages', legacy_all_rows) else 'active_rows'
    if mode not in NORMALIZATION_LABELS:
        raise ValueError('advantage_normalization must be all_rows, active_rows, or none')
    return mode


def all_row_advantages(raw):
    """Use separate rollout moments for each final-axis value channel."""
    return (raw - raw.mean(axis=(0, 1), keepdims=True)) / (raw.std(axis=(0, 1), keepdims=True) + 1e-5)


def active_row_advantages(raw, mask):
    """Use controllable rows for one reservoir's moments."""
    selected = raw[mask > 0]
    if not selected.size:
        return np.zeros_like(raw)
    return (raw - selected.mean()) / (selected.std() + 1e-5)


SYSTEM_NORMALIZATION_LABELS = {
    'all_rows': 'system_over_all_rollout_rows',
    'active_rows': 'system_over_any_controllable_reservoir_rows',
    'none': 'none',
}


def system_advantages(raw, mode, buffers):
    """Prepare one scalar advantage per transition before pooling actor lanes."""
    if raw.ndim != 3 or raw.shape[-1] != 1:
        raise ValueError('Expected scalar system advantages with shape (days, lanes, 1)')
    if mode == 'all_rows':
        return all_row_advantages(raw)
    if mode == 'active_rows':
        active = np.logical_or.reduce([b.active_masks[:-1] > 0 for b in buffers])
        return active_row_advantages(raw, active)
    return raw


def learning_objective(settings):
    mode = settings.get('critic_mode', 'per_reservoir')
    source = settings.get('learning_reward_source', 'individual_mixed')
    if source not in LEARNING_REWARD_SOURCES:
        raise ValueError('learning_reward_source must be individual_mixed or system')
    if source == 'system':
        if mode != 'per_reservoir':
            raise ValueError('System reward ablation requires five per-reservoir critics')
        return dict(advantage_source='per_reservoir_system', critic_reward_layout=SYSTEM_BY_RESERVOIR,
                    reward_formula='0.5 * sum(local rewards) + 0.5 * global reward',
                    actor_value_channels=list(range(5)), normalization=NORMALIZATION_LABELS[advantage_mode(settings)])
    if mode not in ('global', 'per_reservoir', 'shared_v_per_a'):
        raise ValueError('critic_mode must be global, per_reservoir or shared_v_per_a')
    if mode == 'global':
        return dict(advantage_source='common_system', critic_reward_layout='system_reward',
                    reward_formula='0.5 * sum(local rewards) + 0.5 * global reward',
                    actor_value_channels=[0]*5, normalization=SYSTEM_NORMALIZATION_LABELS[advantage_mode(settings)])
    if mode == 'shared_v_per_a':
        return dict(advantage_source='shared_v_per_a', critic_reward_layout='system_value_mixed_actor_rewards',
                    reward_formula='0.5 * own local reward + 0.5 * global reward',
                    actor_value_channels=[0]*5, normalization=NORMALIZATION_LABELS[advantage_mode(settings)])
    return dict(advantage_source='individual_mixed', critic_reward_layout='mixed_by_reservoir',
                reward_formula='0.5 * own local reward + 0.5 * global reward',
                actor_value_channels=list(range(5)), normalization=NORMALIZATION_LABELS[advantage_mode(settings)])


def shared_value_advantages(rewards, values, buffer):
    """Per-agent TD traces using the frozen scalar system value in reward units."""
    if rewards.shape != (*buffer.rewards.shape[:2], 5):
        raise ValueError('Expected five mixed rewards per time step and rollout lane')
    if values.shape != (rewards.shape[0]+1, rewards.shape[1], 1):
        raise ValueError('Shared-value advantages require one value per state and rollout lane')
    residuals = rewards + buffer.gamma * buffer.bootstrap_masks[1:] * values[1:] - values[:-1]
    advantages = np.empty_like(rewards)
    trace = np.zeros_like(rewards[0])
    decay = buffer.gamma * (buffer.gae_lambda if buffer.use_gae else 1.)
    for t in reversed(range(len(rewards))):
        trace = residuals[t] + decay * buffer.masks[t+1] * trace
        if buffer.use_proper_time_limits:
            trace = trace * buffer.bad_masks[t+1]
        advantages[t] = trace
    return advantages


def rollout_advantages(raw, mode, buffers):
    """Normalize each critic channel before pooling reservoir decisions for PPO."""
    if raw.shape[-1] == 1:
        return system_advantages(raw, mode, buffers)
    if raw.ndim != 3 or raw.shape[-1] != len(buffers):
        raise ValueError('Expected one reward channel per reservoir')
    if mode == 'active_rows':
        return np.concatenate([active_row_advantages(raw[..., i:i+1], buffer.active_masks[:-1])
                               for i, buffer in enumerate(buffers)], axis=-1)
    return all_row_advantages(raw) if mode == 'all_rows' else raw
