"""Training-only learning-signal measurements on complete multi-year episodes."""
import numpy as np
from reservoir_rl.common.advantages import SYSTEM_BY_RESERVOIR, advantage_mode, rollout_advantages


def critic_reward_spec(runner, channels):
    """Map each reservoir to the critic channel used for learning."""
    if runner.critic_reward_layout in ('mixed_by_reservoir', SYSTEM_BY_RESERVOIR):
        mapping = tuple(range(runner.num_agents))
        if channels != runner.num_agents or tuple(runner.actor_value_channels) != mapping:
            raise ValueError('Expected one critic channel per reservoir')
        system = runner.critic_reward_layout == SYSTEM_BY_RESERVOIR
        return dict(layout=runner.critic_reward_layout, actor_channels=mapping,
                    actor_reward_sources=(('system_reward' if system else 'mixed_reward'),)*channels,
                    actor_value_bases=(('system_return' if system else 'own_mixed_return'),)*channels,
                    fitted_reward_basis=runner.critic_reward_layout, legacy_value_available=False)
    mapping = (0,) * runner.num_agents
    if channels != 1 or tuple(runner.actor_value_channels) != mapping:
        raise ValueError('Expected one shared system-return value channel')
    return dict(layout=runner.critic_reward_layout, actor_channels=mapping,
        actor_reward_sources=(('mixed_reward' if runner.shared_v_per_a else 'system_reward'),)*runner.num_agents,
        actor_value_bases=('system_return',)*runner.num_agents,
        fitted_reward_basis='system_reward', legacy_value_available=False)


def signal_statistics(values):
    """Describe spread, without treating correlated daily rows as replicates."""
    values = np.asarray(values, dtype=np.float64).reshape(-1)
    if not np.isfinite(values).all():
        raise FloatingPointError('Non-finite learning-signal statistics')
    if not len(values):
        return dict(count=0, **dict.fromkeys(('mean', 'std', 'p05', 'median', 'p95', 'min', 'max')))
    return dict(count=int(values.size), mean=float(values.mean()), std=float(values.std(ddof=0)),
        p05=float(np.percentile(values, 5)), median=float(np.median(values)),
        p95=float(np.percentile(values, 95)), min=float(values.min()), max=float(values.max()))


def _fit(target, prediction):
    target, prediction = np.asarray(target, dtype=np.float64), np.asarray(prediction, dtype=np.float64)
    variance = float(target.var())
    return dict(rmse=float(np.sqrt(np.mean((prediction-target)**2))),
        bias=float(np.mean(prediction-target)), explained_variance=(None if variance < 1e-10 else
            float(1.-np.var(target-prediction)/variance)))


def _advantage_comparison(gae, mc):
    nonzero = (gae != 0.) & (mc != 0.)
    return dict(gae=signal_statistics(gae), monte_carlo=signal_statistics(mc),
        nonzero_comparison_count=int(nonzero.sum()),
        sign_disagreement_fraction=(float(np.mean(np.signbit(gae[nonzero]) != np.signbit(mc[nonzero])))
                                    if nonzero.any() else None))


def learning_signal_report(runner, before, post_prediction):
    """Measure frozen targets/advantages and in-sample critic fit in reward units.

    Monte Carlo here means realized reward-to-go for the collected actions,
    not the true expected value or advantage. No fitting, sampling, normalization
    state update, or policy acceptance decision occurs in this function.
    """
    cb = runner.critic_buffer
    shape = cb.rewards.shape
    if (len(shape) != 3 or shape[0] < 1 or shape[1] < 1 or
            shape[2] != runner.critic_output_dim):
        raise ValueError('Learning-signal diagnostics require complete cascade trajectories')
    spec = critic_reward_spec(runner, shape[2])
    signals = (before['mc'], before['prediction'], before['gae_targets'], post_prediction)
    for value in signals:
        if np.shape(value) != shape:
            raise ValueError('Learning-signal targets and predictions must match the rollout shape')
        if not np.isfinite(value).all():
            raise FloatingPointError('Non-finite learning-signal targets or predictions')
    if (cb.masks.shape != (shape[0]+1, shape[1], 1) or
            not np.isin(cb.masks, (0., 1.)).all() or not np.all(cb.masks[-1] == 0.) or
            not np.all(cb.bad_masks == 1.)):
        raise ValueError('Learning-signal diagnostics require complete rollout lanes without internal resets')
    if not np.all(cb.masks[1:-1] == 1.):
        raise ValueError('Parallel diagnostics require one complete episode per lane without autoresets')
    starts = np.zeros(shape[1], dtype=int)
    recorded_starts = getattr(runner, 'batch_episode_starts', starts)
    if not np.array_equal(starts, recorded_starts):
        raise ValueError('Learning-signal episode boundaries disagree with the rollout metadata')
    windows = runner.batch_window_starts
    source_years = runner.batch_source_years
    if len(windows) != len(starts) or len(source_years) != len(starts):
        raise ValueError('Learning-signal diagnostics require one source window per trajectory')
    ends = np.full(shape[1], shape[0], dtype=int)
    lengths = (ends-starts).tolist()
    recorded_lengths = getattr(runner, 'batch_episode_lengths', [])
    if recorded_lengths and list(recorded_lengths) != lengths:
        raise ValueError('Learning-signal episode lengths disagree with the rollout metadata')
    mc, old_prediction, targets, post_prediction = signals
    # Match the actual float32 training arithmetic before making float64 summaries.
    raw_advantage = before['actor_raw']
    mc_advantage = before['actor_mc']-old_prediction
    mode = advantage_mode(runner.algo_args['algo'])
    prepared = rollout_advantages(raw_advantage, mode, runner.actor_buffer)
    actors = []
    for i, (actor, buffer) in enumerate(zip(runner.actor, runner.actor_buffer)):
        active = buffer.active_masks[:-1] > 0.
        if active.shape != shape[:2]+(1,):
            raise ValueError('Learning-signal actor masks must match the rollout shape')
        if not np.array_equal(buffer.masks, cb.masks):
            raise ValueError('Learning-signal actor and critic episode boundaries must match')
        if not np.isfinite(buffer.active_masks).all():
            raise FloatingPointError('Non-finite learning-signal actor masks')
        # Actor rows have uniform temporal weight. Gamma remains part of
        # return/GAE targets, not an extra multiplier on policy or entropy rows.
        weights = np.ones_like(buffer.active_masks[:-1], dtype=np.float32)
        if actor.use_policy_active_masks:
            weights = weights*buffer.active_masks[:-1]
        objective = weights > 0.
        # train() exits before optimization for an entirely forced actor.
        if not active.any():
            objective = np.zeros_like(objective)
        channel = spec['actor_channels'][i]
        value = slice(channel, channel+1)
        signal = runner.actor_advantage_channels[i]
        own = slice(signal, signal+1)
        actor_raw = raw_advantage[..., own]
        actor_mc_advantage = mc_advantage[..., own]
        training_advantage = prepared[..., own]
        negative = objective & (actor_raw < 0.)
        reversals = int(np.count_nonzero(negative & (training_advantage > 0.)))
        comparison = _advantage_comparison(actor_raw[objective], actor_mc_advantage[objective])
        weight_sum = float(weights[objective].sum(dtype=np.float64))
        actors.append(dict(agent=i, value_channel=channel, advantage_channel=signal,
            learning_reward_source=spec['actor_reward_sources'][i],
            value_basis=spec['actor_value_bases'][i],
            reward=signal_statistics(runner.actor_rewards[..., own]),
            pre_value=signal_statistics(old_prediction[..., value]),
            post_value=signal_statistics(post_prediction[..., value]),
            gae_target=signal_statistics(targets[..., value]),
            mc_target=signal_statistics(mc[..., value]),
            target_field_scope='gae_target and mc_target describe the fitted critic head',
            actor_mc_return=signal_statistics(before['actor_mc'][..., own]),
            baseline_vs_actor_mc_pre=_fit(before['actor_mc'][..., own], old_prediction[..., value]),
            actor_return_target=signal_statistics(actor_raw + old_prediction[..., value]),
            actor_trace_minus_mc_advantage=signal_statistics((actor_raw-actor_mc_advantage)[objective]),
            negative_raw_objective_rows=int(negative.sum()),
            negative_to_positive_rows=reversals,
            negative_to_positive_fraction=(reversals/int(negative.sum()) if negative.any() else None),
            critic_mc_pre=_fit(mc[..., value], old_prediction[..., value]),
            critic_mc_post=_fit(mc[..., value], post_prediction[..., value]),
            controllable_rows=int(active.sum()), objective_rows=int(objective.sum()),
            normalization_scope={'all_rows': ('one_system_channel_all_rows' if raw_advantage.shape[2] == 1
                                             else 'own_reservoir_channel_all_rows'),
                                 'active_rows': ('any_controllable_reservoir_rows' if raw_advantage.shape[2] == 1 else 'own_controllable_rows'),
                                 'none': 'none'}[mode],
            actor_advantage_estimator='gae' if cb.use_gae else 'discounted_return',
            raw_advantage=comparison['gae'], training_advantage=signal_statistics(training_advantage[objective]),
            gae_mc_sign_disagreement_fraction=comparison['sign_disagreement_fraction'],
            nonzero_comparison_count=comparison['nonzero_comparison_count'], objective_weight_sum=weight_sum,
            weighted_training_advantage_mean=(float(np.sum(
                weights[objective].astype(np.float64)*training_advantage[objective])/weight_sum)
                if weight_sum > 0. else None)))
    per_episode = []
    for lane, (window, start, end) in enumerate(zip(windows, starts, ends)):
        rows = (slice(start, end), slice(lane, lane+1))
        entry = dict(window_start_year=int(window), source_years=list(source_years[lane]),
            episode_days=int(end-start), critic_fitted_reward_basis=spec['fitted_reward_basis'],
            realized_fitted_return_reward_units=float(mc[start, lane].mean()),
            gae_start_target=float(targets[start, lane].mean()),
            pre_value_start=float(old_prediction[start, lane].mean()),
            critic_mc_pre=_fit(mc[rows], old_prediction[rows]),
            critic_mc_post=_fit(mc[rows], post_prediction[rows]),
            gae_target_vs_mc=_fit(mc[rows], targets[rows]),
            advantages=_advantage_comparison(raw_advantage[rows], mc_advantage[rows]))
        entry['episode_reward'] = float(mc[start, lane].mean())
        per_episode.append(entry)
    unique, counts = np.unique(np.asarray(windows, dtype=int), return_counts=True)
    frequencies = counts.astype(np.float64)/len(windows)
    use_gae = bool(getattr(cb, 'use_gae', runner.algo_args['algo'].get('use_gae', True)))
    return dict(scope='training_rollout', gamma=float(cb.gamma), gae_lambda=float(cb.gae_lambda),
        final_truncated=cb.final_truncated[:, 0].astype(bool).tolist(),
        final_bootstrap_value_reward_units=(cb.bootstrap_masks[-1]*before['next_prediction'][-1]).tolist(),
        mc_scope='realized rewards within the sampled window, excluding any cutoff bootstrap',
        use_gae=use_gae, target_estimator='gae' if use_gae else 'discounted_return',
        actor_temporal_weighting='uniform_rollout_rows',
        actor_objective_reduction='mean over all rollout rows; configured active masks zero excluded rows',
        interpretation='realized Monte Carlo targets and rowwise spread on the collected training trajectories; '
                       'not true advantages, independent daily samples, or held-out critic accuracy',
        batch=dict(episode_trajectories=len(windows), episode_horizon_days=int(shape[0]),
            parallel_environments=int(shape[1]), daily_rows=int(shape[0]*shape[1]), unique_window_count=len(unique),
            window_start_counts={str(window):int(count) for window, count in zip(unique, counts)},
            window_diversity_effective_count=float(1./np.square(frequencies).sum()),
            diversity_definition='inverse concentration of sampled-window frequencies; not statistical sample size',
            episode_lengths=lengths, trajectory_return_statistics=signal_statistics(
                [mc[start, lane].mean() for lane, start in enumerate(starts)])),
        critic_output_layout=spec['layout'], critic_fitted_reward_basis=spec['fitted_reward_basis'],
        actor_value_channels=list(spec['actor_channels']),
        legacy_team_value_available=spec['legacy_value_available'],
        gae_target_vs_mc=_fit(mc, targets),
        advantages=_advantage_comparison(raw_advantage, mc_advantage),
        actors=actors, per_episode=per_episode)
