"""Read-only accounting of sampled episodes, separate from rewards and updates."""
import csv
import json
import numpy as np
from reservoir_rl.envs.cascade_reservoir.data_loader import IDS
from reservoir_rl.envs.cascade_reservoir.storage_accounting import storage_change_summary
from reservoir_rl.envs.cascade_reservoir.reward import PENALTY_TERMS, REWARD_AGGREGATION, REWARD_DEFINITION, service_requirement_metadata


ACTION_FIELDS = ('target_release_m3s', 'actual_release_m3s', 'realized_action',
                 'correction_magnitude', 'correction_penalty')
STEP_METRIC_FIELDS = (
    'phase', 'seed', 'episode', 'episode_step', 'date', 'training_steps',
    'reward', 'generation_reward', 'ecological_flow_penalty', 'generation_MWh',
    'ecological_flow_shortfall_m3s', 'ecological_flow_deficit_m3',
    'guaranteed_output_penalty', 'guaranteed_output_shortfall_mw', 'guaranteed_output_deficit_mwh',
    'navigation_flow_penalty', 'navigation_flow_shortfall_m3s', 'navigation_flow_deficit_m3',
    'action_violation_rate', *(f'{reservoir}_{key}' for reservoir in IDS for key in ACTION_FIELDS),
)
CONSTRAINT_VECTOR_FIELDS = ('physical_low_m3s', 'physical_high_m3s',
                     'service_feasible', 'ecological_flow_feasible', 'navigation_flow_feasible',
                     'guaranteed_output_feasible')
DEFICIT_FIELDS = dict(ecological_deficit_m3s='ecological_flow', navigation_deficit_m3s='navigation_flow',
                      output_deficit_mw='guaranteed_output')
INTERVAL_FIELDS = ('mapping_min_m3s', 'mapping_max_m3s', 'service_min_m3s', 'service_max_m3s')
CONSTRAINT_FIELDS = (*CONSTRAINT_VECTOR_FIELDS, *INTERVAL_FIELDS, 'service_intervals_m3s', 'normalized_command',
                     'action_violation', 'correction_magnitude_m3s', *DEFICIT_FIELDS)
TWO_STAGE_STEP_FIELDS = STEP_METRIC_FIELDS + tuple(
    f'{reservoir}_{key}' for reservoir in IDS for key in CONSTRAINT_FIELDS)


def constraint_record(transition, i):
    fields = {key: transition[key][i].item() for key in CONSTRAINT_VECTOR_FIELDS}
    intervals = transition['service_intervals_m3s'][i]
    fields.update(mapping_min_m3s=float(transition['mapping_min'][i]),
                  mapping_max_m3s=float(transition['mapping_max'][i]),
                  service_min_m3s=float(intervals[0][0]) if intervals else None,
                  service_max_m3s=float(intervals[-1][1]) if intervals else None)
    fields['service_intervals_m3s'] = json.dumps(intervals,
                                                 separators=(',', ':'), allow_nan=False)
    fields.update(normalized_command=float(transition['normalized_actions'][i]),
                  correction_magnitude_m3s=float(abs(transition['release'][i]-transition['target_release'][i])),
                  action_violation=bool(transition['action_violation'][i]))
    for field, term in DEFICIT_FIELDS.items():
        fields[field] = float(transition['service_shortfalls'][term][i])
    return fields


_STEP_VALUE_FIELDS = STEP_METRIC_FIELDS[6:]
_OPTIONAL_STEP_FIELDS = ('navigation_flow_shortfall_m3s', 'navigation_flow_deficit_m3', 'ecological_flow_shortfall_m3s', 'ecological_flow_deficit_m3', 'guaranteed_output_shortfall_mw', 'guaranteed_output_deficit_mwh')


def _step_integer(value, name, minimum=0):
    if (isinstance(value, (bool, np.bool_)) or
            not isinstance(value, (int, np.integer)) or value < minimum):
        raise ValueError(name+' must be an integer >= '+str(minimum))
    return int(value)


def _step_number(value, name):
    try:
        number = float(value)
    except (ValueError, TypeError, OverflowError) as exc:
        raise ValueError(name+' must be a finite scalar') from exc
    if not np.isfinite(number):
        raise ValueError(name+' must be a finite scalar')
    return number


def _step_sum(values, name):
    values = np.asarray(values, dtype=np.float64)
    if values.shape != (len(IDS),) or not np.isfinite(values).all() or (values < 0.).any():
        raise ValueError(name+' must be a finite nonnegative five-vector')
    return _step_number(values.sum(), name)


def step_record(transition, *, seed, episode, episode_step, phase, training_steps):
    """Key team metrics for one executed day, without a physical trajectory.

    Reward and weighted penalty components retain the legacy undiscounted team
    metric. The default critic learns each reservoir's mixed return.
    Both are recorded separately in episode summaries. Generation and physical shortfalls are sums
    across the five reservoirs. An unavailable service measurement is None;
    a measured zero shortfall remains zero, even with reward penalties disabled.
    Values retain full precision until the CSV writer serializes them.
    """
    if phase not in ('training', 'evaluation', 'training_evaluation', 'validation_evaluation'):
        raise ValueError('Unknown daily log phase: '+str(phase))
    costs = transition.get('reward_penalty_components', {})
    record = dict(phase=phase, seed=_step_integer(seed, 'seed'),
        episode=_step_integer(episode, 'episode'),
        episode_step=_step_integer(episode_step, 'episode_step', 1),
        date=str(transition['date']), training_steps=_step_integer(training_steps, 'training_steps'),
        reward=_step_number(transition['reward'], 'reward'),
        generation_reward=_step_number(transition.get('generation_reward', transition['reward']),
                                       'generation_reward'),
        ecological_flow_penalty=_step_number(costs.get('ecological_flow', 0.),
                                             'ecological_flow_penalty'),
        navigation_flow_penalty=_step_number(costs.get('navigation_flow', 0.), 'navigation_flow_penalty'),
        guaranteed_output_penalty=_step_number(costs.get('guaranteed_output', 0.), 'guaranteed_output_penalty'),
        generation_MWh=_step_sum(transition['energy'], 'generation_MWh'))
    record['action_violation_rate'] = float(np.mean(transition['action_violation']))
    for i, reservoir in enumerate(IDS):
        for key, source in zip(ACTION_FIELDS, ('target_release', 'release', 'realized_action',
                                               'correction_magnitude', 'correction_penalty')):
            record[f'{reservoir}_{key}'] = float(transition[source][i])
        if 'service_intervals_m3s' in transition:
            record.update({f'{reservoir}_{key}': value for key, value in constraint_record(transition, i).items()})
    measurements = (
        ('navigation_flow_shortfall_m3s', 'service_shortfalls', 'navigation_flow'),
        ('navigation_flow_deficit_m3', 'service_shortfall_integrals', 'navigation_flow'),
        ('guaranteed_output_shortfall_mw', 'service_shortfalls', 'guaranteed_output'),
        ('guaranteed_output_deficit_mwh', 'service_shortfall_integrals', 'guaranteed_output'),
        ('ecological_flow_shortfall_m3s', 'service_shortfalls', 'ecological_flow'),
        ('ecological_flow_deficit_m3', 'service_shortfall_integrals', 'ecological_flow'),
    )
    for name, source, term in measurements:
        values = transition.get(source, {}).get(term)
        record[name] = None if values is None else _step_sum(values, name)
    return record


class StepMetricsWriter:
    """A fixed, scalar CSV table; write one header and flush every daily row.

    Ten significant digits limit storage while preserving useful precision in
    the logged metrics. Formatting never changes the transition or training.
    Missing service measurements are empty CSV cells, distinct from zero.
    """

    def __init__(self, stream, *, two_stage=False):
        self.fields = TWO_STAGE_STEP_FIELDS if two_stage else STEP_METRIC_FIELDS
        self.stream = stream
        self.writer = csv.writer(stream, lineterminator='\n')
        self.writer.writerow(self.fields)
        self.stream.flush()

    def write(self, record):
        if set(record) != set(self.fields):
            raise ValueError('Daily CSV rows must contain exactly STEP_METRIC_FIELDS')
        row = []
        for name in self.fields:
            value = record[name]
            if name in _STEP_VALUE_FIELDS:
                if value is None and name in _OPTIONAL_STEP_FIELDS:
                    value = ''
                else:
                    value = format(_step_number(value, name), '.10g')
            row.append(value)
        self.writer.writerow(row)
        self.stream.flush()


def log_step(record, writer):
    """Persist one compact daily row without printing it or retaining history."""
    if writer is not None:
        writer.write(record)


def episode_record(env, rewards, energy_by_reservoir, seed, episode, gamma,
                   gae_lambda, failed_episodes, failure=None, feasibility=None):
    """Describe real executed days; a rejected transition contributes no energy.

    Failure rates count failed episode attempts, not soft reservoir-day events.
    The current runner still stops on a hard failure after emitting this record.
    """
    days = env.index-env.start
    completed = failure is None and env.index == env.stop
    failed = failure is not None
    if not (completed or failed):
        raise ValueError('Episode accounting requires completion or an explicit failure')
    energy = np.asarray(energy_by_reservoir, dtype=np.float64)
    if energy.shape != (5,) or not np.isfinite(energy).all() or (energy < 0.).any():
        raise ValueError('Generation must be a finite nonnegative five-vector')
    totals = rewards.summary()
    if rewards.gamma != gamma or rewards.steps != days:
        raise ValueError('Episode accounting must use the training gamma and executed days')
    power = totals['episode_generation_reward']
    costs = {k: totals['episode_penalty_'+k] for k in PENALTY_TERMS}
    if not np.isclose(rewards.undiscounted_generation_reward,
                      energy.sum()/env.physics.reference_energy, rtol=1e-10, atol=1e-9):
        raise ValueError('Power Reward and actual generation disagree')
    if not np.isclose(totals['episode_reward'], power-sum(costs.values()), rtol=1e-10, atol=1e-9):
        raise ValueError('Reward components do not sum to Total Reward')
    percentages = {k: 100.*v/power if power > 0. else None for k,v in costs.items()}
    percentages['total'] = 100.*sum(costs.values())/power if power > 0. else None
    requirements = getattr(env.data, 'service_requirements', None)
    # Imported at call time: evaluation itself imports the compact step writer.
    from reservoir_rl.envs.cascade_reservoir.evaluation import episode_constraint_status
    constraints = episode_constraint_status(completed=completed, physical_feasible=not failed,
        service_shortfalls=rewards.shortfall_summary())
    record = dict(record_type='training_episode', seed=int(seed), episode=int(episode),
        action_violation_rate=totals['action_violation_rate'],
        window_start_year=int(env.data.dates[env.start].year), **constraints,
        source_years=list(dict.fromkeys(day.year for day in env.data.dates[env.start:env.stop])),
        episode_horizon_days=int(env.stop-env.start),
        start_date=env.data.dates[env.start].isoformat(),
        end_date=env.data.dates[env.stop-1].isoformat(),
        calendar_days=int(env.stop-env.start), simulated_days=int(days),
        actual_generation_MWh=float(energy.sum()), actual_generation_TWh=float(energy.sum()/1e6),
        episode_generation_TWh=float(energy.sum()/1e6) if completed else None,
        generation_MWh_by_reservoir=energy.tolist(), reservoir_ids=list(IDS),
        power_reward=power, **{k+'_penalty':v for k,v in costs.items()},
        total_soft_penalty=sum(costs.values()),
        total_reward=totals['episode_reward'], penalty_to_power_percent=percentages,
        learning_rewards=rewards.learning_summary(),
        hard_constraint_failed=failed, hard_constraint_failure_rate=float(failed),
        hard_constraint_failure_rate_so_far=failed_episodes/float(episode),
        attempted_episodes=int(episode), failed_episodes_so_far=int(failed_episodes), failure=failure,
        service_requirements_available=True,
        ecological_flow_requirements_available=requirements is not None,
        service_shortfalls=rewards.shortfall_summary(),
        service_requirements=service_requirement_metadata(env.data),
        gamma=float(gamma), gae_lambda=float(gae_lambda),
        reward_aggregation=REWARD_AGGREGATION, reward_definition=REWARD_DEFINITION,
        **env.observation_metadata(),
        **env.observation_clipping_log(),
        reward_penalties=dict(env.reward_settings), reference_energy_MWh=env.physics.reference_energy,
        **storage_change_summary(env.initial_storage, env.storage),
        release_bounds_scope='current_transition')
    if feasibility is not None:
        record.update(feasibility)
    return record


def log_episode(record, stream=None, *, console=False):
    """Persist detailed JSON independently of the opt-in console echo."""
    encoded = json.dumps(record, allow_nan=False)
    if stream is not None:
        stream.write(encoded+'\n')
        stream.flush()
    if console:
        print('EPISODE_METRICS '+encoded, flush=True)
