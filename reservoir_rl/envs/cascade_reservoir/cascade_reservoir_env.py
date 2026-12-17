"""Local observations and physically feasible reservoir episode transitions."""
import numpy as np
from gym.spaces import Box, Discrete
from reservoir_rl.envs.cascade_reservoir.data_loader import IDS, validate_service_scale
from reservoir_rl.envs.cascade_reservoir.reservoir_physics import (
    ReservoirPhysics, InfeasibleCascade)
from reservoir_rl.envs.cascade_reservoir.reward import OperationReward, reward_settings
from reservoir_rl.envs.cascade_reservoir.episodes import (
    DEFAULT_EPISODE_DAYS, DEFAULT_ACTION_BINS, EpisodeData, positive_integer)
from reservoir_rl.envs.cascade_reservoir.level_ramp import (
    RAMP_LEVEL_TOLERANCE_M, daily_level_ramp_limits)

ACTOR_OBSERVATION_LAYOUT = 'cascade_local_upstream_downstream_system_v10'
CRITIC_STATE_LAYOUT = 'concatenated_five_actor_observations_v4'
OBSERVATION_NORMALIZATIONS = ('original', 'bounded', 'balanced')
BALANCED_FLOW_INDICES = (1, 2, 10, 15, 16)

# The order is a public data contract. Keep it identical for every reservoir.
ACTOR_OBSERVATION_FEATURES = (
    'current_water_level_fraction',
    'actual_total_inflow_fraction_of_release_capacity',
    'next7d_mean_incremental_inflow_forecast_standardized',
    'season_sin',
    'season_cos',
    'next_day_max_permitted_water_level_fraction',
    'next_day_min_permitted_water_level_fraction',
    'previous_requested_normalized_action',
    'current_storage_ratio',
    'remaining_regulation_capacity_ratio',
    'actual_total_release_fraction_of_release_capacity',
    'actual_turbine_release_fraction_of_turbine_capacity',
    'actual_power_fraction_of_installed_capacity',
    'previous_realized_normalized_action',
    'upstream_water_level_fraction',
    'upstream_actual_release_fraction_of_release_capacity',
    'upstream_next7d_mean_incremental_inflow_forecast_standardized',
    'downstream_water_level_fraction',
    'downstream_remaining_regulation_capacity_ratio',
    'total_storage_fraction_of_combined_normal_storage',
    'total_power_fraction_of_total_installed_capacity',
    'flood_season_indicator',
)
ACTOR_OBSERVATION_SIZE = len(ACTOR_OBSERVATION_FEATURES)
CRITIC_STATE_SIZE = len(IDS) * ACTOR_OBSERVATION_SIZE
BOUNDED_LOW = np.zeros(ACTOR_OBSERVATION_SIZE, dtype=np.float32)
BOUNDED_LOW[3:5] = -1.


def _bounded_flow(flow, reference):
    ratio = flow / reference
    excess = np.maximum(ratio - 1., 0.)
    return .9 * np.minimum(ratio, 1.) + .1 * (excess / (1./9. + excess))


def _balanced_flow(flow, reference):
    if np.any(flow < 0.) or not np.isfinite(flow).all():
        raise ValueError('Balanced flow encoding requires finite nonnegative flow')
    return flow / (flow + reference)


def actor_observation_features(use_daily_level_limits=None, flow_normalization="baseline"):
    """Return the fixed 22-feature layout for either daily-limit setting."""
    if flow_normalization == "release_capacity":
        return tuple(name.replace("_standardized", "_fraction_of_release_capacity")
                     for name in ACTOR_OBSERVATION_FEATURES)
    if flow_normalization not in ("baseline", "forecast_zscore"):
        raise ValueError("Unknown flow observation normalization: "+str(flow_normalization))
    return ACTOR_OBSERVATION_FEATURES


def _level_curve(data, storage):
    """Evaluate the supplied monotone storage-to-level anchors on row vectors."""
    storage = np.asarray(storage, dtype=np.float64)
    if storage.ndim != 2 or storage.shape[1] != len(IDS):
        raise ValueError('Water-level lookup requires a (rows, 5) storage matrix')
    levels = np.empty_like(storage)
    for i, name in enumerate(IDS):
        points = data.anchors[name]
        levels[:, i] = np.interp(storage[:, i], points[:, 1], points[:, 0])
    return levels


def actor_observations_from_components(data, level_limits, storage, previous_release,
        previous_requested_action, previous_realized_action, previous_power, previous_turbine, index, *, flow_observation_scale=1.,
        flow_normalization="baseline", observation_normalization="original", clip_mask=None):
    """Build the 22-feature layout from decision-time components.

    ``actual_total_inflow`` is the physically available inflow at the decision
    instant: external/incremental inflow plus the previous day's executed
    upstream release. The current upstream release is not known yet. The
    forecast is the supplied issued forecast of local incremental inflow and is
    scaled by the selected mode, never recomputed
    from future observations. Levels use the configured operating-level range;
    flows use release/turbine capacity; power uses installed capacity.
    """
    storage = np.asarray(storage, dtype=np.float64)
    if storage.ndim != 2 or storage.shape[1] != len(IDS):
        raise ValueError('Observation storage must have shape (rows, 5)')
    rows = storage.shape[0]
    index = np.asarray(index, dtype=np.int64).reshape(-1)
    if index.shape != (rows,):
        raise ValueError('Observation index must have one entry per storage row')
    fields = (previous_release, previous_requested_action, previous_realized_action, previous_power, previous_turbine)
    arrays = [np.asarray(value, dtype=np.float64) for value in fields]
    if any(value.shape != storage.shape or not np.isfinite(value).all() for value in arrays):
        raise ValueError('Observation components must be finite (rows, 5) matrices')
    previous_release, previous_requested_action, previous_realized_action, previous_power, previous_turbine = arrays
    if ((previous_requested_action < 0.) | (previous_requested_action > 1.)).any():
        raise ValueError('Previous requested actions must be normalized to [0, 1]')

    levels = _level_curve(data, storage)
    external = np.asarray(data.external[index], dtype=np.float64)
    forecast = np.asarray(data.inflow_forecast[index], dtype=np.float64)
    if external.shape != storage.shape or forecast.shape != storage.shape:
        raise ValueError('Observation forcing arrays must match storage rows')
    total_inflow = external.copy()
    total_inflow[:, 1:] += previous_release[:, :-1]
    bounded = observation_normalization == "bounded"
    balanced = observation_normalization == "balanced"
    if observation_normalization not in OBSERVATION_NORMALIZATIONS:
        raise ValueError("Unknown observation normalization: "+str(observation_normalization))
    if bounded:
        flow_observation_scale = 1.
        forecast_feature = _bounded_flow(forecast, data.forecast_reference)
    elif balanced:
        forecast_feature = _balanced_flow(forecast, data.balanced_forecast_reference)
    elif flow_normalization == "baseline":
        forecast_feature = (forecast-data.flow_mean)/data.flow_std
    elif flow_normalization == "forecast_zscore":
        forecast_feature = (forecast-data.forecast_mean)/data.forecast_std
    elif flow_normalization == "release_capacity":
        forecast_feature = (forecast/data.release_cap) * flow_observation_scale
    else:
        raise ValueError("Unknown flow observation normalization: "+str(flow_normalization))

    storage_span = data.vmax-data.vmin
    level_min, level_max = data.levels(data.vmin), data.levels(data.vmax)
    level_span = level_max-level_min
    storage_ratio = (storage-data.vmin)/storage_span
    remaining_ratio = (data.vmax-storage)/storage_span
    if not bounded:
        remaining_ratio = np.clip(remaining_ratio, 0., 1.)
    if balanced:
        inflow_feature = _balanced_flow(total_inflow, data.balanced_inflow_reference)
        release_fraction = _balanced_flow(previous_release, data.balanced_release_reference)
    else:
        inflow_feature = (_bounded_flow(total_inflow, data.inflow_reference) if bounded else
                          (total_inflow/data.release_cap) * flow_observation_scale)
        release_fraction = (previous_release/data.release_cap) * flow_observation_scale
    turbine_fraction = previous_turbine/data.turbine_cap
    power_fraction = previous_power/data.power_cap

    if level_limits is None:
        next_lower = np.broadcast_to(data.levels(data.vmin), storage.shape)
        next_upper = np.broadcast_to(data.levels(data.vmax), storage.shape)
    else:
        next_lower = np.asarray(level_limits.level_lower[index], dtype=np.float64)
        next_upper = np.asarray(level_limits.level_upper[index], dtype=np.float64)
    if next_lower.shape != storage.shape or next_upper.shape != storage.shape:
        raise ValueError('Next-day level bounds must match observation rows')

    # A common non-leap reference year gives each retained month/day the same phase.
    phases = np.asarray([2.*np.pi*(data.dates[i].replace(year=2001).timetuple().tm_yday-1)/365
                         for i in index], dtype=np.float64)
    flood = np.asarray([1. if 6 <= data.dates[i].month <= 9 else 0. for i in index], dtype=np.float64)
    system_storage = storage.sum(axis=1)/data.vmax.sum()
    system_power = previous_power.sum(axis=1)/data.power_cap.sum()

    observations = np.zeros((rows, len(IDS), ACTOR_OBSERVATION_SIZE), dtype=np.float64)
    for i in range(len(IDS)):
        observations[:, i, 0] = (levels[:, i]-level_min[i])/level_span[i]
        observations[:, i, 1] = inflow_feature[:, i]
        observations[:, i, 2] = forecast_feature[:, i]
        observations[:, i, 3] = np.sin(phases)
        observations[:, i, 4] = np.cos(phases)
        observations[:, i, 5] = (next_upper[:, i]-level_min[i])/level_span[i]
        observations[:, i, 6] = (next_lower[:, i]-level_min[i])/level_span[i]
        observations[:, i, 7] = previous_requested_action[:, i]
        observations[:, i, 8] = storage_ratio[:, i]
        observations[:, i, 9] = remaining_ratio[:, i]
        observations[:, i, 10] = release_fraction[:, i]
        observations[:, i, 11] = turbine_fraction[:, i]
        observations[:, i, 12] = power_fraction[:, i]
        observations[:, i, 13] = previous_realized_action[:, i]
        if i:
            observations[:, i, 14] = (levels[:, i-1]-level_min[i-1])/level_span[i-1]
            observations[:, i, 15] = release_fraction[:, i-1]
            observations[:, i, 16] = forecast_feature[:, i-1]
        if i < len(IDS)-1:
            observations[:, i, 17] = (levels[:, i+1]-level_min[i+1])/level_span[i+1]
            observations[:, i, 18] = remaining_ratio[:, i+1]
        else:
            observations[:, i, 18] = 1.
        observations[:, i, 19] = system_storage
        observations[:, i, 20] = system_power
        observations[:, i, 21] = flood
    if bounded:
        if not np.isfinite(observations).all():
            raise FloatingPointError('Non-finite pre-clipping observations')
        if clip_mask is not None:
            clip_mask[...] = (observations < BOUNDED_LOW) | (observations > 1.)
        np.clip(observations, BOUNDED_LOW, 1., out=observations)
    observations = observations.astype(np.float32)
    if not np.isfinite(observations).all():
        raise FloatingPointError('Non-finite reservoir actor observations')
    return observations


class CascadeReservoirEnv:
    n_agents = 5
    observation_layout = ACTOR_OBSERVATION_LAYOUT
    critic_state_layout = CRITIC_STATE_LAYOUT

    def observation_metadata(self):
        metadata = dict(observation_normalization=self.observation_normalization,
                    actor_observation_layout=self.observation_layout,
                    actor_observation_size=self.observation_size,
                    actor_observation_features=list(self.observation_features),
                    critic_state_layout=self.critic_state_layout, critic_state_size=self.state_size,
                    critic_input_layout='concatenated_actor_observations_WDD_BHT_XLD_XJB_THR',
                    feature_normalization=dict(
                        flow_normalization=self.flow_normalization,
                        flow_observation_scale=self.flow_observation_scale,
                        water_level='(level - operating_level_min) / operating_level_span',
                        total_inflow='actual available total inflow / release capacity',
                        forecast={'baseline': 'issued next-7-day mean incremental inflow, training-year standardized',
                                  'forecast_zscore': 'issued forecast standardized by source-reservoir training forecast moments',
                                  'release_capacity': 'flow_observation_scale * issued forecast / source release capacity'
                                  }[self.flow_normalization],
                        **(dict(forecast_mean_m3s=self.data.forecast_mean.tolist(),
                                forecast_scale_m3s=self.data.forecast_std.tolist())
                           if self.flow_normalization == 'forecast_zscore' else {}),
                        previous_realized_action='previous executed release in original Eq. (3) coordinates; zero at reset',
                        release='actual total release / release capacity',
                        turbine='actual turbine release / turbine capacity',
                        power='actual power / installed capacity',
                        storage='(storage - operating_storage_min) / operating_storage_span',
                        remaining_regulation='(normal_storage - storage) / operating_storage_span',
                        system_storage='total storage / combined normal storage',
                        system_power='total power / total installed capacity'),
                    end_storage_policy='unconstrained_within_daily_operating_bounds',
                    feasibility_mode=self.physics.feasibility_mode,
                    feasibility_mode_definition=(
                        'backward: downstream-to-upstream storage compatibility propagated before dispatch' if
                        self.physics.feasibility_mode == 'backward' else
                        'forward_local: each reservoir bounded only by its own storage interval; no upstream propagation'))
        if self.observation_normalization == 'bounded':
            norm = metadata['feature_normalization']
            for key in ('flow_normalization', 'flow_observation_scale', 'forecast_mean_m3s', 'forecast_scale_m3s'):
                norm.pop(key, None)
            norm.update(mode='bounded', reservoir_order=list(IDS),
                total_inflow='R=max(1, peak training incremental inflow + upstream release capacity); headwater upstream capacity=0',
                forecast='R=max(1, peak training issued incremental forecast); upstream uses source reservoir R',
                flow_encoding='x=q/R, e=max(x-1,0); 0.9*min(x,1)+0.1*e/(1/9+e)',
                inflow_reference_m3s=self.data.inflow_reference.tolist(),
                forecast_reference_m3s=self.data.forecast_reference.tolist(),
                operating_storage_min_m3=self.data.vmin.tolist(), operating_storage_max_m3=self.data.vmax.tolist(),
                operating_level_min_m=self._level_min.tolist(), operating_level_max_m=self._level_max.tolist(),
                release_capacity_m3s=self.data.release_cap.tolist(), turbine_capacity_m3s=self.data.turbine_cap.tolist(),
                installed_capacity_MW=self.data.power_cap.tolist(),
                seasonal='calendar sine and cosine', requested_action='normalized discrete action unchanged',
                flood='June through September indicator', output_limits='[0,1] except seasonal sine/cosine [-1,1]')
        elif self.observation_normalization == 'balanced':
            norm = metadata['feature_normalization']
            for key in ('flow_normalization', 'flow_observation_scale', 'forecast_mean_m3s', 'forecast_scale_m3s'):
                norm.pop(key, None)
            norm.update(mode='balanced', reservoir_order=list(IDS),
                total_inflow='R=training median of local incremental inflow plus lagged cumulative upstream natural inflow',
                release='R=training median cumulative natural inflow through the source reservoir',
                forecast='R=median issued incremental forecast with issue date and next 7 source days in training',
                flow_encoding='q/(q+R); each R has a 1 m3/s floor; upstream uses source reservoir R',
                inflow_reference_m3s=self.data.balanced_inflow_reference.tolist(),
                release_reference_m3s=self.data.balanced_release_reference.tolist(),
                forecast_reference_m3s=self.data.balanced_forecast_reference.tolist())
        metadata['action_constraint_mode'] = self.physics.action_constraint_mode
        metadata['action_mapping_basis'] = 'daily_storage_balance_and_engineering_capacity'
        if self.physics.action_constraint_mode == 'two_stage':
            metadata['action_mapping_basis'] = 'cascade_compatible_hard_operating_bounds'
        if self.physics.release_mapping_mode == 'csv':
            metadata['action_mapping_basis'] = 'five_everyday_limit1.csv_action_date'
        return metadata

    def observation_clipping_log(self):
        if self.observation_normalization != 'bounded':
            return {}
        days = self.index - self.start
        return dict(observation_clipping=dict(reservoir_order=list(IDS), features=list(self.observation_features),
            decision_days=days, counts=self._clip_counts.tolist(),
            rates=(self._clip_counts / days).tolist() if days else None))

    def __init__(self, data, config, start_year=None, action_bins=DEFAULT_ACTION_BINS,
                 episode_days=DEFAULT_EPISODE_DAYS, *, training_cutoff=False):
        self.data = data
        self.training_cutoff = training_cutoff
        if not isinstance(config.get('partial_episode_bootstrap', False), bool):
            raise ValueError('Partial episode bootstrap setting must be boolean')
        self.flow_normalization = config.get('flow_normalization', 'baseline')
        self.observation_normalization = config.get('observation_normalization', 'original')
        self.flow_observation_scale = validate_service_scale(
            config.get('flow_observation_scale', 1.), 'flow_observation_scale')
        self.physics = ReservoirPhysics(data, config)
        self.use_daily_level_limits = config.get('use_daily_level_limits', True)
        if not isinstance(self.use_daily_level_limits, bool):
            raise ValueError('use_daily_level_limits must be a boolean')
        self.level_limits = data.load_daily_level_limits() if self.use_daily_level_limits else None
        self.level_ramp_limits = daily_level_ramp_limits(config)
        if self.physics.release_mapping_mode == 'csv' and (
                not self.use_daily_level_limits or not self.level_ramp_limits.enabled):
            raise ValueError('CSV release mapping requires daily level bounds and level ramp limits')
        self.reward_settings = reward_settings(config)
        self.operation_reward = OperationReward(data, self.reward_settings,
                                               timestep_seconds=self.physics.dt)
        start_year = data.dates[0].year if start_year is None else int(start_year)
        self.episode_days = positive_integer(episode_days, 'episode_days')
        self.start, _ = data.indices(start_year, start_year)
        self.stop = self.start+self.episode_days
        if self.stop > len(data.dates):
            raise ValueError('Episode extends beyond the available daily data')
        if training_cutoff:
            if not isinstance(data, EpisodeData):
                raise ValueError('A bootstrap cutoff requires a split-validated episode view')
            self.successor_index = data.training_successor_index(self.start, self.stop)
        self.time_scale_days = self.episode_days
        self._storage_span = data.vmax-data.vmin
        self._level_min, self._level_max = data.levels(data.vmin), data.levels(data.vmax)
        self._level_span = self._level_max-self._level_min
        if (self._storage_span <= 0.).any() or (self._level_span <= 0.).any():
            raise ValueError('Operating storage and water-level ranges must be positive')
        self.observation_features = actor_observation_features(self.use_daily_level_limits, self.flow_normalization)
        if self.observation_normalization in ('bounded', 'balanced'):
            names = list(ACTOR_OBSERVATION_FEATURES)
            mode = self.observation_normalization
            names[1] = 'actual_total_inflow_' + mode
            names[2] = 'next7d_mean_incremental_inflow_forecast_' + mode
            names[16] = 'upstream_' + names[2]
            if mode == 'balanced':
                names[10] = 'actual_total_release_balanced'
                names[15] = 'upstream_' + names[10]
            self.observation_features = tuple(names)
        self.observation_size = len(self.observation_features)
        self.state_size = CRITIC_STATE_SIZE
        if self.observation_normalization == 'bounded':
            state_low = np.tile(BOUNDED_LOW, len(IDS))
            self.observation_space = [Box(BOUNDED_LOW, np.ones_like(BOUNDED_LOW), dtype=np.float32) for _ in IDS]
            self.share_observation_space = [Box(state_low, np.ones_like(state_low), dtype=np.float32) for _ in IDS]
        elif self.observation_normalization == 'balanced':
            low = np.full(self.observation_size, -np.inf, dtype=np.float32)
            high = np.full(self.observation_size, np.inf, dtype=np.float32)
            low[list(BALANCED_FLOW_INDICES)] = 0.
            high[list(BALANCED_FLOW_INDICES)] = 1.
            self.observation_space = [Box(low, high, dtype=np.float32) for _ in IDS]
            self.share_observation_space = [
                Box(np.tile(low, len(IDS)), np.tile(high, len(IDS)), dtype=np.float32) for _ in IDS]
        else:
            self.observation_space = [Box(-np.inf, np.inf, (self.observation_size,), dtype=np.float32) for _ in IDS]
            self.share_observation_space = [Box(-np.inf, np.inf, (self.state_size,), dtype=np.float32) for _ in IDS]
        if (isinstance(action_bins, bool) or
                not isinstance(action_bins, (int, np.integer)) or action_bins < 2):
            raise ValueError('action_bins must be an integer >= 2')
        self.action_bins = action_bins
        self.action_space = [Discrete(action_bins) for _ in range(5)]
        self.initial_storage = data.initial_storage(data.dates[self.start].year)
        self.reset()

    def _next_state_storage_bounds(self, index):
        if self.level_limits is None:
            return self.data.vmin, self.data.vmax
        return self.level_limits.storage_lower[index], self.level_limits.storage_upper[index]

    def _next_state_level_bounds(self, index):
        if self.level_limits is None:
            return self._level_min, self._level_max
        return self.level_limits.level_lower[index], self.level_limits.level_upper[index]

    def _current_state_storage_bounds(self, index):
        """The previous executed row constrains the current state; reset uses global limits."""
        if self.level_limits is None or index == self.start:
            return self.data.vmin, self.data.vmax
        return self.level_limits.storage_lower[index-1], self.level_limits.storage_upper[index-1]

    def _check_current_storage(self, storage, index):
        if storage.shape != (5,) or not np.isfinite(storage).all():
            raise InfeasibleCascade('Starting storage must be a finite five-vector')
        lower, upper = self._current_state_storage_bounds(index)
        tolerance = np.maximum(1., 1e-10*np.abs(storage))
        if ((storage < lower-tolerance) | (storage > upper+tolerance)).any():
            raise InfeasibleCascade('Starting storage violates the preceding action\'s bounds')

    def _transition_failure(self, exc, day, actions, ramp_info):
        """Preserve structured infeasibility evidence across the environment API."""
        message = '{}; date={} storage_m3={} actions={}'.format(
            exc, day, self.storage.tolist(), actions.reshape(5).tolist())
        if not isinstance(exc, InfeasibleCascade):
            return type(exc)(message)
        conflicts = [dict(value) for value in getattr(exc, 'conflicts', [])]
        if ramp_info and not conflicts:
            conflicts = [dict(reservoir='CASCADE', reservoir_index=-1,
                              reason='physical_transition_infeasible')]
        for conflict in conflicts:
            conflict.setdefault('date', day.isoformat())
            index = conflict.get('reservoir_index')
            if not isinstance(index, int) or not 0 <= index < 5:
                continue
            conflict.setdefault('current_storage_m3', float(self.storage[index]))
            if ramp_info:
                conflict.setdefault('current_level_m',
                    float(ramp_info['current_level_m'][index]))
                conflict.setdefault('rise_limit_m_per_day',
                    float(ramp_info['ramp_rise_limit_m_per_day'][index]))
                conflict.setdefault('fall_limit_m_per_day',
                    float(ramp_info['ramp_fall_limit_m_per_day'][index]))
                conflict.setdefault('ramp_season',
                    str(ramp_info['ramp_season'][index]))
        error = InfeasibleCascade(message, conflicts=conflicts)
        if hasattr(exc, 'ramp_metadata'):
            error.ramp_metadata = exc.ramp_metadata
        error.transition_context = dict(date=day.isoformat(),
            storage_m3=self.storage.tolist(),
            actions=actions.reshape(5).astype(int).tolist())
        return error

    def _check_executed_ramp(self, result):
        """Reject a post-execution ramp violation without clipping state."""
        if not result.get('level_ramp_enabled', False):
            return
        delta = result['levels_end']-result['levels_start']
        within = ((delta <= result['ramp_rise_limit_m_per_day']+
                   RAMP_LEVEL_TOLERANCE_M) &
                  (delta >= -result['ramp_fall_limit_m_per_day']-
                   RAMP_LEVEL_TOLERANCE_M))
        result['level_change_m'] = delta
        result['level_ramp_within_limits'] = within
        if within.all():
            return
        conflicts = []
        for index in np.flatnonzero(~within):
            conflicts.append(dict(date=result['date'], reservoir=IDS[index],
                reservoir_index=int(index), reason='executed_daily_level_ramp_violation',
                current_level_m=float(result['levels_start'][index]),
                rise_limit_m_per_day=float(result['ramp_rise_limit_m_per_day'][index]),
                fall_limit_m_per_day=float(result['ramp_fall_limit_m_per_day'][index]),
                ramp_season=str(result['ramp_season'][index]),
                ramp_level_lower_m=float(result['ramp_level_lower_m'][index]),
                ramp_level_upper_m=float(result['ramp_level_upper_m'][index]),
                existing_level_lower_m=float(result['daily_level_lower_m'][index]),
                existing_level_upper_m=float(result['daily_level_upper_m'][index]),
                effective_level_lower_m=float(result['effective_level_lower_m'][index]),
                effective_level_upper_m=float(result['effective_level_upper_m'][index]),
                current_storage_m3=float(result['storage_start'][index]),
                existing_storage_lower_m3=float(result['daily_storage_lower_m3'][index]),
                existing_storage_upper_m3=float(result['daily_storage_upper_m3'][index]),
                effective_storage_lower_m3=float(result['storage_lower_m3'][index]),
                effective_storage_upper_m3=float(result['storage_upper_m3'][index])))
        raise InfeasibleCascade(
            'Executed transition violates the hard daily water-level ramp limit',
            conflicts=conflicts)

    def reset(self):
        if self.observation_normalization == 'bounded':
            self._clip_mask = np.zeros((1, len(IDS), self.observation_size), dtype=bool)
            self._clip_counts = np.zeros_like(self._clip_mask[0], dtype=np.int64)
        storage = self.initial_storage.copy()
        self._check_current_storage(storage, self.start)
        self.index = self.start
        self.storage = storage
        self.previous_release = np.zeros(5)
        self.previous_requested_action = np.zeros(5)
        self.previous_realized_action = np.zeros(5)
        self.previous_power = np.zeros(5)
        self.previous_turbine = np.zeros(5)
        self.last_transition = None
        return self._observations()

    def state(self):
        """Concatenate WDD/BHT/XLD/XJB/THR actor observations for the critic."""
        if self.index == self.stop and self.training_cutoff:
            source = self.data.source
            index = self.successor_index
            limits = source.load_daily_level_limits() if self.use_daily_level_limits else None
            observations = self._decision_observations(source, limits, index)
        else:
            observations = self.actor_observations()
        return observations.reshape(-1)

    def actor_observations(self):
        """Return the fixed local/upstream/downstream/shared-system layout."""
        if self.index == self.stop:
            return np.zeros((5,self.observation_size),dtype=np.float32)
        return self._decision_observations(self.data, self.level_limits, self.index)

    def _decision_observations(self, data, limits, index):
        return actor_observations_from_components(data, limits,
            self.storage[None], self.previous_release[None],
            self.previous_requested_action[None], self.previous_realized_action[None],
            self.previous_power[None], self.previous_turbine[None],
            np.asarray([index], dtype=np.int64), flow_observation_scale=self.flow_observation_scale,
            flow_normalization=self.flow_normalization, observation_normalization=self.observation_normalization,
            clip_mask=getattr(self, '_clip_mask', None))[0]

    def _observations(self):
        state = np.repeat(self.state()[None,:],5,axis=0)
        return self.actor_observations(), state, None

    def normalize_actions(self, actions):
        actions = np.asarray(actions,dtype=np.float64)
        if actions.shape not in ((5,),(5,1)) or not np.isfinite(actions).all():
            raise ValueError('Five finite scalar actions required')
        actions = actions.reshape(5)
        if ((actions != np.floor(actions)) | (actions < 0) | (actions >= self.action_bins)).any():
            raise ValueError('Discrete actions must be integer indices in [0,action_bins-1]')
        return actions/(self.action_bins-1)

    def step(self, actions):
        if self.index >= self.stop:
            raise RuntimeError('Episode finished; reset explicitly')
        actions = np.asarray(actions)
        normalized = self.normalize_actions(actions)
        ramp_info = {}
        try:
            self._check_current_storage(self.storage,self.index)
            daily_bounds = self._next_state_storage_bounds(self.index)
            lower, upper = daily_bounds
            next_level_lower, next_level_upper = self._next_state_level_bounds(self.index)
            if self.level_ramp_limits.enabled:
                lower, upper, ramp_info = self.level_ramp_limits.effective_storage_bounds(
                    self.data, self.storage, self.data.dates[self.index], lower, upper,
                    next_level_lower, next_level_upper)
            release_bounds = (self.data.release_bounds[self.index]
                              if self.physics.release_mapping_mode == 'csv' else None)
            result = self.physics.transition(self.storage, self.data.external[self.index], normalized,
                                             storage_lower=lower, storage_upper=upper,
                                             release_bounds=release_bounds, daily_storage_bounds=daily_bounds)
        except RuntimeError as exc:
            raise self._transition_failure(exc, self.data.dates[self.index],
                                          actions, ramp_info) from exc
        result['date'] = self.data.dates[self.index].isoformat()
        result['sampled_actions'] = actions.reshape(5).astype(np.int64).copy()
        result['requested_normalized_actions'] = normalized.copy()
        result['action_bins'] = self.action_bins
        result['timestep_seconds'] = self.physics.dt
        result['daily_level_limits'] = self.use_daily_level_limits
        result.update(ramp_info if ramp_info else dict(level_ramp_enabled=False))
        result['normalized_actions'] = result['actions'].copy()
        result['actions'] = result['sampled_actions'].copy()
        result['levels_start'] = self.physics._forebay_levels(result['storage_start'])
        result['levels_end'] = self.data.levels(result['storage_end'])
        if ramp_info:
            next_level_lower = ramp_info['effective_level_lower_m']
            next_level_upper = ramp_info['effective_level_upper_m']
        result.update(next_state_level_lower_m=next_level_lower.copy(),
                      next_state_level_upper_m=next_level_upper.copy())
        self._check_executed_ramp(result)
        self.operation_reward.apply(result)
        infos = [dict(bad_transition=False,use_daily_level_limits=self.use_daily_level_limits) for _ in range(5)]
        if self.level_limits is not None:
            for j,info in enumerate(infos):
                info.update(storage_lower_m3=float(lower[j]), storage_upper_m3=float(upper[j]),
                            next_state_level_lower_m=float(result['next_state_level_lower_m'][j]),
                            next_state_level_upper_m=float(result['next_state_level_upper_m'][j]))
        if ramp_info:
            for j,info in enumerate(infos):
                info.update(level_ramp_enabled=True,
                    rise_limit_m_per_day=float(result['ramp_rise_limit_m_per_day'][j]),
                    fall_limit_m_per_day=float(result['ramp_fall_limit_m_per_day'][j]),
                    level_change_m=float(result['level_change_m'][j]),
                    level_ramp_within_limits=bool(result['level_ramp_within_limits'][j]))
        self.last_transition = result
        self.storage = result['storage_end'].copy()
        self.previous_release = result['release'].copy()
        self.previous_requested_action = normalized.copy()
        self.previous_realized_action = result['realized_action'].copy()
        self.previous_power = result['power'].copy()
        self.previous_turbine = result['turbine'].copy()
        if self.observation_normalization == 'bounded':
            self._clip_counts += self._clip_mask[0]
        self.index += 1
        done = self.index == self.stop
        for info in infos:
            info.update(terminated=done and not self.training_cutoff, truncated=done and self.training_cutoff)
        obs,state,available = self._observations()
        return obs,state,result['mixed_rewards'].astype(np.float32).reshape(5,1), \
            np.full(5,done,dtype=bool),infos,available
