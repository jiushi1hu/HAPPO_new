"""Reservoir-specific learning rewards and preserved team reward accounting."""
import numpy as np
from reservoir_rl.envs.cascade_reservoir.data_loader import GUARANTEED_OUTPUT_FILE, IDS, NAVIGATION_FLOW_FILE

PENALTY_TERMS = ('ecological_flow', 'guaranteed_output', 'navigation_flow')
LOCAL_PENALTY_TERMS = ('ecological_flow', 'guaranteed_output')
REWARD_DEFINITION = 'generation_minus_mean_service_shortfalls_v4'
LOCAL_GLOBAL_ALPHA = 0.5
ACTOR_REWARD_DEFINITION = 'half_local_power_ecology_output_correction_plus_half_global_power_navigation_v7'
SYSTEM_REWARD_DEFINITION = 'half_sum_local_power_ecology_output_correction_plus_half_global_power_navigation_v7'
SHORTFALL_UNITS = dict(ecological_flow='m3/s', guaranteed_output='MW', navigation_flow='m3/s')
INTEGRAL_FIELDS = dict(ecological_flow='deficit_volume_m3', guaranteed_output='deficit_energy_mwh', navigation_flow='deficit_volume_m3')
REWARD_AGGREGATION = 'sum(gamma**t * daily_reward), t=0 at episode start'


def service_shortfall(threshold, actual):
    """Return a deficit in the same units as the threshold and actual value."""
    raw = np.maximum(threshold-actual, 0.)
    return np.where(raw > 1e-10*np.maximum(threshold, 1.), raw, 0.)


def ecological_flow_shortfall(threshold, release):
    return service_shortfall(threshold, release)


def service_requirement_metadata(data):
    requirements = getattr(data, 'service_requirements', None)
    if requirements is not None:
        return requirements.metadata()
    return dict(reservoir_ids=list(IDS), guaranteed_output_file=GUARANTEED_OUTPUT_FILE,
                guaranteed_output_mw=data.guaranteed_output_mw.tolist(),
                navigation_flow_file=NAVIGATION_FLOW_FILE, navigation_flow_m3s=data.navigation_flow_m3s.tolist(),
                time_basis="constant_daily_requirement")


def reward_metadata(data, config=None):
    return dict(reward_definition=REWARD_DEFINITION,
                actor_reward_definition=ACTOR_REWARD_DEFINITION,
                system_reward_definition=SYSTEM_REWARD_DEFINITION,
                local_global_alpha=LOCAL_GLOBAL_ALPHA,
                action_mapping=('cascade_feasible_target_projected_to_service_bounds'
                                if (config or {}).get('action_constraint_mode') == 'two_stage'
                                else 'daily_balance_engineering_target_projected_to_operating_interval'),
                correction_definition='-max(0, abs(command - realized_action) - 0.03)',
                service_requirements=service_requirement_metadata(data))


def validate_discount_factor(value):
    """Validate the one discount used by training, evaluation and accounting."""
    message = "Discount factor gamma must be finite and between 0 and 1"
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(message)
    try:
        gamma = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(message) from exc
    if not np.isfinite(gamma) or not 0. <= gamma <= 1.:
        raise ValueError(message)
    return gamma


def reward_settings(config):
    """Validate effective settings before loading data or running simulations."""
    raw = config.get('reward_penalties', {})
    if not isinstance(raw, dict):
        raise ValueError('reward_penalties must be a mapping')
    defaults = {term+'_weight': 1. for term in PENALTY_TERMS}
    allowed = {'enabled'} | set(defaults)
    if set(raw)-allowed:
        raise ValueError('Unknown reward_penalties settings: '+str(sorted(map(str,set(raw)-allowed))))
    enabled = raw.get('enabled', False)
    if not isinstance(enabled, bool):
        raise ValueError('reward_penalties.enabled must be a boolean')
    settings = dict(enabled=enabled)
    for key, default in defaults.items():
        value = raw.get(key, default)
        if isinstance(value, (bool, np.bool_)):
            raise ValueError(key+' must be finite and nonnegative')
        try:
            value = float(value)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(key+' must be finite and nonnegative') from exc
        if not np.isfinite(value) or value < 0:
            raise ValueError(key+' must be finite and nonnegative')
        settings[key] = value
    return settings


class OperationReward:
    """Keep the legacy team reward and add per-reservoir learning rewards.

    Each denominator is a fixed positive requirement. Zero disables that
    reservoir's requirement; means use the fixed active set, never just the
    violating reservoirs. Those means belong only to the legacy team metric;
    local learning penalties use each reservoir's own relative deficits.
    Ecological flow, navigation flow and guaranteed power are soft requirements. Seasonality does not
    gate its penalty, and it never imposes a hard release floor.
    """

    def __init__(self, data, settings, timestep_seconds=86400.):
        self.settings = dict(settings)
        self.power_cap = np.asarray(data.power_cap, dtype=np.float64).copy()
        if (self.power_cap.shape != (len(IDS),) or not np.isfinite(self.power_cap).all()
                or (self.power_cap <= 0.).any()):
            raise ValueError('Local generation rewards require positive finite installed capacities')
        self.requirements = getattr(data, 'service_requirements', None)
        if self.requirements is None and settings['enabled']:
            loader = getattr(data, 'load_service_requirements', None)
            if loader is None:
                raise ValueError('Reward penalties require service requirement data')
            self.requirements = loader()
        self.dt = float(timestep_seconds)
        if not np.isfinite(self.dt) or self.dt <= 0.:
            raise ValueError('Service shortfall accounting requires a positive time step')
        self.thresholds = dict(
            ecological_flow=(self.requirements.ecological_flow_m3s if self.requirements is not None else np.zeros(len(IDS))),
            guaranteed_output=data.guaranteed_output_mw,
            navigation_flow=data.navigation_flow_m3s)
        if any(v.shape != (len(IDS),) or not np.isfinite(v).all() or (v < 0.).any()
               for v in self.thresholds.values()):
            raise ValueError('Service requirements must be finite nonnegative five-vectors')

    def apply(self, transition):
        release = np.asarray(transition['release'])
        actual = dict(ecological_flow=release, navigation_flow=release, guaranteed_output=np.asarray(transition['power']))
        if any(v.shape != (len(IDS),) or not np.isfinite(v).all() or (v < 0.).any()
               for v in actual.values()):
            raise ValueError('Service rewards require finite nonnegative release and power')
        active = {k: threshold > 0. for k, threshold in self.thresholds.items()}
        excess, normalized, local_costs, by_reservoir = {}, {}, {}, {}
        for k, threshold in self.thresholds.items():
            excess[k] = service_shortfall(threshold, actual[k])
            normalized[k] = np.divide(excess[k], threshold, out=np.zeros(len(IDS)), where=active[k])
            weight = self.settings[k+'_weight'] if self.settings['enabled'] else 0.
            local_costs[k] = weight*normalized[k]
            by_reservoir[k] = local_costs[k]/max(int(active[k].sum()), 1)
        costs = {k: float(v.sum()) for k, v in by_reservoir.items()}
        penalty = float(sum(costs.values()))
        generation_reward = transition.get('generation_reward', transition['reward'])
        reward = generation_reward-penalty
        if not np.isfinite(reward):
            raise FloatingPointError('Non-finite penalized reward')
        transition.update(generation_reward=generation_reward, reward=reward, reward_penalty=penalty,
            reward_penalty_components=costs, service_shortfalls=excess,
            normalized_service_shortfalls=normalized, service_active_masks=active,
            service_shortfall_integrals=dict(ecological_flow=excess['ecological_flow']*self.dt,
                navigation_flow=excess['navigation_flow']*self.dt,
                guaranteed_output=excess['guaranteed_output']*(self.dt/3600.)),
            reward_penalty_by_reservoir=sum(by_reservoir.values()))
        self._apply_local_global(transition, local_costs)

    def _apply_local_global(self, transition, local_costs):
        """Mix local power, ecology and guaranteed output with system power and navigation.

        The settings and effective service thresholds are reused. Global generation
        is normalized by total installed power; the original team reward stays
        in transition['reward'] for historical evaluation and diagnostics.
        """
        power = np.asarray(transition['power'], dtype=np.float64)
        if power.shape != (len(IDS),) or not np.isfinite(power).all() or (power < 0.).any():
            raise ValueError('Local generation rewards require finite nonnegative power')
        local_generation = power/self.power_cap
        local_components = {term: local_costs[term] for term in LOCAL_PENALTY_TERMS}
        local_penalties = sum(local_components.values()) - transition['correction_penalty']
        local = local_generation-local_penalties
        global_generation = float(power.sum()/self.power_cap.sum())
        navigation_penalties = local_costs['navigation_flow']
        global_reward = global_generation - float(navigation_penalties.sum())
        mixed = LOCAL_GLOBAL_ALPHA*local+(1.-LOCAL_GLOBAL_ALPHA)*global_reward
        system = float(LOCAL_GLOBAL_ALPHA*local.sum()+(1.-LOCAL_GLOBAL_ALPHA)*global_reward)
        if not np.isfinite(mixed).all() or not np.isfinite(system):
            raise FloatingPointError('Non-finite local/global reward')
        transition.update(local_generation_rewards=local_generation,
            local_reward_penalties=local_penalties, local_reward_penalty_components=local_components,
            global_generation_reward=global_generation, global_navigation_penalties=navigation_penalties,
            local_rewards=local, global_reward=global_reward, mixed_rewards=mixed,
            system_reward=system)


class EpisodeRewardMetrics:
    """Sum gamma**t times each reward/cost, with t=0 at episode start.

    Daily learning rewards enter GAE without this accounting discount. Physical
    exceedance counts and the internal energy reconciliation are never discounted.
    """

    def __init__(self, gamma):
        self.gamma = validate_discount_factor(gamma)
        self.discount = 1.
        self.steps = 0
        self.action_violations = np.zeros(len(IDS), dtype=int)
        self.discounted_correction = np.zeros(len(IDS))
        self.reward = self.generation_reward = self.penalty = 0.
        self.global_reward = self.system_reward = 0.
        self.local_generation_rewards = np.zeros(len(IDS))
        self.local_reward_penalties = np.zeros(len(IDS))
        self.local_rewards = np.zeros(len(IDS))
        self.mixed_rewards = np.zeros(len(IDS))
        self.local_penalty_components = {k: np.zeros(len(IDS)) for k in LOCAL_PENALTY_TERMS}
        self.global_generation_reward = 0.
        self.global_navigation_penalties = np.zeros(len(IDS))
        self.undiscounted_generation_reward = 0.
        self.components = dict.fromkeys(PENALTY_TERMS,0.)
        self.by_reservoir = np.zeros(len(IDS))
        self.violation_days = {k: np.zeros(len(IDS),dtype=int) for k in PENALTY_TERMS}
        self.violation_max = {k: np.zeros(len(IDS)) for k in PENALTY_TERMS}
        self.violation_any_days = dict.fromkeys(PENALTY_TERMS, 0)
        self.active_days = {k: np.zeros(len(IDS), dtype=int) for k in PENALTY_TERMS}
        self.relative_sum = {k: np.zeros(len(IDS)) for k in PENALTY_TERMS}
        self.relative_max = {k: np.zeros(len(IDS)) for k in PENALTY_TERMS}
        self.integrals = {k: np.zeros(len(IDS)) for k in PENALTY_TERMS}

    def update(self, transition):
        generation = float(transition.get('generation_reward',transition['reward']))
        self.action_violations += transition['action_violation']
        self.discounted_correction += self.discount * transition['correction_penalty']
        self.reward += self.discount * float(transition['reward'])
        self.generation_reward += self.discount * generation
        self.undiscounted_generation_reward += generation
        self.penalty += self.discount * float(transition.get('reward_penalty',0.))
        self.by_reservoir += self.discount * transition.get('reward_penalty_by_reservoir',0.)
        if 'mixed_rewards' in transition:
            for name in ('local_generation_rewards', 'local_reward_penalties', 'local_rewards', 'mixed_rewards'):
                value = np.asarray(transition[name], dtype=np.float64)
                if value.shape != (len(IDS),) or not np.isfinite(value).all():
                    raise ValueError('Local/global episode accounting requires finite five-vector '+name)
                setattr(self, name, getattr(self, name)+self.discount*value)
            global_reward, system_reward = float(transition['global_reward']), float(transition['system_reward'])
            expected_mixed = (LOCAL_GLOBAL_ALPHA*np.asarray(transition['local_rewards'])+
                              (1.-LOCAL_GLOBAL_ALPHA)*global_reward)
            expected_system = (LOCAL_GLOBAL_ALPHA*np.asarray(transition['local_rewards']).sum()+
                               (1.-LOCAL_GLOBAL_ALPHA)*global_reward)
            if (not np.isfinite([global_reward, system_reward]).all() or
                    not np.allclose(transition['mixed_rewards'], expected_mixed, rtol=1e-10, atol=1e-10) or
                    not np.isclose(system_reward, expected_system, rtol=1e-10, atol=1e-10)):
                raise ValueError('Local/global episode reward components do not reconcile')
            self.global_reward += self.discount*global_reward
            self.system_reward += self.discount*system_reward
            self.global_generation_reward += self.discount * transition['global_generation_reward']
            self.global_navigation_penalties += self.discount * transition['global_navigation_penalties']
            for term in LOCAL_PENALTY_TERMS:
                self.local_penalty_components[term] += self.discount*transition['local_reward_penalty_components'][term]
        for term in PENALTY_TERMS:
            self.components[term] += self.discount * transition.get('reward_penalty_components',{}).get(term,0.)
            excess = transition.get('service_shortfalls',{}).get(term,np.zeros(len(IDS)))
            relative = transition.get('normalized_service_shortfalls',{}).get(term,np.zeros(len(IDS)))
            self.active_days[term] += transition.get('service_active_masks',{}).get(term,False)
            self.relative_sum[term] += relative
            self.relative_max[term] = np.maximum(self.relative_max[term], relative)
            self.integrals[term] += transition.get('service_shortfall_integrals',{}).get(term,0.)
            self.violation_days[term] += excess > 0.
            self.violation_max[term] = np.maximum(self.violation_max[term], excess)
            self.violation_any_days[term] += int(np.any(excess > 0.))
        self.steps += 1
        self.discount *= self.gamma

    def summary(self, detailed=False):
        result = dict(gamma=self.gamma, episode_reward=self.reward, episode_generation_reward=self.generation_reward,
                      episode_penalty=self.penalty, episode_global_generation_reward=self.global_generation_reward,
                      episode_global_navigation_penalty=float(self.global_navigation_penalties.sum()), episode_global_reward=self.global_reward,
                      episode_system_reward=self.system_reward)
        result.update({'episode_penalty_'+k:v for k,v in self.components.items()})
        result['action_violation_rate'] = float(self.action_violations.sum()) / (len(IDS)*self.steps) if self.steps else 0.
        if detailed:
            result.update(penalty_by_reservoir=self.by_reservoir.tolist(),
                          service_shortfalls=self.shortfall_summary(), **self.learning_summary())
        return result

    def learning_summary(self):
        """Discounted learning components; the system term includes global once."""
        return dict(action_violation_days_by_reservoir=self.action_violations.tolist(),
            action_violation_rates_by_reservoir=(self.action_violations/max(1,self.steps)).tolist(),
            discounted_correction_penalty_by_reservoir=self.discounted_correction.tolist(),
            local_global_alpha=LOCAL_GLOBAL_ALPHA,
            actor_reward_definition=ACTOR_REWARD_DEFINITION,
            system_reward_definition=SYSTEM_REWARD_DEFINITION,
            episode_global_reward=self.global_reward, episode_system_reward=self.system_reward,
            episode_global_generation_reward=self.global_generation_reward,
            episode_global_navigation_penalty=float(self.global_navigation_penalties.sum()),
            episode_global_navigation_penalties_by_reservoir=self.global_navigation_penalties.tolist(),
            episode_local_generation_rewards=self.local_generation_rewards.tolist(),
            episode_local_reward_penalties=self.local_reward_penalties.tolist(),
            episode_local_rewards=self.local_rewards.tolist(), episode_mixed_rewards=self.mixed_rewards.tolist(),
            episode_local_penalty_components={k: v.tolist() for k, v in self.local_penalty_components.items()})

    def shortfall_summary(self):
        """Undiscounted service reliability, severity, and physical deficits."""
        result = {}
        for term in PENALTY_TERMS:
            days, active = self.violation_days[term], self.active_days[term]
            count, eligible = int(days.sum()), int(active.sum())
            integral = INTEGRAL_FIELDS[term]
            result[term] = dict(reservoir_day_count=count, active_reservoir_days=eligible,
                reservoir_day_rate=count/eligible if eligible else None,
                compliance_rate=1.-count/eligible if eligible else None,
                days_any_reservoir=int(self.violation_any_days[term]),
                shortfall_unit=SHORTFALL_UNITS[term], max_shortfall=float(self.violation_max[term].max()),
                mean_relative_shortfall=float(self.relative_sum[term].sum())/eligible if eligible else None,
                max_relative_shortfall=float(self.relative_max[term].max()),
                by_reservoir_days=days.tolist(), by_reservoir_active_days=active.tolist(),
                by_reservoir_violation_rate=[float(c/n) if n else None for c,n in zip(days,active)],
                by_reservoir_compliance_rate=[1.-int(d)/int(a) if a else None for d,a in zip(days,active)],
                by_reservoir_max_shortfall=self.violation_max[term].tolist(),
                **{integral:float(self.integrals[term].sum()),
                   'by_reservoir_'+integral:self.integrals[term].tolist()})
        return result
