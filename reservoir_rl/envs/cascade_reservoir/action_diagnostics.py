"""Read-only diagnostics of completed periodic-evaluation reservoir-days."""
import csv
import numpy as np

from reservoir_rl.envs.cascade_reservoir.data_loader import IDS
from reservoir_rl.envs.cascade_reservoir.dispatch_kernel import FLOW_TOLERANCE
from reservoir_rl.envs.cascade_reservoir.service_projection import project_release
from reservoir_rl.envs.cascade_reservoir.training_metrics import constraint_record
from reservoir_rl.envs.cascade_reservoir.reward import LOCAL_GLOBAL_ALPHA, service_shortfall

METRICS = (
    'actual_action_violation_rate','unavoidable_action_violation_rate','upward_correction_rate',
    'downward_correction_rate','correction_magnitude','minimum_correction_magnitude',
    'excess_correction_magnitude','collapsed_rate','reachable_range_fraction','flood_low_level_rate',
    'nonflood_low_level_rate','local_generation','ecological_penalty','guaranteed_output_penalty',
    'correction_penalty','global_generation','reservoir_navigation_penalty','global_navigation_penalty',
    'local_reward','global_reward','mixed_reward','system_reward','mapping_reward_check_failure_rate',
    'actor_level_bounds_check_failure_rate','date_mismatch_rate',
) + tuple(term+'_'+measure+'_rate' for term in ('ecological_flow','navigation_flow')
          for measure in ('actual_violation','physically_unavoidable','discrete_attainable'))

def _write(writer, stream, row):
    if writer is None:
        writer = csv.DictWriter(stream, fieldnames=list(row))
        writer.writeheader()
    writer.writerow(row)
    return writer


class CorrectionDiagnostics:
    def __init__(self, daily, summary):
        self.daily, self.summary = daily, summary
        self.daily_writer = self.summary_writer = None
        self.sums = {name: np.zeros(len(IDS)) for name in METRICS}
        self.counts = {name: np.zeros(len(IDS),dtype=int) for name in METRICS}
        self.days = 0

    def observe(self, env, index, obs, row, seed, update):
        view = env.data
        source_index = view.source_indices[index]
        day = view.source.dates[source_index]
        csv_bounds = view.source.release_bounds[source_index]
        qmin, qmax = row['mapping_min'], row['mapping_max']
        low, high = row['low'], row['high']
        release, target = row['release'], row['target_release']
        span = qmax-qmin
        actions = np.arange(row['action_bins'])[:, None]/(row['action_bins']-1)
        candidates = qmin + actions*span
        reachable = np.clip(candidates, low, high)
        two_stage = 'service_intervals_m3s' in row
        if two_stage:
            reachable = np.column_stack([project_release(candidates[:, i], intervals, low[i], high[i])
                                         for i, intervals in enumerate(row['service_intervals_m3s'])])
        inverses = np.divide(reachable-qmin, span, where=span>0,
                             out=np.broadcast_to(actions, reachable.shape).copy())
        minimum = np.min(np.abs(actions-inverses), axis=0)
        rmin, rmax = reachable.min(axis=0), reachable.max(axis=0)
        collapsed = high-low <= FLOW_TOLERANCE
        ratio = np.divide(rmax-rmin, high-low, out=np.full(len(IDS), np.nan), where=~collapsed)
        magnitude = row['correction_magnitude']
        signed = release-target
        command = row['sampled_actions']/(row['action_bins']-1)
        observed_bin_release = reachable[row['sampled_actions'], np.arange(len(IDS))]
        levels = row['levels_end']
        # Row dated D supplies the permitted end-of-day levels for the action on D.
        # Use the operating rule curve before intersection with the day's ramp.
        zmin, zmax = env._level_min, env._level_max
        limits = view.source.daily_level_limits if env.level_limits is not None else None
        lower = zmin if limits is None else limits.level_lower[source_index]
        upper = zmax if limits is None else limits.level_upper[source_index]
        level_fraction = np.divide(levels-lower, upper-lower, out=np.full(len(IDS), np.nan),
                                   where=upper > lower)
        flood = 6 <= day.month <= 9  # Same season definition as actor feature 22.
        low_level = np.where(np.isfinite(level_fraction),
                             (levels >= lower-1e-8) & (levels <= lower+.05*(upper-lower)+1e-8), np.nan)
        components = row['local_reward_penalty_components']
        local_gen = row['local_generation_rewards']
        eco, power = -components['ecological_flow'], -components['guaranteed_output']
        corr = row['correction_penalty']
        nav = -row['global_navigation_penalties']
        global_gen = row['global_generation_reward']
        local = local_gen + eco + power + corr
        glob = global_gen + nav.sum()
        alpha = LOCAL_GLOBAL_ALPHA
        daily = dict(csv_min_m3s=csv_bounds[:, 0], csv_max_m3s=csv_bounds[:, 1],
            mapping_min_m3s=qmin, mapping_max_m3s=qmax, physical_min_m3s=low, physical_max_m3s=high,
            action_bin=row['sampled_actions'], normalized_command=command, realized_action=row['realized_action'],
            target_m3s=target, actual_m3s=release, signed_correction_m3s=signed,
            reachable_min_m3s=rmin, reachable_max_m3s=rmax, end_level_m=levels,
            permitted_level_min_m=lower, permitted_level_max_m=upper, end_level_fraction=level_fraction,
            actor_upper_level_decoded_m=zmin+obs[:, 5]*(zmax-zmin),
            actor_lower_level_decoded_m=zmin+obs[:, 6]*(zmax-zmin))
        # Each finite daily value contributes once to that reservoir's round mean.
        metrics = dict(actual_action_violation_rate=row['action_violation'],
            unavoidable_action_violation_rate=minimum>.03,
            upward_correction_rate=signed>0., downward_correction_rate=signed<0.,
            correction_magnitude=magnitude, minimum_correction_magnitude=minimum,
            excess_correction_magnitude=np.maximum(magnitude-minimum, 0.),
            collapsed_rate=collapsed, reachable_range_fraction=ratio,
            flood_low_level_rate=low_level if flood else np.full(len(IDS), np.nan),
            nonflood_low_level_rate=np.full(len(IDS), np.nan) if flood else low_level,
            local_generation=local_gen, ecological_penalty=eco, guaranteed_output_penalty=power,
            correction_penalty=corr, global_generation=np.full(len(IDS), global_gen),
            reservoir_navigation_penalty=nav, global_navigation_penalty=np.full(len(IDS), nav.sum()),
            local_reward=row['local_rewards'], global_reward=np.full(len(IDS), row['global_reward']),
            mixed_reward=row['mixed_rewards'], system_reward=np.full(len(IDS), row['system_reward']))
        thresholds = env.operation_reward.thresholds
        observed_inverse = inverses[row['sampled_actions'], np.arange(len(IDS))]
        reference_bounds = (low, high) if two_stage else (
            np.maximum(row['engineering_min_m3s'], row['inflow']+(row['storage_start']-row['daily_storage_upper_m3'])/env.physics.dt),
            np.minimum(row['engineering_max_m3s'], row['inflow']+(row['storage_start']-row['daily_storage_lower_m3'])/env.physics.dt))
        checks = [
            np.isclose(qmin,reference_bounds[0]) & np.isclose(qmax,reference_bounds[1]),
            np.isclose(command, row['requested_normalized_actions']),
            np.isclose(qmin+command*span, target), np.isclose(observed_bin_release,release),
            np.isclose(observed_inverse,row['realized_action']),
            np.isclose(abs(command-observed_inverse),magnitude),
            np.isclose(corr,-np.maximum(0.,magnitude-.03)), row['action_violation']==(magnitude>.03),
            np.isclose(local_gen,row['power']/view.power_cap),
            np.isclose(global_gen,row['power'].sum()/view.power_cap.sum()),
            np.isclose(local,row['local_rewards']), np.isclose(glob,row['global_reward']),
            np.isclose(alpha*local+(1-alpha)*glob,row['mixed_rewards']),
            np.isclose(alpha*local.sum()+(1-alpha)*glob,row['system_reward'])]
        for term, actual, penalty in (('ecological_flow',release,eco), ('navigation_flow',release,nav),
                                      ('guaranteed_output',row['power'],power)):
            req = thresholds[term]
            enabled = req > 0
            relative = np.divide(service_shortfall(req,actual),req,out=np.zeros(len(IDS)),where=enabled)
            settings = env.operation_reward.settings
            weight = settings[term+'_weight'] if settings['enabled'] else 0.
            checks.extend([np.isclose(relative,row['normalized_service_shortfalls'][term]),
                           np.isclose(-weight*relative,penalty)])
            if term != 'guaranteed_output':
                daily[term+'_requirement_m3s'] = req
                for label, value in (
                        ('actual_violation',service_shortfall(req,release)>0),
                        ('physically_unavoidable',service_shortfall(req,high)>0),
                        ('discrete_attainable',service_shortfall(req,rmax)==0)):
                    metrics[term+'_'+label+'_rate'] = np.where(enabled,value,np.nan)
        metrics['mapping_reward_check_failure_rate'] = ~np.all(np.broadcast_arrays(*checks),axis=0)
        metrics['actor_level_bounds_check_failure_rate'] = ~(
            np.isclose(daily['actor_lower_level_decoded_m'],lower,rtol=0,atol=1e-4) &
            np.isclose(daily['actor_upper_level_decoded_m'],upper,rtol=0,atol=1e-4))
        aligned = day.isoformat() == row['date'] == view.dates[index].isoformat()
        metrics['date_mismatch_rate'] = np.full(len(IDS),not aligned)
        self.days += 1
        for name, values in metrics.items():
            valid = np.isfinite(values)
            self.sums[name] += np.where(valid,values,0.)
            self.counts[name] += valid
        daily.update(metrics)
        for i, reservoir in enumerate(IDS):
            record = dict(seed=seed, training_round=update, date=row['date'], source_date=day.isoformat(),
                          reservoir_id=reservoir, flood_season=int(flood), actor_observes_csv_bounds=0)
            for name, values in daily.items():
                value = values[i]
                record[name] = float(value) if np.isfinite(value) else ''
            if two_stage:
                record.update(constraint_record(row, i))
            self.daily_writer = _write(self.daily_writer,self.daily,record)

    def finish(self, seed, update, status):
        # A failed evaluation can have zero completed days. Leave all means missing.
        for i, reservoir in enumerate(IDS):
            record = dict(seed=seed,training_round=update,reservoir_id=reservoir,
                          evaluation_status=status,completed_days=self.days)
            for name in self.sums:
                count = int(self.counts[name][i])
                record[name] = self.sums[name][i]/count if count else ''
                record[name+'_days'] = count
            self.summary_writer = _write(self.summary_writer,self.summary,record)
        self.days = 0
        for values in (*self.sums.values(), *self.counts.values()):
            values.fill(0)
        self.summary.flush()
        self.daily.flush()
