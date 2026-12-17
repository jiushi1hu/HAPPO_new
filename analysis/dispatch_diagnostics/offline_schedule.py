"""Perfect-foresight, evaluation-only search over discrete release schedules."""
import argparse
import json
from pathlib import Path
from runpy import run_path
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from analysis.dispatch_diagnostics.minimum_compliant import evaluate, load_policy, summaries, write_csv
from reservoir_rl.envs.cascade_reservoir.batched_physics import batched_transition
from reservoir_rl.envs.cascade_reservoir.data_loader import IDS
from reservoir_rl.envs.cascade_reservoir.episodes import episode_environment
from reservoir_rl.envs.cascade_reservoir.level_ramp import RAMP_LEVEL_TOLERANCE_M
from reservoir_rl.envs.cascade_reservoir.reservoir_physics import InfeasibleCascade
from reservoir_rl.envs.cascade_reservoir.reward import EpisodeRewardMetrics, LOCAL_GLOBAL_ALPHA, service_shortfall


def make_env(policy):
    return episode_environment(policy.data, policy.physical_config, policy.data.evaluation_years,
                               policy.episode_days, policy.action_bins)


def system_terms(operation_reward, dispatch):
    """Vectorized scoring of unchanged Eq. (19), cross-checked by scalar replay."""
    power, release = dispatch['power'], dispatch['release']
    requirement = operation_reward.thresholds
    costs = {}
    for key, actual in (('guaranteed_output', power), ('ecological_flow', release), ('navigation_flow', release)):
        shortfall = service_shortfall(requirement[key], actual)
        if key == 'guaranteed_output':
            deficit = shortfall
        relative = np.divide(shortfall, requirement[key], out=np.zeros_like(shortfall), where=requirement[key] > 0.)
        costs[key] = relative * (operation_reward.settings[key+'_weight'] if operation_reward.settings['enabled'] else 0.)
    local = (power/operation_reward.power_cap - costs['ecological_flow']
             - costs['guaranteed_output'] + dispatch['correction_penalty'])
    global_reward = power.sum(axis=1)/operation_reward.power_cap.sum() - costs['navigation_flow'].sum(axis=1)
    alpha = LOCAL_GLOBAL_ALPHA
    return alpha*local.sum(axis=1)+(1.-alpha)*global_reward, deficit


class ScheduleScorer:
    """Propagate the storage state under fixed commands, using the dispatch kernel."""

    def __init__(self, policy):
        self.env = make_env(policy)
        self.gamma = policy.gamma
        self.day_bounds = [self.env._next_state_storage_bounds(t) for t in range(policy.episode_days)]
        self.level_bounds = [self.env._next_state_level_bounds(t) for t in range(policy.episode_days)]

    def ramp_bounds(self, day, storage):
        env = self.env
        low, high = self.day_bounds[day]
        if not env.level_ramp_limits.enabled:
            return low, high, np.ones(len(storage), dtype=bool)
        curves = [env.data.anchors[name] for name in IDS]
        level = np.column_stack([np.interp(storage[:, i], p[:, 1], p[:, 0]) for i, p in enumerate(curves)])
        rise, fall, _ = env.level_ramp_limits.limits_for_date(env.data.dates[day])
        lower, upper = self.level_bounds[day]
        lower = np.maximum(np.maximum(lower, env._level_min), level-fall)
        upper = np.minimum(np.minimum(upper, env._level_max), level+rise)
        a = np.maximum(low, np.column_stack([np.interp(lower[:, i], p[:, 0], p[:, 1]) for i, p in enumerate(curves)]))
        b = np.minimum(high, np.column_stack([np.interp(upper[:, i], p[:, 0], p[:, 1]) for i, p in enumerate(curves)]))
        good = ~np.any((lower > upper+RAMP_LEVEL_TOLERANCE_M) |
                       (a > b+np.maximum(1., 1e-10*np.maximum(abs(a), abs(b)))), axis=1)
        return a, b, good

    def score(self, schedules):
        env = self.env
        n, days, _ = schedules.shape
        storage = np.repeat(env.initial_storage[None, :], n, axis=0)
        total = np.zeros(n)
        violations = np.zeros(n, dtype=int)
        deficit_energy = np.zeros(n)
        feasible = np.ones(n, dtype=bool)
        count = 0
        for t in range(days):
            active = np.flatnonzero(feasible)
            if not len(active):
                break
            low, high, good = self.ramp_bounds(t, storage[active])
            feasible[active[~good]] = False
            if low.ndim > 1:
                low, high = low[good], high[good]
            active = active[good]
            mapping = env.data.release_bounds[t] if env.physics.release_mapping_mode == 'csv' else None

            def step(rows):
                nonlocal count
                lanes = active[rows]
                if not len(lanes):
                    return
                count += len(lanes)
                try:
                    row = batched_transition(
                        env.physics, storage[lanes], np.broadcast_to(env.data.external[t], (len(lanes), len(IDS))),
                        schedules[lanes, t]/(env.action_bins-1),
                        low if low.ndim == 1 else low[rows], high if high.ndim == 1 else high[rows],
                        release_bounds=mapping, daily_storage_bounds=self.day_bounds[t])
                except InfeasibleCascade:
                    if len(lanes) == 1:
                        feasible[lanes] = False
                    else:
                        for part in np.array_split(rows, 2):
                            step(part)
                    return
                reward, deficit = system_terms(env.operation_reward, row)
                total[lanes] += self.gamma**t*reward
                violations[lanes] += (deficit > 0.).sum(axis=1)
                deficit_energy[lanes] += deficit.sum(axis=1)*env.physics.dt/3600.
                storage[lanes] = row['storage_end']

            step(np.arange(len(active)))
        return total, violations, deficit_energy, storage, feasible, count


def order_score(objective, total, violations, deficit):
    if objective == 'return':
        return (-total, violations, deficit)
    # Deficit breaks equal-count schedules, then the original system return.
    return (violations, deficit, -total)


def perturb(schedule, rng, count):
    """Try single-day and multi-day changes, plus a few joint command changes."""
    candidates = np.repeat(schedule[None], count, axis=0)
    days = len(schedule)
    for i, row in enumerate(candidates):
        width = min(days, int(rng.choice((1, 1, 3, 7, 14, 30, 60, 120))))
        start = int(rng.integers(days-width+1))
        reservoirs = slice(None) if i % 12 == 0 else int(rng.integers(len(IDS)))
        index = (slice(start, start+width), reservoirs)
        delta = int(rng.choice((-20, -10, -5, -2, -1, 1, 2, 5, 10, 20)))
        row[index] = np.clip(row[index].astype(int)+delta, 0, 99)
    return candidates


def optimize(scorer, starts, rounds, batch, tolerance, seed):
    rng = np.random.default_rng(seed)
    names = tuple(starts)
    warm_count = len(names)
    constant = np.broadcast_to(np.arange(100, dtype=np.int16)[:, None, None],
                               (100, *next(iter(starts.values())).shape))
    schedules = np.concatenate((np.stack(list(starts.values())), constant))
    names = (*names, *(f'constant_bin_{bin_id}' for bin_id in range(100)))
    r, v, d, end, feasible, work = scorer.score(schedules)
    if not feasible[:warm_count].all():
        raise ValueError('An input warm-start trajectory did not pass batch verification')
    tracks = {}
    for objective in ('return', 'violations'):
        for target in ('free', *starts):
            terminal = None if target == 'free' else end[names.index(target)].copy()
            eligible = feasible if terminal is None else feasible & (np.max(abs(end-terminal), axis=1) <= tolerance)
            i = min(np.flatnonzero(eligible), key=lambda j: order_score(objective, r[j], v[j], d[j]))
            tracks[(objective, target)] = dict(schedule=schedules[i].copy(), warm_start=names[i],
                initial_schedule=schedules[i].copy(), terminal_target=terminal,
                initial_result=(r[i], v[i], d[i]),
                score=order_score(objective, r[i], v[i], d[i]),
                result=(r[i], v[i], d[i], end[i].copy()))
    history = []
    for iteration in range(1, rounds+1):
        started = perf_counter()
        trials = np.concatenate([perturb(t['schedule'], rng, batch) for t in tracks.values()])
        r, v, d, end, feasible, transitions = scorer.score(trials)
        work += transitions
        for k, ((objective, label), track) in enumerate(tracks.items()):
            lo, hi = k*batch, (k+1)*batch
            ok = feasible[lo:hi].copy()
            if track['terminal_target'] is not None:
                ok &= np.max(abs(end[lo:hi]-track['terminal_target']), axis=1) <= tolerance
            ids = lo + np.flatnonzero(ok)
            improved = False
            if ids.size:
                i = min(ids, key=lambda j: order_score(objective, r[j], v[j], d[j]))
                score = order_score(objective, r[i], v[i], d[i])
                if score < track['score']:
                    improved = True
                    track.update(schedule=trials[i].copy(), score=score, result=(r[i], v[i], d[i], end[i].copy()))
            ret, violations, deficit, stock = track['result']
            history.append(dict(objective=objective, terminal=label, iteration=iteration,
                                evaluated=batch, physically_feasible=int(feasible[lo:hi].sum()),
                                terminal_eligible=int(ok.sum()), improved=improved,
                                incumbent_return=ret, incumbent_violations=int(violations),
                                incumbent_firm_deficit_mwh=deficit,
                                seconds_for_all_tracks=perf_counter()-started))
        print(f'iteration {iteration}/{rounds}, candidate-days {work:,}', flush=True)
    return tracks, history, work


def replay_schedule(policy, schedule, label, daily):
    env = make_env(policy)
    metric = EpisodeRewardMetrics(policy.gamma)
    energy = np.zeros(len(IDS))
    for day, action in enumerate(schedule, 1):
        env.step(action)
        row = env.last_transition
        metric.update(row)
        energy += row['energy']
        for i, name in enumerate(IDS):
            daily.append(dict(schedule=label, day=day, date=row['date'], reservoir=name, bin=int(action[i]),
                release_m3s=float(row['release'][i]), storage_m3=float(row['storage_end'][i]),
                energy_MWh=float(row['energy'][i]),
                **{term+'_shortfall': float(s[i]) for term, s in row['service_shortfalls'].items()}))
    return dict(pair=label, repaired=False, energy_by_reservoir_MWh=energy.tolist(),
                initial_storage_m3=env.initial_storage.tolist(), final_storage_m3=env.storage.tolist(),
                command_edits=[0]*len(IDS), no_admissible_command=[0]*len(IDS), **metric.summary(detailed=True))


def best_available(results):
    """Pool verified incumbents. A matched schedule is also free-terminal feasible."""
    def score(row, objective):
        firm = row['service_shortfalls']['guaranteed_output']
        return order_score(objective, row['episode_system_reward'], firm['reservoir_day_count'],
                           firm['deficit_energy_mwh'])

    return {objective: min(results, key=lambda row: score(row, objective))['pair']
            for objective in ('return', 'violations')}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--training-log', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--mapping', choices=('legacy', 'csv', 'checkpoint'), default='legacy')
    parser.add_argument('--rounds', type=int, default=12)
    parser.add_argument('--batch', type=int, default=32, help='Schedule proposals per objective and endpoint per round')
    parser.add_argument('--terminal-tolerance-m3', type=float, default=1e6)
    parser.add_argument('--search-seed', type=int, default=20820)
    args = parser.parse_args()
    if args.rounds < 1 or args.batch < 1 or not np.isfinite(args.terminal_tolerance_m3) or args.terminal_tolerance_m3 < 0.:
        parser.error('Round and batch counts must be positive and terminal tolerance finite and nonnegative')
    torch.set_num_threads(1)
    policy = load_policy(args.checkpoint)
    if (policy.episode_days, policy.action_bins) != (1825, 100):
        parser.error('Expected a 1,825-day checkpoint with 100 action bins')
    archive_mapping = policy.physical_config.get('release_mapping_mode', 'legacy')
    if args.training_log:
        archived = evaluate(policy, 'archive', None, False, [])
        run_path(str(ROOT/'examples/replay_cascade_checkpoint.py'))['verify_final'](
            args.training_log, args.checkpoint, archived)
    if args.mapping != 'checkpoint':
        policy.physical_config['release_mapping_mode'] = args.mapping
    args.output.mkdir(parents=True, exist_ok=False)
    starts, warm = {}, []
    for label, repaired in [('happo', False), ('minimum_compliant', True)]:
        daily = []
        warm.append(evaluate(policy, label, None, repaired, daily))
        starts[label] = np.array([r['executed_bin'] for r in daily], dtype=np.int16).reshape(1825, len(IDS))
    started = perf_counter()
    tracks, history, work = optimize(ScheduleScorer(policy), starts, args.rounds, args.batch,
                                     args.terminal_tolerance_m3, args.search_seed)
    solver_seconds = perf_counter()-started
    daily, results, quality = [], [], []
    for label, schedule in starts.items():
        actual = replay_schedule(policy, schedule, label, daily)
        saved = next(r for r in warm if r['pair'] == label)
        np.testing.assert_allclose(actual['episode_system_reward'], saved['episode_system_reward'])
        np.testing.assert_allclose(actual['final_storage_m3'], saved['final_storage_m3'])
        results.append(actual)
    for (objective, match), track in tracks.items():
        label = f'{objective}_{match}'
        actual = replay_schedule(policy, track['schedule'], label, daily)
        ret, violations, deficit, storage = track['result']
        firm = actual['service_shortfalls']['guaranteed_output']
        np.testing.assert_allclose([actual['episode_system_reward'], firm['reservoir_day_count'], firm['deficit_energy_mwh']],
                                    [ret, violations, deficit], rtol=1e-10, atol=1e-7)
        np.testing.assert_allclose(actual['final_storage_m3'], storage, rtol=1e-10, atol=1e-3)
        target = track['terminal_target']
        difference = None if target is None else float(np.max(abs(np.asarray(actual['final_storage_m3'])-target)))
        if difference is not None and difference > args.terminal_tolerance_m3:
            raise AssertionError('Scalar replay failed the terminal-storage condition')
        results.append(actual)
        quality.append(dict(schedule=label, objective=objective, terminal=match, search_start=track['warm_start'],
                            initial_return=track['initial_result'][0], initial_violations=int(track['initial_result'][1]),
                            initial_deficit_mwh=track['initial_result'][2],
                            max_terminal_difference_m3=difference, decision_changes=int(
                                np.count_nonzero(track['schedule'] != track['initial_schedule']))))
    write_csv(args.output/'daily_schedules.csv', daily)
    write_csv(args.output/'episode_comparison.csv', [
        {k: v for k, v in row.items() if k not in ('repaired', 'command_edits', 'no_admissible_command')}
        for row in summaries(results)])
    write_csv(args.output/'search_history.csv', history)
    (args.output/'solver_report.json').write_text(json.dumps(dict(
        diagnostic='Perfect-foresight heuristic search. No global optimality guarantee or bound.',
        checkpoint=str(args.checkpoint.resolve()), archive_mapping=archive_mapping,
        archive_verified=bool(args.training_log), benchmark_mapping=policy.physical_config.get('release_mapping_mode', 'legacy'),
        normalization=policy.physical_config.get('observation_normalization', 'original'),
        source_years=list(policy.data.evaluation_years), gamma=policy.gamma, search_seed=args.search_seed,
        terminal_tolerance_m3=args.terminal_tolerance_m3, rounds=args.rounds, batch_per_track=args.batch,
        candidate_schedules=len(tracks)*args.rounds*args.batch, screened_seed_schedules=100+len(starts),
        screen_dispatch_rows=work, best_available=best_available(results),
        solver_seconds=solver_seconds, quality=quality), indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
