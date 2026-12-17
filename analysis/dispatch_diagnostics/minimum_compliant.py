"""Evaluation-only closed-loop guaranteed-output repair of a frozen HAPPO policy."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from runpy import run_path
import sys
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from gym.spaces import Box

from reservoir_rl.envs.cascade_reservoir import checkpoint
from reservoir_rl.envs.cascade_reservoir.batched_physics import batched_transition
from reservoir_rl.envs.cascade_reservoir.data_loader import IDS
from reservoir_rl.envs.cascade_reservoir.episodes import episode_environment
from reservoir_rl.envs.cascade_reservoir.reward import EpisodeRewardMetrics, INTEGRAL_FIELDS, service_shortfall

CORRECTION_TOLERANCE = .03


def load_policy(path):
    """Allow the archived 111-input critic only for loading an actor-only benchmark."""
    payload = torch.load(path, map_location='cpu', weights_only=True)
    obs = payload['metadata']['observation']
    if obs['critic_state_size'] != 111:
        return checkpoint.load_checkpoint(path)
    legacy_layout = 'concatenated_five_actor_observations_with_remaining_horizon_v3'
    if obs['critic_state_layout'] != legacy_layout:
        raise ValueError('Unsupported archived critic layout')

    def legacy_spaces(*args, **kwargs):
        env = episode_environment(*args, **kwargs)
        metadata = env.observation_metadata()
        metadata['critic_state_size'] = 111
        metadata['critic_state_layout'] = legacy_layout
        metadata['critic_input_layout'] += '_then_remaining_horizon_fraction'
        env.observation_metadata = lambda: metadata
        env.share_observation_space = [Box(-np.inf, np.inf, (111,), dtype=np.float32) for _ in IDS]
        return env

    # All source, dataset, metadata and tensor checks in the loader still run.
    # Evaluation below constructs the regular environment and uses actors only.
    with patch.object(checkpoint, 'episode_environment', legacy_spaces):
        return checkpoint.load_checkpoint(path)


def original_commands(policy, observations, uniforms):
    probabilities = np.stack([
        actor.evaluate_actions(observations[i:i+1], np.zeros((1, 1), dtype=np.int64))[2]
        .probs[0].cpu().numpy()
        for i, actor in enumerate(policy.actors)
    ])
    if uniforms is None:
        return probabilities.argmax(axis=1)
    cdf = np.cumsum(probabilities.astype(np.float64), axis=1)
    cdf[:, -1] = 1.
    return (cdf <= uniforms[:, None]).sum(axis=1)


def frozen_dispatch(env):
    """Build a pure dispatch function using the current decision's physical inputs."""
    t = env.index
    storage = env.storage.copy()
    external = env.data.external[t].copy()
    env._check_current_storage(storage, t)
    daily = env._next_state_storage_bounds(t)
    low, high = daily
    if env.level_ramp_limits.enabled:
        low, high, _ = env.level_ramp_limits.effective_storage_bounds(
            env.data, storage, env.data.dates[t], *daily, *env._next_state_level_bounds(t))
    mapping = env.data.release_bounds[t] if env.physics.release_mapping_mode == 'csv' else None

    def dispatch(commands):
        actions = np.atleast_2d(commands).astype(np.float64) / (env.action_bins - 1)
        shape = actions.shape
        return batched_transition(env.physics, np.broadcast_to(storage, shape),
                                  np.broadcast_to(external, shape), actions, low, high,
                                  release_bounds=mapping, daily_storage_bounds=daily)

    return dispatch


def repair_commands(proposed, action_bins, guaranteed, dispatch):
    """Visit the cascade in hydraulic order and return one validated joint command."""
    chosen = np.asarray(proposed).copy()
    initial = dispatch(chosen)
    trial_power = initial['power'][0]
    grid = np.arange(action_bins)
    attempted, admissible, changed = [np.zeros(len(IDS), dtype=int) for _ in range(3)]
    for i in range(len(IDS)):
        if service_shortfall(guaranteed[i], trial_power[i]) == 0.:
            continue
        attempted[i] = 1
        alternatives = np.tile(chosen, (action_bins, 1))
        alternatives[:, i] = grid
        candidates = dispatch(alternatives)
        valid = np.flatnonzero(
            (service_shortfall(guaranteed[i], candidates['power'][:, i]) == 0.) &
            (candidates['correction_magnitude'][:, i] <= CORRECTION_TOLERANCE))
        admissible[i] = len(valid)
        if not len(valid):
            continue
        # For equal releases prefer less correction, then a smaller change to
        # the proposed command, then the lower action index.
        order = np.lexsort((valid, abs(valid - chosen[i]), candidates['correction_magnitude'][valid, i],
                            candidates['release'][valid, i]))
        best = valid[order[0]]
        chosen[i] = best
        changed[i] = 1
        trial_power = candidates['power'][best]
    final = dispatch(chosen)
    repaired = changed.astype(bool)
    violations = service_shortfall(guaranteed, final['power'][0]) > 0.
    if np.any(violations[repaired] | (final['correction_magnitude'][0, repaired] > CORRECTION_TOLERANCE)):
        raise RuntimeError('A repaired command did not pass final joint-dispatch validation')
    if not np.array_equal(changed, chosen != proposed):
        raise RuntimeError('A selected repair did not change its command')
    return chosen, final, dict(attempted=attempted, admissible=admissible, changed=changed,
                              proposal_shortfall=service_shortfall(guaranteed, initial['power'][0]))


@torch.no_grad()
def evaluate(policy, label, uniforms, repaired, rows):
    years = list(policy.data.evaluation_years)
    env = episode_environment(policy.data, policy.physical_config, years, policy.episode_days, policy.action_bins)
    initial = env.storage.copy()
    metrics = EpisodeRewardMetrics(policy.gamma)
    energy = np.zeros(len(IDS))
    spill = 0.
    max_residual = 0.
    edits = np.zeros(len(IDS), dtype=int)
    no_alternative = np.zeros(len(IDS), dtype=int)
    for t in range(policy.episode_days):
        obs = env.actor_observations()
        proposed = original_commands(policy, obs, None if uniforms is None else uniforms[t])
        if repaired:
            actions, expected, audit = repair_commands(
                proposed, policy.action_bins, policy.data.guaranteed_output_mw, frozen_dispatch(env))
            edits += audit['changed']
            no_alternative += (audit['attempted'] > 0) & (audit['admissible'] == 0)
        else:
            actions, expected, audit = proposed, None, None
        env.step(actions)
        row = env.last_transition
        if expected is not None:
            for field in ('release', 'storage_end', 'power', 'correction_magnitude'):
                np.testing.assert_allclose(row[field], expected[field][0], rtol=1e-11, atol=1e-7, err_msg=field)
        metrics.update(row)
        energy += row['energy']
        spill += float(row['spill'].sum()) * env.physics.dt
        max_residual = max(max_residual, float(np.abs(row['residual']).max()))
        for i, name in enumerate(IDS):
            rows.append(dict(pair=label, repaired=repaired, day=t+1, date=row['date'], reservoir=name,
                proposed_bin=int(proposed[i]), executed_bin=int(actions[i]),
                attempted=None if audit is None else int(audit['attempted'][i]),
                admissible_bins=None if audit is None else int(audit['admissible'][i]),
                proposal_firm_shortfall_MW=None if audit is None else float(audit['proposal_shortfall'][i]),
                storage_start_m3=float(row['storage_start'][i]), storage_end_m3=float(row['storage_end'][i]),
                upstream_release_m3s=float(row['release'][i-1]) if i else 0.,
                total_release_m3s=float(row['release'][i]), energy_MWh=float(row['energy'][i]),
                mixed_reward=float(row['mixed_rewards'][i]), system_reward=float(row['system_reward']),
                correction_magnitude=float(row['correction_magnitude'][i]),
                correction_violation=int(row['action_violation'][i]),
                **{term+'_shortfall': float(v[i]) for term, v in row['service_shortfalls'].items()}))
    assert env.index == env.stop
    return dict(pair=label, repaired=repaired, seed=policy.metadata['seed'],
                policy_update=policy.metadata['policy_update'], source_years=years,
                completed_steps=metrics.steps, energy_MWh=float(energy.sum()),
                energy_by_reservoir_MWh=energy.tolist(), spill_volume_m3=spill,
                initial_storage_m3=initial.tolist(), final_storage_m3=env.storage.tolist(),
                storage_change_m3=(env.storage-initial).tolist(), max_balance_residual_m3=max_residual,
                command_edits=edits.tolist(), no_admissible_command=no_alternative.tolist(),
                **metrics.summary(detailed=True))


def write_csv(path, rows):
    with path.open('x', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summaries(episodes):
    for result in episodes:
        for i, name in enumerate((*IDS, 'SYSTEM')):
            system = name == 'SYSTEM'
            def pick(seq):
                return sum(seq) if system else seq[i]
            row = dict(pair=result['pair'], repaired=result['repaired'], reservoir=name,
                       energy_MWh=pick(result['energy_by_reservoir_MWh']),
                       discounted_return=result['episode_system_reward'] if system else result['episode_mixed_rewards'][i],
                       initial_storage_m3=pick(result['initial_storage_m3']),
                       final_storage_m3=pick(result['final_storage_m3']),
                       command_edits=pick(result['command_edits']),
                       no_admissible_command=pick(result['no_admissible_command']),
                       correction_violation_days=pick(result['action_violation_days_by_reservoir']))
            for term, integral in INTEGRAL_FIELDS.items():
                service = result['service_shortfalls'][term]
                days = pick(service['by_reservoir_days'])
                active = pick(service['by_reservoir_active_days'])
                row.update({term+'_violation_days': days, term+'_active_days': active,
                            term+'_violation_rate': days/active if active else None,
                            term+'_'+integral: pick(service['by_reservoir_'+integral])})
            yield row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', required=True, type=Path)
    parser.add_argument('--training-log', required=True, type=Path, help='Verify the archived argmax evaluation')
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--stochastic-seeds', nargs='+', type=int, default=[7301, 7302, 7303])
    args = parser.parse_args()
    torch.set_num_threads(1)
    verify_final = run_path(str(ROOT/'examples/replay_cascade_checkpoint.py'))['verify_final']
    policy = load_policy(args.checkpoint)
    if policy.episode_days != 1825 or policy.action_bins != 100:
        parser.error('This benchmark requires the 1,825-day, 100-action evaluation')
    args.output.mkdir(parents=True, exist_ok=False)
    daily, episodes = [], []
    for seed in (None, *args.stochastic_seeds):
        label = 'argmax' if seed is None else f'stochastic_{seed}'
        uniforms = None if seed is None else np.random.default_rng(seed).random((policy.episode_days, len(IDS)))
        original = evaluate(policy, label, uniforms, False, daily)
        if seed is None:
            verify_final(args.training_log, args.checkpoint, original)
        repaired = evaluate(policy, label, uniforms, True, daily)
        assert original['initial_storage_m3'] == repaired['initial_storage_m3']
        episodes.extend((original, repaired))
        print(label, 'completed both evaluations', flush=True)
    write_csv(args.output/'daily_dispatch.csv', daily)
    write_csv(args.output/'episode_comparison.csv', list(summaries(episodes)))
    (args.output/'episodes.json').write_text(json.dumps(dict(
        checkpoint=str(args.checkpoint.resolve()), sha256=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
        normalization=policy.physical_config.get('observation_normalization', 'original'),
        correction_tolerance=CORRECTION_TOLERANCE, argmax_verified_against_archive=True,
        episodes=episodes), indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
