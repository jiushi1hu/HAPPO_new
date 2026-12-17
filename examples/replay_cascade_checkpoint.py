"""Replay a saved cascade policy without training or changing source datasets."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from reservoir_rl.envs.cascade_reservoir.checkpoint import load_checkpoint, ReplayTraceWriter


def verify_final(log_path, checkpoint, result):
    """Match the serialized checkpoint and its operational endpoints to one final evaluation."""
    digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    checkpoint_runs, matches = [], []
    with log_path.open(encoding='utf-8') as stream:
        for line in stream:
            row = json.loads(line)
            if row.get('record_type') == 'policy_checkpoint' and row['sha256'] == digest:
                checkpoint_runs.append(row['run_id'])
            if (row.get('record_type') == 'final_evaluation_sequence' and row['completed']
                    and row['seed'] == result['seed'] and row['policy_update'] == result['policy_update']
                    and row['source_years'] == result['source_years']):
                matches.append(row)
    if len(matches) != 1 or checkpoint_runs != [matches[0]['run_id']]:
        raise ValueError('Expected this exact checkpoint and one matching final evaluation in the same run')
    row = matches[0]
    for field in ('action_violation_rate', 'action_violation_days_by_reservoir',
                  'discounted_correction_penalty_by_reservoir',
                  'episode_system_reward', 'episode_mixed_rewards', 'energy_MWh', 'spill_volume_m3',
                  'initial_storage_m3', 'final_storage_m3', 'storage_change_m3'):
        np.testing.assert_allclose(result[field], row[field], rtol=1e-10, atol=1e-8, err_msg=field)
    for term, integral in (('ecological_flow', 'deficit_volume_m3'), ('navigation_flow', 'deficit_volume_m3'),
                           ('guaranteed_output', 'deficit_energy_mwh')):
        actual, reference = result['service_shortfalls'][term], row['service_shortfalls'][term]
        for field in ('by_reservoir_days', 'by_reservoir_active_days'):
            np.testing.assert_array_equal(actual[field], reference[field], err_msg=term+' '+field)
        field = 'by_reservoir_'+integral
        np.testing.assert_allclose(actual[field], reference[field], rtol=1e-10, atol=1e-8, err_msg=term+' '+field)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True,
                        help='Trusted HAPPO evaluation checkpoint from train_cascade.py')
    parser.add_argument('--source-years', nargs='+', type=int, required=True,
                        help='Ordered source years containing the requested replay horizon')
    parser.add_argument('--episode-days', type=int,
                        help='Must equal the saved training horizon; omit to use the saved value')
    parser.add_argument('--data-dir', type=Path,
                        help='Relocated source directory; data and implementation hashes must match')
    parser.add_argument('--verify-final-log', type=Path,
                        help='Check this baseline replay against its recorded final held-out evaluation')
    parser.add_argument('--override-action', nargs=3, action='append', default=[],
                        metavar=('STEP', 'RESERVOIR', 'INDEX'),
                        help='Replace one discrete command at a one-based step, e.g. 1 BHT 16; repeat as needed')
    parser.add_argument('--output', type=Path, required=True,
                        help='New CSV: five reservoir rows per day, including physical dispatch and saved values')
    args = parser.parse_args()
    if args.verify_final_log and args.override_action:
        parser.error('--verify-final-log requires baseline policy actions')
    if args.output.exists():
        parser.error('output must name a new file')
    overrides = {}
    try:
        for step, name, value in args.override_action:
            key = (int(step), name)
            if key in overrides:
                parser.error('Duplicate action override: '+str(key))
            overrides[key] = int(value)
    except ValueError:
        parser.error('Override step and action index must be integers')
    policy = load_checkpoint(args.checkpoint, data_root=args.data_dir)
    torch.set_num_threads(policy.metadata['settings']['algorithm']['device']['torch_threads'])
    torch.use_deterministic_algorithms(True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x', encoding='utf-8', newline='') as stream:
        result = policy.replay(args.source_years, args.episode_days, ReplayTraceWriter(
            stream, two_stage=policy.physical_config.get('action_constraint_mode') == 'two_stage'),
                               action_overrides=overrides)
    result['checkpoint'] = str(args.checkpoint.resolve())
    result['trace_csv'] = str(args.output.resolve())
    if args.verify_final_log:
        verify_final(args.verify_final_log, args.checkpoint, result)
        result['verified_final_log'] = str(args.verify_final_log.resolve())
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
