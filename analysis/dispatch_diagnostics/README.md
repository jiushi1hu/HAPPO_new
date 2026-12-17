# Ecological-flow dispatch investigation

This analysis replays saved final policies without training or changing the
baseline trajectory. It reconstructs full-precision physical transitions and
examines same-state alternatives for ecological outlet flow.

```bash
python -B analysis/dispatch_diagnostics/analyze_run.py \
  --run-log runs/EXPERIMENT.jsonl --output-dir runs/NEW_dispatch_analysis
```

The output directory must be new. Add `--report-python PATH` to use a separate
interpreter for generating the summary and report. Checkpoint source, configuration and data hashes
must match; historical checkpoints require their matching source snapshot.
No integrity check is relaxed by this analysis.

Final fixed training scenarios and any final held-out sequence are replayed for
each selected seed. Replayed energy, returns and ecological violation counts
must reproduce the original run log. For each violated reservoir, all configured
commands are tested with other commands held fixed. Continuous release bounds
identify the minimum release meeting the threshold and the maximum attainable
release. Full-cascade witnesses preserve daily envelopes and the physical
scheduling window. Generation, power and head remain ordinary physical metadata.

## Outputs

- Per-scenario CSVs with five reservoir records per day, physical states,
  commands, frozen values, returns, ecological classifications and witnesses.
- `manifest.json` with source/data/checkpoint fingerprints and replay checks.
- `summary.json` with ecological counts, severity, calendar-month and episode-year
  aggregates, measured alternative deltas and separate reward accounting.
- `report.md` and three PNGs: ecological frequency/severity, classification
  composition and seasonal violation frequency.

## Interpretation

`same_day_policy_alternative` means another configured command meets the
threshold from the saved starting state. `same_state_release_limit` means the
maximum physically admissible release cannot meet it. Inactive thresholds and
nonviolating days are counted separately. A quadratic grid can require more
release than the continuous minimum; this quantization overshoot is recorded.
Because the grid includes both feasible endpoints, it cannot miss an attainable
one-sided ecological threshold entirely.

Alternatives for separate reservoirs/days are evaluated independently and cannot
be combined into a cumulative intervention. An improved same-day ecological
outcome does not establish a better long-horizon return. A release limit in the
reached state does not prove earlier decisions could not have preserved water.

Ecological violation counts, deficit volumes and generation are undiscounted.
Reward accounting retains gamma. Global, system and legacy scalar rewards repeat
across five daily CSV records and are counted once per day; mixed rewards remain
reservoir-specific. Saved critic values estimate returns rather than marginal
water prices.
# Closed-loop minimum-compliant benchmark

`minimum_compliant.py` evaluates the original checkpoint and a repaired policy
on the checkpoint's saved 1,825-day evaluation sequence. It pairs stochastic
arms with the same uniform draw for each day and reservoir. Each repaired arm
proposes commands from its **own** current observations, processes the
reservoirs upstream to downstream, and executes only the validated joint action.
If a reservoir falls short under the current joint proposal, the benchmark
tries all 100 bins in the complete batched dispatch kernel. It selects the least
executed release that meets guaranteed output and the 0.03 correction tolerance.
If none qualifies, that reservoir's proposed command is retained. The benchmark
uses the unchanged environment reward and is an evaluation-only diagnostic.

```sh
python -B analysis/dispatch_diagnostics/minimum_compliant.py \
  --checkpoint /path/to/update_000100.pt \
  --training-log /path/to/training.jsonl \
  --output /path/to/new_output_directory \
  --stochastic-seeds 7301 7302 7303
```

The tool verifies its original argmax arm against the archived evaluation.
Outputs include daily storage, releases and shortfalls, per-reservoir and
system comparisons, and complete episode aggregates. System returns use the
environment's Eq. (19) accounting. Reservoir returns use the individual mixed
rewards. Both are discounted with the checkpoint's gamma.

## Offline scheduling benchmark

Run `offline_schedule.py` with `--checkpoint`, `--output` and optionally
`--training-log` to verify the archived original evaluation. Choose
`--mapping legacy` for legacy dispatch or `--mapping checkpoint` to use
the recorded mapping. In either case, the original actor and minimum-compliant
warm starts are evaluated with the same mapping as the search. If the requested
mapping differs from the saved one, this is a transfer evaluation.

The search uses complete 1,825-day discrete schedules, repropagates storage
through the full cascade dispatch kernel, and checks each reported schedule
again in the scalar environment. Objective A maximizes discounted Eq. (19).
Objective B minimizes the number of guaranteed-output violations, breaking
ties by deficit energy and then system return. Initialization screens the two
policy warm starts and one constant schedule for each of the 100 bins. Each objective has a free
terminal run and two runs that match each warm start's terminal inventory
within `--terminal-tolerance-m3` at each reservoir. Use `--rounds` and
`--batch` to set the evaluation budget. These are perfect-foresight
heuristic incumbents. The search provides no global optimality bound.
