# Five-reservoir HAPPO

The cascade operates WDD, BHT, XLD, XJB and THR daily. Each actor uses 22 local, neighbor and system features. The centralized critic uses the concatenated 110 features. The engineering action mapping and the two lagged action coordinates are described below. The issued inflow forecasts, action bins, system reward, GAE and value normalization follow the MAPPO baseline. Daily operating bounds and seasonal level ramps constrain dispatch. Local reward uses installed-capacity-normalized power minus relative ecological-flow and guaranteed-output deficits, plus the signed action-correction penalty. Global reward uses normalized system power minus the sum of relative navigation-flow deficits. Agents weight local and global rewards equally. The paper configuration uses five independently parameterized scalar critics. All five see the same 110-dimensional centralized state. Each fits its own reservoir's mixed return and supplies that actor's GAE baseline. The paper reports the replicated module budget but does not disclose the per-critic loss targets. This implementation uses MAPPO’s per-reservoir reward-channel convention.

Appendix A.3 and Table A.3 of Xie et al. specify a 5Res budget of 1,244,025. Each Actor has 134,308 trainable parameters and each centralized Critic has 114,497. Five pairs use 671,540 policy and 572,485 value parameters. All hidden widths are [64, 128, 256, 256], with orthogonal initialization, ReLU, no recurrence, and no input or hidden LayerNorm. Previous checkpoint revisions require the source tree that wrote them.

## Run the five-reservoir comparison

`--learning-reward-source individual_mixed` is the default paper reproduction mode. Each reservoir's critic receives its Eq. (11) mixed reward. Use `--learning-reward-source system` in a separate run directory for the Eq. (19) ablation. All five critics receive the same daily signal, `0.5 × sum(local rewards) + 0.5 × global reward`. Summing the individual mixed rewards would count the global term five times. Each actor still uses the GAE computed from its corresponding critic, so the shared reward does not require identical advantages. The training logs and replay identify the selected objective and still report both reward definitions. The closed-loop minimum-compliant repair is a separate evaluation tool. Training uses the actors' sampled commands.

Value normalization is enabled by default with `--value-normalization shared`. This mode pools running return statistics across the five critics. Select `per_reservoir` for independent statistics or `none` for values and targets in reward units. The adapter decodes predictions as `std * prediction + mean` before native DI-engine GAE, then sends `(target - mean) / std` and a similarly normalized clipping reference to PPO. After the epoch's PPO minibatches, it updates the statistics and rebases every affected critic output head to preserve its reward-unit predictions. Checkpoints save both the mean and the standard deviation.

`--value-normalization native --gae-update-mode recompute` enables the installed DI-engine 0.5.3 HAPPO learner's own shared running statistics. For each agent epoch, DI-engine decodes with the current standard deviation, computes GAE in reward units, divides the old predictions and targets by that same standard deviation, then updates its running statistics before the PPO minibatches. The critic weights and Adam state receive only native optimizer updates. Collection, evaluation, and inference checkpoint replay decode with the final native standard deviation and zero offset. These checkpoints are for inference. The native option requires recomputation because DI-engine's fixed-advantage branch updates its scale while reusing stored normalized values. The centered and disabled modes retain the existing fixed-rollout ablation.

`--gae-update-mode recompute` retains per-agent, per-epoch GAE recomputation and refreshes the value clipping reference each epoch. `--gae-update-mode fixed_rollout` computes GAE once from collected critic predictions and holds the advantages, returns, old values, and ValueNorm scale fixed during all PPO passes. It updates ValueNorm once at the end of the rollout update using each frozen target once. Both modes use native sequential HAPPO policy updates. When ValueNorm changes scale, the adapter transports the affected critics' Adam gradient moments using the squared-error gradient scaling. This transport preserves the moment units. PPO value clipping and gradient norm clipping can still change the subsequent optimizer trajectory.

Use `--observation-normalization balanced` to encode observed inflow, previous total release, and issued incremental-inflow forecasts as `q / (q + R)`. A flow equal to its reference maps to 0.5. References are reservoir-specific medians with a 1 m³/s floor. The release reference uses cumulative natural inflow as a policy-independent proxy. The observed inflow reference uses local incremental inflow plus the preceding day's cumulative natural inflow at the upstream reservoir. The forecast reference uses issued forecasts whose issue date and next seven source dates lie in the training split. Upstream observations use the upstream reservoir's references. The curves approach 1 smoothly, and the other features retain their original encodings. The default `original` and optional `bounded` modes remain available.

Each `training_update` JSONL record logs per-reservoir critic loss, explained variance against the epoch's GAE target, pooled GAE mean and standard deviation in reward units, approximate KL, clip fraction, entropy, and end-of-update ValueNorm moments. It also reports incoming and outgoing cumulative sampled-action ratio statistics, including the 99th percentile, maximum, and effective sample size. The maximum index is zero-based in environment-major, then day-major order. Explained variance is averaged over epochs with nonconstant targets. Checkpoints store the normalization mode and the inference scales for replay.

Install with `python -m pip install -e .` from the project root. DI-engine 0.5.3 owns both optimizers, sequential policy updates, epoch-wise GAE, value scaling and clipped value loss.

Use `--release-mapping-mode csv` to map the 100 action bins directly onto each reservoir's `Qmin` and `Qmax` from the action-date row of `five_everyday_limit11.csv` in `--data-dir`. The default, `--release-mapping-mode legacy`, derives the mapping interval from daily storage balance and engineering capacity as before.

In CSV mode the simulator projects the target onto the physically feasible release interval using same-day cascade inflows, engineering capacity, daily storage and level bounds, and level ramps. The CSV interval defines the command coordinates. If physical feasibility requires a release outside that interval, its realized coordinate can fall outside `[0, 1]`. The correction penalty uses that raw coordinate and the existing 0.03 tolerance. Ecological flow, navigation flow and guaranteed output remain soft penalties. This mode requires backward cascade feasibility and the daily level and ramp limits.

Training and evaluation share the configured mapping. Replay reads the saved mode and checks the CSV hash from the checkpoint. Existing checkpoints remain subject to the replay tool's source and dataset provenance checks.

```sh
run_dir="runs/happo_5res_paper_$(date +%Y%m%d_%H%M%S)"
python -B examples/train_cascade.py --algorithm happo --critic_mode per_reservoir \
  --seeds 10 20 30 40 50 --episodes 300 --episode-days 1825 --parallel-envs 6 \
  --gamma 0.995 --gae-lambda 0.95 --ppo-epochs 10 --advantage-normalization none \
  --hidden-layer-norm false --observation-normalization bounded --action-distribution categorical \
  --action-bins 100 --save-checkpoints \
  --episode-log "$run_dir/training.jsonl" --plot-output "$run_dir/curves"
```

Appendix A.4 fixes the seeds, 50 rounds and interaction budget. The authors' public optimizer configuration specifies ValueNorm on, advantage normalization off, entropy weight 0.016, value weight 0.6 and gradient norm cap 10. The command uses bounded observation encoding to match the latest local MAPPO experiment. The YAML also supports MAPPO’s original encoding, which is its default. The paper does not fully specify the inflow transform, training-window schedule, or local calendar. The comparison uses MAPPO's training-only fitted references, same coverage-balanced sampler, annual inputs and February 29 filtering. Both evaluate the 2020–2024 validation sequence each round and the final policy on 1998, 1999, 1970, 1997 and 2006 in order.

Both local repositories use guaranteed output thresholds [1200, 3000, 3500, 2000, 4400] MW and THR ecological flow 5700 m³/s. Table A.1 specifies [2290, 4567.5, 5345.7, 2750, 4990] MW and 6000 m³/s. The shared local dataset defines this comparison. Absolute dispatch and violation rates are specific to these inputs. For a paired MAPPO run, explicitly match the seeds, normalization flags and evaluation protocol. A scalar MAPPO critic in shared_v_per_a mode gives the published aligned MAPPO parameter budget of 248,805. Its system-return target differs from HAPPO’s five mixed-return targets. MAPPO per_reservoir instead matches the five target definitions and has a 5-output centralized network, which changes its parameter budget.

The public configuration specifies 10 epochs, batch size 1,825, actor/critic learning rates 0.0005, discount 0.995, GAE lambda 0.95, PPO clip 0.2, value weight 0.6, entropy weight 0.016, gradient norm cap 10, value normalization enabled and advantage normalization disabled. The authors did not release their executable reservoir learner or pin its DI-engine version. The version choice and use of its native defaults are reproduction assumptions. [Published configuration](https://github.com/lovemevol/Multi-Agent-Paper/blob/afa537c4fd92ba5b1a2a3602e2bc0d709dc9355e/configs/main_comparison.yaml#L23-L38) · [Reproduction audit](REPRODUCTION_AUDIT.md)

Run `python -B -m unittest discover -s tests` for reservoir regression tests and the two-worker native learner and checkpoint test. The project modules live under `reservoir_rl`. Historical inference checkpoints retain their source and dataset hash requirements.

## Matched ValueNorm runs

This command launches three fresh runs with the same default training-window sampler, physical settings, learning reward, and paper-budget seeds and episode count. Set `modes=(per_reservoir native none)` to compare the independent centered baseline instead of the shared centered default.

```zsh
cd /Users/hujingxin/Documents/Code_python/HAPPO
mkdir -p runs
comparison_dir=$(mktemp -d "runs/valuenorm_$(date +%Y%m%d_%H%M%S)_XXXXXX")
modes=(shared native none)
for mode in "${modes[@]}"; do
  PYTHONDONTWRITEBYTECODE=1 /opt/anaconda3/envs/harl/bin/python -B examples/train_cascade.py \
    --seeds 10 20 30 40 50 --episodes 300 --episode-days 1825 --parallel-envs 6 \
    --learning-reward-source individual_mixed --window-sampling coverage_balanced \
    --observation-normalization original --release-mapping-mode legacy \
    --gae-update-mode recompute --value-normalization "$mode" \
    --episode-log "$comparison_dir/$mode/training.jsonl" --no-plot || break
done
```

For the matched smoke comparison, use `--seeds 10 20 --episodes 12` with the same remaining arguments. This runs two updates per seed and keeps each training and evaluation episode at 1,825 days.

### Optional two-stage release constraints

Add `--action-constraint-mode two_stage` to the existing HAPPO command. The default `engineering` maps bin k linearly at k/99 within the intersection of engineering capacity and the day's pre-ramp storage water-balance interval. Execution projects that target onto the ramp-adjusted, cascade-compatible interval using actual same-day upstream release. The lower engineering bound is zero. Ecological flow, navigation flow and guaranteed output enter the default reward as soft objectives. This interpretation of Eqs. (3)–(4) is a reproduction hypothesis. In both modes observation entries 8 and 14 carry the previous proposed and executed normalized actions directly. Both modes use the configured cascade propagation, operating limits, daily level limits and ramp settings.

For each reservoir, let $I$ be incremental inflow plus today's executed upstream release. Let $S$ be current storage and $[S_{lo},S_{hi}]$ the permitted end storage. The Eq. (3) interval intersects $[I+(S-S_{hi})/\Delta t, I+(S-S_{lo})/\Delta t]$ with nonnegative release, outlet capacity and the backward-propagated downstream compatibility envelope to obtain the hard mapping bounds $[L,U]$. A command $a$ gives $q_t=L+a(U-L)$.

Two-stage mode requires backward cascade compatibility. Eq. (4) retains releases within $[L,U]$ satisfying both flow floors and the guaranteed output. With $c(q)=\rho g\eta H(q)/10^6$ in MW per m³/s, modeled turbine flow is $\min(q,Q_{turb,max},P_{installed}/c(q))$. Fixed head gives a constant coefficient. The storage-sensitivity model evaluates mean forebay level using the candidate end storage. The solver checks each stage-storage interpolation segment, including upper bounds caused by reduced head at high release. Projection selects the closest feasible release, breaking an exact tie toward the smaller release. These conditions are local to the reservoir given the executed upstream flow.

If the service intersection is empty, the hard-feasible target is executed. Individual feasibility flags describe what each requirement could achieve on the physical interval. Deficits measure what the executed release and modeled output actually achieved. For positive Eq. (3) mapping width, the executed action is $(q_e-L)/(U-L)$. A zero-width mapping interval maps every command to the same release, so the recorded inverse equals the requested command and the correction is zero. The existing 0.03 tolerance and reward calculation apply.

Each seed's `*_steps.csv` records both stages for every training, periodic evaluation and final evaluation decision. The per-reservoir `service_intervals_m3s` column is a JSON array of closed intervals, with `[]` for an empty intersection. The daily correction CSV also records the complete service intersection. Both CSVs include separate mapping, hard physical and service bounds. Service extrema are blank for an empty intersection and span the outer endpoints for a disconnected intersection. Mapping bounds equal hard physical bounds by construction. Service bounds can coincide with them, narrow them, or be empty. Each row also records the command, target, execution, normalized correction, penalty, feasibility flags and three service deficits. Files use the episode-log stem, the plot-output stem if provided alone, or `two_stage_seed<seed>_steps.csv` in the working directory.
