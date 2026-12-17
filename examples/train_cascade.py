"""Five-year cascade training on 55 years with five held-out evaluation years."""
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import yaml
from reservoir_rl.models.base.distributions import ACTION_HEADS
from reservoir_rl.common.advantages import LEARNING_REWARD_SOURCES, NORMALIZATION_LABELS, advantage_mode
from reservoir_rl.common.valuenorm import VALUE_NORMALIZATION_MODES, value_normalization_mode
from reservoir_rl.envs.cascade_reservoir.data_loader import (
    CascadeData, HEAD_MODELS, resolve_year_split, validate_service_scale)
from reservoir_rl.envs.cascade_reservoir.cascade_reservoir_env import OBSERVATION_NORMALIZATIONS
from reservoir_rl.envs.cascade_reservoir.episodes import positive_integer
from reservoir_rl.envs.cascade_reservoir.reward import reward_settings, validate_discount_factor
from reservoir_rl.envs.cascade_reservoir.level_ramp import daily_level_ramp_limits
from reservoir_rl.envs.cascade_reservoir.dispatch_kernel import (
    FEASIBILITY_MODES, validate_feasibility_mode)
from reservoir_rl.envs.cascade_reservoir.training_sampler import SAMPLING_MODES, validate_sampling_mode
from reservoir_rl.runners.collector import validate_gae_lambda, validate_seed
from reservoir_rl.runners.di_engine_runner import GAE_UPDATE_MODES, gae_update_mode
from examples.train_cascade_parallel import run_parallel_experiment


def load_configuration():
    directory = ROOT/'reservoir_rl/configs'
    def read(relative):
        return yaml.safe_load((directory/relative).read_text(encoding='utf-8'))
    return read('algos_cfgs/happo_cascade.yaml'), read('envs_cfgs/cascade_reservoir.yaml')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--algorithm', choices=('happo',), default='happo',
                        help='Train HAPPO (default)')
    parser.add_argument('--data-dir',type=Path,default=ROOT/'data/cascade_reservoir_new7')
    parser.add_argument('--episodes',type=int,help='Completed multi-year episodes per seed (default: 300)')
    parser.add_argument('--episode-days',type=int,help='Daily decisions per episode (default: 1825)')
    parser.add_argument('--parallel-envs',type=int,help='Independent worker environments (default: 6)')
    parser.add_argument('--window-sampling',choices=SAMPLING_MODES,
                        help='Training-window schedule: coverage_balanced (default) or legacy uniform sampling')
    parser.add_argument('--log-interval',type=int,help='Print training progress every N updates')
    parser.add_argument('--eval-interval',type=int,choices=(1,),
                        help='The evaluator runs at round 0 and after every update (interval 1)')
    parser.add_argument('--evaluation-years',nargs='+',type=int,metavar='YEAR',
                        help='Exactly five held-out years')
    parser.add_argument('--validation-years',nargs='+',type=int,metavar='YEAR',
                        help='Exactly five consecutive validation years')
    parser.add_argument('--seeds',nargs='+',type=int)
    parser.add_argument('--action-distribution', choices=('categorical',))
    parser.add_argument('--hidden-layer-norm', choices=('true', 'false'),
                        help='Apply LayerNorm after each Actor and Critic hidden activation (paper setting: false)')
    parser.add_argument('--critic_mode', choices=('per_reservoir',),
                        help='Five independent centralized critics')
    parser.add_argument('--learning-reward-source', choices=LEARNING_REWARD_SOURCES,
                        help='Eq. (11) individual mixed rewards (default) or Eq. (19) system reward ablation')
    parser.add_argument('--value-normalization', choices=VALUE_NORMALIZATION_MODES,
                        help='Centered shared (default) or per-reservoir, native DI-engine std-only, or disabled')
    parser.add_argument('--action-bins',type=int,help='Discrete actions per reservoir (default: 100)')
    parser.add_argument('--observation-normalization', choices=OBSERVATION_NORMALIZATIONS,
                        help='Hybrid observations (default: original). Balanced uses smooth median-scaled flow features.')
    parser.add_argument('--flow-normalization', choices=('baseline', 'release_capacity', 'forecast_zscore'),
                        help='Scale forecasts using observed-flow moments, release capacity, or training forecast moments')
    parser.add_argument('--flow-observation-scale', type=float,
                        help='Common capacity multiplier (default: 1); also applies to forecasts in release_capacity mode')
    parser.add_argument('--gamma',type=float,help='Discount factor in [0,1]; 1 gives undiscounted episode return')
    parser.add_argument('--gae-lambda',type=float,help='GAE trace parameter in [0,1]')
    parser.add_argument('--gae-update-mode', choices=GAE_UPDATE_MODES,
                        help='Recompute GAE each PPO epoch (default) or fix rollout advantages and targets')
    parser.add_argument('--advantage-normalization', choices=('none',),
                        help='Actor advantage preprocessing (paper setting: none)')
    parser.add_argument('--partial-episode-bootstrap', action='store_true',
                        help='Bootstrap training cutoffs from the next chronological training state')
    parser.add_argument('--ppo-epochs',type=int,help='Actor optimization epochs per collection round')
    parser.add_argument('--head-model',choices=HEAD_MODELS)
    parser.add_argument('--release-mapping-mode', choices=('legacy', 'csv'), default='legacy',
                        help='Map actions using daily storage balance (legacy) or dated release bounds (csv)')
    parser.add_argument('--action-constraint-mode', choices=('engineering', 'two_stage'),
                        help='Use daily water balance and engineering capacity with soft services (default), or explicitly select service projection')
    parser.add_argument('--feasibility-mode',choices=FEASIBILITY_MODES,
                        help='Release feasibility: backward (original downstream-to-upstream propagation) '
                             'or forward_local (ablation without propagation)')
    parser.add_argument('--ecological-flow-scale',type=float,
                        help='Positive multiplier for reference ecological-flow thresholds; defaults to environment YAML, 1 restores reference values')
    limits = parser.add_mutually_exclusive_group()
    limits.add_argument('--daily-level-limits',dest='daily_level_limits',action='store_true',
                        help='Use the action-date CSV bounds on each next state (default)')
    limits.add_argument('--no-daily-level-limits',dest='daily_level_limits',action='store_false',
                        help='Use global operating bounds only')
    parser.set_defaults(daily_level_limits=None)
    penalties = parser.add_mutually_exclusive_group()
    penalties.add_argument('--reward-penalties',dest='reward_penalties',action='store_true')
    penalties.add_argument('--no-reward-penalties',dest='reward_penalties',action='store_false')
    parser.set_defaults(reward_penalties=None)
    parser.add_argument('--check-data-only',action='store_true',
                        help='Check data, episode calendars and observations without training')
    parser.add_argument('--verbose-console',action='store_true',
                        help='Also print full configuration and JSON diagnostics; default console shows concise progress')
    checkpoint_flags = parser.add_mutually_exclusive_group()
    checkpoint_flags.add_argument('--save-checkpoints',dest='save_checkpoints',action='store_true',
                        help='Save actors, critic and ValueNorm (default with --episode-log)')
    checkpoint_flags.add_argument('--no-save-checkpoints',dest='save_checkpoints',action='store_false')
    parser.set_defaults(save_checkpoints=None)
    parser.add_argument('--save-round-actors', action='store_true',
                        help='Also save actor-only weights at round 0 and each completed update; requires --save-checkpoints')
    parser.add_argument('--checkpoint-interval',type=int,default=0,
                        help='Also save every N completed updates; 0 saves only the final policy; requires --save-checkpoints')
    parser.add_argument('--skip-final-evaluation',action='store_true',help='Reserve evaluation years during tuning')
    parser.add_argument('--episode-log',type=Path,
                        help='New summary JSONL path; also creates compact per-seed CSVs and automatic daily-change diagnostics')
    parser.add_argument('--plot-python',default=sys.executable,help='Python interpreter with Matplotlib')
    parser.add_argument('--plot-output',type=Path,
                        help='Stem for the retained PNGs and directory for daily CSVs')
    parser.add_argument('--figures-only',action='store_true',
                        help='Save PNGs and held-out ecological-flow CSVs using in-memory results. Requires --plot-output')
    parser.add_argument('--no-plot',action='store_true',
                        help='Skip all PNGs; retain daily CSVs with --episode-log')
    args = parser.parse_args(argv)
    if args.save_checkpoints is None:
        args.save_checkpoints = args.episode_log is not None
    if args.no_plot and args.plot_output is not None:
        parser.error('--plot-output requires plotting; remove --no-plot')
    if args.figures_only and (args.plot_output is None or args.episode_log is not None):
        parser.error('--figures-only requires --plot-output and excludes --episode-log')
    if args.save_checkpoints and args.episode_log is None:
        parser.error('--save-checkpoints requires --episode-log')
    if args.save_round_actors and not args.save_checkpoints:
        parser.error('--save-round-actors requires --save-checkpoints')
    if args.checkpoint_interval < 0:
        parser.error('--checkpoint-interval must be nonnegative')
    if args.checkpoint_interval and not args.save_checkpoints:
        parser.error('--checkpoint-interval requires --save-checkpoints')
    config, physical = load_configuration()
    if args.release_mapping_mode == 'csv':
        physical['release_mapping_mode'] = 'csv'
    exp, train, model, algo = (config[key] for key in ('experiment','train','model','algo'))
    if args.partial_episode_bootstrap:
        physical['partial_episode_bootstrap'] = True
    for name in ('episodes','log_interval','seeds','window_sampling'):
        value = getattr(args,name)
        if value is not None:
            exp[name] = value
    if args.episode_days is not None:
        train['episode_length'] = args.episode_days
    if args.parallel_envs is not None:
        train['n_rollout_threads'] = args.parallel_envs
    if args.validation_years is not None:
        exp['validation_years'] = args.validation_years
    if args.evaluation_years is not None:
        exp['evaluation_years'] = args.evaluation_years
        exp.pop('evaluation_labels',None)
    if args.critic_mode is not None:
        algo['critic_mode'] = args.critic_mode
    if args.learning_reward_source is not None:
        algo['learning_reward_source'] = args.learning_reward_source
    if args.value_normalization is not None:
        train['value_normalization'] = args.value_normalization
    train['value_normalization'] = value_normalization_mode(train)
    train['use_valuenorm'] = train['value_normalization'] != 'none'
    if args.flow_normalization is not None:
        physical['flow_normalization'] = args.flow_normalization
    if args.observation_normalization is not None:
        physical['observation_normalization'] = args.observation_normalization
    if args.action_distribution is not None:
        model['action_distribution'] = args.action_distribution
    if args.hidden_layer_norm is not None:
        model['hidden_layer_norm'] = args.hidden_layer_norm == 'true'
    if args.action_bins is not None:
        model['action_bins'] = args.action_bins
    if args.advantage_normalization is not None:
        algo['advantage_normalization'] = args.advantage_normalization
    if args.ppo_epochs is not None:
        algo['ppo_epoch'] = args.ppo_epochs
    if args.gae_update_mode is not None:
        algo['gae_update_mode'] = args.gae_update_mode
    if args.head_model is not None:
        physical['head_model'] = args.head_model
    if args.action_constraint_mode is not None:
        physical['action_constraint_mode'] = args.action_constraint_mode
    if args.feasibility_mode is not None:
        physical['feasibility_mode'] = args.feasibility_mode
    for name in ('ecological_flow_scale', 'flow_observation_scale'):
        value = getattr(args,name)
        if value is not None:
            physical[name] = value
    if args.daily_level_limits is not None:
        physical['use_daily_level_limits'] = args.daily_level_limits
    physical['reward_penalties'] = dict(physical.get('reward_penalties',{}))
    if args.reward_penalties is not None:
        physical['reward_penalties']['enabled'] = args.reward_penalties
    try:
        train['episode_length'] = positive_integer(train['episode_length'],'episode_days')
        train['n_rollout_threads'] = positive_integer(train['n_rollout_threads'],'parallel_envs')
        exp['episodes'] = positive_integer(exp['episodes'],'episodes')
        exp['log_interval'] = positive_integer(exp['log_interval'],'log_interval')
        exp['window_sampling'] = validate_sampling_mode(exp.get('window_sampling','coverage_balanced'))
        if exp['episodes'] % train['n_rollout_threads']:
            raise ValueError('episodes must be divisible by parallel_envs')
        if not isinstance(exp['seeds'],(list,tuple)) or not exp['seeds']:
            raise ValueError('seeds must be a nonempty sequence')
        exp['seeds'] = [validate_seed(seed) for seed in exp['seeds']]
        if len(set(exp['seeds'])) != len(exp['seeds']):
            raise ValueError('seeds must be unique')
        model['action_bins'] = positive_integer(model['action_bins'],'action_bins')
        if model['action_distribution'] not in ACTION_HEADS:
            raise ValueError('Unknown discrete action distribution')
        if model['action_bins'] < 2:
            raise ValueError('Categorical control requires at least two action bins')
        algo['gamma'] = validate_discount_factor(algo['gamma'] if args.gamma is None else args.gamma)
        algo['gae_lambda'] = validate_gae_lambda(algo['gae_lambda'] if args.gae_lambda is None else args.gae_lambda)
        algo['gae_update_mode'] = gae_update_mode(algo)
        algo['advantage_normalization'] = advantage_mode(algo)
        algo['ppo_epoch'] = positive_integer(algo['ppo_epoch'], 'ppo_epoch')
        for name in ('critic_epoch','actor_num_mini_batch','critic_num_mini_batch'):
            algo[name] = positive_integer(algo[name],name)
        for name in ('actor_num_mini_batch','critic_num_mini_batch'):
            if train['episode_length']*train['n_rollout_threads'] % algo[name]:
                raise ValueError(name+' must divide all collected daily transitions')
        if not isinstance(physical.get('use_daily_level_limits'),bool):
            raise ValueError('use_daily_level_limits must be a boolean')
        if physical.get('observation_normalization', 'original') not in OBSERVATION_NORMALIZATIONS:
            raise ValueError('observation_normalization must be original, bounded, or balanced')
        for name in ('ecological_flow_scale', 'flow_observation_scale'):
            physical[name] = validate_service_scale(physical.get(name,1.),name)
        daily_level_ramp_limits(physical)
        physical['feasibility_mode'] = validate_feasibility_mode(
            physical.get('feasibility_mode','backward'))
        if args.release_mapping_mode == 'csv' and (
                physical.get('action_constraint_mode', 'engineering') != 'engineering'
                or physical['feasibility_mode'] != 'backward'
                or not physical['use_daily_level_limits']
                or not daily_level_ramp_limits(physical).enabled):
            parser.error('CSV release mapping requires backward feasibility, daily level and ramp limits, and soft services')
        reward_settings(physical)
        split = resolve_year_split(exp)
        exp.update({name:list(values) for name,values in split.items()})
    except ValueError as exc:
        parser.error(str(exc))
    exp['verbose_console'] = args.verbose_console
    exp['save_checkpoints'] = args.save_checkpoints
    if args.save_round_actors:
        exp['save_round_actors'] = True
    exp['checkpoint_interval'] = args.checkpoint_interval
    exp['training_backend'] = 'di_engine'
    if (algo['critic_mode'] != 'per_reservoir' or model['action_distribution'] != 'categorical'
            or model['action_bins'] != 100 or algo['advantage_normalization'] != 'none'
            or not algo['use_gae']):
        parser.error('di_engine requires per_reservoir critics, categorical 100-bin commands, '
                     'GAE and unstandardized advantages')
    data = CascadeData(args.data_dir,physical,exp)
    return run_parallel_experiment(data, physical, config, args)


if __name__=='__main__':
    main()
