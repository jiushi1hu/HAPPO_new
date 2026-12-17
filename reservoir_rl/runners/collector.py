"""Train sequential cascade HAPPO on complete process-parallel episodes."""
import copy
from pathlib import Path
import random
import time
import numpy as np
import torch
from reservoir_rl.runners.rollout_models import RolloutActor, RolloutCritics

from reservoir_rl.models.base.distributions import ACTION_HEADS
from reservoir_rl.common.advantages import critic_reward_vector, learning_objective
from reservoir_rl.common.buffers.on_policy_actor_buffer import OnPolicyActorBuffer
from reservoir_rl.common.buffers.on_policy_critic_buffer_ep import OnPolicyCriticBufferEP
from reservoir_rl.envs.cascade_reservoir.data_loader import IDS
from reservoir_rl.envs.cascade_reservoir.episodes import episode_environment, positive_integer, training_windows
from reservoir_rl.envs.cascade_reservoir.parallel_env import ParallelCascadeEnvs
from reservoir_rl.envs.cascade_reservoir.evaluation import evaluate_policy, episode_constraint_status
from reservoir_rl.envs.cascade_reservoir.periodic_evaluation import (
    evaluate_periodic_policy, select_periodic_window)
from reservoir_rl.envs.cascade_reservoir.reservoir_physics import InfeasibleCascade
from reservoir_rl.envs.cascade_reservoir.level_ramp import conflicts_from_exception
from reservoir_rl.envs.cascade_reservoir.reward import (
    ACTOR_REWARD_DEFINITION, SYSTEM_REWARD_DEFINITION, EpisodeRewardMetrics,
    reward_settings, validate_discount_factor)
from reservoir_rl.envs.cascade_reservoir.training_metrics import log_episode, log_step, step_record
from reservoir_rl.envs.cascade_reservoir.training_sampler import TrainingWindowSampler, validate_sampling_mode
from reservoir_rl.utils.trans_tools import _t2n

def validate_gae_lambda(value):
    """Return a finite GAE trace parameter in [0, 1] for every entry point."""
    message = "GAE lambda must be finite and between 0 and 1"
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(message)
    try:
        trace = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(message) from exc
    if not np.isfinite(trace) or not 0. <= trace <= 1.:
        raise ValueError(message)
    return trace

def validate_seed(value):
    """Use the integer seed range shared by all RNGs, including NumPy."""
    message = "Seed must be an integer between 0 and 4294967295"
    if (isinstance(value, (bool, np.bool_)) or
            not isinstance(value, (int, np.integer)) or not 0 <= value <= 2**32-1):
        raise ValueError(message)
    return int(value)


class ReservoirCollector:
    """Five independent actors with centralized per-reservoir critics or a shared scalar baseline."""

    algorithm_name = 'happo'
    actor_optimization_scope = 'one entry per independent reservoir optimizer'

    def __init__(self, data, physical_config, algo_args, seed, episode_log=None, step_log=None,
                 periodic_window=None, training_sampler=None,
                 checkpoint_dir=None, ramp_conflict_log=None, correction_diagnostics=None):
        self.correction_diagnostics = correction_diagnostics
        seed = validate_seed(seed)
        self.data, self.physical_config = data, physical_config
        self.algo_args = args = copy.deepcopy(algo_args)
        args['algo']['gamma'] = validate_discount_factor(args['algo']['gamma'])
        args['algo']['gae_lambda'] = validate_gae_lambda(args['algo']['gae_lambda'])
        if args['algo'].get('share_param') or not args['algo'].get('mask_inactive_factors', True):
            raise ValueError('HAPPO requires independent actors and neutral factors on forced decisions')
        args['algo'].setdefault('critic_mode', 'per_reservoir')
        self.objective = learning_objective(args['algo'])
        self.learning_reward_source = args['algo'].get('learning_reward_source', 'individual_mixed')
        self.critic_reward_layout = self.objective['critic_reward_layout']
        self.actor_value_channels = tuple(self.objective['actor_value_channels'])
        self.actor_advantage_channels = self.actor_value_channels
        self.critic_output_dim = max(self.actor_value_channels) + 1
        self.ramp_conflict_log = ramp_conflict_log
        self.length = positive_integer(args['train']['episode_length'], 'episode_days')
        self.n_envs = positive_integer(args['train']['n_rollout_threads'], 'parallel_envs')
        if args['model'].get('action_distribution') not in ACTION_HEADS:
            raise ValueError('Unknown discrete action distribution')
        self.action_bins = positive_integer(args['model'].get('action_bins', 100), 'action_bins')
        if self.action_bins < 2:
            raise ValueError('action_bins must be at least 2')
        if not args['algo'].get('use_policy_active_masks', False):
            raise ValueError('Forced cascade actions require use_policy_active_masks')
        for key in ('actor_num_mini_batch', 'critic_num_mini_batch'):
            count = positive_integer(args['algo'][key], key)
            if self.length*self.n_envs % count:
                raise ValueError(key+' must divide all collected daily transitions')
        self.partial_episode_bootstrap = physical_config.get('partial_episode_bootstrap', False)
        self.windows = training_windows(data, self.length, require_successor=self.partial_episode_bootstrap)
        self.periodic_window = (select_periodic_window(data) if periodic_window is None else
                                copy.deepcopy(periodic_window))
        self.training_window_starts = tuple(self.windows)
        self.sampled_window_starts = []
        self.seed, self.num_agents = seed, 5
        self.window_sampling_mode = validate_sampling_mode(
            args['experiment'].get('window_sampling', 'coverage_balanced'))
        self.training_sampler = (self._make_training_sampler(args['experiment']['episodes'])
                                 if training_sampler is None else training_sampler)
        if (not isinstance(self.training_sampler, TrainingWindowSampler) or
                self.training_sampler.seed != seed or
                self.training_sampler.episode_days != self.length or
                self.training_sampler.episodes != args['experiment']['episodes'] or
                self.training_sampler.batch_size != self.n_envs or
                self.training_sampler.mode != self.window_sampling_mode or
                self.training_sampler.batches_consumed or
                tuple(self.training_sampler.window_starts) != self.training_window_starts):
            raise ValueError('Training sampling plan does not match this runner configuration')
        self.device = torch.device('cpu')
        torch.set_num_threads(positive_integer(args['device']['torch_threads'], 'torch_threads'))
        random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
        torch.use_deterministic_algorithms(True)
        self.reward_settings = reward_settings(physical_config)
        self.envs = [episode_environment(data, physical_config,
            self.windows[self.training_window_starts[0]], self.length, self.action_bins)]
        env = self.envs[0]
        network_args = {**args['model'], **args['algo'], 'critic_output_dim': self.critic_output_dim}
        self.actor = [RolloutActor(network_args, obs, action, self.device)
                      for obs, action in zip(env.observation_space, env.action_space)]
        self.critic = RolloutCritics(network_args, env.share_observation_space[0], self.device)
        self._allocate_buffers()
        self.training_steps = self.update_count = self.collected_training_steps = 0
        self.completed_episodes = self.episode_attempts = self.hard_failed_episodes = 0
        self.batch_episode_starts = np.zeros(self.n_envs, dtype=int)
        self.batch_window_starts, self.batch_source_years, self.batch_episode_lengths = [], [], []
        self.started = time.monotonic()
        self.last_rollout = {}
        self.last_reward_metrics = EpisodeRewardMetrics(args['algo']['gamma']).summary()
        self.training_history, self.episode_history, self.diagnostics_history = [], [], []
        self.periodic_evaluation_history = []
        self.ramp_conflict_history = []
        self.episode_log = episode_log
        self.verbose_console = args['experiment'].get('verbose_console', False)
        if not isinstance(self.verbose_console, bool):
            raise ValueError('verbose_console must be a boolean')
        self.step_log = step_log
        self.checkpoint_dir = None if checkpoint_dir is None else Path(checkpoint_dir)
        interval = args['experiment'].get('checkpoint_interval', 0)
        if isinstance(interval, (bool, np.bool_)) or not isinstance(interval, (int, np.integer)) or interval < 0:
            raise ValueError('checkpoint_interval must be a nonnegative integer')
        self.checkpoint_interval = int(interval)
        if self.checkpoint_interval and self.checkpoint_dir is None:
            raise ValueError('checkpoint_interval requires checkpoint output')
        self.checkpoint_history = []
        self.final_evaluation_daily_series = None
        self.parallel_envs = None
        self.worker_pids = []

    def _log_record(self, record):
        if isinstance(record, dict) and getattr(self, 'run_id', None) is not None:
            record.setdefault('run_id', self.run_id)
        log_episode(record, self.episode_log, console=getattr(self, 'verbose_console', False))

    def _log_ramp_conflicts(self, conflicts, phase, **context):
        if conflicts:
            self.ramp_conflict_history.extend(dict(value) for value in conflicts)
            if self.ramp_conflict_log is not None:
                self.ramp_conflict_log.write(conflicts, phase, **context)

    def _progress_return(self, record=None):
        """Display the actual learning objective rather than legacy accounting."""
        global_value = self.learning_reward_source == 'system'
        episode_field = 'episode_system_reward' if global_value else 'episode_mixed_rewards'
        if record is None:
            rewards = [row['learning_rewards'][episode_field]
                       for row in self.episode_history[-self.n_envs:]]
            return float(np.mean(rewards)) if rewards else None
        evaluation_field = 'system_evaluator_return' if global_value else 'mixed_evaluator_returns'
        values = record.get(evaluation_field, record.get(episode_field))
        return None if values is None else float(np.mean(values))

    @staticmethod
    def _progress_number(value, precision=6):
        return 'unavailable' if value is None else format(value, '.'+str(precision)+'f')

    def _labeled_progress_return(self, record=None):
        label = ('discounted_system_return' if self.learning_reward_source == 'system'
                 else 'discounted_mean_mixed_return')
        return label+'='+self._progress_number(self._progress_return(record))


    def _learning_reward_metadata(self):
        """Describe the actual policy target alongside preserved accounting fields."""
        algo = self.algo_args['algo']
        global_actor = self.learning_reward_source == 'system'
        return dict(algorithm=self.algorithm_name,
            learning_reward_source=self.learning_reward_source,
            critic_reward_layout=self.critic_reward_layout,
            actor_value_channels=list(self.actor_value_channels),
            actor_advantage_channels=list(self.actor_advantage_channels),
            advantage_source=self.objective['advantage_source'],
            actor_reward_sources=(['system_reward'] if global_actor else ['mixed_reward']) * self.num_agents,
            advantage_estimator='gae' if algo.get('use_gae', True) else 'discounted_return',
            advantage_normalization=self.objective['normalization'],
            actor_reward_definition=(SYSTEM_REWARD_DEFINITION if global_actor else ACTOR_REWARD_DEFINITION),
            mixed_reward_definition=ACTOR_REWARD_DEFINITION,
            actor_advantages=('per-reservoir GAE from the system reward and its own critic' if global_actor
                              else 'own mixed-return advantage'))

    def _annotate_learning_rewards(self, record):
        """Add provenance to one runtime record and its learning/window summaries."""
        metadata = self._learning_reward_metadata()
        if getattr(self, 'run_id', None) is not None:
            metadata['run_id'] = self.run_id
        record.update(metadata)
        if isinstance(record.get('learning_rewards'), dict):
            record['learning_rewards'].setdefault('run_id', metadata.get('run_id'))
        record['value_normalization_update'] = self._normalization_schedule()
        if isinstance(record.get('learning_rewards'), dict):
            record['learning_rewards'].update(metadata)
        for window in record.get('windows', ()):
            if isinstance(window, dict):
                self._annotate_learning_rewards(window)
        return record

    def _make_training_sampler(self, episodes):
        return TrainingWindowSampler(self.data, self.length, episodes, self.n_envs,
                                     self.seed, mode=self.window_sampling_mode, require_successor=self.partial_episode_bootstrap)

    def training_coverage_summary(self):
        return self.training_sampler.coverage_summary(self.sampled_window_starts)

    def _allocate_buffers(self):
        args, env = self.algo_args, self.envs[0]
        self.actor_buffer = [OnPolicyActorBuffer({**args["train"], **args["model"]},
                             env.observation_space[i], env.action_space[i]) for i in range(5)]
        self.critic_buffer = OnPolicyCriticBufferEP(
            {**args["train"], **args["model"], **args["algo"],
             'critic_output_dim': self.critic_output_dim}, env.share_observation_space[0])
    def prep_rollout(self):
        for actor in self.actor:
            actor.prep_rollout()
        self.critic.critic.eval()

    def prep_training(self):
        for actor in self.actor:
            actor.actor.train()
        self.critic.critic.train()

    def close(self):
        if self.parallel_envs is not None:
            self.parallel_envs.close()
            self.parallel_envs = None

    def _log_collected_steps(self, lane_results, episode_ids, day_index):
        """The parent owns the log file; workers never append concurrently."""
        if self.step_log is None:
            return
        for offset, (lane, result) in enumerate(lane_results):
            if 'transition' not in result:
                continue
            record = step_record(result['transition'], seed=self.seed, episode=episode_ids[lane],
                episode_step=day_index+1, phase='training',
                training_steps=self.collected_training_steps+day_index*self.n_envs+offset+1)
            log_step(record, self.step_log)

    @torch.no_grad()
    def collect_batch(self, episodes):
        if episodes != self.n_envs:
            raise ValueError('A collection round must contain one full episode per parallel environment')
        years = self.training_sampler.next_batch()
        if any(year not in self.windows for year in years):
            raise ValueError('Sampled window includes unavailable or evaluation daily data')
        self.batch_window_starts = years
        self.batch_source_years = [self.windows[year] for year in years]
        self.batch_episode_lengths = [self.length]*self.n_envs
        self.batch_episode_starts = np.zeros(self.n_envs, dtype=int)
        if self.parallel_envs is None:
            self.parallel_envs = ParallelCascadeEnvs(self.data, self.physical_config,
                self.action_bins, self.length, self.n_envs, self.algo_args['algo']['gamma'],
                self.algo_args['algo']['gae_lambda'], self.seed)
        ids = list(range(self.episode_attempts+1, self.episode_attempts+self.n_envs+1))
        self.episode_attempts += self.n_envs
        self._allocate_buffers()
        self.prep_rollout()
        t = 0
        try:
            initial = self.parallel_envs.reset([self.windows[year] for year in years], ids)
            self.worker_pids = [r['pid'] for r in initial]
            obs = np.stack([r['obs'] for r in initial])
            state = np.stack([r['state'] for r in initial])
            for i, b in enumerate(self.actor_buffer):
                b.obs[0] = obs[:, i]
            cb = self.critic_buffer
            cb.share_obs[0] = state
            forced, largest_residual = 0, 0.
            for t in range(self.length):
                actions, log_probs = [], []
                for i, b in enumerate(self.actor_buffer):
                    action, log_prob = self.actor[i].get_actions(b.obs[t])
                    actions.append(_t2n(action)); log_probs.append(_t2n(log_prob))
                values = self.critic.get_values(cb.share_obs[t])
                results = self.parallel_envs.step(np.stack(actions, axis=1))
                self._log_collected_steps(list(enumerate(results)), ids, t)
                transitions = [r['transition'] for r in results]
                done = np.array([r['done'] for r in results])
                if not np.all(done == (t == self.length-1)):
                    raise RuntimeError('Unexpected early termination or incomplete parallel episode')
                obs = np.stack([r['obs'] for r in results])
                state = np.stack([r['state'] for r in results])
                controls = np.stack([r['controls'] for r in transitions])
                effective_actions = np.stack([r['actions'] for r in transitions])
                next_masks = (~done).astype(np.float32)[:, None]
                for i, b in enumerate(self.actor_buffer):
                    # Even a fixed physical release has a command-dependent correction cost.
                    b.insert(obs[:, i], effective_actions[:, i:i+1], log_probs[i], next_masks,
                             np.ones((self.n_envs, 1), dtype=np.float32))
                    b.active_masks[t] = 1.
                rewards = np.asarray([critic_reward_vector(row, self.critic_reward_layout)
                                      for row in transitions], dtype=np.float32)
                cb.insert(state, _t2n(values), rewards, next_masks, np.ones_like(next_masks),
                          truncated=np.asarray([r['truncated'] for r in results])[:, None])
                forced += int((controls == 0).sum())
                largest_residual = max(largest_residual,
                    max(float(np.abs(r['residual']).max()) for r in transitions))
        except Exception as exc:
            ramp_conflicts = conflicts_from_exception(exc)
            self._log_ramp_conflicts(ramp_conflicts, 'training',
                window_start_year=years[0], episode_step=t+1,
                policy_update=self.update_count+1)
            self._log_collected_steps(getattr(exc, 'successful_step_results', []), ids, t)
            for record in getattr(exc, 'episode_records', []):
                self.hard_failed_episodes += 1
                record.update(failed_episodes_so_far=self.hard_failed_episodes,
                    hard_constraint_failure_rate_so_far=self.hard_failed_episodes/self.episode_attempts)
                self._annotate_learning_rewards(record)
                self._log_record(record)
            self._log_record(dict(record_type='training_sampling_aborted', seed=self.seed,
                attempted_window_starts=years, cause=str(exc),
                ramp_conflict_count=len(ramp_conflicts),
                ramp_conflicts=ramp_conflicts,
                completed_training_coverage=self.training_coverage_summary(),
                coverage_scope='successfully collected full batches only; this failed batch is excluded'))
            self.close()
            raise
        metrics = []
        self.collected_training_steps += self.length*self.n_envs
        for lane, result in enumerate(results):
            record = result['episode_record']
            self.completed_episodes += 1
            record.update(parallel_env_index=lane, parallel_envs=self.n_envs,
                episodes_per_update=self.n_envs, collecting_for_update=self.update_count+1,
                policy_updates_completed=self.update_count, training_steps=self.collected_training_steps,
                ppo_epochs_max=self.algo_args['algo']['ppo_epoch'])
            self._annotate_learning_rewards(record)
            self.episode_history.append(record)
            self._log_record(record)
            metrics.append(result['reward_metrics'])
        self.sampled_window_starts.extend(years)
        self.last_reward_metrics = {
            key: (self.algo_args['algo']['gamma'] if key == 'gamma' else
                  float(np.mean([m[key] for m in metrics]))) for key in metrics[0]}
        self.last_rollout = dict(window_start_year=years[0], episode_days=self.length,
            episode_energy_TWh=float(np.mean([r['episode_record']['actual_generation_TWh'] for r in results])),
            episode_mean_daily_energy_MWh=float(np.mean([
                r['episode_record']['actual_generation_MWh'] for r in results])/self.length),
            completed_episodes=self.completed_episodes, batch_episodes=self.n_envs,
            batch_total_days=self.length*self.n_envs, batch_unique_window_count=len(set(years)),
            forced_fraction=forced/(self.length*self.n_envs*5), max_balance_residual_m3=largest_residual)
        next_value = _t2n(self.critic.get_values(cb.share_obs[-1]).detach())
        cb.compute_returns(next_value, self.value_normalizer)
        predictions = cb.value_preds[:-1]
        if self.value_normalizer is not None:
            predictions = self.value_normalizer.denormalize(predictions)
        targets = cb.returns[:-1]
        self.last_rollout.update(gae_target_mean=float(targets.mean()),
            value_prediction_mean=float(predictions.mean()),
            gae_target_rmse=float(np.sqrt(np.mean((targets-predictions)**2))),
            gae_target_explained_variance=float(1.-np.var(targets-predictions)/max(float(np.var(targets)),1e-8)))
        self.last_rollout.update(
            gae_target_mean_by_reservoir=targets.mean(axis=(0, 1)).tolist(),
            value_prediction_mean_by_reservoir=predictions.mean(axis=(0, 1)).tolist(),
            gae_target_rmse_by_reservoir=np.sqrt(
                np.mean((targets-predictions)**2, axis=(0, 1))).tolist())

    def run(self, episodes, log_interval=1):
        episodes = positive_integer(episodes, 'episodes')
        log_interval = positive_integer(log_interval, 'log_interval')
        if episodes % self.n_envs:
            raise ValueError('Total episodes must be divisible by parallel_envs; no dropped or padded lanes')
        if (self.completed_episodes or self.update_count or self.episode_attempts or
                self.training_sampler.batches_consumed):
            raise RuntimeError('This runner has already collected episodes; model resume is not implemented')
        if self.training_sampler.episodes != episodes:
            self.training_sampler = self._make_training_sampler(episodes)
        updates = episodes//self.n_envs
        self._console_total_updates = updates
        print('seed={} phase=training-start episodes=0/{} updates=0/{}'.format(
            self.seed, episodes, updates), flush=True)
        try:
            self._log_record(dict(self.training_sampler.metadata(), record_type='training_sampling_plan'))
            if self.episode_log is not None:
                from reservoir_rl.envs.cascade_reservoir.checkpoint import model_parameter_hash
                actor_counts = [sum(p.numel() for p in agent.actor.parameters() if p.requires_grad)
                                for agent in self.actor]
                critic_count = sum(p.numel() for p in self.critic.critic.parameters() if p.requires_grad)
                self._log_record(dict(record_type='initial_policy', seed=self.seed, update=0,
                    actor_trainable_parameters=actor_counts, critic_trainable_parameters=critic_count,
                    total_trainable_parameters=sum(actor_counts)+critic_count,
                    actor_sha256=[model_parameter_hash(actor.actor) for actor in self.actor],
                    critic_sha256=model_parameter_hash(self.critic.critic)))
            self.periodic_evaluation()
            self._save_round_actor()
            for k in range(1, updates+1):
                self.collect_batch(self.n_envs)
                self.prep_training()
                actor_info, critic_info = self.train()
                self.update_count += 1
                self.training_steps += self.length*self.n_envs
                row = dict(seed=self.seed, update=self.update_count, training_steps=self.training_steps,
                    elapsed_seconds=time.monotonic()-self.started, **self.last_rollout, **self.last_reward_metrics)
                for i, info in enumerate(actor_info):
                    row.update({'actor{}_{}'.format(i,name):float(value) for name,value in info.items()})
                row.update({'critic_'+name:float(value) for name,value in critic_info.items()})
                if not all(np.isfinite(np.asarray(value)).all() for value in row.values()):
                    raise FloatingPointError('Non-finite training diagnostics')
                self.training_history.append(row)
                optimization_keys = ('optimizer_steps','ratio_samples','ppo_epochs_completed','update_position',
                                     'prefix_factor_min','prefix_factor_max','factor_min','factor_max')
                self._log_record(dict(record_type='training_update', seed=self.seed, update=self.update_count,
                    learning_reward_source=self.learning_reward_source,
                    value_normalization=self.value_normalization,
                    learning_diagnostics=dict(zip(IDS, self.learning_diagnostics)),
                    episode=self.completed_episodes, training_steps=self.training_steps,
                    window_start_years=self.batch_window_starts, source_years_by_episode=self.batch_source_years,
                    episode_lengths=self.batch_episode_lengths, episode_horizon_days=self.length,
                    parallel_envs=self.n_envs, ppo_epochs_max=self.algo_args['algo']['ppo_epoch'],
                    actor_optimization_scope=self.actor_optimization_scope,
                    action_violation_rate=self.last_reward_metrics['action_violation_rate'],
                    discounted_system_return_mean=self.last_reward_metrics['episode_system_reward'],
                    discounted_mean_mixed_return=float(np.mean([record['learning_rewards']['episode_mixed_rewards']
                        for record in self.episode_history[-self.n_envs:]])),
                    episode_reward_mean_basis='discounted legacy team reward',
                    actor_optimization=[{key:float(info[key]) for key in optimization_keys if key in info}
                        for info in actor_info], episode_reward_mean=self.last_reward_metrics['episode_reward'],
                    episode_generation_TWh_mean=self.last_rollout['episode_energy_TWh'],
                    training_sampling_coverage=self.training_coverage_summary()))
                if k % log_interval == 0 or k == updates:
                    print('seed={} phase=training update={}/{} episodes={}/{} steps={} {} generation={:.3f} TWh elapsed={:.0f}s'.format(
                        self.seed,k,updates,self.completed_episodes,episodes,self.training_steps,
                        self._labeled_progress_return(),
                        self.last_rollout['episode_energy_TWh'],time.monotonic()-self.started),flush=True)
                self.periodic_evaluation()
                self._save_round_actor()
                if self.checkpoint_dir is not None and (k == updates or
                        (self.checkpoint_interval and k % self.checkpoint_interval == 0)):
                    from reservoir_rl.envs.cascade_reservoir.checkpoint import save_checkpoint
                    self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
                    checkpoint = save_checkpoint(self,
                        self.checkpoint_dir / ('update_{:06d}.pt'.format(self.update_count)))
                    self.checkpoint_history.append(checkpoint)
                    self._log_record(dict(checkpoint, record_type='policy_checkpoint'))
            print('seed={} phase=training-complete episodes={}/{} updates={}/{}'.format(
                self.seed, self.completed_episodes, episodes, self.update_count, updates), flush=True)
            return dict(seed=self.seed, updates_completed=self.update_count, **self.evaluation_policy_metadata())
        finally:
            self.close()

    @torch.no_grad()
    def _save_round_actor(self):
        if self.algo_args['experiment'].get('save_round_actors', False):
            from reservoir_rl.envs.cascade_reservoir.checkpoint import save_round_actor
            record = save_round_actor(self)
            self._log_record(dict(record, record_type='round_actor_checkpoint'))

    def periodic_evaluation(self):
        """Measure this policy on the fixed evaluation sequence without collection."""
        if (self.periodic_evaluation_history and
                self.periodic_evaluation_history[-1]['evaluation_round'] == self.update_count):
            raise RuntimeError('This policy update has already been evaluated')
        record = evaluate_periodic_policy(self.actor, self.data, self.physical_config,
            seed=self.seed, evaluation_round=self.update_count, training_steps=self.training_steps,
            window=self.periodic_window, gamma=self.algo_args['algo']['gamma'],
            correction_diagnostics=self.correction_diagnostics,
            step_log=self.step_log if self.physical_config.get('action_constraint_mode') == 'two_stage' else None)
        for window in record.get('windows', []):
            if window.get('status') == 'failed':
                self._log_ramp_conflicts(
                    window.get('failure', {}).get('conflicts', []),
                    'training_evaluation', policy_update=self.update_count,
                    episode_step=window.get('failure', {}).get('episode_step'))
        self._annotate_learning_rewards(record)
        self.periodic_evaluation_history.append(record)
        self._log_record(record)
        total = getattr(self, '_console_total_updates', self.update_count)
        rates = []
        for label, metric in (('ecological_violation', 'ecological_flow_violation_rate'),
                              ('guaranteed_output_violation', 'guaranteed_output_violation_rate'),
                              ('navigation_flow_violation', 'navigation_flow_violation_rate'),
                              ('action_correction_violation', 'action_violation_rate')):
            rate = record[metric]
            rates.append(label+'='+('unavailable' if rate is None else format(rate, '.2%')))
        print('seed={} phase=evaluation update={}/{} windows={}/{} {} {}'.format(
            self.seed, self.update_count, total,
            record.get('completed_window_count', record.get('successful_window_count', 0)),
            record['window_count'], self._labeled_progress_return(record),
            ' '.join(rates)), flush=True)
        return record

    def evaluation_policy_metadata(self):
        if self.update_count < 1:
            raise RuntimeError('No trained final policy is available')
        return dict(policy_source='final_training_update', policy_episode=self.completed_episodes,
                    learning_reward_source=self.learning_reward_source,
                    policy_training_steps=self.training_steps, policy_update=self.update_count,
                    value_normalization_update=self._normalization_schedule())

    def final_evaluation(self, *, transition_observer=None):
        metadata = self.evaluation_policy_metadata()
        years = list(self.data.evaluation_years)
        modes = [actor.actor.training for actor in self.actor]
        from reservoir_rl.envs.cascade_reservoir.daily_change_diagnostics import DailyChangeRecorder
        daily_recorder = DailyChangeRecorder(self.seed)
        self.final_evaluation_daily_series = None

        def capture(transition):
            daily_recorder.capture(transition)
            if transition_observer is not None:
                transition_observer(transition)

        print('seed={} phase=held-out-evaluation status=running'.format(self.seed), flush=True)
        try:
            with torch.random.fork_rng(devices=[]):
                row = evaluate_policy(self.actor,self.data,self.physical_config,seed=self.seed,
                    episode=self.completed_episodes,training_steps=self.training_steps,diagnostics=True,
                    gamma=self.algo_args['algo']['gamma'],source_years=years,episode_days=self.length,
                    step_log=self.step_log,transition_observer=capture)
        except InfeasibleCascade as exc:
            progress = getattr(exc, 'evaluation_progress', {})
            ramp_conflicts = conflicts_from_exception(exc)
            self._log_ramp_conflicts(ramp_conflicts, 'final_evaluation',
                episode_step=progress.get('episode_step', 1),
                policy_update=self.update_count)
            self._log_record(self._annotate_learning_rewards(dict(record_type='final_evaluation_sequence', phase='evaluation',
                seed=self.seed, episode=self.completed_episodes, training_steps=self.training_steps,
                evaluation_source_years=years, episode_horizon_days=self.length,
                status='failed', gamma=self.algo_args['algo']['gamma'],
                **episode_constraint_status(completed=False, physical_feasible=False,
                    service_shortfalls=None),
                failure=dict(error_type=type(exc).__name__, reason=str(exc),
                    date=progress.get('date', str(years[0])+'-01-01'),
                    episode_step=progress.get('episode_step', 1),
                    completed_steps=progress.get('completed_steps', 0),
                    conflicts=ramp_conflicts),
                partial_metrics=progress.get('partial_metrics', {}),
                episode_reward=None, energy_MWh=None, energy_TWh=None, **metadata)))
            raise  # Preserve the existing final-evaluation stop-on-failure behavior.
        finally:
            for actor,mode in zip(self.actor,modes):
                actor.actor.train(mode)
        row.update(record_type='final_evaluation_sequence',**metadata,
                   source_year_labels=[label for year,label in zip(years,self.data.evaluation_labels)
                                       if year in row['source_years']])
        self.final_evaluation_daily_series = (daily_recorder.finish(expected_steps=self.length)
            if daily_recorder.dates else None)
        self._annotate_learning_rewards(row)
        self._log_record(row)
        print('seed={} phase=held-out-evaluation status=completed {}'.format(
            self.seed, self._labeled_progress_return(row)), flush=True)
        return [row]
