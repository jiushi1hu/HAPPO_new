"""Versioned, provenance-checked inference checkpoints and deterministic replay.

These files intentionally contain no optimizer or sampler state and cannot resume
training. Only load trusted local checkpoints, particularly on older PyTorch
versions which do not support the restricted ``weights_only`` loader.
"""
import copy
import csv
import hashlib
import inspect
import json
from pathlib import Path

import numpy as np
import torch

from reservoir_rl.common.advantages import (
    NORMALIZATION_LABELS, SYSTEM_NORMALIZATION_LABELS, SYSTEM_BY_RESERVOIR,
    advantage_mode, critic_reward_vector, learning_objective)
from reservoir_rl.common.replay_provenance import validate_replay_sources
from reservoir_rl.common.valuenorm import DIEngineValueScale, ValueNorm, value_normalization_mode
from reservoir_rl.envs.cascade_reservoir.training_metrics import constraint_record, CONSTRAINT_FIELDS
from reservoir_rl.envs.cascade_reservoir.data_loader import CascadeData, IDS
from reservoir_rl.envs.cascade_reservoir.episodes import episode_environment, positive_integer
from reservoir_rl.envs.cascade_reservoir.storage_accounting import storage_change_summary
from reservoir_rl.envs.cascade_reservoir.evaluation import (
    DailyLimitMetrics, _attach_evaluation_progress, episode_constraint_status)
from reservoir_rl.envs.cascade_reservoir.reservoir_physics import InfeasibleCascade
from reservoir_rl.envs.cascade_reservoir.reward import (
    EpisodeRewardMetrics, reward_metadata, validate_discount_factor)
from reservoir_rl.envs.cascade_reservoir.trajectory_diagnostics import (
    ECOLOGICAL_ACTION_DIAGNOSTIC_FIELDS, ecological_action_diagnostics)
from reservoir_rl.models.policy_models.stochastic_policy import StochasticPolicy
from reservoir_rl.models.value_function_models.v_net import build_critic



ROOT = Path(__file__).resolve().parents[3]
CHECKPOINT_FORMAT = 'cascade_reservoir_inference'
CHECKPOINT_VERSION = 10
REPLAY_TRACE_FIELDS = (
    'phase', 'seed', 'policy_update', 'episode_step', 'date', 'reservoir',
    'policy_action_index', 'command_action_index', 'effective_action_index',
    'command_delta_bins', 'release_delta_m3s', 'storage_change_m3',
    'cumulative_ecological_deficit_m3',
    'action_overridden', 'controllable', 'normalized_action', 'mapping_fraction',
    'mapping_min_m3s', 'mapping_max_m3s', 'target_release_m3s', 'realized_action',
    'correction_magnitude', 'correction_penalty', 'action_violation',
    'policy_action_probability', 'command_probability', 'command_log_probability', 'entropy',
    'probability_source', 'action_selection', *ECOLOGICAL_ACTION_DIAGNOSTIC_FIELDS,
    'storage_start_m3', 'storage_end_m3', 'level_start_m', 'level_end_m',
    'external_inflow_m3s', 'inflow_m3s', 'release_m3s', 'turbine_flow_m3s', 'spill_m3s',
    'spill_volume_m3', 'net_head_m', 'power_MW', 'energy_MWh',
    'release_lower_m3s', 'release_upper_m3s', 'storage_lower_m3', 'storage_upper_m3',
    'next_state_level_lower_m', 'next_state_level_upper_m', 'balance_residual_m3',
    'local_generation_reward', 'local_reward_penalty', 'local_reward', 'global_reward',
    'mixed_reward', 'system_reward', 'legacy_team_reward',
    'navigation_flow_shortfall_m3s', 'navigation_flow_deficit_m3',
    'guaranteed_output_shortfall_mw', 'guaranteed_output_deficit_mwh',
    'ecological_flow_shortfall_m3s', 'ecological_flow_deficit_m3',
    'critic_reward_layout', 'value_channel', 'value_basis', 'learning_reward',
    'value', 'next_value', 'td_residual', 'realized_learning_reward_to_go',
    'replay_gae_target', 'replay_gae_advantage',
    'realized_system_reward_to_go', 'realized_mixed_reward_to_go',
    'legacy_team_value', 'realized_legacy_team_reward_to_go',
)


def _plain(value):
    """Store metadata as JSON-compatible primitives, never application objects."""
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, np.ndarray):
        return _plain(value.tolist())
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    raise ValueError('Unsupported checkpoint metadata: '+type(value).__name__)


def _digest(value):
    return hashlib.sha256(json.dumps(_plain(value), sort_keys=True, separators=(',', ':'),
                                    allow_nan=False).encode('utf-8')).hexdigest()


def _file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _source_hashes():
    # Include configs as well as their effective overrides. Tests and output
    # artifacts are deliberately outside the implementation provenance boundary.
    paths = list((ROOT/'reservoir_rl').rglob('*.py')) + list((ROOT/'examples').glob('*.py'))
    paths += list((ROOT/'reservoir_rl/configs').rglob('*.yaml')) + [ROOT/'setup.py']
    return {str(p.relative_to(ROOT)): _file_hash(p) for p in sorted(paths)}


def _state_copy(module):
    result = {name: value.detach().cpu().clone() for name, value in module.state_dict().items()}
    _state_hash(result)
    return result


def model_parameter_hash(module):
    return _state_hash(module.state_dict())


def _state_hash(state):
    if not isinstance(state, dict) or not state:
        raise ValueError('Checkpoint model state must be a nonempty tensor mapping')
    digest = hashlib.sha256()
    for name, value in sorted(state.items()):
        if not isinstance(name, str) or not isinstance(value, torch.Tensor):
            raise ValueError('Checkpoint model state must contain named tensors')
        if not torch.isfinite(value).all():
            raise ValueError('Non-finite checkpoint tensor: '+name)
        value = value.detach().cpu().contiguous()
        digest.update(name.encode('utf-8'))
        digest.update(str(value.dtype).encode('ascii'))
        digest.update(str(tuple(value.shape)).encode('ascii'))
        digest.update(value.numpy().tobytes())
    return digest.hexdigest()


def _critic_layout(metadata):
    """Validate the mixed-return heads, including historical labeled HAPPO layouts."""
    if metadata.get('algorithm_name') != 'happo':
        raise ValueError('Checkpoint requires an explicitly labeled HAPPO policy')
    dimension = metadata['critic_output_dim']
    if isinstance(dimension, (bool, np.bool_)) or not isinstance(dimension, (int, np.integer)):
        raise ValueError('Checkpoint critic output dimension must be an integer')
    explicit = 'critic_reward_layout' in metadata or 'actor_value_channels' in metadata
    if not explicit:
        if dimension != len(IDS)+1:
            raise ValueError('Unversioned HAPPO critic layouts require six outputs')
        return 'mixed_by_reservoir_then_legacy_team', tuple(range(len(IDS))), int(dimension)
    layout = metadata.get('critic_reward_layout')
    channels = metadata.get('actor_value_channels')
    if (not isinstance(channels, (list, tuple)) or len(channels) != len(IDS) or
            any(isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer))
                for value in channels)):
        raise ValueError('Checkpoint actor value channels must identify five integer heads')
    if layout in ('system_reward', 'system_value_mixed_actor_rewards'):
        expected_dimension = 1
    elif layout in ('mixed_by_reservoir', SYSTEM_BY_RESERVOIR):
        expected_dimension = len(IDS)
    elif layout == 'mixed_by_reservoir_then_legacy_team':
        expected_dimension = len(IDS)+1
    else:
        raise ValueError('Unsupported checkpoint critic reward layout')
    expected_channels = (0,)*len(IDS) if expected_dimension == 1 else tuple(range(len(IDS)))
    if dimension != expected_dimension or tuple(channels) != expected_channels:
        raise ValueError('Checkpoint critic reward layout, dimensions and actor channels disagree')
    return layout, expected_channels, expected_dimension


def _save_exclusive(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    created = False
    try:
        with path.open('xb') as stream:
            created = True
            torch.save(payload, stream)
    except FileExistsError:
        raise
    except BaseException:
        # Only remove this invocation's incomplete, exclusively-created output.
        if created:
            path.unlink()
        raise


def save_round_actor(runner):
    """Save the five independent actors evaluated at this round."""
    path = runner.checkpoint_dir / 'actors' / f'round_{runner.update_count:06d}.pt'
    actors = [_state_copy(agent.actor) for agent in runner.actor]
    metadata = dict(format='cascade_happo_round_actors_v3', observation=runner.envs[0].observation_metadata(),
                    seed=int(runner.seed),
                    policy_update=int(runner.update_count), training_steps=int(runner.training_steps),
                    learning_reward_source=runner.learning_reward_source,
                    run_id=runner.run_id, action_bins=runner.action_bins,
                    model=_plain(runner.algo_args['model']), reservoir_ids=list(IDS))
    _save_exclusive(path, dict(metadata, actors=actors))
    return dict(path=str(path.resolve()), sha256=_file_hash(path), **metadata)


def save_checkpoint(runner, path):
    """Exclusively save the completed policy, without changing runner or RNG state."""
    path = Path(path)
    if path.exists():
        raise FileExistsError('Checkpoint already exists: '+str(path))
    if runner.update_count < 1:
        raise ValueError('A checkpoint requires a completed policy update')
    if len(runner.actor) != len(IDS):
        raise ValueError('Checkpoint requires five actors')
    layout_metadata = dict(algorithm_name=runner.algorithm_name,
        critic_output_dim=runner.critic_output_dim, critic_reward_layout=runner.critic_reward_layout,
        actor_value_channels=list(runner.actor_value_channels))
    _critic_layout(layout_metadata)
    if len({id(agent.actor) for agent in runner.actor}) != len(IDS):
        raise ValueError('HAPPO requires five independent actor networks')
    actor_states = [_state_copy(agent.actor) for agent in runner.actor]
    critic_state = _state_copy(runner.critic.critic)
    normalizer_state = (None if runner.value_normalizer is None else
                        _state_copy(runner.value_normalizer))
    data_hashes = dict(runner.data.hashes)
    if any(_file_hash(runner.data.root/name) != expected for name, expected in data_hashes.items()):
        raise ValueError('Source dataset changed after it was loaded')
    settings = _plain(dict(physical=runner.physical_config, algorithm=runner.algo_args))
    metadata = _plain(dict(seed=runner.seed, policy_update=runner.update_count, policy_stage='post_update',
        policy_episode=runner.completed_episodes, training_steps=runner.training_steps,
        episode_horizon_days=runner.length, action_bins=runner.action_bins,
        reservoir_ids=list(IDS), **layout_metadata, **reward_metadata(runner.data, runner.physical_config),
        observation=runner.envs[0].observation_metadata(), settings=settings,
        settings_sha256=_digest(settings), data_root=runner.data.root,
        data_hashes=data_hashes, source_hashes=_source_hashes(),
        training_years=list(runner.data.training_years),
        validation_years=list(runner.data.validation_years),
        evaluation_years=list(runner.data.evaluation_years),
        evaluation_labels=list(runner.data.evaluation_labels),
        model_hashes=dict(actors=[_state_hash(s) for s in actor_states],
            critic=_state_hash(critic_state),
            value_normalizer=None if normalizer_state is None else _state_hash(normalizer_state)),
        purpose='deterministic evaluation replay; training resume is not implemented',
        torch_version=str(torch.__version__), numpy_version=str(np.__version__)))
    metadata['actor_parameter_sharing'] = False
    metadata['learning_reward_source'] = runner.learning_reward_source
    metadata['value_normalization'] = runner.value_normalization
    source = runner.objective['advantage_source']
    if source == 'individual_mixed':
        source = 'per_reservoir_mixed'
    estimator = 'gae' if runner.algo_args['algo'].get('use_gae', True) else 'discounted_return'
    metadata['actor_advantage_estimator'] = f'{source}_{estimator}'
    payload = dict(format=CHECKPOINT_FORMAT, version=CHECKPOINT_VERSION,
        metadata=metadata, metadata_sha256=_digest(metadata), actors=actor_states,
        critic=critic_state, value_normalizer=normalizer_state)
    _save_exclusive(path, payload)
    return dict(path=str(path.resolve()), sha256=_file_hash(path),
        format=CHECKPOINT_FORMAT, version=CHECKPOINT_VERSION,
        policy_update=int(runner.update_count), policy_stage='post_update',
        policy_episode=int(runner.completed_episodes),
        learning_reward_source=runner.learning_reward_source,
        training_steps=int(runner.training_steps), episode_horizon_days=int(runner.length),
        action_bins=int(runner.action_bins), source_hashes=metadata['source_hashes'],
        data_hashes=data_hashes, settings_sha256=metadata['settings_sha256'])


class _FrozenActor:
    def __init__(self, args, observation_space, action_space, state):
        self.args = copy.deepcopy(args)
        self.actor = StochasticPolicy(args, observation_space, action_space)
        self.actor.load_state_dict(state, strict=True)
        self.actor.requires_grad_(False).eval()

    def prep_rollout(self):
        self.actor.eval()

    def act(self, obs, available_actions=None, deterministic=True):
        return self.actor(obs, available_actions, deterministic)[0]

    def evaluate_actions(self, obs, action, available_actions=None, active_masks=None,
                         return_entropy_per_sample=False):
        return self.actor.evaluate_actions(obs, action, available_actions, active_masks,
                                          return_entropy_per_sample=return_entropy_per_sample)


def load_checkpoint(path, data_root=None):
    """Validate source/data/settings and reconstruct frozen CPU inference models.

    No runner, environment worker, optimizer, sampler, or training resume state is
    constructed. A relocated data directory is accepted only for matching bytes.
    """
    kwargs = dict(map_location='cpu')
    if 'weights_only' in inspect.signature(torch.load).parameters:
        kwargs['weights_only'] = True
    payload = torch.load(Path(path), **kwargs)
    if not isinstance(payload, dict) or payload.get('format') != CHECKPOINT_FORMAT:
        raise ValueError('Unsupported cascade inference checkpoint format/version')
    if payload.get('version') == 8:
        raise ValueError('Version 8 used the earlier critic and observation implementations; replay with its original revision')
    if payload.get('version') == 7:
        raise ValueError('Version 7 used hidden LayerNorm; replay with the original HAPPO revision')
    if payload.get('version') == 6:
        raise ValueError('Version 6 used the guaranteed-output observation layout; replay with its original revision')
    if payload.get('version') == 9:
        raise ValueError('Version 9 uses earlier action coordinates; replay with its original source revision')
    if payload.get('version') == 5:
        raise ValueError('Version 5 includes February 29; replay with its original calendar revision')
    if payload.get('version') == 4:
        raise ValueError('Version 4 used physical-interval action mapping; replay with its original source')
    if payload.get('version') == 3:
        raise ValueError('Version 3 uses observations without guaranteed output; replay with its original revision')
    if payload.get('version') == 2:
        raise ValueError('Version 2 checkpoints require the source revision that created them '
                         'due to the observation layout change')
    if payload.get('version') != CHECKPOINT_VERSION:
        raise ValueError('Unsupported cascade inference checkpoint format/version')
    try:
        metadata = payload['metadata']
        if _digest(metadata) != payload['metadata_sha256']:
            raise ValueError('Checkpoint metadata hash mismatch')
        settings = metadata['settings']
        if _digest(settings) != metadata['settings_sha256']:
            raise ValueError('Checkpoint effective settings hash mismatch')
        validate_replay_sources(metadata['source_hashes'], _source_hashes())
        if metadata['reservoir_ids'] != list(IDS):
            raise ValueError('Checkpoint reservoir IDs disagree with the five-reservoir cascade')
        _, _, critic_output_dim = _critic_layout(metadata)
        shared_actor = metadata.get('actor_parameter_sharing', False)
        if not isinstance(shared_actor, bool):
            raise ValueError('Checkpoint actor parameter sharing must be a boolean')
        args = settings['algorithm']
        layout = metadata.get('critic_reward_layout')
        if layout in ('system_reward', 'mixed_by_reservoir', 'system_value_mixed_actor_rewards', SYSTEM_BY_RESERVOIR):
            if (('critic_mode' in args['algo'] or layout == SYSTEM_BY_RESERVOIR) and
                    learning_objective(args['algo'])['critic_reward_layout'] != layout):
                raise ValueError('Checkpoint critic layout disagrees with saved learning settings')
            if metadata.get('learning_reward_source', args['algo'].get('learning_reward_source', 'individual_mixed')) != args['algo'].get('learning_reward_source', 'individual_mixed'):
                raise ValueError('Checkpoint learning reward source disagrees with saved settings')
            source = 'common_system' if layout == 'system_reward' else 'per_reservoir_mixed'
            if layout == SYSTEM_BY_RESERVOIR:
                source = 'per_reservoir_system'
            if layout == 'system_value_mixed_actor_rewards':
                source = 'shared_v_per_a'
            estimator = 'gae' if args['algo'].get('use_gae', True) else 'discounted_return'
            if metadata.get('actor_advantage_estimator') != f'{source}_{estimator}':
                raise ValueError('Checkpoint advantage estimator disagrees with critic layout')
        configured_sharing = args['algo'].get('share_param', False)
        if not isinstance(configured_sharing, bool) or configured_sharing != shared_actor:
            raise ValueError('Checkpoint actor-sharing architecture disagrees with its settings')
        if shared_actor or len(payload['actors']) != len(IDS):
            raise ValueError('Checkpoint requires five actor states')
        hashes = metadata['model_hashes']
        if (hashes['actors'] != [_state_hash(s) for s in payload['actors']] or
                hashes['critic'] != _state_hash(payload['critic']) or
                hashes['value_normalizer'] != (None if payload['value_normalizer'] is None else
                                               _state_hash(payload['value_normalizer']))):
            raise ValueError('Checkpoint model state hash mismatch')
        days = positive_integer(metadata['episode_horizon_days'], 'saved episode horizon')
        norm_mode = value_normalization_mode(args['train'])
        if (args['train']['episode_length'] != days or
                args['model']['action_bins'] != metadata['action_bins'] or
                (norm_mode != 'none') != (payload['value_normalizer'] is not None) or
                metadata.get('value_normalization', norm_mode) != norm_mode):
            raise ValueError('Checkpoint model/horizon settings are inconsistent')
        validate_discount_factor(args['algo']['gamma'])
        root = Path(metadata['data_root'] if data_root is None else data_root).resolve()
        for name, expected in metadata['data_hashes'].items():
            if Path(name).name != name or _file_hash(root/name) != expected:
                raise ValueError('Checkpoint dataset hash mismatch: '+name)
        data = CascadeData(root, settings['physical'], args['experiment'])
        env = episode_environment(data, settings['physical'],
            [data.training_years[0]], 1, metadata['action_bins'])
        if (data.hashes != metadata['data_hashes'] or
                list(data.training_years) != metadata['training_years'] or
                list(data.validation_years) != metadata.get('validation_years') or
                list(data.evaluation_years) != metadata['evaluation_years'] or
                list(data.evaluation_labels) != metadata['evaluation_labels']):
            raise ValueError('Checkpoint dataset/split provenance mismatch')
        saved_observation = dict(metadata['observation'])
        saved_observation.setdefault('observation_normalization', 'original')
        if env.observation_metadata() != saved_observation:
            raise ValueError('Checkpoint observation layout mismatch')
        network_args = {**args['model'], **args['algo'], 'critic_output_dim': critic_output_dim}
        # Initializers consume RNG, so reconstruction must restore its caller's
        # state even on a malformed model state/load failure.
        with torch.random.fork_rng(devices=[]):
            actors = [_FrozenActor(network_args, env.observation_space[i], env.action_space[i], state)
                      for i, state in enumerate(payload['actors'])]
            critic = build_critic(network_args, env.share_observation_space[0])
            critic.load_state_dict(payload['critic'], strict=True)
            critic.requires_grad_(False).eval()
            normalizer = None
            if payload['value_normalizer'] is not None:
                normalizer = (DIEngineValueScale(critic_output_dim if norm_mode == 'per_reservoir' else None)
                              if args['experiment'].get('training_backend') == 'di_engine'
                              else ValueNorm(critic_output_dim))
                normalizer_state = payload['value_normalizer']
                if isinstance(normalizer, DIEngineValueScale) and 'mean' not in normalizer_state:
                    # Older DI-engine checkpoints used uncentered values.
                    normalizer_state = dict(normalizer_state, mean=torch.zeros_like(normalizer.mean))
                normalizer.load_state_dict(normalizer_state, strict=True)
                if norm_mode == 'native' and (
                        normalizer.mean.item() != 0. or
                        not torch.isfinite(normalizer.std).item() or normalizer.std.item() <= 0.):
                    raise ValueError('Native ValueNorm checkpoint requires a positive finite scale and zero decode offset')
                normalizer.requires_grad_(False).eval()
    except (KeyError, TypeError, RuntimeError) as exc:
        raise ValueError('Malformed cascade inference checkpoint: '+str(exc)) from exc
    return FrozenCascadePolicy(metadata, data, actors, critic, normalizer)


class ReplayTraceWriter:
    """Write full-precision, five-row-per-day replay measurements to an open CSV."""
    fields = REPLAY_TRACE_FIELDS

    def __init__(self, stream, *, two_stage=False):
        if two_stage:
            self.fields = self.fields + tuple(key for key in CONSTRAINT_FIELDS if key not in self.fields)
        self.stream = stream
        self.writer = csv.DictWriter(stream, fieldnames=self.fields, lineterminator='\n')
        self.writer.writeheader()
        stream.flush()

    def write(self, record):
        if set(record) != set(self.fields):
            raise ValueError('Replay trace rows must contain exactly REPLAY_TRACE_FIELDS')
        for name, value in record.items():
            if isinstance(value, (float, np.floating)) and not np.isfinite(value):
                raise ValueError('Non-finite replay trace field: '+name)
        self.writer.writerow(record)

    def flush(self):
        self.stream.flush()


class FrozenCascadePolicy:
    """A saved policy reacting to current state, with optional isolated commands."""
    def __init__(self, metadata, data, actors, critic, value_normalizer):
        self.metadata = copy.deepcopy(metadata)
        self.data, self.actors, self.critic = data, actors, critic
        self.actor = actors
        self.value_normalizer = value_normalizer
        self.physical_config = copy.deepcopy(metadata['settings']['physical'])
        self.episode_days = metadata['episode_horizon_days']
        self.action_bins = metadata['action_bins']
        self.gamma = metadata['settings']['algorithm']['algo']['gamma']
        self.gae_lambda = validate_discount_factor(metadata['settings']['algorithm']['algo']['gae_lambda'])
        self.critic_reward_layout, self.actor_value_channels, self.critic_output_dim = _critic_layout(metadata)

    def _values(self, state):
        values = self.critic(state[None]).cpu().numpy()
        if self.value_normalizer is not None:
            values = self.value_normalizer.denormalize(values)
        # Preserve the network's float32 predictions, then promote diagnostic
        # arithmetic so vector GAE and the serialized scalar TD rows agree.
        # NumPy otherwise multiplies float32 arrays by gamma in float32 while
        # the corresponding scalar expression is promoted to float64.
        return values[0].astype(np.float64, copy=True)

    @torch.no_grad()
    def replay(self, source_years, episode_days=None, writer=None, action_overrides=None):
        days = self.episode_days if episode_days is None else positive_integer(episode_days, 'episode_days')
        if days != self.episode_days:
            raise ValueError('Replay horizon must equal the saved episode horizon')
        years = list(source_years)
        if (not years or any(isinstance(y, (bool, np.bool_)) or not isinstance(y, (int, np.integer))
                             for y in years) or len(set(years)) != len(years)):
            raise ValueError('Replay source years must be nonempty unique integer years')
        years = [int(y) for y in years]
        if set(years).issubset(self.data.training_years):
            phase = 'training_evaluation'
        elif set(years).issubset(self.data.validation_years):
            phase = 'validation'
        elif set(years).issubset(self.data.evaluation_years):
            phase = 'evaluation'
        else:
            raise ValueError('Replay cannot mix training and evaluation years or use unknown years')
        overrides = {} if action_overrides is None else dict(action_overrides)
        for key, index in overrides.items():
            if (not isinstance(key, tuple) or len(key) != 2 or
                    isinstance(key[0], (bool, np.bool_)) or not isinstance(key[0], (int, np.integer)) or
                    not 1 <= key[0] <= days or key[1] not in IDS or
                    isinstance(index, (bool, np.bool_)) or not isinstance(index, (int, np.integer)) or
                    not 0 <= index < self.action_bins):
                raise ValueError('Overrides require (one-based step, reservoir ID): valid discrete index')
        training_cutoff = phase == 'training_evaluation' and self.physical_config.get('partial_episode_bootstrap', False)
        env = episode_environment(self.data, self.physical_config, years, days, self.action_bins,
                                  training_cutoff=training_cutoff)
        initial = env.storage.copy()
        limits, metrics = DailyLimitMetrics(env), EpisodeRewardMetrics(self.gamma)
        rows, rewards, value_history, next_value_history = [], [], [], []
        mixed_rewards, team_rewards, legacy_rewards = [], [], []
        energy, spill, residual = 0., 0., 0.
        scalar_system = self.critic_reward_layout == 'system_reward'
        system_actor = scalar_system or self.critic_reward_layout == SYSTEM_BY_RESERVOIR
        shared_v_per_a = self.critic_reward_layout == 'system_value_mixed_actor_rewards'
        legacy_value = self.critic_reward_layout == 'mixed_by_reservoir_then_legacy_team'
        cumulative_deficit = np.zeros(len(IDS))
        energy_by, spill_by = np.zeros(5), np.zeros(5)
        for step in range(1, days+1):
            observations, values = env.actor_observations(), self._values(env.state())
            policy_actions, commands, distributions = [], [], []
            for i, actor in enumerate(self.actors):
                _, _, distribution = actor.evaluate_actions(
                    observations[i:i+1], np.zeros((1, 1), dtype=np.int64))
                action = int(distribution.mode().item())
                policy_actions.append(action)
                commands.append(int(overrides.get((step, IDS[i]), action)))
                distributions.append(distribution)
            try:
                env.step(np.asarray(commands))
            except InfeasibleCascade as exc:
                _attach_evaluation_progress(exc, env, metrics, energy)
                raise
            transition = env.last_transition
            next_values = (np.zeros(self.critic_output_dim) if step == days and not training_cutoff
                           else self._values(env.state()))
            metrics.update(transition)
            limits.update()
            energy += float(transition['energy'].sum())
            spill += float(transition['spill'].sum()*env.physics.dt)
            energy_by += transition['energy']
            spill_by += transition['spill']*env.physics.dt
            residual = max(residual, float(np.abs(transition['residual']).max()))
            if legacy_value:
                rewards.append(np.r_[transition['mixed_rewards'], transition['reward']])
            else:
                rewards.append(np.array(critic_reward_vector(transition, self.critic_reward_layout), copy=True))
            value_history.append(values)
            next_value_history.append(next_values)
            mixed_rewards.append(np.asarray(transition['mixed_rewards']).copy())
            team_rewards.append(float(transition['system_reward']))
            legacy_rewards.append(float(transition['reward']))
            for i, name in enumerate(IDS):
                channel = self.actor_value_channels[i]
                learning_reward = rewards[-1][i if shared_v_per_a else channel]
                td = float(learning_reward+self.gamma*next_values[channel]-values[channel])
                distribution = distributions[i]
                shortfalls = transition.get('service_shortfalls')
                integrals = transition.get('service_shortfall_integrals')
                row = dict(phase=phase, seed=self.metadata['seed'], policy_update=self.metadata['policy_update'],
                    episode_step=step, date=transition['date'], reservoir=name,
                    policy_action_index=policy_actions[i], command_action_index=commands[i],
                    effective_action_index=int(transition['actions'][i]),
                    action_overridden=int((step, name) in overrides), controllable=int(transition['controls'][i]),
                    normalized_action=float(transition['normalized_actions'][i]),
                    mapping_fraction=float(transition['normalized_actions'][i]),
                    mapping_min_m3s=float(transition['mapping_min'][i]),
                    mapping_max_m3s=float(transition['mapping_max'][i]),
                    target_release_m3s=float(transition['target_release'][i]),
                    realized_action=float(transition['realized_action'][i]),
                    correction_magnitude=float(transition['correction_magnitude'][i]),
                    correction_penalty=float(transition['correction_penalty'][i]),
                    action_violation=int(transition['action_violation'][i]),
                    policy_action_probability=float(distribution.probs[0, policy_actions[i]]),
                    command_probability=float(distribution.probs[0, commands[i]]),
                    command_log_probability=float(distribution.log_probs(torch.tensor([[commands[i]]])).item()),
                    entropy=float(distribution.entropy().item()),
                    probability_source='checkpoint_post_update', action_selection='argmax',
                    local_generation_reward=float(transition['local_generation_rewards'][i]),
                    local_reward_penalty=float(transition['local_reward_penalties'][i]),
                    local_reward=float(transition['local_rewards'][i]), global_reward=float(transition['global_reward']),
                    mixed_reward=float(transition['mixed_rewards'][i]), system_reward=float(transition['system_reward']),
                    legacy_team_reward=float(transition['reward']),
                    critic_reward_layout=self.critic_reward_layout, value_channel=channel,
                    value_basis='system_return' if system_actor or shared_v_per_a else 'own_mixed_reward',
                    learning_reward=float(learning_reward), value=float(values[channel]),
                    next_value=float(next_values[channel]), td_residual=td,
                    realized_learning_reward_to_go=0., replay_gae_target=0., replay_gae_advantage=0.,
                    realized_system_reward_to_go=0.,
                    legacy_team_value=float(values[-1]) if legacy_value else None,
                    realized_mixed_reward_to_go=0.,
                    realized_legacy_team_reward_to_go=0.,
                    navigation_flow_shortfall_m3s=float(shortfalls['navigation_flow'][i]),
                    navigation_flow_deficit_m3=float(integrals['navigation_flow'][i]),
                    guaranteed_output_shortfall_mw=float(shortfalls['guaranteed_output'][i]),
                    guaranteed_output_deficit_mwh=float(integrals['guaranteed_output'][i]),
                    ecological_flow_shortfall_m3s=None if shortfalls is None else float(shortfalls['ecological_flow'][i]),
                    ecological_flow_deficit_m3=None if integrals is None else float(integrals['ecological_flow'][i]))
                if 'service_intervals_m3s' in transition:
                    row.update(constraint_record(transition, i))
                requirements = env.operation_reward.requirements
                row.update(ecological_action_diagnostics(distribution.probs[0].detach().cpu().numpy(),
                    transition['low'][i], transition['high'][i],
                    None if requirements is None else requirements.ecological_flow_m3s[i],
                        mapping_min=transition['mapping_min'][i], mapping_max=transition['mapping_max'][i],
                        service_intervals=(transition['service_intervals_m3s'][i]
                                           if 'service_intervals_m3s' in transition else None),
                    forced_release=transition['release'][i] if not transition['controls'][i] else None))
                for field, source in (
                    ('storage_start_m3', 'storage_start'), ('storage_end_m3', 'storage_end'),
                    ('level_start_m', 'levels_start'), ('level_end_m', 'levels_end'),
                    ('external_inflow_m3s', 'external'), ('inflow_m3s', 'inflow'), ('release_m3s', 'release'),
                    ('turbine_flow_m3s', 'turbine'), ('spill_m3s', 'spill'), ('net_head_m', 'net_head_m'),
                    ('power_MW', 'power'), ('energy_MWh', 'energy'), ('release_lower_m3s', 'low'),
                    ('release_upper_m3s', 'high'), ('storage_lower_m3', 'storage_lower_m3'),
                    ('storage_upper_m3', 'storage_upper_m3'), ('next_state_level_lower_m', 'next_state_level_lower_m'),
                    ('next_state_level_upper_m', 'next_state_level_upper_m'), ('balance_residual_m3', 'residual')):
                    row[field] = float(transition[source][i])
                row['spill_volume_m3'] = float(transition['spill'][i]*env.physics.dt)
                previous = rows[-len(IDS)] if step > 1 else None
                row['command_delta_bins'] = commands[i] - previous['command_action_index'] if previous else None
                row['release_delta_m3s'] = row['release_m3s'] - previous['release_m3s'] if previous else None
                row['storage_change_m3'] = row['storage_end_m3'] - initial[i]
                deficit = row['ecological_flow_deficit_m3']
                if deficit is not None:
                    cumulative_deficit[i] += deficit
                row['cumulative_ecological_deficit_m3'] = cumulative_deficit[i] if deficit is not None else None
                rows.append(row)
        remaining = np.zeros_like(rewards[0])
        remaining_mixed, remaining_team, remaining_legacy = np.zeros(len(IDS)), 0., 0.
        replay_gae = np.zeros_like(rewards[0])
        for t in reversed(range(days)):
            remaining = rewards[t]+self.gamma*remaining
            remaining_mixed = mixed_rewards[t]+self.gamma*remaining_mixed
            remaining_team = team_rewards[t]+self.gamma*remaining_team
            remaining_legacy = legacy_rewards[t]+self.gamma*remaining_legacy
            delta = rewards[t]+self.gamma*next_value_history[t]-value_history[t]
            replay_gae = delta+self.gamma*self.gae_lambda*replay_gae
            for i in range(5):
                row, channel = rows[5*t+i], self.actor_value_channels[i]
                signal = i if shared_v_per_a else channel
                row['realized_learning_reward_to_go'] = float(remaining[signal])
                row['replay_gae_advantage'] = float(replay_gae[signal])
                row['replay_gae_target'] = float(replay_gae[signal]+value_history[t][channel])
                row['realized_system_reward_to_go'] = float(remaining_team)
                row['realized_mixed_reward_to_go'] = float(remaining_mixed[i])
                row['realized_legacy_team_reward_to_go'] = float(remaining_legacy)
        feasible = limits.finish()
        if writer is not None:
            for row in rows:
                writer.write(row)
            if hasattr(writer, 'flush'):
                writer.flush()
        used_years = list(dict.fromkeys(d.year for d in env.data.dates))
        totals = metrics.summary(detailed=True)
        totals.update(reward_metadata(self.data, self.physical_config))
        totals.update(episode_constraint_status(completed=True, physical_feasible=True,
            service_shortfalls=totals['service_shortfalls']))
        totals['mixed_reward_definition'] = totals['actor_reward_definition']
        if system_actor:
            totals['actor_reward_definition'] = totals['system_reward_definition']
        totals['learning_reward_source'] = 'system' if system_actor else 'individual_mixed'
        totals['value_normalization'] = value_normalization_mode(self.metadata['settings']['algorithm']['train'])
        totals['advantage_source'] = ('shared_v_per_a' if shared_v_per_a else
                                      'common_system' if scalar_system else
                                      'per_reservoir_system' if system_actor else 'individual_mixed')
        labels = SYSTEM_NORMALIZATION_LABELS if scalar_system else NORMALIZATION_LABELS
        totals['advantage_normalization'] = labels[
            advantage_mode(self.metadata['settings']['algorithm']['algo'])]
        return dict(status='ok', phase=phase, seed=self.metadata['seed'],
            policy_update=self.metadata['policy_update'], policy_episode=self.metadata['policy_episode'],
            training_steps=self.metadata['training_steps'], source_years=used_years,
            episode_horizon_days=days, completed_steps=days, final_truncated=training_cutoff,
            critic_reward_layout=self.critic_reward_layout, critic_output_dim=self.critic_output_dim,
            actor_value_channels=list(self.actor_value_channels),
            actor_advantage_channels=(list(range(len(IDS))) if shared_v_per_a else list(self.actor_value_channels)),
            start_date=env.data.dates[0].isoformat(), end_date=env.data.dates[-1].isoformat(),
            energy_MWh=energy, energy_TWh=energy/1e6, spill_volume_m3=spill,
            energy_by_reservoir_TWh=(energy_by/1e6).tolist(),
            spill_by_reservoir_billion_m3=(spill_by/1e9).tolist(),
            **storage_change_summary(initial, env.storage),
            max_balance_residual_m3=residual,
            **{key:value for key,value in feasible.items() if key not in totals}, **env.observation_metadata(),
            **env.observation_clipping_log(), **totals,
            reward_penalties=dict(env.reward_settings),
            action_overrides=[dict(episode_step=int(step), reservoir=name, action_index=int(index))
                              for (step, name), index in sorted(overrides.items())],
            trace_rows=len(rows), value_interpretation='saved frozen critic in reward units; '
                'value_basis and value_channel identify the critic target; learning_reward feeds actor TD; '
                'replay_gae_target is the actor trace plus its baseline; '
                'mixed/system/legacy Monte Carlo accounting is independent of critic heads; '
                'replay GAE uses this evaluation trajectory and does not reconstruct training advantages')
