"""Native DI-engine discrete HAPPO on trajectories from the cascade collector."""
from importlib.metadata import PackageNotFoundError, version
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from reservoir_rl.common.valuenorm import (
    CriticValueStatistics, DIEngineValueScale, VALUE_NORMALIZATION_SCHEDULES, value_normalization_mode)
from reservoir_rl.runners.collector import ReservoirCollector


DI_ENGINE_VERSION = '0.5.3'
GAE_UPDATE_MODES = ('recompute', 'fixed_rollout')


def gae_update_mode(settings):
    mode = settings.get('gae_update_mode', 'recompute')
    if mode not in GAE_UPDATE_MODES:
        raise ValueError('gae_update_mode must be recompute or fixed_rollout')
    return mode


def normalization_schedule(mode, gae_mode):
    schedule = VALUE_NORMALIZATION_SCHEDULES[mode]
    if mode == 'native':
        if gae_mode != 'recompute':
            raise ValueError('Native DI-engine ValueNorm requires --gae-update-mode recompute')
    elif mode != 'none':
        schedule = schedule.replace('epoch_end', 'rollout_end' if gae_mode == 'fixed_rollout' else 'epoch_end')
        schedule += '_and_adam_transport'
    return schedule


def native_policy_class():
    try:
        installed = version('DI-engine')
    except PackageNotFoundError as exc:
        raise RuntimeError("Install the project with pip install -e .") from exc
    if installed != DI_ENGINE_VERSION:
        raise RuntimeError(f'DI-engine {DI_ENGINE_VERSION} required, found {installed}')
    from ding.policy.happo import HAPPOPolicy
    return HAPPOPolicy


class ReservoirModel(nn.Module):
    """Expose the collector's actual modules to HAPPOPolicy's HAVAC interface."""

    def __init__(self, actors, critics, value_statistics=None):
        super().__init__()
        self.value_statistics = value_statistics
        self.agent_models = nn.ModuleList()
        for actor, critic in zip(actors, critics):
            agent = nn.Module()
            agent.actor = actor.actor
            agent.critic = critic
            self.agent_models.append(agent)
        self.agent_num = len(self.agent_models)

    def forward(self, agent_id, inputs, mode):
        obs = inputs['obs']
        agent = self.agent_models[agent_id]
        result = {}
        if mode in ('compute_actor', 'compute_actor_critic'):
            features = agent.actor.base(obs['agent_state'])
            result['logit'] = agent.actor.act.action_out(features).logits
        if mode in ('compute_critic', 'compute_actor_critic'):
            value = agent.critic(obs['global_state']).squeeze(-1)
            if mode == 'compute_critic' and self.value_statistics is not None:
                stats = self.value_statistics.for_agent(agent_id)
                value = value * float(stats.std) + float(stats.mean)
            result['value'] = value
        return result


def lane_rows(values):
    """Flatten (time, environment, ...) with complete time series adjacent."""
    return torch.as_tensor(values).transpose(0, 1).flatten(0, 1)


def ratio_statistics(factor):
    values = factor.detach().reshape(-1).double().cpu().numpy()
    maximum = float(values.max())
    scaled = values / maximum if maximum > 0 else values
    squared = float(np.square(scaled).sum())
    return dict(min=float(values.min()), max=maximum, mean=float(values.mean()),
                p99=float(np.quantile(values, .99)),
                max_lane_major_index=int(values.argmax()),
                ess=float(scaled.sum()**2 / squared) if squared > 0 else 0.)


class DIEngineReservoirRunner(ReservoirCollector):
    actor_optimization_scope = 'one entry per sequentially updated reservoir parameter group'

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.algo_args['experiment']['training_backend'] = 'di_engine'
        if (self.critic_output_dim != 5 or self.action_bins != 100 or
                self.algo_args['model']['action_distribution'] != 'categorical' or
                self.algo_args['algo']['advantage_normalization'] != 'none' or
                not self.algo_args['algo']['use_gae'] or
                self.algo_args['train']['use_linear_lr_decay']):
            raise ValueError('Unsupported native reservoir HAPPO configuration')
        policy_class = native_policy_class()
        cfg = policy_class.default_config()
        algo, network = self.algo_args['algo'], self.algo_args['model']
        train = self.algo_args['train']
        self.value_normalization = value_normalization_mode(train)
        self.gae_update_mode = algo['gae_update_mode'] = gae_update_mode(algo)
        self._normalization_schedule()
        native_value_norm = self.value_normalization == 'native'
        train['value_normalization'] = self.value_normalization
        train['use_valuenorm'] = self.value_normalization != 'none'
        self.value_statistics = None
        self.value_normalizer = None
        if native_value_norm:
            self.value_normalizer = DIEngineValueScale()
        elif train['use_valuenorm']:
            from ding.utils import RunningMeanStd

            channels = self.num_agents if self.value_normalization == 'per_reservoir' else None
            self.value_statistics = CriticValueStatistics(
                [RunningMeanStd(epsilon=1e-4) for _ in range(channels or 1)])
            self.value_normalizer = DIEngineValueScale(channels)
        model = ReservoirModel(self.actor, self.critic.critic, self.value_statistics)
        cfg.agent_num = model.agent_num
        cfg.action_space = 'discrete'
        cfg.recompute_adv = self.gae_update_mode == 'recompute'
        cfg.collect.discount_factor = algo['gamma']
        cfg.collect.gae_lambda = algo['gae_lambda']
        cfg.learn.update(dict(
            epoch_per_collect=algo['ppo_epoch'],
            batch_size=self.length*self.n_envs//algo['actor_num_mini_batch'],
            learning_rate=network['lr'], critic_learning_rate=network['critic_lr'],
            entropy_weight=algo['entropy_coef'], value_weight=algo['value_loss_coef'],
            clip_ratio=algo['clip_param'], grad_clip_value=algo['max_grad_norm'],
            grad_clip_type='clip_norm', adv_norm=False, value_norm=native_value_norm,
            ppo_param_init=True))  # Preserve the reservoir network initialization.
        self.native_policy = policy_class(cfg, model=model, enable_field=['learn'])
        self._sync_value_scale()

    def _normalization_schedule(self):
        return normalization_schedule(self.value_normalization, self.gae_update_mode)

    def _sync_value_scale(self):
        if self.value_normalizer is None:
            return
        if self.value_normalization == 'native':
            # The same native statistic decodes the learner and the next rollout.
            self.value_normalizer.std.fill_(float(self.native_policy._running_mean_std.std))
            return
        stats = self.value_statistics.stats
        for name in ('mean', 'std'):
            buffer = getattr(self.value_normalizer, name)
            buffer.copy_(buffer.new_tensor([float(getattr(s, name)) for s in stats]).reshape_as(buffer))

    @torch.no_grad()
    def _native_samples(self):
        cb = self.critic_buffer
        state = lane_rows(cb.share_obs[:-1])
        next_state = lane_rows(cb.share_obs[1:])
        obs = lane_rows(np.stack([buf.obs[:-1] for buf in self.actor_buffer], axis=2))
        actions = lane_rows(np.concatenate([buf.actions for buf in self.actor_buffer], axis=-1)).long()
        # No updates since sampling: recover the full behavior logits for DI-engine.
        logits = torch.stack([agent.rollout_distribution(buf).logits.reshape(
            self.length, self.n_envs, self.action_bins) for agent, buf in zip(self.actor, self.actor_buffer)], dim=2)
        logits = lane_rows(logits)
        saved_logp = lane_rows(np.concatenate([buf.action_log_probs for buf in self.actor_buffer], axis=-1))
        if not torch.allclose(logits.gather(-1, actions.unsqueeze(-1)).squeeze(-1), saved_logp,
                              rtol=1e-5, atol=1e-5):
            raise RuntimeError('Behavior logits disagree with collected command log probabilities')
        rewards = lane_rows(cb.rewards)
        terminal = lane_rows(1.-cb.bootstrap_masks[1:]).squeeze(-1)
        boundary = lane_rows(1.-cb.masks[1:]).squeeze(-1)
        samples = [dict(obs=dict(agent_state=obs[b], global_state=state[b].expand(self.num_agents, -1)),
                     next_obs=dict(agent_state=next_state[b, :self.num_agents*obs.shape[-1]].reshape_as(obs[b]),
                                   global_state=next_state[b].expand(self.num_agents, -1)),
                     action=actions[b], logit=logits[b], reward=rewards[b],
                     done=terminal[b], traj_flag=boundary[b])
                for b in range(len(rewards))]
        if self.gae_update_mode == 'fixed_rollout':
            from ding.rl_utils.gae import gae, gae_data

            values = cb.value_preds
            if self.value_normalizer is not None:
                values = self.value_normalizer.denormalize(values)
            old_values = lane_rows(values[:-1])
            next_values = lane_rows(values[1:]).clone()
            advantages = gae(gae_data(old_values, next_values, rewards, terminal[:, None], boundary[:, None]),
                             cb.gamma, cb.gae_lambda)
            for sample, value, advantage in zip(samples, old_values, advantages):
                sample.update(value=value, adv=advantage)
        return samples

    def train(self):
        import ding.policy.happo as native

        samples = self._native_samples()
        epochs = self.algo_args['algo']['ppo_epoch']
        measurements, prefixes = [], []
        split = native.split_data_generator
        critics = self.critic.critic
        optimizer = self.native_policy._critic_optimizer
        fixed = self.gae_update_mode == 'fixed_rollout'
        rollout_targets = []

        def observe_epoch(data, *args, **kwargs):
            agent, epoch = divmod(len(measurements), epochs)
            if epoch == 0:
                prefixes.append(data['factor'].detach())
            adv = data['adv'].detach().double()
            target = data['return'].detach().double()
            variance = target.var(unbiased=False).item()
            measurements.append((adv.mean().item(), adv.square().mean().item(),
                                 1. - (target - data['value']).var(unbiased=False).item() / variance
                                 if variance > 0. else None))
            if self.value_statistics is not None:
                # Native GAE passes reward-unit values and lambda returns here.
                # PPO uses the same centered coordinates for prediction, target,
                # and the old value used as its clipping reference.
                stats = self.value_statistics.for_agent(agent)
                mean, std = float(stats.mean), float(stats.std)
                targets = data['return'].detach().cpu().numpy()
                if fixed and epoch == 0:
                    rollout_targets.append(targets.copy())
                data = {
                    **data, 'value': (data['value'] - mean) / std,
                    'return': (data['return'] - mean) / std,
                }
            yield from split(data, *args, **kwargs)
            if self.value_statistics is not None and not fixed:
                self.value_statistics.finish_epoch(agent, targets, critics, optimizer)

        with patch.object(native, 'split_data_generator', observe_epoch):
            reports = self.native_policy.learn_mode.forward(samples)
        if len(measurements) != self.num_agents * epochs:
            raise RuntimeError('Unexpected native HAPPO agent/epoch schedule')
        if self.value_statistics is not None and fixed:
            self.value_statistics.finish_rollout(np.column_stack(rollout_targets), critics, optimizer)
        self._sync_value_scale()
        with torch.no_grad():
            # Native prefixes already include the preceding agents. Reconstruct
            # the final outgoing factor, which has no following actor to consume it.
            last = self.num_agents - 1
            logits = self.actor[last].rollout_distribution(self.actor_buffer[last]).logits
            new = torch.distributions.Categorical(logits=lane_rows(logits.reshape(
                self.length, self.n_envs, self.action_bins)))
            old = torch.distributions.Categorical(logits=torch.stack([s['logit'][last] for s in samples]))
            actions = torch.stack([s['action'][last] for s in samples])
            prefixes.append(prefixes[-1] * (new.log_prob(actions) - old.log_prob(actions)).exp().reshape(-1, 1))
        factors = [ratio_statistics(prefix) for prefix in prefixes]
        self.learning_diagnostics = []
        actors, value_losses = [], []
        for agent_id in range(self.num_agents):
            prefix = f'agent{agent_id}_'
            updates = [row for row in reports if prefix+'policy_loss' in row]
            actors.append(dict(optimizer_steps=len(updates), update_position=agent_id+1,
                               ppo_epochs_completed=self.algo_args['algo']['ppo_epoch'],
                               policy_loss=np.mean([r[prefix+'policy_loss'] for r in updates]),
                               dist_entropy=np.mean([r[prefix+'entropy_loss'] for r in updates])))
            value_losses.extend(row[prefix+'value_loss'] for row in updates)
            gae_mean, gae_sq, variance = zip(*measurements[agent_id*epochs:(agent_id+1)*epochs])
            mean = float(np.mean(gae_mean))
            ev = [v for v in variance if v is not None]
            if self.value_normalization == 'native':
                stats = self.native_policy._running_mean_std
            else:
                stats = self.value_statistics.for_agent(agent_id) if self.value_statistics is not None else None
            self.learning_diagnostics.append(dict(
                critic_loss=float(np.mean([r[prefix+'value_loss'] for r in updates])),
                explained_variance=float(np.mean(ev)) if ev else None,
                gae_mean=mean, gae_std=float(np.sqrt(max(0., np.mean(gae_sq)-mean**2))),
                approximate_kl=float(np.mean([r[prefix+'approx_kl'] for r in updates])),
                clip_fraction=float(np.mean([r[prefix+'clipfrac'] for r in updates])),
                entropy=float(actors[-1]['dist_entropy']),
                value_norm=(dict(mean=float(stats.mean), std=float(stats.std), count=float(stats._count))
                            if stats is not None else None),
                ratio_samples=len(samples), incoming_prefix_ratio=factors[agent_id],
                outgoing_prefix_ratio=factors[agent_id+1]))
        return actors, dict(value_loss=np.mean(value_losses))
