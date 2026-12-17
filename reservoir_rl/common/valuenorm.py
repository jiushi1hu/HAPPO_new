"""ValueNorm."""
import numpy as np
import torch
import torch.nn as nn

VALUE_NORMALIZATION_MODES = ('shared', 'none', 'per_reservoir', 'native')
VALUE_NORMALIZATION_SCHEDULES = {
    'shared': 'shared_mean_std_with_epoch_end_rebase',
    'none': 'disabled',
    'per_reservoir': 'per_reservoir_mean_std_with_epoch_end_rebase',
    'native': 'native_shared_std_only_before_epoch_minibatches',
}


def value_normalization_mode(settings):
    mode = settings.get('value_normalization', 'shared' if settings.get('use_valuenorm', True) else 'none')
    if mode not in VALUE_NORMALIZATION_MODES:
        raise ValueError('value_normalization must be shared, per_reservoir, native, or none')
    return mode


class ValueNorm(nn.Module):
    """Normalize a vector of observations - across the first norm_axes dimensions"""

    def __init__(
        self,
        input_shape,
        norm_axes=1,
        beta=0.99999,
        per_element_update=False,
        epsilon=1e-5,
        device=torch.device("cpu"),
    ):
        super(ValueNorm, self).__init__()

        self.input_shape = input_shape
        self.norm_axes = norm_axes
        self.epsilon = epsilon
        self.beta = beta
        self.per_element_update = per_element_update
        self.tpdv = dict(dtype=torch.float32, device=device)

        self.running_mean = nn.Parameter(
            torch.zeros(input_shape), requires_grad=False
        ).to(**self.tpdv)
        self.running_mean_sq = nn.Parameter(
            torch.zeros(input_shape), requires_grad=False
        ).to(**self.tpdv)
        self.debiasing_term = nn.Parameter(torch.tensor(0.0), requires_grad=False).to(
            **self.tpdv
        )

    def running_mean_var(self):
        """Get running mean and variance."""
        debiased_mean = self.running_mean / self.debiasing_term.clamp(min=self.epsilon)
        debiased_mean_sq = self.running_mean_sq / self.debiasing_term.clamp(
            min=self.epsilon
        )
        debiased_var = (debiased_mean_sq - debiased_mean**2).clamp(min=1e-2)
        return debiased_mean, debiased_var

    @torch.no_grad()
    def update(self, input_vector):
        if isinstance(input_vector, np.ndarray):
            input_vector = torch.from_numpy(input_vector)
        input_vector = input_vector.to(**self.tpdv)

        batch_mean = input_vector.mean(dim=tuple(range(self.norm_axes)))
        batch_sq_mean = (input_vector**2).mean(dim=tuple(range(self.norm_axes)))

        if self.per_element_update:
            batch_size = np.prod(input_vector.size()[: self.norm_axes])
            weight = self.beta**batch_size
        else:
            weight = self.beta

        self.running_mean.mul_(weight).add_(batch_mean * (1.0 - weight))
        self.running_mean_sq.mul_(weight).add_(batch_sq_mean * (1.0 - weight))
        self.debiasing_term.mul_(weight).add_(1.0 * (1.0 - weight))

    def normalize(self, input_vector):
        if isinstance(input_vector, np.ndarray):
            input_vector = torch.from_numpy(input_vector)
        input_vector = input_vector.to(**self.tpdv)

        mean, var = self.running_mean_var()
        out = (input_vector - mean[(None,) * self.norm_axes]) / torch.sqrt(var)[
            (None,) * self.norm_axes
        ]

        return out

    def denormalize(self, input_vector):
        """Transform normalized data back into original distribution"""
        if isinstance(input_vector, np.ndarray):
            input_vector = torch.from_numpy(input_vector)
        input_vector = input_vector.to(**self.tpdv)

        mean, var = self.running_mean_var()
        out = (
            input_vector * torch.sqrt(var)[(None,) * self.norm_axes]
            + mean[(None,) * self.norm_axes]
        )

        out = out.cpu().numpy()

        return out


class DIEngineValueScale(nn.Module):
    """Inference view of HAPPO's return statistics."""

    def __init__(self, channels=None):
        super().__init__()
        self.register_buffer('std', torch.ones(() if channels is None else (channels,)))
        self.register_buffer('mean', torch.zeros_like(self.std))

    def denormalize(self, values):
        scale = self.std.item() if self.std.ndim == 0 else self.std.detach().cpu().numpy()
        mean = self.mean.item() if self.mean.ndim == 0 else self.mean.detach().cpu().numpy()
        return torch.as_tensor(values).detach().cpu().numpy() * scale + mean


class CriticValueStatistics:
    """Update one shared statistic or one statistic per critic after PPO."""

    def __init__(self, stats):
        self.stats = stats

    def for_agent(self, agent):
        return self.stats[0] if len(self.stats) == 1 else self.stats[agent]

    @staticmethod
    @torch.no_grad()
    def _update_and_rebase(stats, targets, critics, optimizer):
        old_mean, old_std = float(stats.mean), float(stats.std)
        stats.update(targets)
        # PPO used the old scale for all minibatches and the clipping reference.
        # Preserve decoded predictions for every head that uses these statistics.
        new_std = float(stats.std)
        ratio = old_std / new_std
        shift = (old_mean - float(stats.mean)) / new_std
        for critic in critics:
            head = critic.v_out
            head.weight.mul_(ratio)
            head.bias.mul_(ratio).add_(shift)
            if ratio == 1.:
                continue
            # For the same reward-unit squared error, dL/d(head) scales by
            # ratio and dL/d(trunk) by ratio squared. Transport the gradient
            # averages accordingly. The additive bias shift has no Jacobian effect.
            for param in critic.parameters():
                state = optimizer.state.get(param)
                if not state:
                    continue
                gradient_scale = ratio if param is head.weight or param is head.bias else ratio**2
                state['exp_avg'].mul_(gradient_scale)
                state['exp_avg_sq'].mul_(gradient_scale**2)
                if 'max_exp_avg_sq' in state:
                    state['max_exp_avg_sq'].mul_(gradient_scale**2)

    def finish_epoch(self, agent, targets, critics, optimizer):
        affected = critics if len(self.stats) == 1 else (critics[agent],)
        self._update_and_rebase(self.for_agent(agent), targets, affected, optimizer)

    def finish_rollout(self, targets, critics, optimizer):
        """Count each frozen reward-unit target once, after all PPO epochs."""
        if len(self.stats) == 1:
            self._update_and_rebase(self.stats[0], targets.reshape(-1), critics, optimizer)
        else:
            for i, stats in enumerate(self.stats):
                self._update_and_rebase(stats, targets[:, i], (critics[i],), optimizer)
