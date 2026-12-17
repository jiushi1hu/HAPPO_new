"""Reservoir network interfaces for collection and evaluation."""

import torch
from reservoir_rl.models.policy_models.stochastic_policy import StochasticPolicy
from reservoir_rl.models.value_function_models.v_net import build_critic


class RolloutActor:
    def __init__(self, args, obs_space, act_space, device):
        self.args = args
        self.actor = StochasticPolicy(args, obs_space, act_space, device)

    def get_actions(
        self, obs, available_actions=None, deterministic=False
    ):
        """Compute actions for the given inputs.
        Args:
            obs: (np.ndarray) local agent inputs to the actor.
            available_actions: (np.ndarray) denotes which actions are available to agent
                                 (if None, all actions available)
            deterministic: (bool) whether the action should be mode of distribution or should be sampled.
        """
        actions, action_log_probs = self.actor(
            obs, available_actions, deterministic
        )
        return actions, action_log_probs

    def evaluate_actions(
        self,
        obs,
        action,
        available_actions=None,
        active_masks=None,
        return_entropy_per_sample=False,
    ):
        """Get action logprobs, entropy, and distributions for actor update.
        Args:
            obs: (np.ndarray / torch.Tensor) local agent inputs to the actor.
            action: (np.ndarray / torch.Tensor) actions whose log probabilities and entropy to compute.
            available_actions: (np.ndarray / torch.Tensor) denotes which actions are available to agent
                                    (if None, all actions available)
            active_masks: (np.ndarray / torch.Tensor) denotes whether an agent is active or dead.
            return_entropy_per_sample: return an unreduced entropy vector so
                the caller can apply active masks before the full-row mean.
        """

        (
            action_log_probs,
            dist_entropy,
            action_distribution,
        ) = self.actor.evaluate_actions(
            obs, action, available_actions, active_masks,
            return_entropy_per_sample=return_entropy_per_sample,
        )
        return action_log_probs, dist_entropy, action_distribution

    def act(
        self, obs, available_actions=None, deterministic=False
    ):
        """Compute actions using the given inputs.
        Args:
            obs: (np.ndarray) local agent inputs to the actor.
            available_actions: (np.ndarray) denotes which actions are available to agent
                                    (if None, all actions available)
            deterministic: (bool) whether the action should be mode of distribution or should be sampled.
        """
        actions, _ = self.actor(
            obs, available_actions, deterministic
        )
        return actions

    def prep_training(self):
        """Prepare for training."""
        self.actor.train()

    def prep_rollout(self):
        """Prepare for rollout."""
        self.actor.eval()
    @torch.no_grad()
    def rollout_distribution(self, actor_buffer):
        """Evaluate all old-rollout states, keeping the original action masks."""
        available = actor_buffer.available_actions
        _, _, distribution = self.evaluate_actions(
            actor_buffer.obs[:-1].reshape(-1, *actor_buffer.obs.shape[2:]),
            actor_buffer.actions.reshape(-1, actor_buffer.actions.shape[-1]),
            None if available is None else available[:-1].reshape(-1, available.shape[-1]),
            return_entropy_per_sample=True,
        )
        return torch.distributions.Categorical(logits=distribution.logits.detach().clone())



class RolloutCritics:
    def __init__(self, args, obs_space, device):
        self.critic = build_critic(args, obs_space, device)

    def get_values(self, obs):
        return self.critic(obs)
