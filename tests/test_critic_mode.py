import unittest
from types import SimpleNamespace

import numpy as np
from gym.spaces import Box, Discrete
from torch import nn

from examples.train_cascade import load_configuration
from reservoir_rl.common.advantages import learning_objective, rollout_advantages, shared_value_advantages
from reservoir_rl.envs.cascade_reservoir.cascade_reservoir_env import ACTOR_OBSERVATION_SIZE, CRITIC_STATE_SIZE
from reservoir_rl.models.policy_models.stochastic_policy import StochasticPolicy
from reservoir_rl.models.value_function_models.v_net import build_critic


class CriticModeTest(unittest.TestCase):
    def test_channel_mapping_and_active_normalization(self):
        self.assertEqual(learning_objective({})['advantage_source'], 'individual_mixed')
        self.assertEqual(learning_objective({})['actor_value_channels'], list(range(5)))
        self.assertEqual(learning_objective({'critic_mode': 'global'})['actor_value_channels'], [0]*5)
        settings = {'critic_mode': 'per_reservoir'}
        self.assertEqual(learning_objective(settings)['actor_value_channels'], list(range(5)))
        raw = np.arange(15, dtype=np.float32).reshape(3, 1, 5)
        buffers = [SimpleNamespace(active_masks=np.ones((4, 1, 1))) for _ in range(5)]
        buffers[0].active_masks[0] = 0
        buffers[1].active_masks[:] = 0
        normalized = rollout_advantages(raw, 'active_rows', buffers)
        np.testing.assert_allclose(normalized[:, 0, 0], [-3, -1, 1], atol=2e-5)
        np.testing.assert_array_equal(normalized[:, 0, 1], 0)
        all_rows = rollout_advantages(raw, 'all_rows', buffers)
        np.testing.assert_allclose(normalized[..., 2:], all_rows[..., 2:])
        np.testing.assert_array_equal(rollout_advantages(raw, 'none', buffers), raw)

    def test_default_networks(self):
        config, _ = load_configuration()
        args = {**config['model'], **config['algo']}
        self.assertEqual(args['critic_mode'], 'per_reservoir')
        self.assertFalse(args['share_param'])
        self.assertEqual(args['advantage_normalization'], 'none')
        self.assertTrue(config['train']['use_valuenorm'])
        self.assertFalse(args['use_feature_normalization'])
        args['critic_output_dim'] = 1 + max(learning_objective(args)['actor_value_channels'])
        self.assertEqual((ACTOR_OBSERVATION_SIZE, args['action_bins'], CRITIC_STATE_SIZE, args['critic_output_dim']),
                         (22, 100, 110, 5))
        actor = StochasticPolicy(args, Box(-np.inf, np.inf, (22,), dtype=np.float32), Discrete(100))
        critics = build_critic(args, Box(-np.inf, np.inf, (110,), dtype=np.float32))
        self.assertEqual(len(critics), 5)
        self.assertEqual(sum(p.numel() for p in critics.parameters()), 572485)
        self.assertEqual(next(m for m in actor.modules() if isinstance(m, nn.Linear)).in_features, 22)
        for network in critics:
            self.assertEqual(next(m for m in network.modules() if isinstance(m, nn.Linear)).in_features, 110)
        critic = critics[0]
        for model, widths, count in ((actor, [64, 128, 256, 256, 100], 134308),
                                     (critic, [64, 128, 256, 256, 1], 114497)):
            self.assertEqual([m.out_features for m in model.modules() if isinstance(m, nn.Linear)], widths)
            self.assertFalse(any(isinstance(m, nn.LayerNorm) for m in model.modules()))
            self.assertEqual(sum(p.numel() for p in model.parameters() if p.requires_grad), count)
        self.assertEqual(5 * sum(p.numel() for p in actor.parameters() if p.requires_grad)
                         + sum(p.numel() for p in critics.parameters() if p.requires_grad), 1_244_025)

    def test_shared_value_gae_keeps_lanes_and_rewards_separate(self):
        rewards = np.arange(20, dtype=np.float32).reshape(2, 2, 5)
        values = np.array([[1, 4], [2, 8], [3, 9]], dtype=np.float32)[..., None]
        masks = np.ones_like(values)
        masks[-1] = 0
        buffer = SimpleNamespace(rewards=np.zeros((2, 2, 1)), masks=masks, bootstrap_masks=masks,
                                 gamma=.5, gae_lambda=.8, use_gae=True, use_proper_time_limits=False)
        actual = shared_value_advantages(rewards, values, buffer)
        for lane in range(2):
            for reservoir in range(5):
                final = rewards[1, lane, reservoir]-values[1, lane, 0]
                first = rewards[0, lane, reservoir]+.5*values[1, lane, 0]-values[0, lane, 0]+.4*final
                np.testing.assert_allclose(actual[:, lane, reservoir], [first, final], atol=1e-6)
        with self.assertRaises(ValueError):
            shared_value_advantages(buffer.rewards, values, buffer)
