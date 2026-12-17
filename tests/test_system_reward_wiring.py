"""Verify the Eq. (19) learning signal through the actual DI-engine update."""
import itertools
import unittest
from unittest.mock import patch

import numpy as np
import torch

from examples.train_cascade import ROOT, load_configuration
from reservoir_rl.envs.cascade_reservoir.data_loader import CascadeData
from reservoir_rl.runners.di_engine_runner import DIEngineReservoirRunner, lane_rows


class SystemRewardWiringTest(unittest.TestCase):
    def test_common_signal_under_both_gae_modes_and_all_value_scales(self):
        self.assertEqual(load_configuration()[0]['algo']['learning_reward_source'], 'individual_mixed')
        for gae_mode, value_mode in itertools.product(('recompute', 'fixed_rollout'),
                                                      ('none', 'shared', 'per_reservoir')):
            with self.subTest(gae_mode=gae_mode, value_mode=value_mode):
                self._check_update(gae_mode, value_mode)

    def _check_update(self, gae_mode, value_mode):
        import ding.policy.happo as native

        config, physical = load_configuration()
        config['experiment']['episodes'] = 2
        config['train'].update(episode_length=6, n_rollout_threads=2, value_normalization=value_mode)
        config['algo'].update(learning_reward_source='system', gae_update_mode=gae_mode,
                              ppo_epoch=2, actor_num_mini_batch=2, critic_num_mini_batch=2)
        data = CascadeData(ROOT/'data/cascade_reservoir_new7', physical, config['experiment'])
        runner = DIEngineReservoirRunner(data, physical, config, 1)
        try:
            self._check_rollout_and_loss(runner, native)
        finally:
            runner.close()

    def _check_rollout_and_loss(self, runner, native):
        with patch.object(runner, '_log_collected_steps') as collected:
            runner.collect_batch(2)
        days = [[row['transition'] for _, row in call.args[0]] for call in collected.call_args_list]
        eq19 = np.array([[.5*t['local_rewards'].sum() + .5*t['global_reward'] for t in day] for day in days])
        mixed = np.array([[t['mixed_rewards'] for t in day] for day in days])
        self.assertFalse(np.allclose(eq19, mixed.sum(-1)))
        self.assertFalse(np.allclose(eq19, mixed.mean(-1)))
        cb = runner.critic_buffer
        common = torch.tensor(eq19.T.reshape(-1), dtype=torch.float32)
        np.testing.assert_array_equal(cb.rewards, np.repeat(eq19.astype(np.float32)[..., None], 5, axis=-1))
        samples = runner._native_samples()
        self.assertEqual(samples[0]['obs']['agent_state'].shape, (5, 22))
        self.assertEqual(samples[0]['obs']['global_state'].shape, (5, 110))
        self.assertEqual(len({id(agent.actor) for agent in runner.actor}), 5)
        self.assertEqual(len({id(critic) for critic in runner.critic.critic}), 5)
        torch.testing.assert_close(torch.stack([s['reward'] for s in samples]), common[:, None].expand(-1, 5))
        commands = torch.stack([s['action'] for s in samples])
        behavior = torch.stack([s['logit'] for s in samples])
        done = torch.stack([s['done'] for s in samples])
        boundary = torch.stack([s['traj_flag'] for s in samples])
        values = cb.value_preds if runner.value_normalizer is None else runner.value_normalizer.denormalize(cb.value_preds)
        rollout_values, rollout_next = lane_rows(values[:-1]), lane_rows(values[1:])
        if runner.value_statistics is not None:
            raw_targets = [[] for _ in runner.value_statistics.stats]
        split, loss = native.split_data_generator, native.happo_error
        model = runner.native_policy._model
        visited, minibatches = [], []
        factor = torch.ones(len(samples))
        previous_agent = None

        @torch.no_grad()
        def expected_prefix(agent):
            nonlocal previous_agent, factor
            if previous_agent is not None and agent != previous_agent:
                prior = previous_agent
                logits = lane_rows(runner.actor[prior].rollout_distribution(runner.actor_buffer[prior])
                                   .logits.reshape(6, 2, 100))
                old = torch.distributions.Categorical(logits=behavior[:, prior]).log_prob(commands[:, prior])
                new = torch.distributions.Categorical(logits=logits).log_prob(commands[:, prior])
                factor = factor * (new-old).exp()
            previous_agent = agent
            return factor

        def check_split(data, *args, **kwargs):
            agent, epoch = divmod(len(visited), 2)
            visited.append(agent)
            torch.testing.assert_close(data['reward'], common)
            torch.testing.assert_close(data['factor'].flatten(), expected_prefix(agent))
            with torch.no_grad():
                if runner.gae_update_mode == 'recompute':
                    value = model(agent, {'obs': data['obs']}, 'compute_critic')['value']
                    successor = model(agent, {'obs': data['next_obs']}, 'compute_critic')['value']
                else:
                    value, successor = rollout_values[:, agent], rollout_next[:, agent]
                delta = common + cb.gamma * successor * (1-done) - value
                advantage = delta.clone()
                for t in range(len(common)-2, -1, -1):
                    advantage[t] += cb.gamma * cb.gae_lambda * (1-boundary[t]) * advantage[t+1]
                target = value + advantage
                torch.testing.assert_close(target[done.bool()], common[done.bool()])
                torch.testing.assert_close(data['adv'], advantage)
                mean, std = 0., 1.
                if runner.value_statistics is not None:
                    stats = runner.value_statistics.for_agent(agent)
                    mean, std = float(stats.mean), float(stats.std)
                    if runner.gae_update_mode == 'recompute' or epoch == 0:
                        raw_targets[agent if len(raw_targets) == 5 else 0].extend(target.tolist())
                torch.testing.assert_close(data['value'], (value-mean)/std)
                torch.testing.assert_close(data['return'], (target-mean)/std)
            for batch in split(data, *args, **kwargs):
                minibatches.append(batch)
                yield batch

        def check_loss(data, *args, **kwargs):
            batch = minibatches[-1]
            for field, key in [('adv', 'adv'), ('return_', 'return'), ('value_old', 'value'), ('factor', 'factor'),
                               ('action', 'action'), ('logit_old', 'logit')]:
                torch.testing.assert_close(getattr(data, field), batch[key])
            return loss(data, *args, **kwargs)

        runner.prep_training()
        with patch.object(native, 'split_data_generator', check_split), patch.object(native, 'happo_error', check_loss):
            runner.train()
        self.assertEqual(visited, [i for i in range(5) for _ in range(2)])
        self.assertEqual(len(minibatches), 20)
        if runner.value_statistics is not None:
            for observed, stats in zip(raw_targets, runner.value_statistics.stats):
                values = np.asarray(observed, dtype=np.float64)
                count = len(values) + 1e-4  # RunningMeanStd starts with mean 0 and variance 1.
                mean = values.sum()/count
                variance = (np.dot(values, values) + 1e-4)/count - mean**2
                self.assertAlmostEqual(stats._count, count)
                np.testing.assert_allclose([stats.mean, stats.std], [mean, np.sqrt(variance+1e-8)], rtol=2e-6)
