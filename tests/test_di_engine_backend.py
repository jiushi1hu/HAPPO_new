import csv
from datetime import date
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from examples.train_cascade import load_configuration
from reservoir_rl.envs.cascade_reservoir.checkpoint import ReplayTraceWriter, load_checkpoint, save_checkpoint
from reservoir_rl.envs.cascade_reservoir.batched_physics import batched_transition
from reservoir_rl.envs.cascade_reservoir.data_loader import CascadeData
from reservoir_rl.envs.cascade_reservoir.evaluation import evaluate_policy
from reservoir_rl.common.valuenorm import CriticValueStatistics
from reservoir_rl.runners.di_engine_runner import DIEngineReservoirRunner, lane_rows, ratio_statistics


class NativeCascadeTest(unittest.TestCase):
    def test_native_value_clipping_plateau_and_inward_gradient(self):
        from ding.rl_utils.happo import happo_value_data, happo_value_error

        # Identical value coordinates for prediction, epoch-start reference and target.
        # With std=20, the 0.2 normalized clip radius is four reward units.
        mean, std = 100., 20.
        old = (torch.tensor([140., 140., 140.], dtype=torch.float64) - mean) / std
        target = (torch.tensor([0., 0., 0.], dtype=torch.float64) - mean) / std
        new = ((torch.tensor([139., 135., 145.], dtype=torch.float64) - mean) / std).requires_grad_()
        loss = happo_value_error(happo_value_data(new, old, target, None), clip_ratio=.2)
        loss.backward()
        # Farther movement toward the target is flat beyond the radius. Movement
        # away from the target retains the ordinary squared-error gradient.
        torch.testing.assert_close(new.grad, torch.tensor([6.95, 0., 7.25], dtype=new.dtype) / 3)
        reanchored = new.detach().clone().requires_grad_()
        happo_value_error(happo_value_data(reanchored, new.detach(), target, None), clip_ratio=.2).backward()
        torch.testing.assert_close(reanchored.grad, (new.detach() - target) / 3)

    def test_reference_gae_stops_trace_but_bootstraps_truncation(self):
        from ding.rl_utils.gae import gae, gae_data

        value = torch.tensor([.5, 1., 2., 3.])
        successor = torch.tensor([1., 100., 3., 4.])
        rewards = torch.tensor([1., 2., 3., 4.])
        terminal = torch.tensor([0., 1., 0., 0.])
        boundary = torch.tensor([0., 1., 0., 1.])
        # The first lane terminates. The second ends at a time limit.
        expected = torch.tensor([1.4 + .72, 1., 3.7 + .72*4.6, 4.6])
        torch.testing.assert_close(gae(gae_data(value, successor, rewards, terminal, boundary), .9, .8), expected)

    def test_native_value_norm_uses_di_engine_statistics_and_checkpoint_scale(self):
        import ding.policy.happo as native
        from ding.utils import RunningMeanStd

        config, physical = load_configuration()
        config['experiment']['episodes'] = 4
        config['train'].update(episode_length=6, n_rollout_threads=2, value_normalization='native')
        config['algo'].update(ppo_epoch=2, actor_num_mini_batch=2)
        data = CascadeData(Path(__file__).resolve().parents[1]/'data/cascade_reservoir_new4',
                           physical, config['experiment'])
        runner = DIEngineReservoirRunner(data, physical, config, 1)
        self.addCleanup(runner.close)
        self.assertTrue(runner.native_policy._value_norm)
        self.assertIsNone(runner.value_statistics)
        stats = runner.native_policy._running_mean_std
        reference = RunningMeanStd(epsilon=1e-4)
        runner.collect_batch(2)
        runner.prep_training()
        original_update = stats.update
        original_split = native.split_data_generator
        native_targets = []
        checked_epochs = []

        def update(target):
            agent = len(native_targets) // 2
            head = runner.critic.critic[agent].v_out
            before = head.weight.detach().clone(), head.bias.detach().clone()
            optimizer = runner.native_policy._critic_optimizer
            moments = {
                param: {key: tensor.clone() for key, tensor in optimizer.state.get(param, {}).items()}
                for param in (head.weight, head.bias)
            }
            native_targets.append((float(stats.std), target.copy()))
            original_update(target)
            reference.update(target)
            torch.testing.assert_close(head.weight, before[0], rtol=0, atol=0)
            torch.testing.assert_close(head.bias, before[1], rtol=0, atol=0)
            for param, previous in moments.items():
                torch.testing.assert_close(optimizer.state.get(param, {}), previous, rtol=0, atol=0)

        def inspect(data, *args, **kwargs):
            agent = len(checked_epochs) // 2
            self.assertEqual(len(native_targets), len(checked_epochs) + 1)
            old_std, targets = native_targets[-1]
            torch.testing.assert_close(data['return'] * old_std, torch.from_numpy(targets))
            with torch.no_grad():
                prediction = runner.critic.critic[agent](data['obs']['global_state']).squeeze(-1)
            torch.testing.assert_close(data['value'], prediction)
            done = data['done'].bool()
            torch.testing.assert_close(data['return'][done] * old_std, data['reward'][done])
            checked_epochs.append(agent)
            yield from original_split(data, *args, **kwargs)

        with patch.object(stats, 'update', update), patch.object(native, 'split_data_generator', inspect):
            runner.train()
        self.assertEqual(checked_epochs, [i for i in range(5) for _ in range(2)])
        self.assertAlmostEqual(stats._count, 120.0001)
        self.assertAlmostEqual(stats.mean, reference.mean)
        self.assertAlmostEqual(stats.std, reference.std)
        self.assertEqual(runner.value_normalizer.mean.item(), 0.)
        self.assertAlmostEqual(runner.value_normalizer.std.item(), float(stats.std), places=6)
        runner.update_count = 1
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'native.pt'
            save_checkpoint(runner, path)
            frozen = load_checkpoint(path)
            self.assertEqual(frozen.metadata['value_normalization'], 'native')
            state = runner.critic_buffer.share_obs[0, 0]
            with torch.no_grad():
                raw = runner.critic.get_values(state[None]).numpy()[0]
            np.testing.assert_allclose(frozen._values(state), raw * stats.std)
            self.assertEqual(frozen.replay(data.evaluation_years)['value_normalization'], 'native')

        # The next collector batch uses the updated native scale without updating it.
        count = stats._count
        runner.collect_batch(2)
        self.assertEqual(stats._count, count)
        buffer = runner.critic_buffer
        decoded = buffer.value_preds[:-1] * stats.std
        np.testing.assert_allclose(runner.last_rollout['value_prediction_mean_by_reservoir'],
                                   decoded.mean(axis=(0, 1)), rtol=1.e-6)

    def test_value_statistics_rebase_preserves_reward_unit_predictions(self):
        from ding.utils import RunningMeanStd

        states = torch.tensor([[2., -1.], [0., 3.]], dtype=torch.float64)
        for count in (1, 2):
            with self.subTest(statistics_count=count):
                statistics = CriticValueStatistics([RunningMeanStd(epsilon=1e-4) for _ in range(count)])
                class Critic(torch.nn.Module):
                    def __init__(self):
                        super().__init__()
                        self.trunk = torch.nn.Linear(2, 3, dtype=torch.float64)
                        self.v_out = torch.nn.Linear(3, 1, dtype=torch.float64)

                    def forward(self, x):
                        return self.v_out(self.trunk(x))

                critics = torch.nn.ModuleList([Critic(), Critic()])
                optimizer = torch.optim.Adam(critics.parameters(), amsgrad=True)
                targets = torch.tensor([[2.], [-1.]], dtype=torch.float64)

                def predictions():
                    return [
                        critic(states).detach() * statistics.for_agent(i).std + statistics.for_agent(i).mean
                        for i, critic in enumerate(critics)
                    ]

                def gradients():
                    optimizer.zero_grad()
                    for i, critic in enumerate(critics):
                        rms = statistics.for_agent(i)
                        (critic(states) - (targets - rms.mean)/rms.std).square().mean().backward()

                for _ in range(2):
                    gradients()
                    optimizer.step()
                gradients()
                old_grad = {p: p.grad.clone() for p in critics.parameters()}
                old_state = {p: {k: v.clone() for k, v in optimizer.state[p].items()} for p in critics.parameters()}
                old_std = [statistics.for_agent(i).std for i in range(2)]
                before = predictions()
                statistics.finish_epoch(0, np.array([1., 9., 17.]), critics, optimizer)
                for old, new in zip(before, predictions()):
                    torch.testing.assert_close(old, new, rtol=1e-12, atol=1e-12)
                gradients()
                for i, critic in enumerate(critics):
                    ratio = old_std[i]/statistics.for_agent(i).std
                    for name, param in critic.named_parameters():
                        scale = ratio if name.startswith('v_out.') else ratio**2
                        torch.testing.assert_close(param.grad, old_grad[param]*scale, rtol=1e-12, atol=1e-12)
                        for key, factor in [('exp_avg', scale), ('exp_avg_sq', scale**2),
                                            ('max_exp_avg_sq', scale**2), ('step', 1.)]:
                            torch.testing.assert_close(optimizer.state[param][key], old_state[param][key]*factor)
                self.assertAlmostEqual(statistics.for_agent(0).mean, 27 / 3.0001)
                if count == 2:
                    self.assertEqual(statistics.for_agent(1).mean, 0.)

    def test_normalization_ablations_and_cumulative_probability_ratios(self):
        import ding.policy.happo as native

        for mode, gae_mode in [('none', 'recompute'), ('per_reservoir', 'recompute'), ('shared', 'recompute'),
                               *((mode, 'fixed_rollout') for mode in ('none', 'shared', 'per_reservoir'))]:
            with self.subTest(mode=mode, gae_mode=gae_mode):
                config, physical = load_configuration()
                config['experiment']['episodes'] = 2
                config['train'].update(episode_length=6, n_rollout_threads=2, value_normalization=mode)
                config['algo'].update(ppo_epoch=2, actor_num_mini_batch=2, critic_num_mini_batch=2)
                config['algo']['gae_update_mode'] = gae_mode
                data = CascadeData(Path(__file__).resolve().parents[1]/'data/cascade_reservoir_new4',
                                   physical, config['experiment'])
                runner = DIEngineReservoirRunner(data, physical, config, 1)
                with self.subTest('rollout'), tempfile.TemporaryDirectory() as folder:
                    try:
                        self.assertEqual(runner.learning_reward_source, 'individual_mixed')
                        initial_count = .0001
                        if gae_mode == 'fixed_rollout' and runner.value_statistics is not None:
                            for i, stats in enumerate(runner.value_statistics.stats):
                                stats.update(np.array([1.+i, 13.+i]))
                            runner._sync_value_scale()
                            initial_count += 2.
                        runner.collect_batch(2)
                        runner.prep_training()
                        samples = runner._native_samples()
                        self.assertEqual(tuple(samples[0]['obs']['agent_state'].shape), (5, 22))
                        self.assertEqual(tuple(samples[0]['obs']['global_state'].shape), (5, 110))
                        if gae_mode == 'fixed_rollout':
                            split = native.split_data_generator
                            calls = []
                            values = torch.stack([s['value'] for s in samples])
                            advantages = torch.stack([s['adv'] for s in samples])
                            returns = lane_rows(runner.critic_buffer.returns[:-1])
                            torch.testing.assert_close(values+advantages, returns)
                            torch.testing.assert_close(returns[[5, 11]],
                                                       torch.stack([samples[b]['reward'] for b in (5, 11)]))

                            def inspect(data, *args, **kwargs):
                                agent = len(calls)//2
                                rms = (runner.value_statistics.for_agent(agent)
                                       if runner.value_statistics is not None else None)
                                mean, std = (float(rms.mean), float(rms.std)) if rms else (0., 1.)
                                if rms:
                                    self.assertAlmostEqual(rms._count, initial_count)
                                torch.testing.assert_close(data['adv'], advantages[:, agent])
                                torch.testing.assert_close(data['value'], (values[:, agent]-mean)/std)
                                torch.testing.assert_close(data['return'], (returns[:, agent]-mean)/std)
                                calls.append(agent)
                                yield from split(data, *args, **kwargs)

                            with patch.object(native, 'split_data_generator', inspect), patch.object(
                                    native, 'gae', wraps=native.gae) as learner_gae:
                                runner.train()
                            self.assertEqual(calls, [i for i in range(5) for _ in range(2)])
                            learner_gae.assert_not_called()
                        else:
                            split = native.split_data_generator
                            epochs_seen = []

                            def inspect_recomputed(data, *args, **kwargs):
                                agent = len(epochs_seen) // 2
                                rms = (runner.value_statistics.for_agent(agent)
                                       if runner.value_statistics is not None else None)
                                mean, std = (float(rms.mean), float(rms.std)) if rms else (0., 1.)
                                with torch.no_grad():
                                    critic = runner.critic.critic[agent]
                                    current = critic(data['obs']['global_state']).squeeze(-1)
                                    successor = critic(data['next_obs']['global_state']).squeeze(-1)
                                torch.testing.assert_close(data['value'], current, atol=1.e-5, rtol=1.e-5)
                                target = data['return'] * std + mean
                                done = data['done'].bool()
                                self.assertEqual(int(done.sum()), 2)
                                torch.testing.assert_close(target[done], data['reward'][done])
                                gamma = config['algo']['gamma']
                                trace_discount = gamma * config['algo']['gae_lambda']
                                boundary = data['traj_flag'].bool()
                                values = current * std + mean
                                delta = data['reward'] + gamma * (successor * std + mean).masked_fill(done, 0.) - values
                                expected = torch.empty_like(delta)
                                trace = torch.zeros_like(delta[0])
                                for row in reversed(range(len(delta))):
                                    trace = delta[row] + trace_discount * trace * (~boundary[row])
                                    expected[row] = trace
                                torch.testing.assert_close(data['adv'], expected, atol=1.e-5, rtol=1.e-5)
                                torch.testing.assert_close(target, values + expected, atol=1.e-5, rtol=1.e-5)
                                epochs_seen.append(agent)
                                yield from split(data, *args, **kwargs)

                            with patch.object(native, 'split_data_generator', inspect_recomputed):
                                runner.train()
                            self.assertEqual(epochs_seen, [i for i in range(5) for _ in range(2)])
                        factor = torch.ones(len(samples))
                        with torch.no_grad():
                            for i, (actor, buffer, diagnostics) in enumerate(zip(
                                    runner.actor, runner.actor_buffer, runner.learning_diagnostics)):
                                previous = torch.stack([s['logit'][i] for s in samples]).softmax(-1)
                                current = lane_rows(actor.rollout_distribution(buffer).probs.reshape(6, 2, 100))
                                action = torch.stack([s['action'][i] for s in samples]).unsqueeze(-1)
                                for key, value in ratio_statistics(factor).items():
                                    self.assertAlmostEqual(diagnostics['incoming_prefix_ratio'][key], value, places=5)
                                factor *= (current.gather(1, action) / previous.gather(1, action)).flatten()
                                for key, value in ratio_statistics(factor).items():
                                    self.assertAlmostEqual(diagnostics['outgoing_prefix_ratio'][key], value, places=5)
                        if mode == 'none':
                            self.assertIsNone(runner.value_normalizer)
                            self.assertTrue(all(d['value_norm'] is None for d in runner.learning_diagnostics))
                        else:
                            self.assertEqual(runner.value_normalizer.std.shape, () if mode == 'shared' else (5,))
                            expected_count = 12. * (5 if mode == 'shared' else 1) * (2 if gae_mode == 'recompute' else 1)
                            for d in runner.learning_diagnostics:
                                self.assertAlmostEqual(d['value_norm']['count'], expected_count+initial_count)
                        runner.update_count = 1
                        path = Path(folder)/'ablation.pt'
                        save_checkpoint(runner, path)
                        frozen = load_checkpoint(path)
                        replay = frozen.replay(data.evaluation_years)
                        self.assertEqual(replay['value_normalization'], mode)
                        self.assertEqual(frozen.metadata['settings']['algorithm']['algo']['gae_update_mode'], gae_mode)
                        state = samples[0]['obs']['global_state'][0]
                        with torch.no_grad():
                            v = runner.critic.get_values(state[None]).cpu().numpy()
                            if runner.value_normalizer is not None:
                                v = runner.value_normalizer.denormalize(v)
                            np.testing.assert_allclose(frozen._values(state), v[0])
                    finally:
                        runner.close()

    def test_system_reward_routes_to_five_native_gae_channels_and_replay(self):
        import ding.policy.happo as native

        config, physical = load_configuration()
        config['experiment']['episodes'] = 2
        config['train'].update(episode_length=6, n_rollout_threads=2)
        config['algo'].update(ppo_epoch=1, actor_num_mini_batch=2, critic_num_mini_batch=2,
                              learning_reward_source='system')
        data = CascadeData(Path(__file__).resolve().parents[1]/'data/cascade_reservoir_new4',
                           physical, config['experiment'])
        runner = DIEngineReservoirRunner(data, physical, config, 1)
        self.addCleanup(runner.close)
        self.assertEqual(sum(p.numel() for p in runner.native_policy._model.parameters()), 1244025)
        self.assertEqual(runner.actor_value_channels, tuple(range(5)))

        with patch.object(runner, '_log_collected_steps') as collected:
            runner.collect_batch(2)
        rows = [[result['transition'] for _, result in call.args[0]] for call in collected.call_args_list]
        system = np.asarray([[row['system_reward'] for row in day] for day in rows], dtype=np.float32)
        mixed = np.asarray([[row['mixed_rewards'] for row in day] for day in rows], dtype=np.float32)
        self.assertFalse(np.allclose(system, mixed.sum(-1)))
        self.assertFalse(np.allclose(system, mixed.mean(-1)))
        np.testing.assert_array_equal(runner.critic_buffer.rewards, np.repeat(system[..., None], 5, axis=-1))

        original_gae, split = native.gae, native.split_data_generator
        advantages, targets = [], []

        def verify_gae(record, gamma, lam):
            np.testing.assert_array_equal(record.reward.numpy(), system.T.flatten())
            delta = record.reward + gamma * record.next_value * (1 - record.done) - record.value
            expected = delta.clone()
            for t in reversed(range(len(delta)-1)):
                expected[t] += gamma * lam * (1 - record.traj_flag[t]) * expected[t+1]
            actual = original_gae(record, gamma, lam)
            torch.testing.assert_close(actual, expected)
            advantages.append(actual.clone())
            stats = runner.value_statistics.for_agent(len(advantages) - 1)
            targets.append((record.value + expected - float(stats.mean)) / float(stats.std))
            return actual

        def verify_targets(agent_data, *args, **kwargs):
            torch.testing.assert_close(agent_data['return'], targets[-1])
            return split(agent_data, *args, **kwargs)

        runner.prep_training()
        with patch.object(native, 'gae', side_effect=verify_gae), patch.object(
                native, 'split_data_generator', side_effect=verify_targets):
            runner.train()
        self.assertEqual(len(advantages), 5)
        self.assertFalse(torch.allclose(advantages[0], advantages[1]))
        runner.update_count = 1
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'system.pt'
            save_checkpoint(runner, path)
            frozen = load_checkpoint(path)
            stream = io.StringIO()
            replay = frozen.replay(data.evaluation_years, writer=ReplayTraceWriter(stream))
        self.assertEqual(replay['learning_reward_source'], 'system')
        self.assertEqual(replay['critic_output_dim'], 5)
        rows = list(csv.DictReader(io.StringIO(stream.getvalue())))
        self.assertEqual(len(rows), 30)
        for i, row in enumerate(rows):
            self.assertEqual(int(row['value_channel']), i % 5)
            self.assertEqual(row['value_basis'], 'system_return')
            self.assertEqual(row['learning_reward'], row['system_reward'])
            self.assertEqual(row['realized_learning_reward_to_go'], row['realized_system_reward_to_go'])

    def test_csv_parallel_collection_evaluation_and_replay(self):
        config, physical = load_configuration()
        physical['release_mapping_mode'] = 'csv'
        physical['observation_normalization'] = 'balanced'
        config['experiment']['episodes'] = 2
        config['train'].update(episode_length=6, n_rollout_threads=2)
        config['algo'].update(ppo_epoch=1, actor_num_mini_batch=2, critic_num_mini_batch=2)
        data = CascadeData(Path(__file__).resolve().parents[1]/'data/cascade_reservoir_new7',
                           physical, config['experiment'])
        runner = DIEngineReservoirRunner(data, physical, config, 1)
        self.addCleanup(runner.close)
        with patch.object(runner, '_log_collected_steps') as collected:
            runner.collect_batch(2)
        for t, call in enumerate(collected.call_args_list):
            for lane, result in call.args[0]:
                np.testing.assert_array_equal(runner.critic_buffer.rewards[t, lane],
                                              result['transition']['mixed_rewards'].astype(np.float32))
        runner.prep_training()
        runner.train()
        runner.update_count = 1
        years = data.evaluation_years
        transitions = []
        result = evaluate_policy(runner.actor, data, physical, 1, 2, 12,
                                 gamma=config['algo']['gamma'], source_years=years, episode_days=6,
                                 transition_observer=transitions.append)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'csv.pt'
            save_checkpoint(runner, path)
            frozen = load_checkpoint(path)
            self.assertEqual(frozen.physical_config['release_mapping_mode'], 'csv')
            self.assertEqual(frozen.metadata['observation']['observation_normalization'], 'balanced')
            stream = io.StringIO()
            replay = frozen.replay(years, writer=ReplayTraceWriter(stream))
        self.assertEqual(replay['episode_system_reward'], result['episode_system_reward'])
        records = list(csv.DictReader(io.StringIO(stream.getvalue())))
        self.assertEqual(len(transitions), 6)
        self.assertEqual(len(records), 30)
        for t, row in enumerate(transitions):
            bounds = data.release_bounds[data.dates.index(date.fromisoformat(row['date']))]
            np.testing.assert_array_equal(np.column_stack((row['mapping_min'], row['mapping_max'])), bounds)
            batch = batched_transition(runner.envs[0].physics, row['storage_start'][None], row['external'][None],
                row['normalized_actions'][None], row['storage_lower_m3'], row['storage_upper_m3'],
                release_bounds=bounds, daily_storage_bounds=(row['daily_storage_lower_m3'], row['daily_storage_upper_m3']))
            for field in ('release', 'storage_end', 'realized_action', 'correction_penalty'):
                np.testing.assert_allclose(batch[field][0], row[field])
            np.testing.assert_array_equal(
                [float(x['release_m3s']) for x in records[t*5:(t+1)*5]], row['release'])

    def test_two_lanes_two_epochs_and_checkpoint(self):
        import ding.policy.happo as native
        config, physical = load_configuration()
        config['experiment'].update(episodes=2, training_backend='di_engine')
        config['train'].update(episode_length=6, n_rollout_threads=2)
        config['algo'].update(ppo_epoch=2, actor_num_mini_batch=2, critic_num_mini_batch=2)
        data = CascadeData(Path(__file__).resolve().parents[1]/'data/cascade_reservoir_new7',
                           physical, config['experiment'])
        reference = DIEngineReservoirRunner(data, physical, config, 1)
        runner = DIEngineReservoirRunner(data, physical, config, 1)
        self.addCleanup(runner.close)
        model = runner.native_policy._model
        self.assertEqual(sum(p.numel() for p in model.parameters()), 1244025)
        for expected, actual in zip(reference.actor, runner.actor):
            for a, b in zip(expected.actor.parameters(), actual.actor.parameters()):
                torch.testing.assert_close(a, b)
        runner.collect_batch(2)
        samples = runner._native_samples()
        self.assertEqual(len(samples), 12)
        self.assertEqual(samples[0]['logit'].shape, (5, 100))
        self.assertEqual(samples[0]['obs']['agent_state'].shape, (5, 22))
        self.assertEqual(samples[0]['obs']['global_state'].shape, (5, 110))
        cb = runner.critic_buffer
        for lane in range(2):
            for day in range(6):
                np.testing.assert_equal(samples[lane*6+day]['reward'].numpy(), cb.rewards[day, lane])
        for agent in runner.actor:
            self.assertFalse(hasattr(agent, 'actor_optimizer'))
        self.assertFalse(hasattr(runner.critic, 'critic_optimizer'))
        runner.prep_training()
        with patch.object(native, 'gae', wraps=native.gae) as gae:
            actors, _ = runner.train()
        self.assertEqual(gae.call_count, 10)
        for i, call in enumerate(gae.call_args_list):
            record = call.args[0]
            np.testing.assert_array_equal(record.reward.numpy(), cb.rewards[:, :, i//2].T.flatten())
            np.testing.assert_array_equal(record.traj_flag.numpy(), [0]*5+[1]+[0]*5+[1])
            self.assertEqual(record.value.shape, (12,))
        self.assertEqual([a['optimizer_steps'] for a in actors], [4]*5)
        self.assertNotEqual(float(runner.value_normalizer.std), 1.)
        for old, new in zip(reference.actor, runner.actor):
            self.assertTrue(any(not torch.equal(a,b) for a,b in zip(old.actor.parameters(),new.actor.parameters())))
        for old, new in zip(reference.critic.critic, runner.critic.critic):
            self.assertTrue(any(not torch.equal(a,b) for a,b in zip(old.parameters(),new.parameters())))
        runner.update_count = 1
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'update.pt'
            save_checkpoint(runner, path)
            frozen = load_checkpoint(path)
            np.testing.assert_allclose(frozen.value_normalizer.std, runner.value_normalizer.std)
            for i in range(5):
                obs = samples[0]['obs']['agent_state'][i:i+1]
                torch.testing.assert_close(frozen.actors[i].act(obs, deterministic=True),
                                           runner.actor[i].act(obs, deterministic=True))
