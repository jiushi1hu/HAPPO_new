import csv
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
from gym.spaces import Box

from examples.train_cascade import ROOT, load_configuration
from reservoir_rl.common.buffers.on_policy_critic_buffer_ep import OnPolicyCriticBufferEP
from reservoir_rl.common.valuenorm import ValueNorm
from reservoir_rl.envs.cascade_reservoir.cascade_reservoir_env import (
    BALANCED_FLOW_INDICES, _balanced_flow, actor_observations_from_components)
from reservoir_rl.envs.cascade_reservoir.data_loader import CascadeData, balanced_flow_references
from reservoir_rl.envs.cascade_reservoir.episodes import episode_environment, training_windows


class CascadeCutoffTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        args, cls.physical = load_configuration()
        cls.data = CascadeData(ROOT/'data/cascade_reservoir_new7', cls.physical, args['experiment'])

    def test_release_capacity_normalization(self):
        from copy import copy

        data = copy(self.data)
        data.inflow_forecast = np.array([data.release_cap * np.arange(2., 7.)])
        data.external = np.array([data.release_cap * .5])
        releases = data.release_cap[None, :] * .25
        zeros = np.zeros_like(releases)
        realized = np.array([[-.25, .125, .5, 1., 1.25]])
        args = (data, None, data.vmin[None, :], releases, zeros, realized, zeros, zeros, [0])
        baseline = actor_observations_from_components(*args)
        np.testing.assert_allclose(baseline[0, :, 2],
                                   ((data.inflow_forecast-data.flow_mean)/data.flow_std)[0], rtol=1e-6)
        scaled = actor_observations_from_components(*args, flow_observation_scale=2.,
                                                    flow_normalization='release_capacity')[0]
        inflows = data.external[0].copy()
        inflows[1:] += releases[0, :-1]
        np.testing.assert_allclose(scaled[:, 1], 2.*inflows/data.release_cap)
        np.testing.assert_array_equal(scaled[:, 2], 2.*np.arange(2., 7.))
        np.testing.assert_array_equal(scaled[:, 10], np.full(5, .5))
        np.testing.assert_array_equal(scaled[:, 15], np.r_[0., scaled[:-1, 10]])
        np.testing.assert_array_equal(scaled[:, 16], np.r_[0., scaled[:-1, 2]])
        np.testing.assert_array_equal(scaled[:, 13], realized[0])
        other = np.ones(22, dtype=bool)
        other[[1, 2, 10, 15, 16]] = False
        np.testing.assert_array_equal(scaled[:, other], baseline[0][:, other])
        env = episode_environment(self.data, dict(self.physical, flow_normalization='release_capacity'), [1965], 3)
        env.reset()
        np.testing.assert_allclose(env.actor_observations()[:, 2],
                                   env.data.inflow_forecast[0]/env.data.release_cap, rtol=1e-6)
        np.testing.assert_array_equal(env.state()[:110], env.actor_observations().ravel())

    def test_bounded_flow_references_and_raw_realized_action(self):
        from copy import copy
        data = copy(self.data)
        train = np.isin(data.years, data.training_years)
        np.testing.assert_array_equal(data.forecast_reference,
            np.maximum(1., data.inflow_forecast[train].max(axis=0)))
        np.testing.assert_array_equal(data.inflow_reference,
            np.maximum(1., data.external[train].max(axis=0) + np.r_[0., data.release_cap[:-1]]))
        ratios = np.array([[0., .5, 1., 2., 4.]])
        data.inflow_forecast = ratios * data.forecast_reference
        data.external = ratios * data.inflow_reference
        zeros = np.zeros_like(ratios)
        realized = np.array([[0., .125, .5, .875, 1.]])
        args = (data, None, data.vmin[None], zeros, zeros, realized, zeros, zeros, [0])
        obs = actor_observations_from_components(*args, observation_normalization='bounded')[0]
        np.testing.assert_allclose(obs[:, 1], [0., .45, .9, .99, .9+.3/(3.+1./9.)])
        np.testing.assert_array_equal(obs[:, 1], obs[:, 2])
        np.testing.assert_array_equal(obs[1:, 16], obs[:-1, 2])
        np.testing.assert_allclose(obs[:, 13], realized[0])
        np.testing.assert_array_equal(actor_observations_from_components(*args),
            actor_observations_from_components(*args, observation_normalization='original'))

    def test_bounded_spaces_clipping_accounting_and_bootstrap(self):
        config = dict(self.physical, observation_normalization='bounded')
        env = episode_environment(self.data, config, [1965], 1, training_cutoff=True)
        reference = episode_environment(self.data, config, [1965], 2)
        # Deliberately exceed one feature's capacity without altering dispatch inputs.
        env.previous_power[0] = 2. * env.data.power_cap[0]
        obs = env.actor_observations()
        self.assertEqual(obs[0, 12], 1.)
        for space, row in zip(env.observation_space, obs):
            self.assertTrue(space.contains(row))
        self.assertEqual(obs.shape, (5, 22))
        np.testing.assert_array_equal(env.state(), obs.ravel())
        actions = np.full(5, 49)
        _, shared, *_ = env.step(actions)
        successor, *_ = reference.step(actions)
        np.testing.assert_array_equal(shared[0], successor.ravel())
        self.assertTrue(env.share_observation_space[0].contains(shared[0]))
        log = env.observation_clipping_log()['observation_clipping']
        self.assertEqual((log['decision_days'], log['counts'][0][12], log['rates'][0][12]), (1, 1, 1.))
        env.reset()
        self.assertIsNone(env.observation_clipping_log()['observation_clipping']['rates'])

    def test_balanced_references_use_only_training_days(self):
        external = np.tile(np.arange(1., 6.), (20, 1))
        forecast = 2.*external
        training = np.ones(20, dtype=bool)
        training[9:11] = False
        expected = balanced_flow_references(external, forecast, training)
        for actual, reference in zip(expected, ([1, 3, 6, 10, 15],
                                                [1, 3, 6, 10, 15], [2, 4, 6, 8, 10])):
            np.testing.assert_array_equal(actual, reference)
        external[~training] = 1e6
        # Days 2..10 can see a held-out date within the next seven source days.
        forecast[2:11] = 1e6
        for original, changed in zip(expected, balanced_flow_references(external, forecast, training)):
            np.testing.assert_array_equal(original, changed)

    def test_balanced_flow_shape_sources_and_flood_tail(self):
        multipliers = np.array([0., .5, 1., 2., 10., 100., 1000.])
        encoded = _balanced_flow(multipliers, 1.)
        np.testing.assert_allclose(encoded[:4], [0., 1./3., .5, 2./3.])
        self.assertTrue((np.diff(encoded.astype(np.float32)) > 0.).all())
        self.assertTrue(((0. <= encoded) & (encoded < 1.)).all())

        config = dict(self.physical, observation_normalization='balanced')
        env = episode_environment(self.data, config, [1965], 4)
        original = episode_environment(self.data, self.physical, [1965], 4)
        unaffected = sorted(set(range(22)) - set(BALANCED_FLOW_INDICES))
        for _ in range(4):
            obs = env.actor_observations()
            self.assertEqual(obs.shape, (5, 22))
            np.testing.assert_array_equal(env.state(), obs.ravel())
            self.assertTrue(env.share_observation_space[0].contains(env.state()))
            np.testing.assert_array_equal(obs[:, unaffected], original.actor_observations()[:, unaffected])
            inflow = env.data.external[env.index] + np.r_[0., env.previous_release[:-1]]
            np.testing.assert_allclose(obs[:, 1], _balanced_flow(inflow, self.data.balanced_inflow_reference))
            np.testing.assert_allclose(obs[:, 10], _balanced_flow(env.previous_release, self.data.balanced_release_reference))
            forecast = env.data.inflow_forecast[env.index]
            np.testing.assert_allclose(obs[:, 2], _balanced_flow(forecast, self.data.balanced_forecast_reference))
            np.testing.assert_array_equal(obs[1:, 15:17], obs[:-1][:, [10, 2]])
            np.testing.assert_array_equal(obs[0, 15:17], [0., 0.])
            env.step(np.full(5, 49))
            original.step(np.full(5, 49))
            np.testing.assert_array_equal(env.storage, original.storage)
            np.testing.assert_array_equal(env.last_transition['mixed_rewards'], original.last_transition['mixed_rewards'])

    def test_daily_engineering_projection(self):
        cfg = dict(self.physical, observation_normalization='bounded')
        env = episode_environment(self.data, cfg, [1965], 32)
        obs = env.reset()[0]
        np.testing.assert_array_equal(obs[:, [7, 13]], 0.)
        bins = np.arange(100)[:, None] / 99.
        for day in range(31):
            commands = (np.arange(5)*23 + 17*day) % 100
            obs = env.step(commands)[0]
            row = env.last_transition
            cap = env.data.release_cap
            L = np.maximum(0., row['inflow']+(row['storage_start']-row['daily_storage_upper_m3'])/env.physics.dt)
            U = np.minimum(cap, row['inflow']+(row['storage_start']-row['daily_storage_lower_m3'])/env.physics.dt)
            np.testing.assert_allclose(row['mapping_min'], L)
            np.testing.assert_allclose(row['mapping_max'], U)
            lo, hi = row['low'], row['high']
            self.assertTrue(((0 <= lo) & (lo <= hi) & (hi <= cap)).all())
            b = (row['release']-L)/(U-L)
            self.assertTrue(((0 <= b) & (b <= 1)).all())
            np.testing.assert_allclose(obs[:, 7], commands/99.)
            np.testing.assert_allclose(obs[:, 13], b)
            mag = abs(commands/99.-b)
            np.testing.assert_allclose(row['correction_penalty'], -np.maximum(0., mag-.03))
            projected = (np.clip(L+(U-L)*bins, lo, hi)-L)/(U-L)
            self.assertTrue((abs(bins-projected).min(axis=0) <= .03).all())
            np.testing.assert_allclose(row['inflow'][1:], row['external'][1:]+row['release'][:-1])
            np.testing.assert_allclose(row['storage_end'], row['storage_start']+
                                       env.physics.dt*(row['inflow']-row['release']))

    def test_forecast_zscore_uses_training_issues_for_both_neighbors(self):
        data = self.data
        train = np.isin(data.years, data.training_years)
        training_forecasts = data.inflow_forecast[train]
        np.testing.assert_allclose(data.forecast_mean, training_forecasts.mean(axis=0))
        np.testing.assert_allclose(data.forecast_std, training_forecasts.std(axis=0))
        config = dict(self.physical, flow_observation_scale=3.)
        for year in (data.validation_years[0], data.evaluation_years[0]):
            env = episode_environment(data, dict(config, flow_normalization='forecast_zscore'), [year], 3)
            obs = env.actor_observations()
            expected = (env.data.inflow_forecast[0]-data.forecast_mean)/data.forecast_std
            np.testing.assert_allclose(obs[:, 2], expected, rtol=1e-6)
            np.testing.assert_array_equal(obs[:, 16], np.r_[0., obs[:-1, 2]])
            baseline = episode_environment(data, dict(config, flow_normalization='baseline'), [year], 3)
            others = np.ones(22, dtype=bool)
            others[[2, 16]] = False
            np.testing.assert_array_equal(obs[:, others], baseline.actor_observations()[:, others])

    def test_annual_evaluation_reconciles_across_source_year_join(self):
        from reservoir_rl.envs.cascade_reservoir.evaluation import evaluate_policy
        actor = Mock(args={'action_bins': 100})
        actor.act.return_value = np.array([49])
        rewards = []
        result = evaluate_policy([actor]*5, self.data, dict(self.physical, flow_normalization='forecast_zscore'),
            seed=1, episode=0, training_steps=0, gamma=.995, source_years=[1998, 1970], episode_days=366,
            transition_observer=lambda row: rewards.append(row['system_reward']))
        first, second = result['annual_metrics']
        self.assertEqual([(y['source_year'], y['days']) for y in (first, second)], [(1998, 365), (1970, 1)])
        np.testing.assert_allclose(first['final_storage_m3'], second['initial_storage_m3'])
        self.assertAlmostEqual(first['undiscounted_system_return'], sum(rewards[:-1]))
        self.assertAlmostEqual(second['undiscounted_system_return'], rewards[-1])
        self.assertAlmostEqual(result['system_return'], sum(.995**i*r for i, r in enumerate(rewards)))
        self.assertAlmostEqual(first['generation_TWh']+second['generation_TWh'], result['energy_TWh'])

    def test_critic_concatenation_and_physical_successor(self):
        actions = np.arange(5)*15
        reference = episode_environment(self.data, self.physical, [1965], 4)
        np.testing.assert_array_equal(reference.actor_observations()[:, 13], np.zeros(5))
        states = [reference.state()]
        for t in range(3):
            obs, *_ = reference.step(actions+t)
            np.testing.assert_allclose(obs[:, 7], (actions+t)/(reference.action_bins-1))
            np.testing.assert_allclose(obs[:, 13], reference.last_transition['realized_action'])
            states.append(reference.state())
        reference.reset()
        np.testing.assert_array_equal(reference.actor_observations()[:, 13], np.zeros(5))
        for bootstrap in (False, True):
            config = dict(self.physical, partial_episode_bootstrap=bootstrap)
            env = episode_environment(self.data, config, [1965], 3, training_cutoff=bootstrap)
            for t in range(3):
                state = env.state()
                self.assertEqual(state.shape, (110,))
                np.testing.assert_array_equal(state, states[t])
                np.testing.assert_array_equal(state, env.actor_observations().ravel())
                obs, shared, _, done, infos, _ = env.step(actions+t)
            self.assertTrue(done.all())
            self.assertFalse(obs.any())
            self.assertEqual(infos[0]['terminated'], not bootstrap)
            self.assertEqual(infos[0]['truncated'], bootstrap)
            np.testing.assert_array_equal(shared[0], states[3] if bootstrap else np.zeros(110))

    def test_split_isolation(self):
        self.assertTrue(set(training_windows(self.data, require_successor=True)) <= set(training_windows(self.data)))
        for year in range(self.data.start_year, self.data.end_year+1):
            first, stop = self.data.indices(year, year)
            self.assertEqual(stop-first, 365)
            self.assertFalse(any((d.month, d.day) == (2, 29) for d in self.data.dates[first:stop]))
        for years, days in (([1969], 365), ([1970], 3), ([1965, 1967], 366), ([2024], 365)):
            with self.assertRaisesRegex(ValueError, 'training successor'):
                episode_environment(self.data, self.physical, years, days, training_cutoff=True)

    def test_trace_masks_and_value_units(self):
        norm = ValueNorm(1)
        norm.update(np.array([[8.], [12.]], dtype=np.float32))
        ones = np.ones((2, 1), dtype=np.float32)
        for gae in (False, True):
            args = dict(episode_length=3, n_rollout_threads=2, gamma=.5, gae_lambda=.8,
                        use_gae=gae, use_proper_time_limits=True)
            cb = OnPolicyCriticBufferEP(args, Box(-1., 1., (1,), dtype=np.float32))
            for t in range(3):
                # An earlier reset tests that later rewards/advantages cannot cross it.
                mask = ones if t == 1 else 0*ones
                cb.insert(ones, 0*ones, ones, mask, ones,
                          truncated=np.array([[t == 2], [False]]))
            cb.compute_returns(ones, norm)  # V=10; normalized successor 1 means V'=12.
            np.testing.assert_array_equal(cb.bootstrap_masks[-1,:,0], [1, 0])
            np.testing.assert_array_equal(cb.masks[-1,:,0], [0, 0])
            np.testing.assert_allclose(cb.returns[-2,:,0], [7., 1.])
            np.testing.assert_allclose(cb.returns[1,:,0], [4.8, 2.4] if gae else [4.5, 1.5], atol=1e-6)
            np.testing.assert_allclose(cb.returns[0,:,0], [1., 1.])
