import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from reservoir_rl.envs.cascade_reservoir.data_loader import _load_thresholds
from reservoir_rl.envs.cascade_reservoir.periodic_evaluation import _violation_metrics
from reservoir_rl.envs.cascade_reservoir.reward import EpisodeRewardMetrics, OperationReward, reward_settings
from reservoir_rl.envs.cascade_reservoir.training_metrics import step_record


class NavigationFlowTest(unittest.TestCase):
    def test_threshold_file_is_keyed_by_reservoir(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'navigation-flow.csv'
            rows = 'reservoir_idx,navigation_flow_m3s\nTHR,6500\nXLD,0\nXJB,1800\nWDD,0\nBHT,0\n'
            path.write_text(rows)
            np.testing.assert_array_equal(_load_thresholds(path, 'reservoir_idx', 'navigation_flow_m3s'),
                                          [0, 0, 0, 1800, 6500])
            path.write_text(rows.replace('XJB', 'XLD'))
            with self.assertRaises(ValueError):
                _load_thresholds(path, 'reservoir_idx', 'navigation_flow_m3s')

    def test_reward_and_active_day_accounting(self):
        data = SimpleNamespace(power_cap=np.ones(5), guaranteed_output_mw=np.ones(5),
                               service_requirements=SimpleNamespace(ecological_flow_m3s=np.ones(5)),
                               navigation_flow_m3s=np.array([0., 0., 0., 1800., 6500.]))
        def transition(weight):
            settings = reward_settings({'reward_penalties': {'enabled': True, 'navigation_flow_weight': weight}})
            row = dict(date='2000-01-01', release=np.array([1., 1., 1., 900., 6500.]),
                       power=np.ones(5), energy=np.full(5, 24.), reward=1.)
            row.update(target_release=row['release'], realized_action=np.zeros(5),
                       correction_magnitude=np.zeros(5), correction_penalty=np.zeros(5),
                       action_violation=np.zeros(5, dtype=bool))
            with np.errstate(divide='raise', invalid='raise'):
                OperationReward(data, settings).apply(row)
            return row

        day = transition(2.)
        reference = transition(0.)
        self.assertEqual(day['reward_penalty_components'],
                         dict(navigation_flow=.5, ecological_flow=0., guaranteed_output=0.))
        np.testing.assert_allclose(reference['mixed_rewards']-day['mixed_rewards'], [.5]*5)
        np.testing.assert_array_equal(reference['local_rewards'], day['local_rewards'])
        self.assertAlmostEqual(reference['system_reward']-day['system_reward'], .5)
        metrics = EpisodeRewardMetrics(.5)
        for row in (day, reference):
            metrics.update(row)
        summary = metrics.shortfall_summary()
        navigation = summary['navigation_flow']
        self.assertEqual(navigation['by_reservoir_days'], [0, 0, 0, 2, 0])
        self.assertEqual(navigation['by_reservoir_violation_rate'], [None, None, None, 1., 0.])
        self.assertEqual(_violation_metrics(summary)['navigation_flow_violation_rate'], .5)
        self.assertEqual(navigation['deficit_volume_m3'], 2*900*86400)
        daily = step_record(day, seed=1, episode=1, episode_step=1, phase='evaluation', training_steps=0)
        self.assertEqual(daily['navigation_flow_deficit_m3'], 900*86400)
        data.navigation_flow_m3s = np.zeros(5)
        inactive = EpisodeRewardMetrics(1.)
        inactive.update(transition(2.))
        self.assertIsNone(inactive.shortfall_summary()['navigation_flow']['reservoir_day_rate'])

    def test_unit_weight_learning_rewards_and_discounted_statistics(self):
        data = SimpleNamespace(power_cap=np.array([10., 20., 30., 40., 50.]),
            guaranteed_output_mw=np.array([10., 0., 0., 0., 0.]),
            service_requirements=SimpleNamespace(ecological_flow_m3s=np.array([0., 4., 0., 0., 0.])),
            navigation_flow_m3s=np.array([0., 0., 0., 4., 8.]))
        row = dict(release=np.array([0., 1., 0., 2., 2.]), power=np.array([5., 20., 0., 20., 0.]),
                   reward=45./150., correction_penalty=np.array([-.25, 0., 0., 0., 0.]),
                   action_violation=np.array([True, False, False, False, False]))
        OperationReward(data, reward_settings({'reward_penalties': {'enabled': True}})).apply(row)
        local = np.array([-.25, .25, 0., .5, 0.])
        global_reward = 45./150. - (.5 + .75)
        np.testing.assert_allclose(row['local_rewards'], local)
        self.assertAlmostEqual(row['global_reward'], global_reward)
        np.testing.assert_allclose(row['mixed_rewards'], .5 * (local + global_reward))
        self.assertAlmostEqual(row['system_reward'], .5 * (local.sum() + global_reward))
        metrics = EpisodeRewardMetrics(.5)
        metrics.update(row)
        metrics.update(row)
        stats = metrics.summary(detailed=True)
        np.testing.assert_allclose(stats['episode_mixed_rewards'], 1.5 * row['mixed_rewards'])
        self.assertAlmostEqual(stats['episode_global_generation_reward'], 1.5 * 45./150.)
        self.assertAlmostEqual(stats['episode_global_navigation_penalty'], 1.5 * 1.25)
        np.testing.assert_allclose(stats['episode_global_navigation_penalties_by_reservoir'],
                                   [0., 0., 0., .75, 1.125])
        self.assertEqual(set(stats['episode_local_penalty_components']), {'ecological_flow', 'guaranteed_output'})
