import unittest
from types import SimpleNamespace

import numpy as np

from analysis.dispatch_diagnostics.offline_schedule import ScheduleScorer, best_available, order_score, replay_schedule
from examples.train_cascade import ROOT, load_configuration
from reservoir_rl.envs.cascade_reservoir.data_loader import CascadeData


class OfflineScheduleTest(unittest.TestCase):
    def test_batched_schedule_agrees_with_scalar_evaluation(self):
        config, physical = load_configuration()
        data = CascadeData(ROOT/'data/cascade_reservoir_new7', physical, config['experiment'])
        schedules = np.random.default_rng(419).integers(0, 100, size=(3, 14, 5))
        for mode in ('legacy', 'csv'):
            with self.subTest(mode=mode):
                policy = SimpleNamespace(data=data, physical_config=dict(physical, release_mapping_mode=mode),
                                         episode_days=14, action_bins=100, gamma=.995)
                reward, violations, deficit, storage, feasible, work = ScheduleScorer(policy).score(schedules)
                self.assertTrue(feasible.all())
                self.assertEqual(work, 42)
                for i, schedule in enumerate(schedules):
                    actual = replay_schedule(policy, schedule, 'test', [])
                    np.testing.assert_allclose(storage[i], actual['final_storage_m3'], rtol=1e-11)
                    metrics = actual['service_shortfalls']['guaranteed_output']
                    np.testing.assert_allclose(
                        [reward[i], violations[i], deficit[i]],
                        [actual['episode_system_reward'], metrics['reservoir_day_count'], metrics['deficit_energy_mwh']],
                        rtol=1e-11)

    def test_objectives_can_prefer_different_schedules(self):
        a = (10., 5, 200.)
        b = (9., 4, 300.)
        self.assertLess(order_score('return', *a), order_score('return', *b))
        self.assertLess(order_score('violations', *b), order_score('violations', *a))
        self.assertLess(order_score('violations', 8., 4, 250.), order_score('violations', *b))
        rows = [dict(pair=label, episode_system_reward=ret, service_shortfalls={
                    'guaranteed_output': dict(reservoir_day_count=violations, deficit_energy_mwh=deficit)})
                for label, (ret, violations, deficit) in zip(('free', 'matched'), (a, b))]
        self.assertEqual(best_available(rows), {'return': 'free', 'violations': 'matched'})
