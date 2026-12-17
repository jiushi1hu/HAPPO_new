import unittest

import numpy as np

from analysis.dispatch_diagnostics.minimum_compliant import frozen_dispatch, repair_commands
from examples.train_cascade import ROOT, load_configuration
from reservoir_rl.envs.cascade_reservoir.data_loader import CascadeData
from reservoir_rl.envs.cascade_reservoir.episodes import episode_environment


class MinimumCompliantTest(unittest.TestCase):
    def test_sequential_minimum_and_no_alternative(self):
        calls = []

        def dispatch(commands):
            a = np.atleast_2d(commands)
            calls.append(a.copy())
            power = np.column_stack((a[:, 0], a[:, 0] + a[:, 1], a[:, 2], a[:, 3], a[:, 4]))
            correction = np.zeros_like(power, dtype=float)
            correction[a[:, 0] == 40, 0] = .031
            correction[a[:, 0] == 41, 0] = .03
            return dict(power=power, correction_magnitude=correction, release=a)

        proposed = np.array([10, 15, 20, 25, 30])
        joint, predicted, audit = repair_commands(proposed, 100, [40, 50, 101, 0, 0], dispatch)
        np.testing.assert_array_equal(proposed, [10, 15, 20, 25, 30])
        np.testing.assert_array_equal(joint, [41, 15, 20, 25, 30])
        np.testing.assert_array_equal(predicted['power'][0], [41, 56, 20, 25, 30])
        np.testing.assert_array_equal(audit['attempted'], [1, 0, 1, 0, 0])
        np.testing.assert_array_equal(audit['admissible'], [59, 0, 0, 0, 0])
        self.assertEqual([len(x) for x in calls], [1, 100, 100, 1])

    def test_actual_kernel_replay_does_not_mutate_environment(self):
        config, physical = load_configuration()
        physical['release_mapping_mode'] = 'csv'
        data = CascadeData(ROOT/'data/cascade_reservoir_new7', physical, config['experiment'])
        env = episode_environment(data, physical, data.evaluation_years, 3)
        index, state = env.index, env.state().copy()
        storage = env.storage.copy()
        actions, expected, audit = repair_commands(np.full(5, 15), 100, data.guaranteed_output_mw,
                                                    frozen_dispatch(env))
        self.assertGreater(audit['attempted'].sum(), 0)
        self.assertEqual(env.index, index)
        self.assertIsNone(env.last_transition)
        np.testing.assert_array_equal(env.storage, storage)
        np.testing.assert_array_equal(env.state(), state)
        env.step(actions)
        self.assertEqual(env.index, index + 1)
        for field in ('release', 'power', 'storage_end', 'correction_magnitude'):
            np.testing.assert_allclose(env.last_transition[field], expected[field][0], rtol=1e-11, atol=1e-7)
