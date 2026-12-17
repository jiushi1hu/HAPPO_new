import csv
from datetime import date
from pathlib import Path
import tempfile
import unittest

import numpy as np

from reservoir_rl.envs.cascade_reservoir.data_loader import IDS, load_release_bounds
from reservoir_rl.envs.cascade_reservoir.level_ramp import RampConflictWriter
from reservoir_rl.envs.cascade_reservoir.dispatch_kernel import InfeasibleCascade, dispatch_release


class ActionCorrectionTest(unittest.TestCase):
    def test_mapping_bounds_follow_dates_and_reservoir_names(self):
        days = [date(2000, 1, i) for i in (1, 2)]
        columns = [f'{name}_{bound}_m3s' for name in reversed(IDS) for bound in ('Qmax', 'Qmin')]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'bounds.csv'
            with path.open('w', newline='') as stream:
                writer = csv.DictWriter(stream, ['date', *columns])
                writer.writeheader()
                for day in reversed(days):
                    row = {'date': day.isoformat()}
                    for i, name in enumerate(IDS):
                        row[f'{name}_Qmin_m3s'] = day.day + i
                        row[f'{name}_Qmax_m3s'] = day.day + i + 10
                    writer.writerow(row)
            bounds = load_release_bounds(path, days)
            np.testing.assert_array_equal(bounds[:, :, 0], np.arange(5) + np.array([[1], [2]]))
            np.testing.assert_array_equal(bounds[:, :, 1], bounds[:, :, 0]+10)
            with self.assertRaises(ValueError):
                load_release_bounds(path, days[:1])

    def test_engineering_mapping_and_storage_projection(self):
        storage = np.full((1, 5), 6000.)
        lower, upper = np.zeros_like(storage), 2*storage
        upper[:, 0] = 3000.
        row = dispatch_release(storage, np.zeros_like(storage), np.full_like(storage, .1),
                               lower, upper, np.full(5, 4000.), 1.,
                               daily_storage_bounds=(lower, 2*storage), mapping_min=np.full(5, 2000.), mapping_max=np.full(5, 4000.))
        for key, expected in [('low', 3000.), ('high', 4000.), ('target_release', 2200.),
                              ('release', 3000.), ('realized_action', .5),
                              ('correction_magnitude', .4), ('correction_penalty', -.37)]:
            self.assertAlmostEqual(row[key][0, 0], expected)

    def test_csv_mapping_stays_separate_from_physical_limits(self):
        storage = np.full((1, 5), 6000.)
        lower, upper = np.zeros_like(storage), 2*storage
        upper[0, 0] = 3000.
        bounds = np.tile([2000., 4000.], (5, 1))
        bounds[1] = [4500., 6500.]
        bounds[2] = [0., 8000.]
        actions = np.array([[.1, 0., 1., .5, .5]])
        row = dispatch_release(storage, np.zeros_like(storage), actions,
                               lower, upper, np.full(5, 4000.), 1.,
                               csv_mapping_bounds=bounds)
        np.testing.assert_array_equal(row['mapping_min'][0], bounds[:, 0])
        np.testing.assert_array_equal(row['mapping_max'][0], bounds[:, 1])
        np.testing.assert_allclose(row['target_release'][0, :3], [2200, 4500, 8000])
        np.testing.assert_allclose(row['release'][0, :3], [3000, 4000, 4000])
        np.testing.assert_allclose(row['realized_action'][0, :3], [.5, -.25, .5])
        np.testing.assert_allclose(row['correction_penalty'][0, :3], [-.37, -.22, -.47])
        np.testing.assert_array_equal(row['inflow'][0, 1:], row['release'][0, :-1])
        upper[0, 0] = 1000.
        with self.assertRaisesRegex(InfeasibleCascade, 'Empty release interval'):
            dispatch_release(storage, np.zeros_like(storage), actions,
                             lower, upper, np.full(5, 4000.), 1.,
                             csv_mapping_bounds=bounds)

    def test_singleton_mapping_and_empty_intersection(self):
        storage = np.zeros((1, 5))
        actions = np.full_like(storage, .27)
        bounds = np.zeros(5)
        row = dispatch_release(storage, storage, actions, storage, storage, np.ones(5), 1.,
                               mapping_min=bounds, mapping_max=bounds)
        self.assertTrue(row['degenerate_mapping'].all())
        np.testing.assert_array_equal(row['realized_action'], actions)
        np.testing.assert_array_equal(row['correction_magnitude'], 0.)
        external = storage.copy()
        external[0, 0] = 1.e-5
        with self.assertRaises(InfeasibleCascade) as ctx:
            dispatch_release(storage, external, actions, storage, storage, np.ones(5), 1.,
                             mapping_min=bounds, mapping_max=bounds)
        conflict = ctx.exception.conflicts[0]
        self.assertEqual(conflict['actual_inflow_m3s'], 1.e-5)
        self.assertGreater(conflict['release_lower_m3s'], conflict['release_upper_m3s'])
        self.assertEqual(conflict['engineering_max_m3s'], 0.)

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'conflicts.csv'
            writer = RampConflictWriter(path, seed=1)
            try:
                writer.write(ctx.exception.conflicts, 'evaluation')
            finally:
                writer.close()
            with path.open() as stream:
                saved = next(csv.DictReader(stream))
            for key in ('engineering_min_m3s', 'engineering_max_m3s', 'actual_inflow_m3s',
                        'current_storage_m3', 'next_storage_min_m3', 'next_storage_max_m3',
                        'release_lower_m3s', 'release_upper_m3s'):
                self.assertEqual(float(saved[key]), conflict[key])

    def test_target_inside_physical_interval(self):
        storage = np.full((1, 5), 100.)
        result = dispatch_release(storage, np.zeros_like(storage), np.full_like(storage, .25),
                                  np.zeros_like(storage), 2*storage, np.full(5, 80.), 1.,
                                  mapping_min=np.full(5, 4.), mapping_max=np.full(5, 20.))
        np.testing.assert_allclose(result['release'], 8.)
        np.testing.assert_allclose(result['correction_penalty'], 0.)
        self.assertFalse(result['action_violation'].any())

    def test_daily_water_balance_example(self):
        storage = np.full((1, 5), 100e8)
        incoming = np.zeros_like(storage)
        incoming[0, 0] = 5000.
        row = dispatch_release(storage, incoming, np.full_like(storage, .2),
            np.full_like(storage, 98e8), np.full_like(storage, 101e8),
            np.full(5, 8000.), 86400., mapping_min=np.full(5, 1000.))
        self.assertAlmostEqual(row['mapping_min'][0, 0], 3842.59, places=2)
        self.assertAlmostEqual(row['mapping_max'][0, 0], 7314.81, places=2)
        self.assertAlmostEqual(row['target_release'][0, 0], 4537.04, places=2)
        np.testing.assert_array_equal(row['release'], row['target_release'])
        np.testing.assert_array_equal(row['correction_magnitude'], 0.)

    def test_ramp_projection_and_same_day_coupling(self):
        storage = np.full((2, 5), 100.)
        lower, upper = np.zeros_like(storage), 2*storage
        lower[:, 0], upper[:, 0] = 40., 80.
        actions = np.array([[.1]*5, [.9]*5])
        row = dispatch_release(storage, np.zeros_like(storage), actions, lower, upper,
            np.full(5, 100.), 1., daily_storage_bounds=(np.zeros(5), np.full(5, 200.)))
        np.testing.assert_allclose(row['target_release'][:, 0], [10., 90.])
        np.testing.assert_allclose(row['release'][:, 0], [20., 60.])
        np.testing.assert_allclose(row['realized_action'][:, 0], [.2, .6])
        np.testing.assert_allclose(row['correction_penalty'][:, 0], [-.07, -.27])
        np.testing.assert_allclose(row['inflow'][:, 1:], row['release'][:, :-1])

    def test_downstream_compatibility_is_an_execution_constraint(self):
        storage = np.full((1, 5), 100.)
        upper = 2*storage
        upper[:, 1] = 100.
        row = dispatch_release(storage, np.zeros_like(storage), np.ones_like(storage),
            np.zeros_like(storage), upper, np.array([100., 30., 100., 100., 100.]), 1.)
        self.assertEqual(row['target_release'][0, 0], 100.)
        self.assertEqual(row['release'][0, 0], 30.)
        self.assertEqual(row['inflow'][0, 1], 30.)
