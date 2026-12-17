import csv
import io
import json
from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np
import yaml

from reservoir_rl.envs.cascade_reservoir.action_diagnostics import CorrectionDiagnostics
from reservoir_rl.envs.cascade_reservoir.batched_physics import batched_transition
from reservoir_rl.envs.cascade_reservoir.data_loader import CascadeData, IDS
from reservoir_rl.envs.cascade_reservoir.episodes import episode_environment
from reservoir_rl.envs.cascade_reservoir.reservoir_physics import ReservoirPhysics
from reservoir_rl.envs.cascade_reservoir.reward import OperationReward, reward_settings
from reservoir_rl.envs.cascade_reservoir.training_metrics import step_record, StepMetricsWriter


class TwoStageConstraintsTest(unittest.TestCase):
    def setUp(self):
        self.dt = 86400.
        self.storage = np.full(5, 100*self.dt)
        self.config = dict(timestep_seconds=self.dt, head_model='fixed', efficiency=.5,
                           water_density_kg_m3=1000., gravity_m_s2=10., action_constraint_mode='two_stage')
        self.data = SimpleNamespace(head=np.full(5, 200.), power_cap=np.full(5, 100.),
            turbine_cap=np.full(5, 50.), release_cap=np.full(5, 100.),
            vmin=np.zeros(5), vmax=2*self.storage,
            service_requirements=SimpleNamespace(ecological_flow_m3s=np.zeros(5)),
            navigation_flow_m3s=np.zeros(5), guaranteed_output_mw=np.zeros(5))
        self.csv = np.tile([300., 400.], (5, 1))

    def dispatch(self, actions, **kwargs):
        return ReservoirPhysics(self.data, self.config).transition(
            self.storage, np.zeros(5), np.array(actions), release_bounds=self.csv if self.config.get("action_constraint_mode") == "two_stage" else None, **kwargs)

    def test_projection_reward_and_downstream_receives_execution(self):
        self.data.guaranteed_output_mw[0] = 40.
        self.data.navigation_flow_m3s[1] = 75.
        self.data.service_requirements.ecological_flow_m3s[2] = 23.
        row = self.dispatch([.1, .9, .21, .2, 1.])
        np.testing.assert_allclose(row['mapping_min'], 0.)
        np.testing.assert_allclose(row['mapping_max'], 100.)
        np.testing.assert_allclose(row['target_release'], [10., 90., 21., 20., 100.])
        np.testing.assert_allclose(row['release'], [40., 90., 23., 20., 100.])
        np.testing.assert_allclose(row['inflow'][1:], row['release'][:-1])
        np.testing.assert_allclose(row['correction_magnitude'], [.3, 0, .02, 0, 0])
        np.testing.assert_allclose(row['correction_penalty'], [-.27, 0, 0, 0, 0])
        np.testing.assert_allclose(row['spill'][1], 40.)
        OperationReward(self.data, reward_settings({})).apply(row)
        self.assertAlmostEqual(row['mixed_rewards'][0], .5*(.4-.27)+.5*row['power'].sum()/500)
        self.assertTrue(row['service_feasible'].all())

    def test_nonzero_hard_floor_sets_both_mapping_and_inverse(self):
        # At zero inflow these end-storage limits require release in [20,60].
        lower = np.zeros(5)
        upper = self.data.vmax.copy()
        lower[0] = self.storage[0] - 60*self.dt
        upper[0] = self.storage[0] - 20*self.dt
        self.data.navigation_flow_m3s[0] = 40.
        row = self.dispatch([.25]*5, storage_lower=lower, storage_upper=upper)
        self.assertEqual((row['mapping_min'][0], row['mapping_max'][0]), (20., 60.))
        self.assertEqual(row['target_release'][0], 30.)
        self.assertEqual(row['service_intervals_m3s'][0], ((40., 60.),))
        self.assertEqual(row['realized_action'][0], .5)
        self.assertAlmostEqual(row['correction_penalty'][0], -.22)

    def test_cascade_feasible_mapping_and_service_projection(self):
        # Local end storage permits [1000,2200]. Reservoir 2 has no room
        # to store inflow and can discharge at most 1800.
        self.storage[:] = 3000*self.dt
        self.data.vmax = self.storage*2
        self.data.release_cap[:] = 3000.
        self.data.release_cap[1] = 1800.
        self.data.power_cap[:] = 3000.
        self.data.turbine_cap[:] = 2000.
        lower, upper = self.data.vmin.copy(), self.data.vmax.copy()
        lower[0] = self.storage[0] - 2200*self.dt
        upper[0] = self.storage[0] - 1000*self.dt
        upper[1] = self.storage[1]
        # Fixed coefficient 1 MW per m3/s of turbine flow; output sets the floor.
        self.data.guaranteed_output_mw[0] = 1500.
        self.data.navigation_flow_m3s[0] = 1400.
        self.data.service_requirements.ecological_flow_m3s[0] = 1200.
        def step(command):
            return self.dispatch([command]*5, storage_lower=lower, storage_upper=upper)
        row = step(.3)
        self.assertEqual((row['mapping_min'][0], row['mapping_max'][0]), (1000., 1800.))
        self.assertEqual((row['low'][0], row['high'][0]), (1000., 1800.))
        self.assertEqual(row['service_intervals_m3s'][0], ((1500., 1800.),))
        self.assertEqual(row['target_release'][0], 1240.)
        self.assertEqual(row['release'][0], 1500.)
        self.assertEqual(row['realized_action'][0], .625)
        self.assertAlmostEqual(row['correction_penalty'][0], -.295)

        # An impossible navigation floor leaves the target and hard bounds intact.
        self.data.navigation_flow_m3s[0] = 1900.
        row = step(.95)
        self.assertEqual(row['target_release'][0], 1760.)
        self.assertEqual(row['service_intervals_m3s'][0], ())
        self.assertFalse(row['navigation_flow_feasible'][0])
        self.assertEqual(row['release'][0], 1760.)
        self.assertEqual(row['inflow'][1], 1760.)
        self.assertEqual(row['realized_action'][0], .95)
        OperationReward(self.data, reward_settings({})).apply(row)
        self.assertEqual(row['service_shortfalls']['navigation_flow'][0], 140.)

        # Here both service endpoints lie strictly inside the hard interval.
        # H(q)=200-q/20, so 1400 m3/s of turbine flow produces 770 MW at q=1800.
        self.data.release_cap[1] = 2000.
        self.config['head_model'] = 'storage_sensitivity'
        points = np.array([[0., 0.], [600., 6000*self.dt]])
        self.data.anchors = {name: points for name in IDS}
        self.data.levels = lambda v: np.interp(v, points[:, 1], points[:, 0])
        self.data.head_sensitivity = dict(efficiency=np.full(5, .5), reference_net_head_m=np.full(5, 200.),
            head_slope_m_per_m=np.ones(5), assumed_reference_forebay_level_m=np.full(5, 300.))
        # Positive, nonbinding services leave Eq. (4) equal to Eq. (3).
        self.data.service_requirements.ecological_flow_m3s[0] = 800.
        self.data.navigation_flow_m3s[0] = 900.
        self.data.guaranteed_output_mw[0] = 100.
        nonbinding = step(.3)
        np.testing.assert_allclose(nonbinding['service_intervals_m3s'][0], [[1000., 2000.]])
        self.assertEqual(nonbinding['release'][0], 1300.)
        self.data.navigation_flow_m3s[0] = 1500.
        self.data.guaranteed_output_mw[0] = 770.
        self.data.turbine_cap[0] = 1400.
        row = step(.3)
        self.assertEqual((row['mapping_min'][0], row['mapping_max'][0]), (1000., 2000.))
        self.assertEqual((row['low'][0], row['high'][0]), (1000., 2000.))
        np.testing.assert_allclose(row['service_intervals_m3s'][0], [[1500., 1800.]])
        self.assertEqual((row['target_release'][0], row['release'][0], row['realized_action'][0]),
                         (1300., 1500., .5))
        upper_projection = step(.95)
        self.assertAlmostEqual(upper_projection['release'][0], 1800.)
        self.assertAlmostEqual(upper_projection['turbine'][0], 1400.)
        self.assertAlmostEqual(upper_projection['power'][0], 770.)

    def test_unattainable_output_and_collapsed_physical_interval(self):
        self.data.guaranteed_output_mw[0] = 60.
        self.data.navigation_flow_m3s[0] = 10.
        row = self.dispatch([.2]*5)
        self.assertFalse(row['guaranteed_output_feasible'][0])
        self.assertEqual(row['service_intervals_m3s'][0], ())
        self.assertEqual(row['release'][0], row['target_release'][0])
        self.data.service_requirements.ecological_flow_m3s[:] = 5.
        row = self.dispatch([.2]*5, storage_lower=self.storage, storage_upper=self.storage)
        np.testing.assert_array_equal(row['release'], 0.)
        np.testing.assert_array_equal(row['storage_end'], self.storage)
        np.testing.assert_array_equal(row['realized_action'], .2)
        np.testing.assert_array_equal(row['correction_penalty'], 0.)
        OperationReward(self.data, reward_settings({})).apply(row)
        np.testing.assert_array_equal(row['service_shortfalls']['ecological_flow'], 5.)
        self.assertEqual(row['service_shortfalls']['guaranteed_output'][0], 60.)

    def test_variable_head_upper_bound_from_turbine_saturation(self):
        # For the first reservoir H(q)=200-q, c(q)=1-.005q MW/(m3/s).
        # P(q)=min(q,50)*c(q). For G=32 the feasible set is [40,72].
        self.config['head_model'] = 'storage_sensitivity'
        points = np.array([[0., 0.], [200., self.storage[0]], [400., 2*self.storage[0]]])
        self.data.anchors = {name: points for name in IDS}
        self.data.levels = lambda v: np.interp(v, points[:, 1], points[:, 0])
        self.data.head_sensitivity = dict(efficiency=np.full(5, .5), reference_net_head_m=np.full(5, 200.),
            head_slope_m_per_m=np.ones(5), assumed_reference_forebay_level_m=np.full(5, 200.))
        self.data.guaranteed_output_mw[0] = 32.
        row = self.dispatch([1.]*5)
        np.testing.assert_allclose(row['service_intervals_m3s'][0], [[40., 72.]])
        self.assertAlmostEqual(row['release'][0], 72.)
        self.assertAlmostEqual(row['turbine'][0], 50.)
        self.assertAlmostEqual(row['power'][0], 32.)
        self.assertAlmostEqual(row['net_head_m'][0], 128.)
        self.assertAlmostEqual(row['correction_penalty'][0], -.25)
        physics = ReservoirPhysics(self.data, self.config)
        for q in np.linspace(0, 100, 101):
            release = np.full(5, q)
            power = physics.generation(release, self.storage, self.storage-release*self.dt)['power'][0]
            self.assertEqual(power >= 32.-1e-12, 40 <= q <= 72)
        self.data.navigation_flow_m3s[0] = 80.
        row = self.dispatch([1.]*5)
        self.assertTrue(row['guaranteed_output_feasible'][0] and row['navigation_flow_feasible'][0])
        self.assertFalse(row['service_feasible'][0])
        self.assertEqual(row['release'][0], 100.)

    def test_two_stage_requires_cascade_compatibility(self):
        self.config['feasibility_mode'] = 'forward_local'
        with self.assertRaisesRegex(ValueError, 'two_stage requires backward'):
            self.dispatch([.3]*5)

    def test_engineering_mapping_default_keeps_services_soft(self):
        self.config.pop('action_constraint_mode')
        self.data.guaranteed_output_mw[:] = 60.
        row = self.dispatch([.2]*5)
        np.testing.assert_allclose(row['target_release'], 20.)
        np.testing.assert_allclose(row['release'], 20.)
        self.assertNotIn('service_intervals_m3s', row)

    def test_configured_environment_batch_and_persisted_decision(self):
        root = Path(__file__).resolve().parents[1]
        cfg = yaml.safe_load((root/'reservoir_rl/configs/envs_cfgs/cascade_reservoir.yaml').read_text())
        cfg['action_constraint_mode'] = 'two_stage'
        experiment = yaml.safe_load((root/'reservoir_rl/configs/algos_cfgs/happo_cascade.yaml').read_text())['experiment']
        data = CascadeData(root/'data/cascade_reservoir_new7', cfg, experiment)
        env = episode_environment(data, cfg, [data.training_years[0]], 1, 100)
        commands = np.array([0, 25, 50, 75, 99])
        obs = env.actor_observations()
        env.step(commands)
        row = env.last_transition
        batch = batched_transition(env.physics, row['storage_start'][None], row['external'][None],
            commands[None]/99., row['storage_lower_m3'], row['storage_upper_m3'], release_bounds=self.csv)
        for key in ('mapping_min', 'mapping_max', 'target_release', 'release', 'power', 'realized_action',
                    'service_feasible', 'correction_penalty'):
            np.testing.assert_allclose(batch[key][0], row[key])
        self.assertTrue((row['levels_end'] >= row['next_state_level_lower_m']-1e-9).all())
        self.assertTrue((row['levels_end'] <= row['next_state_level_upper_m']+1e-9).all())
        stream = io.StringIO()
        StepMetricsWriter(stream, two_stage=True).write(step_record(row, seed=1, episode=1,
            episode_step=1, phase='training', training_steps=1))
        record = next(csv.DictReader(io.StringIO(stream.getvalue())))
        daily = io.StringIO()
        CorrectionDiagnostics(daily, io.StringIO()).observe(env, 0, obs, row, 1, 0)
        diagnostic_rows = list(csv.DictReader(io.StringIO(daily.getvalue())))
        self.assertEqual(len(diagnostic_rows), len(IDS))
        for i, name in enumerate(IDS):
            diagnostic = diagnostic_rows[i]
            self.assertEqual(float(diagnostic['mapping_reward_check_failure_rate']), 0.)
            for prefix, expected in [('mapping', (row['mapping_min'][i], row['mapping_max'][i])),
                                     ('physical', (row['low'][i], row['high'][i]))]:
                self.assertEqual(tuple(float(diagnostic[prefix+'_'+end+'_m3s']) for end in ('min','max')), expected)
            intervals = row['service_intervals_m3s'][i]
            for key, expected in [('service_min_m3s', intervals[0][0] if intervals else None),
                                  ('service_max_m3s', intervals[-1][1] if intervals else None)]:
                self.assertEqual(diagnostic[key], record[name+'_'+key])
                self.assertEqual(float(diagnostic[key]) if diagnostic[key] else None, expected)
            self.assertEqual(bool(json.loads(record[name+'_service_intervals_m3s'])), row['service_feasible'][i])
            self.assertAlmostEqual(float(record[name+'_physical_low_m3s']), row['low'][i])
            self.assertAlmostEqual(float(record[name+'_output_deficit_mw']), row['service_shortfalls']['guaranteed_output'][i])
