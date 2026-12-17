"""Daily water balance, chain feasibility and generation with free end storage."""
import numpy as np
from reservoir_rl.envs.cascade_reservoir.service_projection import ServiceProjection
from reservoir_rl.envs.cascade_reservoir.data_loader import HEAD_MODELS
from reservoir_rl.envs.cascade_reservoir.dispatch_kernel import (
    InfeasibleCascade, dispatch_release, validate_feasibility_mode,
    DEFAULT_FEASIBILITY_MODE, storage_bounds, _backward, _release_conflicts)



class ReservoirPhysics:
    def __init__(self, data, config):
        self.data = data
        self.config = dict(config)
        if config.get("release_mapping", "linear") != "linear":
            raise ValueError("This experiment uses linear normalized-action mapping")
        self.dt = float(config["timestep_seconds"])
        if self.dt != 86400.0:
            raise ValueError("This model is daily")
        eta = float(config["efficiency"])
        if not 0 < eta <= 1:
            raise ValueError("Efficiency must lie in (0, 1]")
        density = float(config["water_density_kg_m3"])
        gravity = float(config["gravity_m_s2"])
        if not np.isfinite([density, gravity]).all() or density <= 0 or gravity <= 0:
            raise ValueError("Water density and gravity must be finite and positive")
        self.head_model = config.get("head_model", "fixed")
        if self.head_model not in HEAD_MODELS:
            raise ValueError("Unknown head model: " + str(self.head_model))
        self.feasibility_mode = validate_feasibility_mode(
            config.get("feasibility_mode", DEFAULT_FEASIBILITY_MODE))
        self.rho_g_eta = density * gravity * eta
        self.head_data_status = "supplied_typical_head"
        if self.head_model == "fixed":
            self.coefficient = self.rho_g_eta * data.head / 1e6
            self.effective_turbine_cap = np.minimum(data.turbine_cap, data.power_cap / self.coefficient)
        else:
            if getattr(data, "head_sensitivity", None) is None:
                raise ValueError("Load the sensitivity data before selecting storage_sensitivity")
            if not np.allclose(data.head_sensitivity["efficiency"], eta, rtol=0., atol=1e-12):
                raise ValueError("Head sensitivity efficiency must match the physical configuration")
            self.head_data_status = "assumed_sensitivity_only"
        self.action_constraint_mode = config.get('action_constraint_mode', 'engineering')
        if self.action_constraint_mode not in ('engineering', 'two_stage'):
            raise ValueError('action_constraint_mode must be engineering or two_stage')
        self.release_mapping_mode = config.get('release_mapping_mode', 'legacy')
        if self.release_mapping_mode not in ('legacy', 'csv'):
            raise ValueError('release_mapping_mode must be legacy or csv')
        if self.release_mapping_mode == 'csv' and (
                self.action_constraint_mode != 'engineering' or self.feasibility_mode != 'backward'):
            raise ValueError('CSV release mapping requires backward feasibility and soft service constraints')
        self.service_projection = ServiceProjection(self) if self.action_constraint_mode == 'two_stage' else None
        self.reference_energy = float(24 * data.power_cap.sum())

    def _forebay_levels(self, storage):
        storage = np.asarray(storage, dtype=np.float64)
        if storage.shape != (5,) or not np.isfinite(storage).all():
            raise ValueError("Generation requires a finite five-vector of storage")
        tolerance = np.maximum(1., 1e-10 * np.abs(storage))
        if ((storage < self.data.vmin - tolerance) | (storage > self.data.vmax + tolerance)).any():
            raise InfeasibleCascade("Generation storage violates operating bounds")
        # Absorb tolerated roundoff only in the elevation lookup. Water balance
        # and the physical storage vectors are never clipped or changed.
        return self.data.levels(np.clip(storage, self.data.vmin, self.data.vmax))

    def generation(self, release, storage_start=None, storage_end=None):
        """Daily mean-head generation shared by transitions and the reference.

        The sensitivity scenario has constant efficiency and a constant combined
        tailwater/loss offset, so no flow/head root solve is required. Installed
        capacity is enforced at the modeled daily mean head.
        """
        release = np.asarray(release, dtype=np.float64)
        if (release.ndim < 1 or release.shape[-1] != 5 or
                not np.isfinite(release).all() or (release < 0).any()):
            raise ValueError("Generation releases must be finite nonnegative five-vectors")
        result = {}
        if self.head_model == "fixed":
            head = self.data.head.copy()
            coefficient, cap = self.coefficient, self.effective_turbine_cap
        else:
            start_level = self._forebay_levels(storage_start)
            end_level = self._forebay_levels(storage_end)
            mean_level = (start_level + end_level) / 2.
            scenario = self.data.head_sensitivity
            head = (scenario["reference_net_head_m"] + scenario["head_slope_m_per_m"] *
                    (mean_level - scenario["assumed_reference_forebay_level_m"]))
            if not np.isfinite(head).all() or (head <= 0).any():
                raise ValueError("Calculated net head must be finite and positive")
            coefficient = self.rho_g_eta * head / 1e6
            cap = np.minimum(self.data.turbine_cap, self.data.power_cap / coefficient)
            result["forebay_level_mean_m"] = mean_level
        turbine = np.minimum(release, cap)
        power = turbine * coefficient
        result.update(net_head_m=head, effective_turbine_cap_m3s=cap.copy(),
                      turbine=turbine, spill=release-turbine, power=power, energy=24.*power)
        return result

    def _storage_bounds(self, storage_lower, storage_upper):
        """Validate END-of-day bounds without changing the global curve domain."""
        if storage_lower is None and storage_upper is None:
            return self.data.vmin, self.data.vmax
        if storage_lower is None or storage_upper is None:
            raise ValueError("Supply both daily storage_lower and storage_upper")
        lower, upper = [np.asarray(x, dtype=np.float64) for x in (storage_lower, storage_upper)]
        if (lower.shape != (5,) or upper.shape != (5,) or
                not np.isfinite(lower).all() or not np.isfinite(upper).all()):
            raise ValueError("Daily storage bounds must be finite ordered five-vectors")
        return storage_bounds(lower, upper, self.data.vmin, self.data.vmax)

    def downstream_intervals(self, storage, external, storage_lower=None, storage_upper=None):
        storage_min, storage_max = self._storage_bounds(storage_lower, storage_upper)
        d = self.data
        lo, hi, failed = _backward(np.asarray(storage)[None], np.asarray(external)[None],
            storage_min[None], storage_max[None], np.zeros((1, 5)), d.release_cap[None], self.dt)
        if failed.any():
            raise InfeasibleCascade('Empty downstream-compatible release interval',
                _release_conflicts(lo, hi, failed, 'cascade_storage_compatibility'))
        return lo[0], hi[0]

    def release_bound_arguments(self, release_bounds):
        if self.release_mapping_mode == 'csv':
            if release_bounds is None:
                raise ValueError('CSV release mapping requires the action-date release bounds')
            return dict(csv_mapping_bounds=release_bounds)
        if release_bounds is None or self.service_projection is not None:
            return {}
        return dict(mapping_min=release_bounds[..., 0], mapping_max=release_bounds[..., 1])

    def transition(self, storage, external, actions, storage_lower=None, storage_upper=None, *, release_bounds=None, daily_storage_bounds=None):
        """Apply one action using only information available at decision time.

        Bounds constrain end-of-day storage. Every decision uses the same
        physical action mapping; episode boundaries impose no extra release
        restrictions and storage is never overwritten.
        """
        storage, external, actions = [np.asarray(x, dtype=np.float64) for x in (storage, external, actions)]
        if any(x.shape != (5,) or not np.isfinite(x).all() for x in (storage, external, actions)):
            raise ValueError("Expected three finite five-vectors")
        if ((actions < 0) | (actions > 1)).any() or (external < 0).any():
            raise ValueError("Invalid normalized action or external flow")
        d = self.data
        storage_min, storage_max = self._storage_bounds(storage_lower, storage_upper)
        if ((storage < d.vmin - 1) | (storage > d.vmax + 1)).any():
            raise InfeasibleCascade("Starting storage violates operating bounds")
        dispatched = dispatch_release(storage[None], external[None], actions[None],
            storage_min[None], storage_max[None], d.release_cap, self.dt,
            service_projection=self.service_projection, daily_storage_bounds=daily_storage_bounds,
            feasibility_mode=self.feasibility_mode, **self.release_bound_arguments(release_bounds))
        def unbatch(value):
            if isinstance(value, dict):
                return {key:unbatch(item) for key, item in value.items()}
            item = value[0]
            if isinstance(item, np.ndarray):
                return item.copy()
            if isinstance(item, np.generic):
                return item.item()
            return item
        dispatch = {key:unbatch(value) for key, value in dispatched.items()}
        inflow, release = dispatch['inflow'], dispatch['release']
        next_storage = storage + (inflow - release) * self.dt
        residual = next_storage - storage - (inflow - release) * self.dt
        tolerance = np.maximum(1., 1e-10 * np.abs(storage))
        if ((next_storage < storage_min - tolerance) | (next_storage > storage_max + tolerance)).any():
            raise InfeasibleCascade("Storage bound violation after execution")
        if (release < -1e-8).any() or (release > d.release_cap + 1e-8).any():
            raise InfeasibleCascade("Release capacity violation")
        generated = self.generation(release, storage, next_storage)
        power, energy = generated["power"], generated["energy"]
        if (np.abs(residual) > tolerance).any() or (power > d.power_cap + 1e-7).any():
            raise AssertionError("Water/energy calculation failed")
        system_residual = next_storage.sum() - storage.sum() - (external.sum() - release[-1]) * self.dt
        if abs(system_residual) > tolerance.sum():
            raise AssertionError("Cascade water conservation failed")
        result = dict(storage_start=storage.copy(), storage_end=next_storage,
                    external=external.copy(), residual=residual,
                    reward=float(energy.sum() / self.reference_energy),
                    system_residual=float(system_residual), **dispatch, **generated)
        result.update(feasibility_mode=self.feasibility_mode,
            forced_interval=np.asarray(dispatch['forced_interval'], dtype=bool).copy(),
            empty_interval=np.asarray(dispatch['empty_interval'], dtype=bool).copy(),
            forced_actor_days=int(result['forced_interval'].sum()),
            empty_interval_days=int(result['empty_interval'].sum()),
            # Fractional width of the executed interval, so a nearly collapsed
            # day is visible even when it is not exactly forced.
            release_interval_fraction=((result['high']-result['low']) /
                                       np.maximum(d.release_cap, 1e-12)).copy())
        if storage_lower is not None:
            result.update(storage_lower_m3=storage_min.copy(), storage_upper_m3=storage_max.copy())
        return result
