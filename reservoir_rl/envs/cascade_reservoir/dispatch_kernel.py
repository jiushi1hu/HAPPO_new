"""Shared scalar/batch release dispatch under current physical constraints."""
from reservoir_rl.envs.cascade_reservoir.service_projection import project_release
import logging

import numpy as np
from reservoir_rl.envs.cascade_reservoir.data_loader import IDS


FLOW_TOLERANCE = 1e-8

# Release-feasibility ablations. ``backward`` is the original kernel: the
# downstream storage envelope is propagated upstream so a joint release choice
# is feasible for every reservoir at once. ``forward_local`` disables that
# propagation and keeps only each reservoir's own storage interval, applied as
# releases are computed upstream to downstream.
FEASIBILITY_MODES = ('backward', 'forward_local')
DEFAULT_FEASIBILITY_MODE = 'backward'


def validate_feasibility_mode(mode):
    """Return a supported propagation mode; reject everything else."""
    if not isinstance(mode, str) or mode not in FEASIBILITY_MODES:
        raise ValueError('feasibility_mode must be one of '+str(list(FEASIBILITY_MODES)))
    return mode


class InfeasibleCascade(RuntimeError):
    """A physical infeasibility that may carry machine-readable evidence."""

    def __init__(self, message, conflicts=None):
        super().__init__(message)
        self.conflicts = [] if conflicts is None else [dict(value) for value in conflicts]
        logging.getLogger(__name__).error('%s: %s', message, self.conflicts)


def _release_conflicts(lower, upper, failed, reason):
    records = []
    for row, reservoir in zip(*np.where(failed)):
        records.append(dict(row=int(row), reservoir=IDS[int(reservoir)],
            reservoir_index=int(reservoir), reason=reason,
            release_lower_m3s=float(lower[row, reservoir]),
            release_upper_m3s=float(upper[row, reservoir])))
    return records


def _matrix(value, name, shape=None):
    result = np.asarray(value, dtype=np.float64)
    if result.ndim != 2 or result.shape[1] != 5 or not np.isfinite(result).all():
        raise ValueError(name+' must be a finite batch of five-vectors')
    if shape is not None and result.shape != shape:
        raise ValueError('All dispatch matrices must have the same shape')
    return result


def _vectors(value, name, shape):
    result = np.asarray(value, dtype=np.float64)
    if result.shape not in ((5,), shape) or not np.isfinite(result).all():
        raise ValueError(name+' must be a finite five-vector or matching batch')
    return np.broadcast_to(result, shape)


def reconcile_bounds(lower, upper, outer_min, outer_max, tolerance):
    """Resolve roundoff-only inversions inside the parent interval, preserving real gaps."""
    gap = lower - upper
    tiny = (gap > 0.) & (gap <= tolerance)
    if not np.any(tiny):
        return lower, upper
    point = np.clip(upper + .5*gap, outer_min, outer_max)
    return np.where(tiny, point, lower), np.where(tiny, point, upper)


def storage_bounds(lower, upper, vmin, vmax):
    # Use the same volume precision as the level-ramp intersection.
    tol = np.maximum(1., 1e-10*np.maximum(np.abs(lower), np.abs(upper)))
    if np.any((lower < vmin-tol) | (upper > vmax+tol)):
        raise InfeasibleCascade('Storage limits outside operating range')
    lower, upper = reconcile_bounds(np.maximum(lower, vmin), np.minimum(upper, vmax), vmin, vmax, tol)
    if np.any(lower > upper):
        raise InfeasibleCascade('Empty storage interval', [dict(
            lower_m3=lower.tolist(), upper_m3=upper.tolist())])
    return lower, upper


def reconstruct_action(actions, release, lower, upper):
    """Invert Eq. (3), checking the unique target before retaining a singleton command."""
    span = upper - lower
    target = release_from_normalized_action(lower, upper, actions)
    bad = (span == 0.) & (np.abs(release-target) > FLOW_TOLERANCE)
    if np.any(bad):
        raise InfeasibleCascade('Release differs from singleton mapping', [dict(
            indices=np.argwhere(bad).tolist(), target_m3s=target[bad].tolist(),
            release_m3s=release[bad].tolist())])
    return np.divide(release-lower, span, out=np.broadcast_to(actions, target.shape).astype(float),
                     where=(span > 0.) & (release != target))


def _backward(storage, external, storage_lower, storage_upper, eng_min, eng_max, dt):
    """Propagate downstream storage and outlet compatibility upstream."""
    lower, upper = eng_min.copy(), eng_max.copy()
    conflicts = np.zeros(storage.shape, dtype=bool)
    for i in range(3, -1, -1):
        lower[:, i] = np.maximum(lower[:, i], lower[:, i+1]-external[:, i+1]+
                                (storage_lower[:, i+1]-storage[:, i+1])/dt)
        upper[:, i] = np.minimum(upper[:, i], upper[:, i+1]-external[:, i+1]+
                                (storage_upper[:, i+1]-storage[:, i+1])/dt)
        lower[:, i], upper[:, i] = reconcile_bounds(
            lower[:, i], upper[:, i], eng_min[:, i], eng_max[:, i], FLOW_TOLERANCE)
        conflicts[:, i] = lower[:, i] > upper[:, i]
    # Check the headwater's own balance in the forward pass with actual inflow.
    return lower, upper, conflicts


def release_from_normalized_action(lower, upper, action):
    """Linearly interpolate a feasible release for a normalized action."""
    return lower + action * (upper - lower)


def correct_release(target, lower, upper):
    """Eq. (4): nearest release satisfying level ramps and cascade compatibility."""
    lower, upper = reconcile_bounds(lower, upper, -np.inf, np.inf, FLOW_TOLERANCE)
    if np.any(np.greater(lower, upper)):
        raise InfeasibleCascade('Empty execution interval', [dict(
            release_lower_m3s=np.asarray(lower).tolist(), release_upper_m3s=np.asarray(upper).tolist())])
    return np.clip(target, lower, upper)


def dispatch_release(storage, external, actions, storage_lower, storage_upper,
                     release_cap, dt, *, mapping_min=None, mapping_max=None,
                     daily_storage_bounds=None, feasibility_mode=DEFAULT_FEASIBILITY_MODE,
                     service_projection=None, csv_mapping_bounds=None):
    """Return release dispatch for independent rows, each with five reservoirs.

    Inputs are ``(N,5)`` arrays; release_cap may also be a five-vector.
    Optional mapping_min/max are engineering limits, defaulting to [0, release_cap].
    daily_storage_bounds are the pre-ramp next-state limits for Eq. (3).
    storage_lower/upper include any level ramps for Eq. (4).
    csv_mapping_bounds supplies the fixed Eq. (3) coordinates independently
    of the engineering and storage limits used for execution.
    All returned arrays retain the leading row dimension, including diagnostics.
    No input is modified. Empty batches are supported.

    ``feasibility_mode='backward'`` is the original downstream-to-upstream
    propagation. ``feasibility_mode='forward_local'`` is the ablation: each
    reservoir is bounded only by its own storage interval and capacity, with
    the resulting upstream release still passed downstream as inflow.
    Infeasible intervals raise in both modes; nothing is clipped or relaxed.
    """
    feasibility_mode = validate_feasibility_mode(feasibility_mode)
    if service_projection is not None and feasibility_mode != 'backward':
        raise ValueError('two_stage requires backward cascade compatibility')
    storage = _matrix(storage, 'Storage')
    shape = storage.shape
    external = _matrix(external, 'External inflow', shape)
    actions = _matrix(actions, 'Normalized actions', shape)
    storage_lower = _matrix(storage_lower, 'Lower storage bounds', shape)
    storage_upper = _matrix(storage_upper, 'Upper storage bounds', shape)
    cap = _vectors(release_cap, 'Release capacity', shape)
    if not np.isscalar(dt) or not np.isfinite(dt) or dt <= 0.:
        raise ValueError('The dispatch time step must be finite and positive')
    if ((external < 0.).any() or (actions < 0.).any() or (actions > 1.).any() or
            (cap <= 0.).any()):
        raise ValueError('Invalid forcing, actions, capacity or storage bounds')
    eng_min = np.zeros(shape) if mapping_min is None else _vectors(mapping_min, 'Minimum release', shape)
    eng_max = cap if mapping_max is None else _vectors(mapping_max, 'Maximum release', shape)
    if ((eng_min < 0.) | (eng_min > eng_max) | (eng_max > cap)).any():
        raise ValueError('Engineering limits must be ordered and within total release capacity')
    if csv_mapping_bounds is not None:
        if service_projection is not None or feasibility_mode != 'backward':
            raise ValueError('CSV release mapping requires backward feasibility and soft service constraints')
        csv_bounds = np.asarray(csv_mapping_bounds, dtype=np.float64)
        if csv_bounds.shape not in ((5, 2), (*shape, 2)):
            raise ValueError('CSV mapping bounds must have shape (5, 2) or (N, 5, 2)')
        csv_min = _vectors(csv_bounds[..., 0], 'CSV minimum release', shape)
        csv_max = _vectors(csv_bounds[..., 1], 'CSV maximum release', shape)
        if ((csv_min < 0.) | (csv_min >= csv_max)).any():
            raise ValueError('CSV mapping bounds require nonnegative minima and positive widths')
    daily_min, daily_max = storage_lower, storage_upper
    if daily_storage_bounds is not None:
        daily_min = _vectors(daily_storage_bounds[0], 'Daily minimum storage', shape)
        daily_max = _vectors(daily_storage_bounds[1], 'Daily maximum storage', shape)
    daily_min, daily_max = storage_bounds(daily_min, daily_max, -np.inf, np.inf)
    storage_lower, storage_upper = storage_bounds(storage_lower, storage_upper, daily_min, daily_max)

    lower, upper = eng_min, eng_max
    if feasibility_mode == 'backward':
        lower, upper, failed = _backward(storage, external, storage_lower, storage_upper,
                                         eng_min, eng_max, dt)
        if failed.any():
            raise InfeasibleCascade('Empty downstream-compatible release interval',
                _release_conflicts(lower, upper, failed, 'cascade_storage_compatibility'))

    inflow, release, low, high = [np.empty(shape) for _ in range(4)]
    mapping_min, mapping_max, target = [np.empty(shape) for _ in range(3)]
    extra = {}
    if service_projection is not None:
        extra = dict(service_intervals_m3s=np.empty(shape, dtype=object),
                     service_feasible=np.empty(shape, dtype=bool),
                     guaranteed_output_feasible=np.empty(shape, dtype=bool),
                     ecological_flow_feasible=np.empty(shape, dtype=bool),
                     navigation_flow_feasible=np.empty(shape, dtype=bool))
    for i in range(5):
        # Use the executed upstream flow, which becomes known during this pass.
        qin = external[:, i] + (release[:, i-1] if i else 0.)
        inflow[:, i] = qin
        low[:, i] = np.maximum(lower[:, i], qin + (storage[:, i]-storage_upper[:, i])/dt)
        high[:, i] = np.minimum(upper[:, i], qin + (storage[:, i]-storage_lower[:, i])/dt)
        if csv_mapping_bounds is None:
            mapping_min[:, i] = np.maximum(eng_min[:, i], qin + (storage[:, i]-daily_max[:, i])/dt)
            mapping_max[:, i] = np.minimum(eng_max[:, i], qin + (storage[:, i]-daily_min[:, i])/dt)
            mapping_min[:, i], mapping_max[:, i] = reconcile_bounds(
                mapping_min[:, i], mapping_max[:, i], eng_min[:, i], eng_max[:, i], FLOW_TOLERANCE)
            low[:, i], high[:, i] = reconcile_bounds(
                np.maximum(low[:, i], mapping_min[:, i]), np.minimum(high[:, i], mapping_max[:, i]),
                mapping_min[:, i], mapping_max[:, i], FLOW_TOLERANCE)
        else:
            mapping_min[:, i], mapping_max[:, i] = csv_min[:, i], csv_max[:, i]
            low[:, i], high[:, i] = reconcile_bounds(
                low[:, i], high[:, i], lower[:, i], upper[:, i], FLOW_TOLERANCE)
        failed = (low[:, i] > high[:, i]) | (mapping_min[:, i] > mapping_max[:, i])
        if failed.any():
            raise InfeasibleCascade('Empty release interval at '+IDS[i], [
                dict(row=int(row), reservoir=IDS[i], reservoir_index=i,
                     reason=('empty_mapping' if mapping_min[row, i] > mapping_max[row, i]
                             else 'empty_execution'),
                     current_storage_m3=float(storage[row, i]), actual_inflow_m3s=float(qin[row]),
                     next_storage_min_m3=float(daily_min[row, i]), next_storage_max_m3=float(daily_max[row, i]),
                     timestep_seconds=float(dt), engineering_min_m3s=float(eng_min[row, i]),
                     engineering_max_m3s=float(eng_max[row, i]), mapping_min_m3s=float(mapping_min[row, i]),
                     mapping_max_m3s=float(mapping_max[row, i]), release_lower_m3s=float(low[row, i]),
                     release_upper_m3s=float(high[row, i]))
                for row in np.flatnonzero(failed)])
        if service_projection is not None:
            mapping_min[:, i], mapping_max[:, i] = low[:, i], high[:, i]
        target[:, i] = release_from_normalized_action(mapping_min[:, i], mapping_max[:, i], actions[:, i])
        if service_projection is None:
            release[:, i] = correct_release(target[:, i], low[:, i], high[:, i])
        else:
            for row in range(shape[0]):
                components, output_ok = service_projection.intervals(
                    i, storage[row, i], inflow[row, i], low[row, i], high[row, i])
                extra['service_intervals_m3s'][row, i] = components
                extra['service_feasible'][row, i] = bool(components)
                extra['guaranteed_output_feasible'][row, i] = output_ok
                extra['ecological_flow_feasible'][row, i] = service_projection.ecology[i] <= high[row, i]
                extra['navigation_flow_feasible'][row, i] = service_projection.navigation[i] <= high[row, i]
                release[row, i] = project_release(target[row, i], components, low[row, i], high[row, i])

    controls = (high-low > FLOW_TOLERANCE).astype(np.float32)
    realized = reconstruct_action(actions, release, mapping_min, mapping_max)
    magnitude = np.abs(actions-realized)
    return dict(daily_storage_lower_m3=daily_min.copy(), daily_storage_upper_m3=daily_max.copy(),
                engineering_min_m3s=eng_min.copy(), engineering_max_m3s=eng_max.copy(),
                inflow=inflow, release=release, low=low, high=high,
                mapping_min=mapping_min, mapping_max=mapping_max, target_release=target,
                realized_action=realized, correction_magnitude=magnitude,
                correction_penalty=-np.maximum(0., magnitude-.03), action_violation=magnitude>.03,
                controls=controls, actions=actions.copy(), empty_interval=np.zeros(shape, dtype=bool),
                forced_interval=(controls == 0),
                feasibility_mode=feasibility_mode,
                degenerate_mapping=(mapping_min == mapping_max),
                physical_low_m3s=low.copy(), physical_high_m3s=high.copy(), **extra)
