"""Project physical release targets using the configured daily generation model."""
import math
import numpy as np

from reservoir_rl.envs.cascade_reservoir.data_loader import IDS


def project_release(target, intervals, physical_low, physical_high):
    """Closest service-feasible release, falling back to the hard physical interval."""
    if not intervals:
        return np.clip(target, physical_low, physical_high)
    if len(intervals) == 1:
        return np.clip(target, *intervals[0])
    candidates = np.stack([np.clip(target, a, b) for a, b in intervals])
    # Components are ordered. A distance tie goes to the smaller release.
    indices = np.argmin(np.abs(candidates - target), axis=0, keepdims=True)
    return np.take_along_axis(candidates, indices, axis=0)[0]


class ServiceProjection:
    def __init__(self, physics):
        self.physics = physics
        data = physics.data
        requirements = data.service_requirements or data.load_service_requirements()
        self.ecology = requirements.ecological_flow_m3s
        self.navigation = data.navigation_flow_m3s
        self.guarantee = data.guaranteed_output_mw

    def power_intervals(self, i, storage, inflow, low, high):
        """Solve P(q)>=G on the physical interval, including spill and installed capacity."""
        physics = self.physics
        data = physics.data
        g = self.guarantee[i]
        if g == 0:
            return [(low, high)]
        if g > data.power_cap[i]:
            return []
        turbine_cap = data.turbine_cap[i]
        if physics.head_model == 'fixed':
            needed = g / physics.coefficient[i]
            return [(max(low, needed), high)] if needed <= min(turbine_cap, high) else []

        # End storage is affine in release. On each stage-storage segment,
        # c(q) = rho*g*eta*H(q)/1e6 = intercept - slope*q, with slope >= 0.
        points = data.anchors[IDS[i]]
        scenario = data.head_sensitivity
        volumes, levels = points[:, 1], points[:, 0]
        knots = inflow + (storage - volumes) / physics.dt
        cuts = np.r_[low, knots[(knots > low) & (knots < high)][::-1], high]
        start_level = np.interp(np.clip(storage, data.vmin[i], data.vmax[i]), volumes, levels)
        end_storage = np.clip(storage + (inflow - cuts)*physics.dt, data.vmin[i], data.vmax[i])
        mean_level = (start_level + np.interp(end_storage, volumes, levels)) / 2
        head = scenario['reference_net_head_m'][i] + scenario['head_slope_m_per_m'][i] * (
            mean_level - scenario['assumed_reference_forebay_level_m'][i])
        coeff = physics.rho_g_eta * head / 1e6
        if not np.isfinite(coeff).all() or (coeff <= 0).any():
            raise ValueError('Calculated net head must be finite and positive')
        intervals = []
        for left, right, c_left, c_right in zip(cuts, cuts[1:], coeff, coeff[1:]):
            # min(q, turbine_cap)*c(q) >= G needs BOTH inequalities.
            if c_left*turbine_cap < g:
                continue
            if c_left == c_right or left == right:
                a, b = max(left, g/c_left), right
            else:
                slope = (c_left - c_right)/(right - left)
                intercept = c_left + slope*left
                discriminant = intercept**2 - 4*slope*g
                if discriminant < 0:
                    continue
                denominator = intercept + math.sqrt(discriminant)
                a = max(left, 2*g/denominator)
                b = min(right, denominator/(2*slope))
                if c_right*turbine_cap < g:
                    b = min(b, left + (c_left - g/turbine_cap)/slope)
            if a <= b:
                if intervals and a == intervals[-1][1]:
                    intervals[-1] = (intervals[-1][0], b)
                else:
                    intervals.append((a, b))
        return intervals

    def intervals(self, i, storage, inflow, low, high):
        power = self.power_intervals(i, storage, inflow, low, high)
        floor = max(self.ecology[i], self.navigation[i])
        return (tuple((max(floor, a), b) for a, b in power if floor <= b),
                bool(power))
