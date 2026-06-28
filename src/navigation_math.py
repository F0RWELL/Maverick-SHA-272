from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import numpy as np

from .dem_loader import sample_dem


G_MPS2 = 9.80665


@dataclass
class NavigationMetrics:
    sigma_h_m: float
    sigma_radio_m: float
    sigma_abs_altitude_m: float
    sigma_dem_m: float
    sigma_interp_m: float
    sigma_footprint_m: float
    terrain_std_m: float
    terrain_gradient_std_m: float
    g_perp_bar_sq: float
    g_parallel_bar_sq: float
    rho1: float
    rho2: float
    peak_margin: float
    confidence_score: float
    confidence_label: str
    confidence_peak: float
    confidence_terrain: float
    confidence_noise: float
    confidence_cross: float
    confidence_route: float
    l_est_m: float
    l_dyn_m: float
    l_delay_m: float
    l_sample_m: float
    lookahead_m: float
    e_cross_m: float
    psi_ab_deg: float
    psi_wind_deg: float
    psi_des_deg: float
    psi_cmd_deg: float
    psi_dot_max_deg_s: float
    lateral_accel_cmd_mps2: float
    a_lat_max_mps2: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "sigma_h_m": round(self.sigma_h_m, 4),
            "sigma_radio_m": round(self.sigma_radio_m, 4),
            "sigma_abs_altitude_m": round(self.sigma_abs_altitude_m, 4),
            "sigma_dem_m": round(self.sigma_dem_m, 4),
            "sigma_interp_m": round(self.sigma_interp_m, 4),
            "sigma_footprint_m": round(self.sigma_footprint_m, 4),
            "terrain_std_m": round(self.terrain_std_m, 4),
            "terrain_gradient_std_m": round(self.terrain_gradient_std_m, 4),
            "g_perp_bar_sq": round(self.g_perp_bar_sq, 8),
            "g_parallel_bar_sq": round(self.g_parallel_bar_sq, 8),
            "rho1": round(self.rho1, 5),
            "rho2": round(self.rho2, 5),
            "peak_margin": round(self.peak_margin, 5),
            "confidence_score": round(self.confidence_score, 5),
            "confidence_label": self.confidence_label,
            "confidence_peak": round(self.confidence_peak, 5),
            "confidence_terrain": round(self.confidence_terrain, 5),
            "confidence_noise": round(self.confidence_noise, 5),
            "confidence_cross": round(self.confidence_cross, 5),
            "confidence_route": round(self.confidence_route, 5),
            "l_est_m": round(self.l_est_m, 3),
            "l_dyn_m": round(self.l_dyn_m, 3),
            "l_delay_m": round(self.l_delay_m, 3),
            "l_sample_m": round(self.l_sample_m, 3),
            "lookahead_m": round(self.lookahead_m, 3),
            "e_cross_m": round(self.e_cross_m, 3),
            "psi_ab_deg": round(self.psi_ab_deg, 3),
            "psi_wind_deg": round(self.psi_wind_deg, 3),
            "psi_des_deg": round(self.psi_des_deg, 3),
            "psi_cmd_deg": round(self.psi_cmd_deg, 3),
            "psi_dot_max_deg_s": round(self.psi_dot_max_deg_s, 3),
            "lateral_accel_cmd_mps2": round(self.lateral_accel_cmd_mps2, 4),
            "a_lat_max_mps2": round(self.a_lat_max_mps2, 4),
        }


def navigation_defaults(config: dict) -> dict:
    nav = dict(config.get("navigation", {}))
    nav.setdefault("sigma_radio_m", 2.0)
    nav.setdefault("sigma_abs_altitude_m", 1.5)
    nav.setdefault("sigma_dem_m", 3.0)
    nav.setdefault("sigma_footprint_m", 0.0)
    nav.setdefault("gamma_est", 1.5)
    nav.setdefault("eps_pos_m", 25.0)
    nav.setdefault("phi_max_deg", 35.0)
    nav.setdefault("e_ref_m", 40.0)
    nav.setdefault("tau_psi_s", 1.0)
    nav.setdefault("min_profile_points", 10)
    nav.setdefault("k_e", 1.0)
    nav.setdefault("v_min_mps", 5.0)
    nav.setdefault("max_lookahead_m", 5000.0)
    nav.setdefault("min_lookahead_m", 1.0)
    nav.setdefault("min_cross_gradient_mpm", 0.003)
    nav.setdefault("rho_min", 0.55)
    nav.setdefault("rho_scale", 0.08)
    nav.setdefault("margin_min", 0.04)
    nav.setdefault("margin_scale", 0.04)
    nav.setdefault("terrain_sigma0_m", 18.0)
    nav.setdefault("profile_gradient_sigma0_m", 4.0)
    nav.setdefault("sigma_h0_m", 8.0)
    nav.setdefault("confidence_floor", 0.3)
    nav.setdefault("g_perp0", 0.008)
    nav.setdefault("confidence_cross_gate", 0.55)
    nav.setdefault("confidence_cross_floor", 0.35)
    nav.setdefault("confidence_terrain_floor", 0.15)
    nav.setdefault("route_confidence_fraction", 0.22)
    nav.setdefault("route_confidence_min_m", 2000.0)
    nav.setdefault("route_confidence_power", 2.0)
    nav.setdefault("confidence_high_threshold", 0.75)
    nav.setdefault("confidence_medium_threshold", 0.35)
    return nav


def wrap_angle_deg(angle_deg: float) -> float:
    return (float(angle_deg) + 180.0) % 360.0 - 180.0


def wrap_360_deg(angle_deg: float) -> float:
    return float(angle_deg) % 360.0


def azimuth_from_points(start_m: tuple[float, float], end_m: tuple[float, float]) -> float:
    dx = float(end_m[0] - start_m[0])
    dy = float(end_m[1] - start_m[1])
    return wrap_360_deg(math.degrees(math.atan2(dx, -dy)))


def direction_unit(azimuth_deg: float) -> tuple[float, float]:
    rad = math.radians(float(azimuth_deg))
    return math.sin(rad), -math.cos(rad)


def cross_track_unit(azimuth_deg: float) -> tuple[float, float]:
    rad = math.radians(float(azimuth_deg))
    return math.cos(rad), math.sin(rad)


def cross_track_error_m(
    route_start_m: tuple[float, float],
    point_m: tuple[float, float],
    route_azimuth_deg: float,
) -> float:
    nx, ny = cross_track_unit(route_azimuth_deg)
    return float((point_m[0] - route_start_m[0]) * nx + (point_m[1] - route_start_m[1]) * ny)


def _sigmoid(value: float) -> float:
    value = max(-60.0, min(60.0, float(value)))
    return 1.0 / (1.0 + math.exp(-value))


def _safe_std(values: np.ndarray) -> float:
    finite = np.asarray(values, dtype=float)
    finite = finite[np.isfinite(finite)]
    return float(np.std(finite)) if finite.size else 0.0


def _mean_sq(values: np.ndarray) -> float:
    finite = np.asarray(values, dtype=float)
    finite = finite[np.isfinite(finite)]
    return float(np.mean(finite * finite)) if finite.size else 0.0


def terrain_gradients_on_path(
    dem: np.ndarray,
    path_x_m: np.ndarray,
    path_y_m: np.ndarray,
    azimuth_deg: float,
    cell_size_m: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    dem_float = np.asarray(dem, dtype=float)
    grad_y, grad_x = np.gradient(dem_float, float(cell_size_m), float(cell_size_m))
    gx = sample_dem(grad_x, path_x_m, path_y_m, cell_size_m)
    gy = sample_dem(grad_y, path_x_m, path_y_m, cell_size_m)
    tx, ty = direction_unit(azimuth_deg)
    nx, ny = cross_track_unit(azimuth_deg)
    g_parallel = gx * tx + gy * ty
    g_perp = gx * nx + gy * ny
    return gx, gy, g_parallel, g_perp


def compute_navigation_metrics(
    dem: np.ndarray,
    observed_profile: np.ndarray,
    path_x_m: np.ndarray,
    path_y_m: np.ndarray,
    azimuth_deg: float,
    speed_mps: float,
    sample_rate_hz: float,
    cell_size_m: float,
    config: dict,
    rho1: float,
    rho2: float,
    route_start_m: tuple[float, float] | None = None,
    route_end_m: tuple[float, float] | None = None,
    previous_cmd_deg: float | None = None,
    dt_s: float | None = None,
) -> NavigationMetrics:
    nav = navigation_defaults(config)
    metric_scale = max(0.05, min(5.0, float(config.get("map_metric_scale", 1.0))))
    observed = np.asarray(observed_profile, dtype=float)
    gx, gy, g_parallel, g_perp = terrain_gradients_on_path(
        dem,
        np.asarray(path_x_m, dtype=float),
        np.asarray(path_y_m, dtype=float),
        azimuth_deg,
        cell_size_m,
    )
    gx = gx / metric_scale
    gy = gy / metric_scale
    g_parallel = g_parallel / metric_scale
    g_perp = g_perp / metric_scale

    delta_s_m = float(speed_mps) / max(1e-6, float(sample_rate_hz))
    grad_norm_sq = _mean_sq(gx) + _mean_sq(gy)
    g_parallel_bar_sq = _mean_sq(g_parallel)
    g_perp_bar_sq = _mean_sq(g_perp)
    cell_ground_m = float(cell_size_m) * metric_scale
    sigma_interp_sq = (cell_ground_m**2 / 12.0) * grad_norm_sq
    sigma_interp_sq += (delta_s_m**2 / 12.0) * g_parallel_bar_sq
    sigma_interp_m = math.sqrt(max(0.0, sigma_interp_sq))

    sigma_radio_m = float(nav["sigma_radio_m"])
    sigma_abs_altitude_m = float(nav["sigma_abs_altitude_m"])
    sigma_dem_m = float(nav["sigma_dem_m"])
    sigma_footprint_m = float(nav["sigma_footprint_m"])
    sigma_h_sq = (
        sigma_radio_m**2
        + sigma_abs_altitude_m**2
        + sigma_dem_m**2
        + sigma_interp_m**2
        + sigma_footprint_m**2
    )
    sigma_h_m = math.sqrt(max(0.0, sigma_h_sq))

    phi_max_rad = math.radians(float(nav["phi_max_deg"]))
    a_lat_max_mps2 = max(1e-6, G_MPS2 * math.tan(phi_max_rad))
    eps_pos_m = max(1e-6, float(nav["eps_pos_m"]))
    min_g = float(nav["min_cross_gradient_mpm"])
    g_perp_used_sq = max(g_perp_bar_sq, min_g * min_g)
    l_est_m = (
        float(nav["gamma_est"])
        * float(speed_mps)
        * sigma_h_sq
        / (max(1e-6, float(sample_rate_hz)) * g_perp_used_sq * eps_pos_m**2)
    )
    e_ref_m = abs(float(nav["e_ref_m"]))
    l_dyn_m = math.sqrt(max(0.0, 2.0 * float(speed_mps) ** 2 * e_ref_m / a_lat_max_mps2 - e_ref_m**2))
    l_delay_m = float(speed_mps) * max(0.0, float(nav["tau_psi_s"]))
    l_sample_m = float(nav["min_profile_points"]) * float(speed_mps) / max(1e-6, float(sample_rate_hz))
    lookahead_m = max(float(nav["min_lookahead_m"]), l_est_m, l_dyn_m, l_delay_m, l_sample_m)
    lookahead_m = min(float(nav["max_lookahead_m"]), lookahead_m)

    if route_start_m is None:
        route_start_m = (float(path_x_m[0]), float(path_y_m[0]))
    if route_end_m is None:
        route_end_m = (float(path_x_m[-1]), float(path_y_m[-1]))
    psi_ab_deg = azimuth_from_points(route_start_m, route_end_m)
    current_m = (float(path_x_m[-1]), float(path_y_m[-1]))
    e_cross_m = cross_track_error_m(route_start_m, current_m, psi_ab_deg) * metric_scale

    terrain_std_m = _safe_std(observed)
    terrain_gradient_std_m = _safe_std(np.diff(observed)) if observed.size > 1 else 0.0
    peak_margin = max(0.0, float(rho1) - float(rho2))
    confidence_peak = _sigmoid((float(rho1) - float(nav["rho_min"])) / max(1e-6, float(nav["rho_scale"])))
    confidence_peak *= _sigmoid((peak_margin - float(nav["margin_min"])) / max(1e-6, float(nav["margin_scale"])))
    confidence_terrain = 1.0 - math.exp(-((terrain_std_m / max(1e-6, float(nav["terrain_sigma0_m"]))) ** 2))
    confidence_terrain *= 1.0 - math.exp(-((terrain_gradient_std_m / max(1e-6, float(nav["profile_gradient_sigma0_m"]))) ** 2))
    confidence_noise = 1.0 / (1.0 + (sigma_h_m / max(1e-6, float(nav["sigma_h0_m"]))) ** 2)
    g0_perp = max(1e-9, float(nav.get("g_perp0", 0.008)))
    confidence_cross = 1.0 - math.exp(-(g_perp_bar_sq / (g0_perp**2)))

    route_len_m = math.hypot(float(route_end_m[0] - route_start_m[0]), float(route_end_m[1] - route_start_m[1])) * metric_scale
    route_ref_m = max(float(nav["route_confidence_min_m"]), route_len_m * float(nav["route_confidence_fraction"]))
    route_power = max(0.25, float(nav["route_confidence_power"]))
    confidence_route = math.exp(-((abs(e_cross_m) / max(1e-6, route_ref_m)) ** route_power))
    confidence_cross_eff = max(float(nav["confidence_cross_floor"]), confidence_cross)
    confidence_terrain_eff = max(float(nav["confidence_terrain_floor"]), confidence_terrain)
    confidence_score = (
        max(confidence_peak, 1e-6) ** 0.65
        * max(confidence_terrain_eff, 1e-6) ** 0.10
        * max(confidence_noise, 0.05) ** 0.10
        * max(confidence_cross_eff, 1e-6) ** 0.10
        * max(confidence_route, 1e-6) ** 0.15
    )
    confidence_score = max(0.0, min(1.0, confidence_score))
    if confidence_score >= float(nav["confidence_high_threshold"]):
        confidence_label = "HIGH"
    elif confidence_score >= float(nav["confidence_medium_threshold"]):
        confidence_label = "MEDIUM"
    else:
        confidence_label = "LOW"

    planned_speed_mps = float(nav.get("planned_speed_mps", speed_mps))
    drift_sin = math.sin(math.radians(wrap_angle_deg(float(azimuth_deg) - psi_ab_deg)))
    wind_ratio = max(-1.0, min(1.0, float(speed_mps) * drift_sin / max(1e-6, planned_speed_mps)))
    psi_wind_deg = math.degrees(math.asin(wind_ratio))

    confidence_floor = max(1e-6, float(nav["confidence_floor"]))
    k_e_eff = float(nav["k_e"]) * confidence_score
    l_eff_m = lookahead_m / max(confidence_score, confidence_floor)
    correction_deg = math.degrees(math.atan2(k_e_eff * e_cross_m, max(1e-6, l_eff_m)))
    psi_des_deg = wrap_360_deg(psi_ab_deg - psi_wind_deg - correction_deg)

    previous_deg = float(azimuth_deg if previous_cmd_deg is None else previous_cmd_deg)
    dt = 1.0 / max(1e-6, float(sample_rate_hz)) if dt_s is None else max(0.0, float(dt_s))
    psi_dot_max_rad_s = a_lat_max_mps2 / max(float(nav["v_min_mps"]), abs(float(speed_mps)))
    psi_dot_max_deg_s = math.degrees(psi_dot_max_rad_s)
    max_delta_deg = psi_dot_max_deg_s * dt
    delta_cmd_deg = max(-max_delta_deg, min(max_delta_deg, wrap_angle_deg(psi_des_deg - previous_deg)))
    psi_cmd_deg = wrap_360_deg(previous_deg + delta_cmd_deg)

    eta_rad = math.radians(wrap_angle_deg(psi_des_deg - float(azimuth_deg)))
    lateral_accel_cmd_mps2 = 2.0 * float(speed_mps) ** 2 / max(1e-6, lookahead_m) * math.sin(eta_rad)
    lateral_accel_cmd_mps2 = max(-a_lat_max_mps2, min(a_lat_max_mps2, lateral_accel_cmd_mps2))

    return NavigationMetrics(
        sigma_h_m=sigma_h_m,
        sigma_radio_m=sigma_radio_m,
        sigma_abs_altitude_m=sigma_abs_altitude_m,
        sigma_dem_m=sigma_dem_m,
        sigma_interp_m=sigma_interp_m,
        sigma_footprint_m=sigma_footprint_m,
        terrain_std_m=terrain_std_m,
        terrain_gradient_std_m=terrain_gradient_std_m,
        g_perp_bar_sq=g_perp_bar_sq,
        g_parallel_bar_sq=g_parallel_bar_sq,
        rho1=float(rho1),
        rho2=float(rho2),
        peak_margin=peak_margin,
        confidence_score=confidence_score,
        confidence_label=confidence_label,
        confidence_peak=confidence_peak,
        confidence_terrain=confidence_terrain,
        confidence_noise=confidence_noise,
        confidence_cross=confidence_cross,
        confidence_route=confidence_route,
        l_est_m=l_est_m,
        l_dyn_m=l_dyn_m,
        l_delay_m=l_delay_m,
        l_sample_m=l_sample_m,
        lookahead_m=lookahead_m,
        e_cross_m=e_cross_m,
        psi_ab_deg=psi_ab_deg,
        psi_wind_deg=psi_wind_deg,
        psi_des_deg=psi_des_deg,
        psi_cmd_deg=psi_cmd_deg,
        psi_dot_max_deg_s=psi_dot_max_deg_s,
        lateral_accel_cmd_mps2=lateral_accel_cmd_mps2,
        a_lat_max_mps2=a_lat_max_mps2,
    )
