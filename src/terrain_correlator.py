from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from .dem_loader import map_center_m, sample_dem
from .navigation_math import NavigationMetrics, compute_navigation_metrics
from .relief_profile import path_xy, sample_profile
from .utils import speed_candidates_mps


def _metric_scale(config: dict) -> float:
    try:
        return max(0.05, min(5.0, float(config.get("map_metric_scale", 1.0))))
    except Exception:
        return 1.0


def _ground_to_map_speed_mps(speed_mps: float, config: dict) -> float:
    return float(speed_mps) / max(1e-6, _metric_scale(config))


def _map_to_ground_speed_mps(speed_mps: float, config: dict) -> float:
    return float(speed_mps) * _metric_scale(config)


@dataclass
class CorrelationResult:
    azimuth_deg: float
    offset_m: float
    speed_mps: float
    score: float
    corr_height: float
    corr_gradient: float
    confidence: str
    observed_profile: np.ndarray
    candidate_profile: np.ndarray
    distances_m: np.ndarray
    path_x_m: np.ndarray
    path_y_m: np.ndarray
    heatmap: np.ndarray
    heatmap_azimuths: np.ndarray
    heatmap_offsets_m: np.ndarray
    heatmap_speeds_mps: np.ndarray
    second_best_score: float
    peak_margin: float
    confidence_score: float
    navigation: NavigationMetrics | None = None
    planned_path_x_m: np.ndarray | None = None
    planned_path_y_m: np.ndarray | None = None

    @property
    def current_xy_m(self) -> tuple[float, float]:
        return float(self.path_x_m[-1]), float(self.path_y_m[-1])

    def to_dict(self) -> dict:
        x, y = self.current_xy_m
        result = {
            "azimuth_deg": round(float(self.azimuth_deg), 3),
            "offset_m": round(float(self.offset_m), 3),
            "speed_mps": round(float(self.speed_mps), 3),
            "speed_kmh": round(float(self.speed_mps) * 3.6, 3),
            "track_angle_deg": round(float(self.azimuth_deg), 3),
            "ground_speed_mps": round(float(self.speed_mps), 3),
            "ground_speed_kmh": round(float(self.speed_mps) * 3.6, 3),
            "correlation_score": round(float(self.score), 5),
            "corr_height": round(float(self.corr_height), 5),
            "corr_gradient": round(float(self.corr_gradient), 5),
            "second_best_score": round(float(self.second_best_score), 5),
            "peak_margin": round(float(self.peak_margin), 5),
            "confidence_score": round(float(self.confidence_score), 5),
            "confidence": self.confidence,
            "current_x_m": round(x, 3),
            "current_y_m": round(y, 3),
            "points": int(self.observed_profile.size),
            "note": "Read-only analytics result; no drone control commands are generated.",
            "navigation": self.navigation.to_dict() if self.navigation is not None else None,
        }
        if self.planned_path_x_m is not None and self.planned_path_y_m is not None:
            result.update(
                {
                    "planned_start_x_m": round(float(self.planned_path_x_m[0]), 3),
                    "planned_start_y_m": round(float(self.planned_path_y_m[0]), 3),
                    "planned_end_x_m": round(float(self.planned_path_x_m[-1]), 3),
                    "planned_end_y_m": round(float(self.planned_path_y_m[-1]), 3),
                    "path_semantics": "path_x_m/path_y_m are estimated by terrain correlation; planned_path_* is the operator route.",
                }
            )
        return result


def _pearson(a: np.ndarray, b: np.ndarray) -> float:
    mask = np.isfinite(a) & np.isfinite(b)
    if int(np.sum(mask)) < 4:
        return 0.0
    av = a[mask].astype(float)
    bv = b[mask].astype(float)
    av -= float(np.mean(av))
    bv -= float(np.mean(bv))
    denom = float(np.linalg.norm(av) * np.linalg.norm(bv))
    if denom <= 1e-9:
        return 0.0
    return float(np.dot(av, bv) / denom)


def _smooth_profile(values: np.ndarray, window: int) -> np.ndarray:
    data = np.asarray(values, dtype=float)
    if window <= 1 or data.size < window:
        return data
    window = int(window)
    if window % 2 == 0:
        window += 1
    kernel = np.ones(window, dtype=float) / float(window)
    finite = np.isfinite(data)
    filled = np.where(finite, data, 0.0)
    weights = np.convolve(finite.astype(float), kernel, mode="same")
    smoothed = np.convolve(filled, kernel, mode="same")
    out = np.full(data.shape, np.nan, dtype=float)
    valid = weights > 1e-9
    out[valid] = smoothed[valid] / weights[valid]
    return out


def score_profiles(
    observed: np.ndarray,
    candidate: np.ndarray,
    config: dict | None = None,
) -> tuple[float, float, float]:
    analysis = (config or {}).get("analysis", {})
    smoothing_window = int(analysis.get("score_smoothing_window", 5))
    observed_scored = _smooth_profile(np.asarray(observed, dtype=float), smoothing_window)
    candidate_scored = _smooth_profile(np.asarray(candidate, dtype=float), smoothing_window)
    corr_height = _pearson(observed_scored, candidate_scored)
    corr_gradient = _pearson(np.gradient(observed_scored), np.gradient(candidate_scored))
    height_weight = float(analysis.get("score_height_weight", 0.55))
    gradient_weight = float(analysis.get("score_gradient_weight", 0.25))
    rmse_weight = float(analysis.get("score_rmse_weight", 0.20))
    total_weight = max(1e-6, height_weight + gradient_weight + rmse_weight)

    mask = np.isfinite(observed_scored) & np.isfinite(candidate_scored)
    if int(np.sum(mask)) >= 4:
        rmse_m = float(np.sqrt(np.mean((observed_scored[mask] - candidate_scored[mask]) ** 2)))
        scale_m = max(
            float(analysis.get("score_rmse_scale_floor_m", 10.0)),
            float(np.nanstd(observed_scored[mask])),
        )
        rmse_similarity = float(np.exp(-rmse_m / max(1e-6, scale_m)))
    else:
        rmse_similarity = 0.0
    score = (
        height_weight * corr_height
        + gradient_weight * corr_gradient
        + rmse_weight * rmse_similarity
    ) / total_weight
    return max(0.0, min(1.0, float(score))), corr_height, corr_gradient


def _time_axis(
    points: int,
    sample_rate_hz: float,
    timestamps_s: np.ndarray | None = None,
) -> np.ndarray:
    if timestamps_s is not None:
        raw = np.asarray(timestamps_s, dtype=float)
        if raw.size == points and np.all(np.isfinite(raw)):
            t = raw.copy()
            for idx in range(1, t.size):
                if t[idx] < t[idx - 1]:
                    t[idx:] += 24.0 * 3600.0
            t -= t[0]
            if np.all(np.diff(t) >= -1e-6) and float(t[-1]) > 0.0:
                return t
    return np.arange(points, dtype=float) / max(1e-6, float(sample_rate_hz))


def _local_sample_rate_hz(time_s: np.ndarray, fallback_hz: float) -> float:
    if time_s.size < 2:
        return float(fallback_hz)
    duration = float(time_s[-1] - time_s[0])
    if duration <= 1e-6:
        return float(fallback_hz)
    return float((time_s.size - 1) / duration)


def _second_best_score(
    score_cube: np.ndarray,
    azimuths: np.ndarray,
    offsets: np.ndarray,
    speeds: np.ndarray,
    best_index: tuple[int, int, int],
    config: dict,
) -> float:
    analysis = config.get("analysis", {})
    exclusion_az_deg = float(analysis.get("peak_exclusion_azimuth_deg", 3.0))
    exclusion_offset_cells = int(analysis.get("peak_exclusion_offset_cells", 1))
    exclusion_speed_cells = int(analysis.get("peak_exclusion_speed_cells", 1))
    ai, oi, si = best_index

    az_delta = np.abs(((azimuths - azimuths[ai] + 180.0) % 360.0) - 180.0)
    az_ok = az_delta > exclusion_az_deg
    offset_ok = np.abs(np.arange(offsets.size) - oi) > exclusion_offset_cells
    speed_ok = np.abs(np.arange(speeds.size) - si) > exclusion_speed_cells
    outside = (
        az_ok[:, None, None]
        | offset_ok[None, :, None]
        | speed_ok[None, None, :]
    )
    values = score_cube[outside]
    values = values[np.isfinite(values)]
    return float(np.max(values)) if values.size else 0.0


def offset_candidates_m(config: dict, cell_size_m: float, track_span_m: float | None = None) -> np.ndarray:
    analysis = config.get("analysis", {})
    requested_step_m = max(1e-6, float(analysis.get("offset_step_m", 250.0)))
    min_m = float(analysis.get("offset_min_m", -3000.0))
    max_m = float(analysis.get("offset_max_m", 3000.0))

    step_m = requested_step_m
    if bool(analysis.get("offset_step_auto_cell", True)):
        cell_fraction = max(0.05, float(analysis.get("offset_step_cell_fraction", 1.0)))
        range_radius_cells = max(0.0, float(analysis.get("offset_range_cell_radius", 2.0)))
        step_m = max(step_m, float(cell_size_m) * cell_fraction)
        min_radius_m = float(cell_size_m) * range_radius_cells
        if min_radius_m > 0.0:
            min_m = min(min_m, -min_radius_m)
            max_m = max(max_m, min_radius_m)
        if track_span_m is not None and float(track_span_m) > 0.0:
            dynamic_radius_m = 0.5 * float(track_span_m) + min_radius_m
            min_m = min(min_m, -dynamic_radius_m)
            max_m = max(max_m, dynamic_radius_m)

    if max_m < min_m:
        min_m, max_m = max_m, min_m
    max_candidates = int(analysis.get("offset_max_candidates", 81))
    if max_candidates > 1:
        step_m = max(step_m, (max_m - min_m) / max(1, max_candidates - 1))
    offsets = np.arange(min_m, max_m + 0.5 * step_m, step_m, dtype=float)
    if min_m < 0.0 < max_m and not np.any(np.isclose(offsets, 0.0, atol=1e-9)):
        offsets = np.sort(np.append(offsets, 0.0))
    return offsets.astype(float)


def _limited_candidates(min_m: float, max_m: float, step_m: float, max_candidates: int) -> np.ndarray:
    if max_m < min_m:
        min_m, max_m = max_m, min_m
    step = max(1e-6, float(step_m))
    max_candidates = max(3, int(max_candidates))
    if max_candidates > 1:
        step = max(step, (float(max_m) - float(min_m)) / max(1, max_candidates - 1))
    values = np.arange(float(min_m), float(max_m) + 0.5 * step, step, dtype=float)
    if min_m < 0.0 < max_m and not np.any(np.isclose(values, 0.0, atol=1e-9)):
        values = np.sort(np.append(values, 0.0))
    return values.astype(float)


def _second_best_score_2d(score_grid: np.ndarray, best_index: tuple[int, int]) -> float:
    if score_grid.size <= 1:
        return 0.0
    mask = np.ones(score_grid.shape, dtype=bool)
    ai, li = best_index
    a0 = max(0, ai - 1)
    a1 = min(score_grid.shape[0], ai + 2)
    l0 = max(0, li - 1)
    l1 = min(score_grid.shape[1], li + 2)
    mask[a0:a1, l0:l1] = False
    values = score_grid[mask]
    values = values[np.isfinite(values)]
    return float(np.max(values)) if values.size else 0.0


def _route_guided_result_from_points(
    dem: np.ndarray,
    observed_profile: np.ndarray,
    start_m: tuple[float, float],
    end_m: tuple[float, float],
    config: dict,
    timestamps_s: np.ndarray | None,
    speed_mps_override: float | None,
) -> CorrelationResult:
    analysis = config.get("analysis", {})
    cell_size_m = float(config.get("cell_size_m", 50.0))
    metric_scale = _metric_scale(config)
    cell_ground_m = cell_size_m * metric_scale
    route_dx = float(end_m[0] - start_m[0])
    route_dy = float(end_m[1] - start_m[1])
    route_map_len_m = float(np.hypot(route_dx, route_dy))
    route_ground_len_m = route_map_len_m * metric_scale
    route_max_m = float(analysis.get("route_max_m", 10000.0))
    if route_ground_len_m > route_max_m:
        raise ValueError(f"По новому ТЗ маршрут должен быть не длиннее {route_max_m:.0f} м")
    if route_map_len_m <= 1e-6:
        raise ValueError("Маршрут слишком короткий")

    observed = np.asarray(observed_profile, dtype=float)
    max_points = int(analysis.get("max_points", 180))
    if observed.size < 8:
        raise ValueError("Нужно минимум 8 NMEA-точек для корреляции")
    nominal_rate_hz = float(config.get("sample_rate_hz", 5.0))
    time_s = _time_axis(observed.size, nominal_rate_hz, timestamps_s)
    if observed.size > max_points:
        observed = observed[-max_points:]
        time_s = time_s[-max_points:]

    rate_hz = _local_sample_rate_hz(time_s, nominal_rate_hz)
    speed_ground_mps = (
        float(speed_mps_override)
        if speed_mps_override is not None and float(speed_mps_override) > 0.0
        else _map_to_ground_speed_mps(float(speed_candidates_mps(config)[0]), config)
    )

    along_ground = time_s * speed_ground_mps
    along_step_m = max(
        float(analysis.get("route_corr_along_step_m", 25.0)),
        cell_ground_m * float(analysis.get("route_corr_cell_step_fraction", 0.35)),
    )
    lateral_step_m = max(
        float(analysis.get("route_corr_lateral_step_m", 25.0)),
        cell_ground_m * float(analysis.get("route_corr_cell_step_fraction", 0.35)),
    )
    along_radius_m = max(
        float(analysis.get("route_corr_along_max_m", 250.0)),
        cell_ground_m * 0.75,
    )
    lateral_radius_m = max(
        float(analysis.get("route_corr_lateral_max_m", 800.0)),
        cell_ground_m * 1.25,
    )
    if bool(analysis.get("route_lock_along_offset", False)):
        along_offsets_m = np.asarray([0.0], dtype=float)
    else:
        along_offsets_m = _limited_candidates(
            -along_radius_m,
            along_radius_m,
            along_step_m,
            int(analysis.get("route_corr_max_along_candidates", 41)),
        )
    if bool(analysis.get("route_lock_lateral_offset", False)):
        lateral_offsets_m = np.asarray([0.0], dtype=float)
    else:
        lateral_offsets_m = _limited_candidates(
            -lateral_radius_m,
            lateral_radius_m,
            lateral_step_m,
            int(analysis.get("route_corr_max_lateral_candidates", 81)),
        )

    tx = route_dx / route_map_len_m
    ty = route_dy / route_map_len_m
    nx = -ty
    ny = tx
    route_azimuth = float((np.degrees(np.arctan2(route_dx, -route_dy)) + 360.0) % 360.0)
    score_grid = np.zeros((along_offsets_m.size, lateral_offsets_m.size), dtype=np.float32)
    best_score = -1.0
    best_index = (0, 0)
    best: dict[str, object] = {
        "along_offset": 0.0,
        "lateral_offset": 0.0,
        "candidate": np.zeros_like(observed),
        "x": np.zeros_like(observed),
        "y": np.zeros_like(observed),
        "corr_height": 0.0,
        "corr_gradient": 0.0,
    }

    for ai, along_offset_m in enumerate(along_offsets_m):
        along_candidate_m = np.clip(along_ground + float(along_offset_m), 0.0, route_ground_len_m)
        along_map_m = along_candidate_m / max(1e-6, metric_scale)
        for li, lateral_offset_m in enumerate(lateral_offsets_m):
            lateral_map_m = float(lateral_offset_m) / max(1e-6, metric_scale)
            x_values = float(start_m[0]) + tx * along_map_m + nx * lateral_map_m
            y_values = float(start_m[1]) + ty * along_map_m + ny * lateral_map_m
            candidate = sample_dem(dem, x_values, y_values, cell_size_m)
            score, corr_height, corr_gradient = score_profiles(observed, candidate, config)
            score_grid[ai, li] = max(0.0, float(score))
            if score > best_score:
                best_score = float(score)
                best_index = (ai, li)
                best.update(
                    {
                        "along_offset": float(along_offset_m),
                        "lateral_offset": float(lateral_offset_m),
                        "candidate": np.asarray(candidate, dtype=float).copy(),
                        "x": np.asarray(x_values, dtype=float).copy(),
                        "y": np.asarray(y_values, dtype=float).copy(),
                        "corr_height": float(corr_height),
                        "corr_gradient": float(corr_gradient),
                    }
                )

    second_best = _second_best_score_2d(score_grid, best_index)
    path_x = np.asarray(best["x"], dtype=float)
    path_y = np.asarray(best["y"], dtype=float)
    navigation = compute_navigation_metrics(
        dem=dem,
        observed_profile=observed,
        path_x_m=path_x,
        path_y_m=path_y,
        azimuth_deg=route_azimuth,
        speed_mps=speed_ground_mps,
        sample_rate_hz=rate_hz,
        cell_size_m=cell_size_m,
        config=config,
        rho1=float(best_score),
        rho2=float(second_best),
        route_start_m=start_m,
        route_end_m=end_m,
    )

    route_t = np.clip(along_ground / max(1e-6, route_ground_len_m), 0.0, 1.0)
    planned_x = float(start_m[0]) + route_dx * route_t
    planned_y = float(start_m[1]) + route_dy * route_t
    return CorrelationResult(
        azimuth_deg=route_azimuth,
        offset_m=float(best["lateral_offset"]),
        speed_mps=speed_ground_mps,
        score=float(best_score),
        corr_height=float(best["corr_height"]),
        corr_gradient=float(best["corr_gradient"]),
        confidence=navigation.confidence_label,
        observed_profile=observed,
        candidate_profile=np.asarray(best["candidate"], dtype=float),
        distances_m=np.clip(along_ground + float(best["along_offset"]), 0.0, route_ground_len_m),
        path_x_m=path_x,
        path_y_m=path_y,
        heatmap=score_grid,
        heatmap_azimuths=along_offsets_m,
        heatmap_offsets_m=lateral_offsets_m,
        heatmap_speeds_mps=np.asarray([speed_ground_mps], dtype=float),
        second_best_score=float(second_best),
        peak_margin=max(0.0, float(best_score) - float(second_best)),
        confidence_score=navigation.confidence_score,
        navigation=navigation,
        planned_path_x_m=np.asarray(planned_x, dtype=float),
        planned_path_y_m=np.asarray(planned_y, dtype=float),
    )


def route_result_from_points(
    dem: np.ndarray,
    observed_profile: np.ndarray,
    start_m: tuple[float, float],
    end_m: tuple[float, float],
    config: dict,
    base_result: CorrelationResult | None = None,
    timestamps_s: np.ndarray | None = None,
    speed_mps_override: float | None = None,
) -> CorrelationResult:
    cell_size_m = float(config.get("cell_size_m", 50.0))
    nominal_rate_hz = float(config.get("sample_rate_hz", 5.0))
    metric_scale = _metric_scale(config)
    analysis = config.get("analysis", {})
    if bool(analysis.get("route_guided_correlation", True)):
        return _route_guided_result_from_points(
            dem,
            observed_profile,
            start_m,
            end_m,
            config,
            timestamps_s,
            speed_mps_override,
        )
    if metric_scale < 0.999 and speed_mps_override is not None and float(speed_mps_override) > 0.0:
        base_result = None

    if speed_mps_override is not None and float(speed_mps_override) > 0.0:
        corr_speed_mps = _ground_to_map_speed_mps(float(speed_mps_override), config)
        corr_speed_kmh = corr_speed_mps * 3.6
        corr_config = dict(config)
        corr_config["fixed_speed_kmh"] = corr_speed_kmh
        analysis = dict(corr_config.get("analysis", {}))
        analysis["speed_candidates_kmh"] = [corr_speed_kmh]
        analysis["speed_min_kmh"] = min(float(analysis.get("speed_min_kmh", corr_speed_kmh)), corr_speed_kmh)
        analysis["speed_max_kmh"] = max(float(analysis.get("speed_max_kmh", corr_speed_kmh)), corr_speed_kmh)
        corr_config["analysis"] = analysis
    else:
        corr_config = config

    est = base_result if base_result is not None else correlate_profile(
        dem,
        observed_profile,
        corr_config,
        timestamps_s=timestamps_s,
    )

    observed = est.observed_profile
    time_s = _time_axis(observed.size, nominal_rate_hz, timestamps_s)
    rate_hz = _local_sample_rate_hz(time_s, nominal_rate_hz)
    speed_mps = (
        float(speed_mps_override)
        if speed_mps_override is not None and float(speed_mps_override) > 0.0
        else _map_to_ground_speed_mps(float(est.speed_mps), config)
    )

    navigation = compute_navigation_metrics(
        dem=dem,
        observed_profile=observed,
        path_x_m=est.path_x_m,
        path_y_m=est.path_y_m,
        azimuth_deg=float(est.azimuth_deg),
        speed_mps=speed_mps,
        sample_rate_hz=rate_hz,
        cell_size_m=cell_size_m,
        config=config,
        rho1=float(est.score),
        rho2=float(est.second_best_score),
        route_start_m=start_m,
        route_end_m=end_m,
    )

    planned_x = np.linspace(float(start_m[0]), float(end_m[0]), observed.size)
    planned_y = np.linspace(float(start_m[1]), float(end_m[1]), observed.size)
    return replace(
        est,
        offset_m=float(est.offset_m) * metric_scale,
        speed_mps=speed_mps,
        distances_m=np.asarray(est.distances_m, dtype=float) * metric_scale,
        heatmap_offsets_m=np.asarray(est.heatmap_offsets_m, dtype=float) * metric_scale,
        confidence=navigation.confidence_label,
        peak_margin=max(0.0, float(est.score) - float(est.second_best_score)),
        confidence_score=navigation.confidence_score,
        navigation=navigation,
        planned_path_x_m=planned_x,
        planned_path_y_m=planned_y,
    )


def correlate_profile(
    dem: np.ndarray,
    observed_profile: np.ndarray,
    config: dict,
    timestamps_s: np.ndarray | None = None,
) -> CorrelationResult:
    analysis = config.get("analysis", {})
    cell_size_m = float(config.get("cell_size_m", 50.0))
    max_points = int(analysis.get("max_points", 180))

    observed = np.asarray(observed_profile, dtype=float)
    if observed.size < 8:
        raise ValueError("Нужно минимум 8 NMEA-точек для корреляции")
    if observed.size > max_points:
        observed = observed[-max_points:]
        if timestamps_s is not None:
            timestamps_s = np.asarray(timestamps_s, dtype=float)[-max_points:]

    azimuths = np.arange(0.0, 360.0, float(analysis.get("azimuth_step_deg", 1.0)))
    speeds = speed_candidates_mps(config)
    if speeds.size == 0:
        raise ValueError("Нет допустимых кандидатов скорости")

    center = map_center_m(dem, cell_size_m)
    nominal_rate_hz = float(config.get("sample_rate_hz", 5.0))
    time_s = _time_axis(observed.size, nominal_rate_hz, timestamps_s)
    rate_hz = _local_sample_rate_hz(time_s, nominal_rate_hz)
    duration_s = max(0.0, float(time_s[-1] - time_s[0])) if time_s.size > 1 else 0.0
    offsets = offset_candidates_m(config, cell_size_m, track_span_m=duration_s * float(np.max(speeds)))
    score_cube = np.zeros((azimuths.size, offsets.size, speeds.size), dtype=np.float32)

    best_score = -1.0
    best_index = (0, 0, 0)
    best = {
        "azimuth": 0.0,
        "offset": 0.0,
        "speed": 0.0,
        "corr_height": 0.0,
        "corr_gradient": 0.0,
        "candidate": np.zeros_like(observed),
        "distances": np.zeros_like(observed),
    }

    for ai, azimuth in enumerate(azimuths):
        for oi, offset in enumerate(offsets):
            for si, speed_mps in enumerate(speeds):
                distances = offset + time_s * speed_mps
                candidate = sample_profile(dem, azimuth, distances, cell_size_m, center)
                score, corr_height, corr_gradient = score_profiles(observed, candidate, config)
                score_cube[ai, oi, si] = max(0.0, float(score))
                if score > best_score:
                    best_score = score
                    best_index = (ai, oi, si)
                    best.update(
                        {
                            "azimuth": float(azimuth),
                            "offset": float(offset),
                            "speed": float(speed_mps),
                            "corr_height": float(corr_height),
                            "corr_gradient": float(corr_gradient),
                            "candidate": candidate.copy(),
                            "distances": distances.copy(),
                        }
                    )

    path_x, path_y = path_xy(center, best["azimuth"], best["distances"])
    heatmap = np.max(score_cube, axis=2)
    second_best = _second_best_score(score_cube, azimuths, offsets, speeds, best_index, config)
    navigation = compute_navigation_metrics(
        dem=dem,
        observed_profile=observed,
        path_x_m=path_x,
        path_y_m=path_y,
        azimuth_deg=float(best["azimuth"]),
        speed_mps=float(best["speed"]),
        sample_rate_hz=rate_hz,
        cell_size_m=cell_size_m,
        config=config,
        rho1=float(best_score),
        rho2=float(second_best),
    )

    return CorrelationResult(
        azimuth_deg=float(best["azimuth"]),
        offset_m=float(best["offset"]),
        speed_mps=float(best["speed"]),
        score=float(best_score),
        corr_height=float(best["corr_height"]),
        corr_gradient=float(best["corr_gradient"]),
        confidence=navigation.confidence_label,
        observed_profile=observed,
        candidate_profile=np.asarray(best["candidate"], dtype=float),
        distances_m=np.asarray(best["distances"], dtype=float),
        path_x_m=path_x,
        path_y_m=path_y,
        heatmap=heatmap,
        heatmap_azimuths=azimuths,
        heatmap_offsets_m=offsets,
        heatmap_speeds_mps=speeds,
        second_best_score=float(second_best),
        peak_margin=max(0.0, float(best_score) - float(second_best)),
        confidence_score=navigation.confidence_score,
        navigation=navigation,
    )
