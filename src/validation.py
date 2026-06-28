from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .dem_loader import map_center_m, sample_dem
from .navigation_math import cross_track_unit, wrap_angle_deg
from .nmea_generator import generate_gpgga_radio
from .nmea_parser import RadioAltimeterRecord
from .relief_profile import path_xy
from .terrain_correlator import CorrelationResult, correlate_profile, offset_candidates_m
from .utils import fixed_speed_mps


@dataclass
class LocalizationValidationRow:
    case_id: int
    truth_azimuth_deg: float
    estimated_azimuth_deg: float
    truth_speed_mps: float
    estimated_speed_mps: float
    lateral_drift_m: float
    pos_error_m: float
    delta_azimuth_deg: float
    delta_speed_mps: float
    score: float
    second_best_score: float
    confidence: str
    confidence_score: float


def _config_for_speed(config: dict, speed_mps: float) -> dict:
    out = dict(config)
    out["fixed_speed_kmh"] = float(speed_mps) * 3.6
    analysis = dict(out.get("analysis", {}))
    speed_kmh = float(speed_mps) * 3.6
    analysis["speed_min_kmh"] = max(1.0, speed_kmh * 0.75)
    analysis["speed_max_kmh"] = max(speed_kmh, speed_kmh * 1.25)
    analysis["speed_step_kmh"] = max(2.0, float(analysis.get("speed_step_kmh", 10.0)))
    out["analysis"] = analysis
    return out


def _records_for_path(
    dem: np.ndarray,
    config: dict,
    x_m: np.ndarray,
    y_m: np.ndarray,
    timestamps_s: np.ndarray,
    noise_m: float,
    seed: int,
) -> list[RadioAltimeterRecord]:
    absolute_altitude_m = float(config.get("absolute_altitude_m", 1500.0))
    cell_size_m = float(config.get("cell_size_m", 50.0))
    terrain = sample_dem(dem, x_m, y_m, cell_size_m)
    terrain = np.nan_to_num(terrain, nan=float(np.nanmedian(dem)))
    rng = np.random.default_rng(seed)
    radio = np.maximum(25.0, absolute_altitude_m - terrain + rng.normal(0.0, noise_m, size=terrain.shape))
    records: list[RadioAltimeterRecord] = []
    for timestamp_s, radio_altitude_m in zip(timestamps_s, radio):
        raw = generate_gpgga_radio(float(timestamp_s), float(radio_altitude_m))
        records.append(RadioAltimeterRecord(float(timestamp_s), float(radio_altitude_m), raw))
    return records


def _observed_profile(records: list[RadioAltimeterRecord], config: dict) -> np.ndarray:
    absolute_altitude_m = float(config.get("absolute_altitude_m", 1500.0))
    return np.asarray([absolute_altitude_m - record.radio_altitude_m for record in records], dtype=float)


def _route_length_m(dem: np.ndarray, cell_size_m: float) -> float:
    span_m = min(dem.shape[0], dem.shape[1]) * cell_size_m
    return max(cell_size_m * 80.0, min(span_m * 0.16, cell_size_m * 220.0))


def _valid_path(dem: np.ndarray, cell_size_m: float, x_m: np.ndarray, y_m: np.ndarray) -> bool:
    width_m = dem.shape[1] * cell_size_m
    height_m = dem.shape[0] * cell_size_m
    margin_m = cell_size_m * 2.0
    return bool(
        np.all((x_m >= margin_m) & (x_m <= width_m - margin_m))
        and np.all((y_m >= margin_m) & (y_m <= height_m - margin_m))
    )


def run_localization_validation(
    dem: np.ndarray,
    config: dict,
    cases: int = 5,
    seed: int = 2026,
) -> tuple[list[LocalizationValidationRow], dict[str, float | int | str]]:
    cell_size_m = float(config.get("cell_size_m", 50.0))
    center = map_center_m(dem, cell_size_m)
    points = int(config.get("analysis", {}).get("max_points", 180))
    points = max(32, min(240, points))
    base_speed_mps = fixed_speed_mps(config)
    route_len_m = _route_length_m(dem, cell_size_m)
    rng = np.random.default_rng(seed)
    rows: list[LocalizationValidationRow] = []

    attempts = 0
    while len(rows) < cases and attempts < cases * 30:
        attempts += 1
        case_id = len(rows) + 1
        azimuth_deg = float(rng.uniform(0.0, 360.0))
        speed_mps = float(base_speed_mps * rng.uniform(0.82, 1.18))
        lateral_drift_m = float(rng.choice([-1.0, -0.55, 0.0, 0.55, 1.0]) * cell_size_m * rng.uniform(0.25, 1.1))
        distances_m = np.linspace(-0.5 * route_len_m, 0.5 * route_len_m, points, dtype=float)
        timestamps_s = (distances_m - distances_m[0]) / max(1e-6, speed_mps)
        x_m, y_m = path_xy(center, azimuth_deg, distances_m)
        nx, ny = cross_track_unit(azimuth_deg)
        x_m = x_m + nx * lateral_drift_m
        y_m = y_m + ny * lateral_drift_m
        if not _valid_path(dem, cell_size_m, x_m, y_m):
            continue

        case_config = _config_for_speed(config, speed_mps)
        records = _records_for_path(
            dem,
            case_config,
            x_m,
            y_m,
            timestamps_s,
            noise_m=float(case_config.get("demo", {}).get("radio_noise_m", 1.0)),
            seed=seed + case_id * 17,
        )
        observed = _observed_profile(records, case_config)
        result = correlate_profile(dem, observed, case_config, timestamps_s=timestamps_s)
        est_x, est_y = result.current_xy_m
        truth_x = float(x_m[-1])
        truth_y = float(y_m[-1])
        delta_azimuth = abs(wrap_angle_deg(float(result.azimuth_deg) - azimuth_deg))
        rows.append(
            LocalizationValidationRow(
                case_id=case_id,
                truth_azimuth_deg=azimuth_deg,
                estimated_azimuth_deg=float(result.azimuth_deg),
                truth_speed_mps=speed_mps,
                estimated_speed_mps=float(result.speed_mps),
                lateral_drift_m=lateral_drift_m,
                pos_error_m=float(math.hypot(est_x - truth_x, est_y - truth_y)),
                delta_azimuth_deg=delta_azimuth,
                delta_speed_mps=abs(float(result.speed_mps) - speed_mps),
                score=float(result.score),
                second_best_score=float(result.second_best_score),
                confidence=result.confidence,
                confidence_score=float(result.confidence_score),
            )
        )

    if len(rows) < cases:
        raise ValueError("Не удалось сгенерировать достаточно валидных маршрутов внутри DEM")

    offsets = offset_candidates_m(config, cell_size_m, track_span_m=route_len_m)
    step_m = float(np.min(np.diff(offsets))) if offsets.size > 1 else 0.0
    offset_info: dict[str, float | int | str] = {
        "cell_size_m": cell_size_m,
        "requested_offset_step_m": float(config.get("analysis", {}).get("offset_step_m", 250.0)),
        "effective_offset_step_m": step_m,
        "offset_candidates": int(offsets.size),
        "offset_min_m": float(offsets[0]),
        "offset_max_m": float(offsets[-1]),
        "route_length_m": route_len_m,
    }
    return rows, offset_info


def run_cross_flat_confidence_test(config: dict) -> CorrelationResult:
    test_config = dict(config)
    test_config["cell_size_m"] = 50.0
    test_config["fixed_speed_kmh"] = 72.0
    analysis = dict(test_config.get("analysis", {}))
    analysis.update(
        {
            "offset_min_m": -4500.0,
            "offset_max_m": 4500.0,
            "offset_step_m": 250.0,
            "offset_step_auto_cell": True,
            "speed_candidates_kmh": [72.0],
            "max_points": 180,
        }
    )
    test_config["analysis"] = analysis

    width, height = 420, 260
    x = np.linspace(0.0, 12.0 * math.pi, width, dtype=float)
    dem = (520.0 + 95.0 * np.sin(x) + 30.0 * np.sin(x * 0.37))[None, :]
    dem = np.repeat(dem, height, axis=0).astype(np.float32)

    speed_mps = float(test_config["fixed_speed_kmh"]) / 3.6
    points = int(analysis["max_points"])
    distances_m = np.linspace(-4200.0, 4200.0, points, dtype=float)
    timestamps_s = (distances_m - distances_m[0]) / speed_mps
    center = map_center_m(dem, float(test_config["cell_size_m"]))
    x_m, y_m = path_xy(center, 90.0, distances_m)
    records = _records_for_path(dem, test_config, x_m, y_m, timestamps_s, noise_m=0.3, seed=404)
    observed = _observed_profile(records, test_config)
    return correlate_profile(dem, observed, test_config, timestamps_s=timestamps_s)


def format_validation_table(rows: list[LocalizationValidationRow]) -> str:
    header = (
        "case  pos_error_m  d_az_deg  d_speed_mps  drift_m  "
        "score  second  conf  conf_score"
    )
    lines = [header]
    for row in rows:
        lines.append(
            f"{row.case_id:>4}  "
            f"{row.pos_error_m:>11.1f}  "
            f"{row.delta_azimuth_deg:>8.2f}  "
            f"{row.delta_speed_mps:>11.2f}  "
            f"{row.lateral_drift_m:>7.1f}  "
            f"{row.score:>5.3f}  "
            f"{row.second_best_score:>6.3f}  "
            f"{row.confidence:>6}  "
            f"{row.confidence_score:>10.3f}"
        )
    return "\n".join(lines)
