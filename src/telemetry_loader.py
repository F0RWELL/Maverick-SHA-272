from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from .dem_loader import map_center_m
from .nmea_generator import generate_gpgga_radio
from .nmea_parser import RadioAltimeterRecord
from .relief_profile import path_xy, sample_profile
from .utils import fixed_speed_mps


def demo_distances_m(config: dict, dem: np.ndarray | None = None) -> np.ndarray:
    demo = config.get("demo", {})
    points = int(demo.get("points", 180))
    rate_hz = float(config.get("sample_rate_hz", 5.0))
    speed_step_m = fixed_speed_mps(config) / max(1e-6, rate_hz)
    cell_size_m = float(config.get("cell_size_m", 50.0))

    overview_mode = cell_size_m >= 500.0 and cell_size_m > speed_step_m * 8.0
    if overview_mode:
        step_m = max(speed_step_m, cell_size_m * 2.0)
        if dem is not None:
            map_span_m = min(dem.shape[1] * cell_size_m, dem.shape[0] * cell_size_m)
            step_m = min(step_m, map_span_m * 0.18 / max(1, points - 1))
        offset_m = float(demo.get("overview_offset_m", -0.5 * step_m * (points - 1)))
    else:
        step_m = speed_step_m
        offset_m = float(demo.get("true_offset_m", -2100.0))

    return offset_m + np.arange(points, dtype=float) * step_m


def radio_altimeter_error_m(
    distances_m: np.ndarray,
    config: dict,
    total_distance_m: float | None = None,
) -> np.ndarray:
    demo = config.get("demo", {})
    distances = np.asarray(distances_m, dtype=float)
    if distances.size == 0:
        return np.asarray([], dtype=float)
    if total_distance_m is None:
        total_distance_m = float(np.nanmax(distances) - np.nanmin(distances))
    total = max(1.0, float(total_distance_m))
    start = float(np.nanmin(distances))
    t = np.clip((distances - start) / total, 0.0, 1.0)

    bias_m = float(demo.get("radio_bias_m", 0.0))
    drift_m = max(0.0, float(demo.get("radio_profile_drift_m", 0.0)))
    noise_m = max(0.0, float(demo.get("radio_noise_m", 0.0)))
    tau_fraction = max(0.05, float(demo.get("radio_drift_tau_fraction", 0.35)))
    first_order_response = 1.0 - np.exp(-t / tau_fraction)
    thermal_relaxation = t * (1.0 - t)
    low_frequency_error = drift_m * (0.15 + 0.78 * first_order_response - 0.18 * thermal_relaxation)
    slow_measurement_error = noise_m * (0.35 * (t - 0.5) + 0.08 * (t * t * (3.0 - 2.0 * t) - 0.5))
    return bias_m + low_frequency_error + slow_measurement_error


def generate_demo_telemetry(dem: np.ndarray, config: dict) -> tuple[list[RadioAltimeterRecord], list[str]]:
    demo = config.get("demo", {})
    absolute_altitude_m = float(config.get("absolute_altitude_m", 1500.0))
    cell_size_m = float(config.get("cell_size_m", 50.0))
    rate_hz = float(config.get("sample_rate_hz", 5.0))
    azimuth = float(demo.get("true_azimuth_deg", 74.0))
    quantization_m = max(0.0, float(demo.get("radio_quantization_m", 0.0)))

    distances = demo_distances_m(config, dem)
    points = int(distances.size)
    time_s = np.arange(points, dtype=float) / rate_hz
    terrain = sample_profile(dem, azimuth, distances, cell_size_m, map_center_m(dem, cell_size_m))
    terrain = np.nan_to_num(terrain, nan=float(np.nanmedian(dem)))
    sensor_error = radio_altimeter_error_m(distances, config)
    radio = absolute_altitude_m - terrain + sensor_error
    if quantization_m > 0.0:
        radio = np.round(radio / quantization_m) * quantization_m
    radio = np.maximum(radio, 25.0)

    lines: list[str] = []
    records: list[RadioAltimeterRecord] = []
    for timestamp_s, radio_altitude_m in zip(time_s, radio):
        line = generate_gpgga_radio(float(timestamp_s), float(radio_altitude_m))
        lines.append(line)
        records.append(RadioAltimeterRecord(float(timestamp_s), float(radio_altitude_m), line))
    return records, lines


def save_nmea(path: Path, lines: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def save_telemetry_csv(
    path: Path,
    records: list[RadioAltimeterRecord],
    absolute_altitude_m: float,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["timestamp_s", "absolute_altitude_m", "radio_altitude_m", "terrain_altitude_m"])
        for record in records:
            terrain = absolute_altitude_m - record.radio_altitude_m
            writer.writerow(
                [
                    f"{record.timestamp_s:.3f}",
                    f"{absolute_altitude_m:.3f}",
                    f"{record.radio_altitude_m:.3f}",
                    f"{terrain:.3f}",
                ]
            )


def load_telemetry_csv(path: Path) -> list[dict[str, float]]:
    rows: list[dict[str, float]] = []
    with path.open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            rows.append({key: float(value) for key, value in row.items() if value not in {None, ""}})
    return rows


def current_track_xy(
    dem: np.ndarray,
    azimuth_deg: float,
    offset_m: float,
    speed_mps: float,
    points: int,
    rate_hz: float,
    cell_size_m: float,
) -> tuple[np.ndarray, np.ndarray]:
    distances = offset_m + np.arange(points, dtype=float) / rate_hz * speed_mps
    return path_xy(map_center_m(dem, cell_size_m), azimuth_deg, distances)
