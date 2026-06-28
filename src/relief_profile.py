from __future__ import annotations

from typing import Sequence

import numpy as np

from .dem_loader import map_center_m, sample_dem
from .nmea_parser import RadioAltimeterRecord


def direction_vector(azimuth_deg: float) -> tuple[float, float]:
    rad = np.deg2rad(azimuth_deg)
    return float(np.sin(rad)), float(-np.cos(rad))


def path_xy(
    center_xy_m: tuple[float, float],
    azimuth_deg: float,
    distances_m: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    dx, dy = direction_vector(azimuth_deg)
    x = center_xy_m[0] + dx * distances_m
    y = center_xy_m[1] + dy * distances_m
    return x, y


def sample_profile(
    dem: np.ndarray,
    azimuth_deg: float,
    distances_m: np.ndarray,
    cell_size_m: float,
    center_xy_m: tuple[float, float] | None = None,
) -> np.ndarray:
    if center_xy_m is None:
        center_xy_m = map_center_m(dem, cell_size_m)
    x, y = path_xy(center_xy_m, azimuth_deg, distances_m)
    return sample_dem(dem, x, y, cell_size_m)


def build_observed_profile(
    records: Sequence[RadioAltimeterRecord | dict],
    absolute_altitude_m: float,
) -> np.ndarray:
    values: list[float] = []
    for record in records:
        if isinstance(record, dict):
            radio_altitude_m = float(record["radio_altitude_m"])
        else:
            radio_altitude_m = float(record.radio_altitude_m)
        values.append(absolute_altitude_m - radio_altitude_m)
    return np.asarray(values, dtype=float)
