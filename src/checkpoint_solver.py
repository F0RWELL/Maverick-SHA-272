from __future__ import annotations

import csv
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from .geotiff_loader import (
    GeoTiffDem,
    GeoTiffMetadata,
    inspect_geotiff_metadata,
    load_geotiff_dem_overview,
    read_geotiff_window,
    sample_array_bilinear,
)
from .report import terrain_image
from .terrain_correlator import score_profiles


@dataclass(frozen=True)
class CheckpointResult:
    step_m: float
    speed_mps: float | None
    sample_rate_hz: float | None
    score: float
    corr_height: float
    corr_gradient: float
    distance_m: np.ndarray
    local_x: np.ndarray
    local_y: np.ndarray
    global_x: np.ndarray
    global_y: np.ndarray
    pixel_col: np.ndarray
    pixel_row: np.ndarray
    dem_height_m: np.ndarray
    observed_height_m: np.ndarray
    source_dem: GeoTiffDem | None = field(default=None, repr=False, compare=False)


def load_height_lines(path: Path) -> np.ndarray:
    values: list[float] = []
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        raw = line.strip().replace(",", ".")
        if not raw:
            continue
        for part in raw.split():
            values.append(float(part))
    if len(values) < 3:
        raise ValueError("Файл высот должен содержать минимум 3 значения")
    return np.asarray(values, dtype=float)


def _direction_xy(azimuth_deg: float, coordinate_mode: str) -> tuple[float, float]:
    rad = np.deg2rad(float(azimuth_deg))
    dx = float(np.sin(rad))
    dy = float(np.cos(rad))
    if coordinate_mode == "pixel":
        dy = -dy
    return dx, dy


def _direction_local_m(azimuth_deg: float) -> tuple[float, float]:
    rad = np.deg2rad(float(azimuth_deg))
    return float(np.sin(rad)), float(np.cos(rad))


def _candidate_steps(pixel_size_m: float, points: int, max_distance_m: float) -> np.ndarray:
    if points <= 1:
        return np.asarray([0.0], dtype=float)
    max_step = max_distance_m / max(1, points - 1)
    min_step = max(0.25, min(pixel_size_m * 0.15, max_step))
    coarse = np.linspace(min_step, max_step, 140, dtype=float)
    return coarse


def _trajectory_for_step(
    dem: GeoTiffDem | GeoTiffMetadata,
    start_x: float,
    start_y: float,
    azimuth_deg: float,
    step_m: float,
    points: int,
    coordinate_mode: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    distance = np.arange(points, dtype=float) * float(step_m)
    if dem.affine is None:
        dx, dy = _direction_xy(azimuth_deg, coordinate_mode)
        if coordinate_mode == "pixel":
            pixel_col = float(start_x) + dx * distance
            pixel_row = float(start_y) + dy * distance
            local_x, local_y = dem.pixel_to_map(pixel_col, pixel_row)
            global_x, global_y = local_x.copy(), local_y.copy()
        else:
            local_x = float(start_x) + dx * distance
            local_y = float(start_y) + dy * distance
            global_x, global_y = local_x.copy(), local_y.copy()
            pixel_col, pixel_row = dem.map_to_pixel(local_x, local_y)
        return distance, local_x, local_y, global_x, global_y, pixel_col, pixel_row

    if coordinate_mode == "pixel":
        start_map_x, start_map_y = dem.pixel_to_map(float(start_x), float(start_y))
    else:
        start_map_x, start_map_y = float(start_x), float(start_y)

    start_local_x, start_local_y = dem.map_to_local_m(start_map_x, start_map_y)
    dx, dy = _direction_local_m(azimuth_deg)
    local_x = float(start_local_x) + dx * distance
    local_y = float(start_local_y) + dy * distance
    global_x, global_y = dem.local_m_to_map(local_x, local_y)
    pixel_col, pixel_row = dem.map_to_pixel(global_x, global_y)
    return distance, local_x, local_y, global_x, global_y, pixel_col, pixel_row


def _sample_geotiff_window(
    geotiff_path: Path,
    metadata: GeoTiffMetadata,
    pixel_col: np.ndarray,
    pixel_row: np.ndarray,
) -> np.ndarray:
    cols = np.asarray(pixel_col, dtype=float)
    rows = np.asarray(pixel_row, dtype=float)
    out = np.full(np.broadcast(cols, rows).shape, np.nan, dtype=float)
    finite = np.isfinite(cols) & np.isfinite(rows)
    if not np.any(finite):
        return out

    left = max(0, int(np.floor(float(np.nanmin(cols[finite])))) - 2)
    top = max(0, int(np.floor(float(np.nanmin(rows[finite])))) - 2)
    right = min(metadata.width, int(np.ceil(float(np.nanmax(cols[finite])))) + 3)
    bottom = min(metadata.height, int(np.ceil(float(np.nanmax(rows[finite])))) + 3)
    if right - left < 2 or bottom - top < 2:
        return out

    data = read_geotiff_window(geotiff_path, left, top, right, bottom, metadata=metadata)
    sampled = sample_array_bilinear(data, cols - left, rows - top)
    out[finite] = sampled[finite]
    return out


def solve_checkpoint_trajectory(
    heights_m: np.ndarray,
    geotiff_path: Path,
    start_x: float,
    start_y: float,
    azimuth_deg: float,
    coordinate_mode: str = "map",
    step_m: float | None = None,
    speed_mps: float | None = None,
    sample_rate_hz: float | None = None,
    max_distance_m: float = 10_000.0,
    config: dict | None = None,
) -> CheckpointResult:
    if coordinate_mode not in {"map", "pixel"}:
        raise ValueError("coordinate_mode должен быть 'map' или 'pixel'")
    metadata = inspect_geotiff_metadata(geotiff_path)
    if metadata.is_rgb:
        raise ValueError(
            "GeoTIFF содержит RGB-картинку, а не матрицу высот. "
            "Для checkpoint нужен DEM GeoTIFF с одним каналом высот."
        )
    observed = np.asarray(heights_m, dtype=float)
    analysis_config = config or {}
    if step_m is None and speed_mps is not None and sample_rate_hz is not None:
        if float(speed_mps) > 0.0 and float(sample_rate_hz) > 0.0:
            step_m = float(speed_mps) / float(sample_rate_hz)
    if step_m is not None and float(step_m) > 0.0:
        steps = np.asarray([float(step_m)], dtype=float)
    else:
        steps = _candidate_steps(metadata.pixel_size_m(), observed.size, float(max_distance_m))

    def evaluate_steps(candidate_steps: np.ndarray, current_best):
        best_local = current_best
        for candidate_step in candidate_steps:
            distance, local_x, local_y, global_x, global_y, pixel_col, pixel_row = _trajectory_for_step(
                metadata,
                start_x,
                start_y,
                azimuth_deg,
                float(candidate_step),
                observed.size,
                coordinate_mode,
            )
            if distance[-1] > max_distance_m + 1e-6:
                continue
            candidate = _sample_geotiff_window(geotiff_path, metadata, pixel_col, pixel_row)
            finite_fraction = float(np.mean(np.isfinite(candidate)))
            if finite_fraction < 0.85:
                continue
            score, corr_height, corr_gradient = score_profiles(observed, candidate, analysis_config)
            score *= finite_fraction
            if best_local is None or score > best_local[0]:
                best_local = (
                    float(score),
                    float(corr_height),
                    float(corr_gradient),
                    float(candidate_step),
                    distance,
                    local_x,
                    local_y,
                    global_x,
                    global_y,
                    pixel_col,
                    pixel_row,
                    candidate,
                )
        return best_local

    best: tuple[
        float,
        float,
        float,
        float,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
    ] | None = None
    best = evaluate_steps(steps, best)
    if step_m is None and best is not None and steps.size > 1:
        coarse_delta = float(np.median(np.diff(steps)))
        lo = max(float(steps[0]), float(best[3]) - coarse_delta)
        hi = min(float(steps[-1]), float(best[3]) + coarse_delta)
        best = evaluate_steps(np.linspace(lo, hi, 121, dtype=float), best)
    if step_m is None and best is not None and steps.size > 1:
        fine_delta = max(0.02, float(np.median(np.diff(steps))) / 80.0)
        lo = max(float(steps[0]), float(best[3]) - fine_delta)
        hi = min(float(steps[-1]), float(best[3]) + fine_delta)
        best = evaluate_steps(np.linspace(lo, hi, 81, dtype=float), best)

    if best is None:
        raise ValueError("Не удалось построить траекторию: профиль выходит за границы GeoTIFF")

    (
        score,
        corr_height,
        corr_gradient,
        best_step,
        distance,
        local_x,
        local_y,
        global_x,
        global_y,
        pixel_col,
        pixel_row,
        candidate,
    ) = best
    return CheckpointResult(
        step_m=best_step,
        speed_mps=float(speed_mps) if speed_mps is not None else None,
        sample_rate_hz=float(sample_rate_hz) if sample_rate_hz is not None else None,
        score=score,
        corr_height=corr_height,
        corr_gradient=corr_gradient,
        distance_m=distance,
        local_x=local_x,
        local_y=local_y,
        global_x=global_x,
        global_y=global_y,
        pixel_col=pixel_col,
        pixel_row=pixel_row,
        dem_height_m=np.asarray(candidate, dtype=float),
        observed_height_m=observed,
        source_dem=None,
    )


def export_checkpoint_result(output_dir: Path, geotiff_path: Path, result: CheckpointResult) -> list[Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "trajectory.csv"
    json_path = output_dir / "trajectory_result.json"
    png_path = output_dir / "trajectory_preview.png"

    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(
            [
                "index",
                "distance_m",
                "local_x",
                "local_y",
                "global_x",
                "global_y",
                "pixel_col",
                "pixel_row",
                "observed_height_m",
                "dem_height_m",
                "height_error_m",
            ]
        )
        for idx in range(result.distance_m.size):
            dem_h = float(result.dem_height_m[idx])
            obs_h = float(result.observed_height_m[idx])
            writer.writerow(
                [
                    idx,
                    f"{result.distance_m[idx]:.3f}",
                    f"{result.local_x[idx]:.3f}",
                    f"{result.local_y[idx]:.3f}",
                    f"{result.global_x[idx]:.8f}",
                    f"{result.global_y[idx]:.8f}",
                    f"{result.pixel_col[idx]:.3f}",
                    f"{result.pixel_row[idx]:.3f}",
                    f"{obs_h:.3f}",
                    f"{dem_h:.3f}",
                    f"{obs_h - dem_h:.3f}",
                ]
            )

    summary = {
        "step_m": round(result.step_m, 5),
        "speed_mps": round(float(result.speed_mps), 5) if result.speed_mps is not None else None,
        "speed_kmh": round(float(result.speed_mps) * 3.6, 5) if result.speed_mps is not None else None,
        "sample_rate_hz": round(float(result.sample_rate_hz), 5) if result.sample_rate_hz is not None else None,
        "total_distance_m": round(float(result.distance_m[-1]), 3),
        "points": int(result.distance_m.size),
        "correlation_score": round(result.score, 5),
        "corr_height": round(result.corr_height, 5),
        "corr_gradient": round(result.corr_gradient, 5),
        "start": {
            "local_x": round(float(result.local_x[0]), 3),
            "local_y": round(float(result.local_y[0]), 3),
            "global_x": round(float(result.global_x[0]), 8),
            "global_y": round(float(result.global_y[0]), 8),
        },
        "end": {
            "local_x": round(float(result.local_x[-1]), 3),
            "local_y": round(float(result.local_y[-1]), 3),
            "global_x": round(float(result.global_x[-1]), 8),
            "global_y": round(float(result.global_y[-1]), 8),
        },
    }
    json_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    save_checkpoint_preview(png_path, geotiff_path, result)
    return [csv_path, json_path, png_path]


def save_checkpoint_preview(path: Path, geotiff_path: Path, result: CheckpointResult) -> None:
    metadata = inspect_geotiff_metadata(geotiff_path)
    finite = np.isfinite(result.pixel_col) & np.isfinite(result.pixel_row)
    if np.any(finite):
        min_col = float(np.nanmin(result.pixel_col[finite]))
        max_col = float(np.nanmax(result.pixel_col[finite]))
        min_row = float(np.nanmin(result.pixel_row[finite]))
        max_row = float(np.nanmax(result.pixel_row[finite]))
        route_span_px = max(max_col - min_col, max_row - min_row)
        margin_px = max(96, int(route_span_px * 0.45), int(1200.0 / max(1e-6, metadata.pixel_size_m())))
        left = max(0, int(np.floor(min_col)) - margin_px)
        right = min(metadata.width, int(np.ceil(max_col)) + margin_px)
        top = max(0, int(np.floor(min_row)) - margin_px)
        bottom = min(metadata.height, int(np.ceil(max_row)) + margin_px)
        data = read_geotiff_window(geotiff_path, left, top, right, bottom, metadata=metadata)
        if data.size == 0 or min(data.shape) < 2:
            left, top, right, bottom = 0, 0, metadata.width, metadata.height
            data = load_geotiff_dem_overview(geotiff_path, max_pixels=2_000_000).data
    else:
        left, top, right, bottom = 0, 0, metadata.width, metadata.height
        data = load_geotiff_dem_overview(geotiff_path, max_pixels=2_000_000).data

    image = terrain_image(data, max_pixels=2_000_000).resize((1000, 680), Image.Resampling.LANCZOS)
    draw = ImageDraw.Draw(image)
    points = [
        (
            int((float(c) - left) / max(1, right - left) * image.width),
            int((float(r) - top) / max(1, bottom - top) * image.height),
        )
        for c, r in zip(result.pixel_col, result.pixel_row)
        if np.isfinite(c) and np.isfinite(r)
    ]
    if len(points) > 1:
        draw.line(points, fill=(3, 18, 26), width=7)
        draw.line(points, fill=(36, 216, 232), width=4)
        sx, sy = points[0]
        ex, ey = points[-1]
        draw.ellipse((sx - 8, sy - 8, sx + 8, sy + 8), fill=(52, 211, 107), outline=(255, 255, 255), width=2)
        draw.ellipse((ex - 8, ey - 8, ex + 8, ey + 8), fill=(228, 54, 73), outline=(255, 255, 255), width=2)
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path)
