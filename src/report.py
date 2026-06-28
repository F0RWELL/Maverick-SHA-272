from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from .dem_loader import save_dem
from .terrain_correlator import CorrelationResult
from .telemetry_loader import save_telemetry_csv


def _lerp_color(a: tuple[int, int, int], b: tuple[int, int, int], t: float) -> tuple[int, int, int]:
    return tuple(int(a[i] + (b[i] - a[i]) * t) for i in range(3))


def terrain_image(dem: np.ndarray, max_pixels: int = 4_000_000) -> Image.Image:
    if dem.size > max_pixels:
        stride = int(np.ceil(np.sqrt(dem.size / max_pixels)))
        dem = dem[::stride, ::stride]

    stops = [
        (0.00, (38, 96, 55)),
        (0.18, (74, 132, 67)),
        (0.36, (145, 154, 78)),
        (0.55, (190, 154, 84)),
        (0.74, (159, 125, 92)),
        (0.90, (192, 184, 153)),
        (1.00, (245, 246, 231)),
    ]
    dem_values = dem.astype(np.float32, copy=False)
    display_values = dem_values
    has_bathymetry = float(np.nanmin(dem_values)) < -500.0 and float(np.nanmax(dem_values)) > 500.0
    if has_bathymetry:
        display_values = np.maximum(dem_values, 0.0)
    finite = display_values[np.isfinite(display_values)]
    low = float(np.percentile(finite, 1.0)) if finite.size else 0.0
    high = float(np.percentile(finite, 99.6)) if finite.size else 1.0
    values = np.clip((display_values - low) / max(1e-6, high - low), 0.0, 1.0)
    rgb = np.zeros((*dem.shape, 3), dtype=np.uint8)
    for i in range(len(stops) - 1):
        left, c1 = stops[i]
        right, c2 = stops[i + 1]
        mask = (values >= left) & (values <= right)
        t = np.clip((values[mask] - left) / max(1e-9, right - left), 0.0, 1.0)
        for channel in range(3):
            rgb[..., channel][mask] = (
                c1[channel] + (c2[channel] - c1[channel]) * t
            ).astype(np.uint8)
    if has_bathymetry:
        water = dem_values < 0.0
        depth = np.clip((-dem_values[water]) / 6000.0, 0.0, 1.0)
        shallow = np.array((26, 88, 116), dtype=np.float32)
        deep = np.array((6, 28, 54), dtype=np.float32)
        rgb[water] = (shallow * (1.0 - depth[:, None]) + deep * depth[:, None]).astype(np.uint8)
    if dem.size > 8_000_000:
        return Image.fromarray(rgb, mode="RGB")

    gy, gx = np.gradient(dem_values)
    slope = np.pi / 2.0 - np.arctan(np.hypot(gx, gy))
    aspect = np.arctan2(-gx, gy)
    altitude = np.float32(np.deg2rad(45.0))
    azimuth = np.float32(np.deg2rad(315.0))
    shade = (
        np.sin(altitude) * np.sin(slope)
        + np.cos(altitude) * np.cos(slope) * np.cos(azimuth - aspect)
    )
    shade = (shade - float(np.nanmin(shade))) / (float(np.nanmax(shade) - np.nanmin(shade)) or 1.0)
    lit = rgb.astype(float) * (0.58 + 0.55 * shade[..., None])
    return Image.fromarray(np.clip(lit, 0, 255).astype(np.uint8), mode="RGB")


def _smooth_heatmap_values(values: np.ndarray, passes: int = 2) -> np.ndarray:
    out = np.asarray(values, dtype=np.float32)
    if out.ndim != 2 or min(out.shape) < 3:
        return out
    for _ in range(max(0, int(passes))):
        padded = np.pad(out, ((1, 1), (1, 1)), mode="edge")
        out = (
            padded[:-2, :-2]
            + 2.0 * padded[:-2, 1:-1]
            + padded[:-2, 2:]
            + 2.0 * padded[1:-1, :-2]
            + 4.0 * padded[1:-1, 1:-1]
            + 2.0 * padded[1:-1, 2:]
            + padded[2:, :-2]
            + 2.0 * padded[2:, 1:-1]
            + padded[2:, 2:]
        ) / 16.0
    return out


def heatmap_image(heatmap: np.ndarray) -> Image.Image:
    raw = np.asarray(heatmap, dtype=float)
    if raw.ndim != 2 or raw.size == 0:
        raw = np.zeros((2, 2), dtype=float)
    value = np.clip(raw, 0.0, 1.0)
    finite = value[np.isfinite(value)]
    if finite.size:
        positive = finite[finite > 1e-9]
        floor = float(np.percentile(positive, 2.0)) * 0.72 if positive.size else float(np.percentile(finite, 5.0))
        value = np.where(np.isfinite(value), value, floor)
        value = np.where(value <= 1e-9, floor, value)
        value = _smooth_heatmap_values(value, passes=2)
        finite = value[np.isfinite(value)]
        low = float(np.percentile(finite, 3.0))
        high = float(np.percentile(finite, 99.7))
    else:
        value = np.zeros((2, 2), dtype=float)
        low, high = 0.0, 1.0
    if high <= low + 1e-6:
        high = low + 1.0
    value = np.clip((value - low) / max(1e-6, high - low), 0.0, 1.0)

    min_w = 420
    min_h = 240
    if value.shape[1] < min_w or value.shape[0] < min_h:
        scale = max(min_w / max(1, value.shape[1]), min_h / max(1, value.shape[0]))
        target = (max(2, int(value.shape[1] * scale)), max(2, int(value.shape[0] * scale)))
        scalar = Image.fromarray(np.uint8(np.clip(value, 0.0, 1.0) * 255), mode="L")
        scalar = scalar.resize(target, Image.Resampling.BICUBIC).filter(ImageFilter.GaussianBlur(radius=0.45))
        value = np.asarray(scalar, dtype=np.float32) / 255.0
    value = np.clip(value, 0.0, 1.0) ** 0.78

    stops = [
        (0.00, (25, 48, 76)),
        (0.14, (31, 88, 146)),
        (0.30, (32, 143, 184)),
        (0.48, (48, 182, 146)),
        (0.68, (206, 207, 86)),
        (0.86, (235, 127, 58)),
        (1.00, (229, 53, 70)),
    ]
    rgb = np.zeros((*value.shape, 3), dtype=np.uint8)
    for i in range(len(stops) - 1):
        left, c1 = stops[i]
        right, c2 = stops[i + 1]
        mask = (value >= left) & (value <= right)
        t = np.clip((value[mask] - left) / max(1e-9, right - left), 0.0, 1.0)
        for channel in range(3):
            rgb[..., channel][mask] = (
                c1[channel] + (c2[channel] - c1[channel]) * t
            ).astype(np.uint8)
    return Image.fromarray(rgb, mode="RGB")


def save_map_preview(path: Path, dem: np.ndarray, result: CorrelationResult, cell_size_m: float) -> None:
    image = terrain_image(dem).resize((900, 520), Image.Resampling.LANCZOS)
    image = image.filter(ImageFilter.UnsharpMask(radius=1.4, percent=130, threshold=2))
    draw = ImageDraw.Draw(image)
    height, width = dem.shape

    def to_px(x_m: float, y_m: float) -> tuple[int, int]:
        return int(x_m / (width * cell_size_m) * image.width), int(
            y_m / (height * cell_size_m) * image.height
        )

    planned_x = result.planned_path_x_m
    planned_y = result.planned_path_y_m
    planned_points = (
        [to_px(float(x), float(y)) for x, y in zip(planned_x, planned_y)]
        if planned_x is not None and planned_y is not None
        else []
    )
    estimated_points = [to_px(float(x), float(y)) for x, y in zip(result.path_x_m, result.path_y_m)]
    if len(planned_points) > 1:
        draw.line(planned_points, fill=(5, 18, 24), width=7)
        draw.line(planned_points, fill=(0, 210, 230), width=4)
    if len(estimated_points) > 1:
        draw.line(estimated_points, fill=(5, 18, 24), width=5)
        draw.line(estimated_points, fill=(255, 176, 72), width=3)
    if planned_points:
        draw.ellipse((planned_points[0][0] - 7, planned_points[0][1] - 7, planned_points[0][0] + 7, planned_points[0][1] + 7), fill=(60, 220, 80))
        draw.rectangle((planned_points[-1][0] - 7, planned_points[-1][1] - 7, planned_points[-1][0] + 7, planned_points[-1][1] + 7), fill=(220, 30, 50))
    elif estimated_points:
        draw.ellipse((estimated_points[0][0] - 7, estimated_points[0][1] - 7, estimated_points[0][0] + 7, estimated_points[0][1] + 7), fill=(60, 220, 80))
    if estimated_points:
        x, y = estimated_points[-1]
        draw.ellipse((x - 8, y - 8, x + 8, y + 8), outline=(255, 245, 220), width=3)
    image.save(path)


def save_profile_preview(path: Path, result: CorrelationResult) -> None:
    width, height = 900, 320
    image = Image.new("RGB", (width, height), (8, 18, 28))
    draw = ImageDraw.Draw(image)
    pad = 46
    draw.rectangle((pad, 20, width - 20, height - pad), outline=(38, 55, 70))

    observed = result.observed_profile
    candidate = result.candidate_profile
    all_values = np.concatenate([observed, candidate])
    lo = float(np.nanmin(all_values))
    hi = float(np.nanmax(all_values))
    span = hi - lo or 1.0

    def points(values: np.ndarray) -> list[tuple[int, int]]:
        pts = []
        for idx, value in enumerate(values):
            x = pad + idx / max(1, values.size - 1) * (width - pad - 22)
            y = height - pad - (float(value) - lo) / span * (height - pad - 24)
            pts.append((int(x), int(y)))
        return pts

    draw.line(points(observed), fill=(55, 220, 230), width=3)
    draw.line(points(candidate), fill=(230, 202, 95), width=3)
    image.save(path)


def export_analysis(
    output_dir: Path,
    dem: np.ndarray,
    result: CorrelationResult,
    records: list,
    config: dict,
) -> list[Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    absolute_altitude_m = float(config.get("absolute_altitude_m", 1500.0))
    cell_size_m = float(config.get("cell_size_m", 50.0))

    result_path = output_dir / "result.json"
    result_path.write_text(
        json.dumps(result.to_dict(), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    telemetry_path = output_dir / "telemetry_out.csv"
    save_telemetry_csv(telemetry_path, records, absolute_altitude_m)

    report_path = output_dir / "report.txt"
    nav = result.navigation
    nav_lines = []
    if nav is not None:
        nav_lines = [
            f"Second peak: {result.second_best_score:.3f}",
            f"Peak margin: {result.peak_margin:.3f}",
            f"Confidence score: {result.confidence_score:.3f}",
            f"Lookahead: {nav.lookahead_m:.1f} m",
            f"L_est/L_dyn/L_delay/L_sample: {nav.l_est_m:.1f} / {nav.l_dyn_m:.1f} / {nav.l_delay_m:.1f} / {nav.l_sample_m:.1f} m",
            f"Desired course: {nav.psi_des_deg:.1f} deg",
            f"Limited command course: {nav.psi_cmd_deg:.1f} deg",
            f"Effective sigma_h: {nav.sigma_h_m:.2f} m",
            f"Terrain std / gradient std: {nav.terrain_std_m:.2f} m / {nav.terrain_gradient_std_m:.2f} m",
            f"Cross-track error: {nav.e_cross_m:.1f} m",
            f"Cross observability confidence: {nav.confidence_cross:.3f}",
            f"g_perp_bar_sq: {nav.g_perp_bar_sq:.8f}",
        ]
    report_path.write_text(
        "\n".join(
            [
                "МАВЕРИК report",
                "Read-only dashboard: no drone control commands were generated.",
                f"Score: {result.score:.3f}",
                f"Confidence: {result.confidence}",
                f"Azimuth: {result.azimuth_deg:.1f} deg",
                f"Speed: {result.speed_mps * 3.6:.1f} km/h ({result.speed_mps:.2f} m/s)",
                f"Offset: {result.offset_m:.1f} m",
                *nav_lines,
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    dem_path = output_dir / "dem.npy"
    save_dem(dem_path, dem)

    heatmap_path = output_dir / "correlation_heatmap.png"
    heatmap_image(result.heatmap).resize((640, 360), Image.Resampling.LANCZOS).save(heatmap_path)

    map_path = output_dir / "map_preview.png"
    save_map_preview(map_path, dem, result, cell_size_m)

    profile_path = output_dir / "profile_preview.png"
    save_profile_preview(profile_path, result)

    return [result_path, telemetry_path, report_path, dem_path, heatmap_path, map_path, profile_path]
