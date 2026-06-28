from __future__ import annotations

import csv
from pathlib import Path

import numpy as np


def generate_demo_dem(config: dict) -> np.ndarray:
    demo = config.get("demo", {})
    width = int(demo.get("dem_width", 720))
    height = int(demo.get("dem_height", 440))

    y, x = np.mgrid[0:height, 0:width]
    nx = x / max(1, width - 1)
    ny = y / max(1, height - 1)

    terrain = (
        0.38 * np.sin(nx * 18.0 + ny * 5.0)
        + 0.22 * np.cos(nx * 8.0 - ny * 14.0)
        + 0.16 * np.sin((nx + ny) * 22.0)
    )

    hills = [
        (0.25, 0.35, 0.10, 0.18, 1.20),
        (0.55, 0.45, 0.13, 0.12, 1.60),
        (0.73, 0.28, 0.11, 0.14, 1.10),
        (0.42, 0.76, 0.18, 0.10, -0.80),
        (0.82, 0.72, 0.20, 0.16, -0.55),
    ]
    for cx, cy, sx, sy, amp in hills:
        terrain += amp * np.exp(-(((nx - cx) / sx) ** 2 + ((ny - cy) / sy) ** 2))

    ridge = np.exp(-((ny - (0.52 + 0.08 * np.sin(nx * 15.0))) / 0.08) ** 2)
    terrain += 0.75 * ridge
    deterministic_texture = (
        0.020 * np.sin(nx * 54.0 + ny * 31.0)
        + 0.014 * np.cos(nx * 73.0 - ny * 47.0)
        + 0.010 * np.sin((nx * 91.0 + ny * 63.0))
    )
    terrain += deterministic_texture

    terrain -= float(np.nanmin(terrain))
    peak = float(np.nanmax(terrain)) or 1.0
    terrain = 160.0 + (terrain / peak) * 1120.0
    return terrain.astype(np.float32)


def load_dem(path: Path | None, config: dict, max_pixels: int | None = None) -> np.ndarray:
    if path is None:
        return generate_demo_dem(config)

    suffix = path.suffix.lower()
    if suffix == ".npy":
        dem = np.load(path)
    elif suffix in {".tif", ".tiff"}:
        from .geotiff_loader import load_geotiff_dem, load_geotiff_dem_overview

        geotiff = (
            load_geotiff_dem_overview(path, max_pixels=max_pixels)
            if max_pixels is not None
            else load_geotiff_dem(path)
        )
        dem = geotiff.data
        config["cell_size_m"] = geotiff.pixel_size_m()
        if geotiff.overview_factor > 1:
            config["dem_overview_factor"] = int(geotiff.overview_factor)
        else:
            config.pop("dem_overview_factor", None)
    elif suffix in {".csv", ".txt"}:
        rows: list[list[float]] = []
        with path.open("r", encoding="utf-8-sig", newline="") as fh:
            reader = csv.reader(fh)
            for row in reader:
                if row:
                    rows.append([float(cell) for cell in row])
        dem = np.array(rows, dtype=np.float32)
    else:
        raise ValueError("Поддерживаются DEM-файлы .npy, .csv, .txt, .tif или .tiff")

    if dem.ndim != 2 or min(dem.shape) < 4:
        raise ValueError("DEM должен быть двумерной матрицей высот")
    return dem.astype(np.float32)


def save_dem(path: Path, dem: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, dem.astype(np.float32))


def map_size_m(dem: np.ndarray, cell_size_m: float) -> tuple[float, float]:
    height, width = dem.shape
    return width * cell_size_m, height * cell_size_m


def map_center_m(dem: np.ndarray, cell_size_m: float) -> tuple[float, float]:
    width_m, height_m = map_size_m(dem, cell_size_m)
    return width_m / 2.0, height_m / 2.0


def sample_dem(dem: np.ndarray, x_m: np.ndarray, y_m: np.ndarray, cell_size_m: float) -> np.ndarray:
    x = np.asarray(x_m, dtype=float) / cell_size_m
    y = np.asarray(y_m, dtype=float) / cell_size_m

    x0 = np.floor(x).astype(int)
    y0 = np.floor(y).astype(int)
    x1 = x0 + 1
    y1 = y0 + 1

    valid = (x0 >= 0) & (y0 >= 0) & (x1 < dem.shape[1]) & (y1 < dem.shape[0])
    out = np.full(np.broadcast(x, y).shape, np.nan, dtype=float)
    if not np.any(valid):
        return out

    xv = x[valid]
    yv = y[valid]
    x0v = x0[valid]
    y0v = y0[valid]
    x1v = x1[valid]
    y1v = y1[valid]
    wx = xv - x0v
    wy = yv - y0v

    top = dem[y0v, x0v] * (1.0 - wx) + dem[y0v, x1v] * wx
    bottom = dem[y1v, x0v] * (1.0 - wx) + dem[y1v, x1v] * wx
    out[valid] = top * (1.0 - wy) + bottom * wy
    return out
