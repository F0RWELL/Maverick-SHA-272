from __future__ import annotations

import math
import ssl
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image
from PIL.TiffImagePlugin import ImageFileDirectory_v2

from .geotiff_loader import (
    GEOKEY_DIRECTORY_TAG,
    MODEL_PIXEL_SCALE_TAG,
    MODEL_TIEPOINT_TAG,
    _affine_from_tags,
    _geokeys,
    sample_array_bilinear,
)
from .terrain_tiles import TILE_SIZE, terrarium_to_elevation


GEO_DOUBLE_PARAMS_TAG = 34736
GEO_ASCII_PARAMS_TAG = 34737
MAX_LAT = 85.05112878


def _lon_to_global_px(lon_deg: np.ndarray | float, zoom: int) -> np.ndarray:
    lon = np.asarray(lon_deg, dtype=float)
    return (lon + 180.0) / 360.0 * (2**int(zoom)) * TILE_SIZE


def _lat_to_global_py(lat_deg: np.ndarray | float, zoom: int) -> np.ndarray:
    lat = np.clip(np.asarray(lat_deg, dtype=float), -MAX_LAT, MAX_LAT)
    lat_rad = np.deg2rad(lat)
    return (
        1.0
        - np.log(np.tan(lat_rad) + 1.0 / np.cos(lat_rad)) / math.pi
    ) / 2.0 * (2**int(zoom)) * TILE_SIZE


def _read_wgs84_bounds(path: Path) -> tuple[float, float, float, float, int, int]:
    with Image.open(path) as image:
        width, height = image.size
        affine = _affine_from_tags(image)
        keys = _geokeys(image)
    if affine is None:
        raise ValueError("В GeoTIFF нет ModelPixelScale/ModelTiepoint, границы не прочитать")
    epsg = keys.get(3072) or keys.get(2048)
    model_type = keys.get(1024)
    if epsg != 4326 and model_type != 2:
        raise ValueError("Автосборка DEM сейчас поддерживает GeoTIFF в WGS84/EPSG:4326")
    a, b, c, d, e, f = affine
    if abs(b) > 1e-12 or abs(d) > 1e-12:
        raise ValueError("Повернутые GeoTIFF пока не поддерживаются")
    west = float(c)
    east = float(c + a * width)
    north = float(f)
    south = float(f + e * height)
    if east < west:
        west, east = east, west
    if north < south:
        south, north = north, south
    return west, south, east, north, int(width), int(height)


def _load_terrarium_tile(project_root: Path, z: int, x: int, y: int) -> np.ndarray | None:
    path = project_root / "data" / "terrain_tile_cache" / str(z) / str(x) / f"{y}.png"
    if not path.exists():
        url = f"https://s3.amazonaws.com/elevation-tiles-prod/terrarium/{z}/{x}/{y}.png"
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            try:
                with urllib.request.urlopen(url, timeout=10.0) as response:
                    path.write_bytes(response.read())
            except Exception:
                context = ssl._create_unverified_context()
                with urllib.request.urlopen(url, timeout=10.0, context=context) as response:
                    path.write_bytes(response.read())
        except Exception:
            path.unlink(missing_ok=True)
            return None
    try:
        return terrarium_to_elevation(path)
    except Exception:
        return None


def _terrain_mosaic(
    project_root: Path,
    west: float,
    south: float,
    east: float,
    north: float,
    zoom: int,
) -> tuple[np.ndarray, int, int, int]:
    px_w = float(_lon_to_global_px(west, zoom))
    px_e = float(_lon_to_global_px(east, zoom))
    py_n = float(_lat_to_global_py(north, zoom))
    py_s = float(_lat_to_global_py(south, zoom))

    tile_x0 = int(math.floor(min(px_w, px_e) / TILE_SIZE)) - 1
    tile_x1 = int(math.floor(max(px_w, px_e) / TILE_SIZE)) + 1
    tile_y0 = int(math.floor(min(py_n, py_s) / TILE_SIZE)) - 1
    tile_y1 = int(math.floor(max(py_n, py_s) / TILE_SIZE)) + 1

    world_tiles = 2**int(zoom)
    tile_y0 = max(0, tile_y0)
    tile_y1 = min(world_tiles - 1, tile_y1)
    out_w = (tile_x1 - tile_x0 + 1) * TILE_SIZE
    out_h = (tile_y1 - tile_y0 + 1) * TILE_SIZE
    mosaic = np.full((out_h, out_w), np.nan, dtype=np.float32)

    for ty in range(tile_y0, tile_y1 + 1):
        for tx in range(tile_x0, tile_x1 + 1):
            wrapped_tx = tx % world_tiles
            tile = _load_terrarium_tile(project_root, zoom, wrapped_tx, ty)
            if tile is None:
                continue
            x0 = (tx - tile_x0) * TILE_SIZE
            y0 = (ty - tile_y0) * TILE_SIZE
            mosaic[y0 : y0 + TILE_SIZE, x0 : x0 + TILE_SIZE] = tile

    if not np.isfinite(mosaic).any():
        raise ValueError("Не удалось скачать elevation tiles для этого участка")
    finite = mosaic[np.isfinite(mosaic)]
    mosaic = np.nan_to_num(mosaic, nan=float(np.median(finite)))
    return mosaic, tile_x0 * TILE_SIZE, tile_y0 * TILE_SIZE, zoom


def _save_wgs84_dem_tiff(
    path: Path,
    data: np.ndarray,
    west: float,
    north: float,
    scale_x_deg: float,
    scale_y_deg: float,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    image = Image.fromarray(np.asarray(data, dtype=np.float32), mode="F")
    tags = ImageFileDirectory_v2()
    tags[MODEL_PIXEL_SCALE_TAG] = (float(scale_x_deg), float(scale_y_deg), 0.0)
    tags[MODEL_TIEPOINT_TAG] = (0.0, 0.0, 0.0, float(west), float(north), 0.0)
    tags[GEOKEY_DIRECTORY_TAG] = (
        1,
        1,
        0,
        7,
        1024,
        0,
        1,
        2,
        1025,
        0,
        1,
        1,
        2048,
        0,
        1,
        4326,
        2049,
        GEO_ASCII_PARAMS_TAG,
        7,
        0,
        2054,
        0,
        1,
        9102,
        2057,
        GEO_DOUBLE_PARAMS_TAG,
        1,
        1,
        2059,
        GEO_DOUBLE_PARAMS_TAG,
        1,
        0,
    )
    tags[GEO_DOUBLE_PARAMS_TAG] = (298.257223563, 6378137.0)
    tags[GEO_ASCII_PARAMS_TAG] = "WGS 84|"
    image.save(path, tiffinfo=tags)


def prepare_dem_from_geotiff(
    source_geotiff: Path,
    output_tif: Path,
    project_root: Path,
    zoom: int = 15,
    max_pixels: int = 12_000_000,
) -> dict[str, float | int | str]:
    west, south, east, north, src_w, src_h = _read_wgs84_bounds(source_geotiff)
    total_pixels = src_w * src_h
    scale = min(1.0, math.sqrt(max(1, int(max_pixels)) / max(1, total_pixels)))
    out_w = max(32, int(round(src_w * scale)))
    out_h = max(32, int(round(src_h * scale)))
    scale_x_deg = (east - west) / max(1, out_w)
    scale_y_deg = (north - south) / max(1, out_h)

    mosaic, global_px0, global_py0, used_zoom = _terrain_mosaic(
        project_root,
        west,
        south,
        east,
        north,
        int(zoom),
    )

    cols = np.arange(out_w, dtype=float)
    lon = west + cols * scale_x_deg
    global_x = _lon_to_global_px(lon, int(zoom)) - global_px0
    dem = np.empty((out_h, out_w), dtype=np.float32)

    chunk_rows = 192
    for row0 in range(0, out_h, chunk_rows):
        row1 = min(out_h, row0 + chunk_rows)
        rows = np.arange(row0, row1, dtype=float)
        lat = north - rows * scale_y_deg
        global_y = _lat_to_global_py(lat, int(zoom)) - global_py0
        x_grid = np.broadcast_to(global_x[None, :], (row1 - row0, out_w))
        y_grid = np.broadcast_to(global_y[:, None], (row1 - row0, out_w))
        dem[row0:row1, :] = sample_array_bilinear(mosaic, x_grid, y_grid).astype(np.float32)

    finite = dem[np.isfinite(dem)]
    if finite.size == 0:
        raise ValueError("DEM получился пустым")
    dem = np.nan_to_num(dem, nan=float(np.median(finite)))
    _save_wgs84_dem_tiff(output_tif, dem, west, north, scale_x_deg, scale_y_deg)
    return {
        "source": str(source_geotiff),
        "output": str(output_tif),
        "zoom": int(used_zoom),
        "width": int(out_w),
        "height": int(out_h),
        "west_lon": float(west),
        "south_lat": float(south),
        "east_lon": float(east),
        "north_lat": float(north),
        "min_elevation_m": float(np.min(dem)),
        "max_elevation_m": float(np.max(dem)),
        "mean_elevation_m": float(np.mean(dem)),
    }
