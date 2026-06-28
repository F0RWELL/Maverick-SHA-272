from __future__ import annotations

from dataclasses import dataclass
import math
import os
from pathlib import Path

import numpy as np
from PIL import Image


MODEL_PIXEL_SCALE_TAG = 33550
MODEL_TIEPOINT_TAG = 33922
MODEL_TRANSFORMATION_TAG = 34264
GEOKEY_DIRECTORY_TAG = 34735
GDAL_NODATA_TAG = 42113


def _configure_large_image_limit() -> None:
    raw = os.environ.get("AERORELIEF_MAX_IMAGE_PIXELS", "").strip()
    if not raw:
        Image.MAX_IMAGE_PIXELS = None
        return
    if raw.lower() in {"none", "off", "0", "unlimited"}:
        Image.MAX_IMAGE_PIXELS = None
        return
    try:
        Image.MAX_IMAGE_PIXELS = int(raw)
    except ValueError:
        Image.MAX_IMAGE_PIXELS = None


_configure_large_image_limit()


@dataclass(frozen=True)
class GeoTiffDem:
    data: np.ndarray
    affine: tuple[float, float, float, float, float, float] | None
    path: Path
    nodata: float | None = None
    epsg: int | None = None
    is_geographic: bool = False
    overview_factor: int = 1

    @property
    def width(self) -> int:
        return int(self.data.shape[1])

    @property
    def height(self) -> int:
        return int(self.data.shape[0])

    def map_to_pixel(self, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        x_arr = np.asarray(x, dtype=float)
        y_arr = np.asarray(y, dtype=float)
        if self.affine is None:
            return x_arr, y_arr
        a, b, c, d, e, f = self.affine
        det = a * e - b * d
        if abs(det) <= 1e-12:
            return x_arr, y_arr
        col = (e * (x_arr - c) - b * (y_arr - f)) / det
        row = (-d * (x_arr - c) + a * (y_arr - f)) / det
        return col, row

    def pixel_to_map(self, col: np.ndarray, row: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        col_arr = np.asarray(col, dtype=float)
        row_arr = np.asarray(row, dtype=float)
        if self.affine is None:
            return col_arr, row_arr
        a, b, c, d, e, f = self.affine
        return a * col_arr + b * row_arr + c, d * col_arr + e * row_arr + f

    def sample_map(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        col, row = self.map_to_pixel(x, y)
        return sample_array_bilinear(self.data, col, row)

    def _center_lat_deg(self) -> float:
        if self.affine is None:
            return 0.0
        _x, y = self.pixel_to_map(self.width / 2.0, self.height / 2.0)
        return float(np.asarray(y, dtype=float))

    def map_to_local_m(self, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        x_arr = np.asarray(x, dtype=float)
        y_arr = np.asarray(y, dtype=float)
        if not self.is_geographic or self.affine is None:
            return x_arr, y_arr
        _a, _b, origin_lon, _d, _e, origin_lat = self.affine
        m_lon, m_lat = meters_per_degree(self._center_lat_deg())
        return (x_arr - origin_lon) * m_lon, (y_arr - origin_lat) * m_lat

    def local_m_to_map(self, x_m: np.ndarray, y_m: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        x_arr = np.asarray(x_m, dtype=float)
        y_arr = np.asarray(y_m, dtype=float)
        if not self.is_geographic or self.affine is None:
            return x_arr, y_arr
        _a, _b, origin_lon, _d, _e, origin_lat = self.affine
        m_lon, m_lat = meters_per_degree(self._center_lat_deg())
        return origin_lon + x_arr / max(1e-9, m_lon), origin_lat + y_arr / max(1e-9, m_lat)

    def pixel_size_m(self) -> float:
        if self.affine is None:
            return 1.0
        a, b, _c, d, e, _f = self.affine
        if self.is_geographic:
            m_lon, m_lat = meters_per_degree(self._center_lat_deg())
            sx = float(np.hypot(a * m_lon, d * m_lat))
            sy = float(np.hypot(b * m_lon, e * m_lat))
        else:
            sx = float(np.hypot(a, d))
            sy = float(np.hypot(b, e))
        vals = [value for value in (sx, sy) if value > 1e-9]
        return float(np.mean(vals)) if vals else 1.0


@dataclass(frozen=True)
class GeoTiffMetadata:
    width: int
    height: int
    affine: tuple[float, float, float, float, float, float] | None
    nodata: float | None
    epsg: int | None
    is_geographic: bool
    is_rgb: bool

    @property
    def pixels(self) -> int:
        return int(self.width) * int(self.height)

    def pixel_size_m(self) -> float:
        if self.affine is None:
            return 1.0
        a, b, _c, d, e, _f = self.affine
        if self.is_geographic:
            _x, center_lat = self.pixel_to_map(self.width / 2.0, self.height / 2.0)
            m_lon, m_lat = meters_per_degree(float(center_lat))
            sx = float(np.hypot(a * m_lon, d * m_lat))
            sy = float(np.hypot(b * m_lon, e * m_lat))
        else:
            sx = float(np.hypot(a, d))
            sy = float(np.hypot(b, e))
        vals = [value for value in (sx, sy) if value > 1e-9]
        return float(np.mean(vals)) if vals else 1.0

    def pixel_to_map(self, col: np.ndarray, row: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        col_arr = np.asarray(col, dtype=float)
        row_arr = np.asarray(row, dtype=float)
        if self.affine is None:
            return col_arr, row_arr
        a, b, c, d, e, f = self.affine
        return a * col_arr + b * row_arr + c, d * col_arr + e * row_arr + f

    def map_to_pixel(self, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        x_arr = np.asarray(x, dtype=float)
        y_arr = np.asarray(y, dtype=float)
        if self.affine is None:
            return x_arr, y_arr
        a, b, c, d, e, f = self.affine
        det = a * e - b * d
        if abs(det) <= 1e-12:
            return x_arr, y_arr
        col = (e * (x_arr - c) - b * (y_arr - f)) / det
        row = (-d * (x_arr - c) + a * (y_arr - f)) / det
        return col, row

    def _center_lat_deg(self) -> float:
        if self.affine is None:
            return 0.0
        _x, y = self.pixel_to_map(self.width / 2.0, self.height / 2.0)
        return float(np.asarray(y, dtype=float))

    def map_to_local_m(self, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        x_arr = np.asarray(x, dtype=float)
        y_arr = np.asarray(y, dtype=float)
        if not self.is_geographic or self.affine is None:
            return x_arr, y_arr
        _a, _b, origin_lon, _d, _e, origin_lat = self.affine
        m_lon, m_lat = meters_per_degree(self._center_lat_deg())
        return (x_arr - origin_lon) * m_lon, (y_arr - origin_lat) * m_lat

    def local_m_to_map(self, x_m: np.ndarray, y_m: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        x_arr = np.asarray(x_m, dtype=float)
        y_arr = np.asarray(y_m, dtype=float)
        if not self.is_geographic or self.affine is None:
            return x_arr, y_arr
        _a, _b, origin_lon, _d, _e, origin_lat = self.affine
        m_lon, m_lat = meters_per_degree(self._center_lat_deg())
        return origin_lon + x_arr / max(1e-9, m_lon), origin_lat + y_arr / max(1e-9, m_lat)


def meters_per_degree(lat_deg: float) -> tuple[float, float]:
    lat = math.radians(max(-89.9, min(89.9, float(lat_deg))))
    meters_lat = (
        111132.92
        - 559.82 * math.cos(2.0 * lat)
        + 1.175 * math.cos(4.0 * lat)
        - 0.0023 * math.cos(6.0 * lat)
    )
    meters_lon = (
        111412.84 * math.cos(lat)
        - 93.5 * math.cos(3.0 * lat)
        + 0.118 * math.cos(5.0 * lat)
    )
    return max(1e-9, abs(meters_lon)), max(1e-9, abs(meters_lat))


def _tag_values(image: Image.Image, tag: int) -> tuple[float, ...] | None:
    value = image.tag_v2.get(tag)
    if value is None:
        return None
    if isinstance(value, bytes):
        return None
    if not isinstance(value, (tuple, list)):
        value = (value,)
    try:
        return tuple(float(item) for item in value)
    except Exception:
        return None


def _nodata_value(image: Image.Image) -> float | None:
    value = image.tag_v2.get(GDAL_NODATA_TAG)
    if value is None:
        return None
    try:
        if isinstance(value, bytes):
            value = value.decode("ascii", errors="ignore")
        return float(str(value).strip().strip("\x00"))
    except Exception:
        return None


def _affine_from_tags(image: Image.Image) -> tuple[float, float, float, float, float, float] | None:
    matrix = _tag_values(image, MODEL_TRANSFORMATION_TAG)
    if matrix is not None and len(matrix) >= 16:
        return (
            float(matrix[0]),
            float(matrix[1]),
            float(matrix[3]),
            float(matrix[4]),
            float(matrix[5]),
            float(matrix[7]),
        )

    scale = _tag_values(image, MODEL_PIXEL_SCALE_TAG)
    tie = _tag_values(image, MODEL_TIEPOINT_TAG)
    if scale is None or tie is None or len(scale) < 2 or len(tie) < 6:
        return None

    pixel_x, pixel_y = float(tie[0]), float(tie[1])
    map_x, map_y = float(tie[3]), float(tie[4])
    scale_x, scale_y = float(scale[0]), float(scale[1])
    c = map_x - pixel_x * scale_x
    f = map_y + pixel_y * scale_y
    return scale_x, 0.0, c, 0.0, -scale_y, f


def _geokeys(image: Image.Image) -> dict[int, int]:
    raw = image.tag_v2.get(GEOKEY_DIRECTORY_TAG)
    if raw is None:
        return {}
    try:
        values = [int(value) for value in raw]
    except Exception:
        return {}
    if len(values) < 4:
        return {}
    key_count = values[3]
    keys: dict[int, int] = {}
    idx = 4
    for _ in range(key_count):
        if idx + 3 >= len(values):
            break
        key_id, tiff_tag, count, value_offset = values[idx : idx + 4]
        idx += 4
        if tiff_tag == 0 and count == 1:
            keys[int(key_id)] = int(value_offset)
    return keys


def _is_visual_rgb_image(image: Image.Image) -> bool:
    mode = str(getattr(image, "mode", ""))
    if mode in {"RGB", "RGBA", "P"}:
        return True
    bands = getattr(image, "getbands", lambda: ())()
    if len(bands) >= 3 and {"R", "G", "B"}.issubset(set(bands)):
        return True
    return False


def inspect_geotiff_metadata(path: Path) -> GeoTiffMetadata:
    with Image.open(path) as image:
        keys = _geokeys(image)
        model_type = keys.get(1024)
        epsg = keys.get(3072) or keys.get(2048)
        return GeoTiffMetadata(
            width=int(image.size[0]),
            height=int(image.size[1]),
            affine=_affine_from_tags(image),
            nodata=_nodata_value(image),
            epsg=epsg,
            is_geographic=bool(model_type == 2 or epsg == 4326),
            is_rgb=_is_visual_rgb_image(image),
        )


def _scale_affine(
    affine: tuple[float, float, float, float, float, float] | None,
    factor: int,
) -> tuple[float, float, float, float, float, float] | None:
    if affine is None:
        return None
    if factor <= 1:
        return affine
    a, b, c, d, e, f = affine
    return a * factor, b * factor, c, d * factor, e * factor, f


def _downsample_nanmean(data: np.ndarray, factor: int) -> np.ndarray:
    if factor <= 1:
        return np.asarray(data, dtype=np.float32)
    rows = (data.shape[0] // factor) * factor
    cols = (data.shape[1] // factor) * factor
    if rows < factor or cols < factor:
        return np.asarray(data, dtype=np.float32)
    trimmed = np.asarray(data[:rows, :cols], dtype=np.float32)
    with np.errstate(invalid="ignore"):
        out = np.nanmean(trimmed.reshape(rows // factor, factor, cols // factor, factor), axis=(1, 3))
    return out.astype(np.float32, copy=False)


def _decode_tiff_tile(tif, page, index: int) -> np.ndarray:
    tif.filehandle.seek(page.dataoffsets[index])
    raw = tif.filehandle.read(page.databytecounts[index])
    decoded = page.decode(raw, index)[0]
    tile = np.asarray(decoded, dtype=np.float32).squeeze()
    if tile.ndim == 3:
        tile = tile[..., 0]
    return tile.astype(np.float32, copy=False)


def _read_tiled_window(
    path: Path,
    metadata: GeoTiffMetadata,
    left: int,
    top: int,
    right: int,
    bottom: int,
) -> np.ndarray | None:
    try:
        import tifffile
    except Exception:
        return None

    with tifffile.TiffFile(str(path)) as tif:
        page = tif.pages[0]
        if not bool(getattr(page, "is_tiled", False)):
            return None
        tile_w = int(page.tilewidth)
        tile_h = int(page.tilelength)
        tiles_per_row = int(math.ceil(metadata.width / tile_w))
        out = np.full((bottom - top, right - left), np.nan, dtype=np.float32)
        tx0 = left // tile_w
        tx1 = (right - 1) // tile_w
        ty0 = top // tile_h
        ty1 = (bottom - 1) // tile_h
        for ty in range(ty0, ty1 + 1):
            for tx in range(tx0, tx1 + 1):
                index = ty * tiles_per_row + tx
                if index < 0 or index >= len(page.dataoffsets):
                    continue
                tile = _decode_tiff_tile(tif, page, index)
                tile_x0 = tx * tile_w
                tile_y0 = ty * tile_h
                tile_x1 = min(tile_x0 + tile.shape[1], metadata.width)
                tile_y1 = min(tile_y0 + tile.shape[0], metadata.height)
                ix0 = max(left, tile_x0)
                iy0 = max(top, tile_y0)
                ix1 = min(right, tile_x1)
                iy1 = min(bottom, tile_y1)
                if ix1 <= ix0 or iy1 <= iy0:
                    continue
                out_y0 = iy0 - top
                out_y1 = iy1 - top
                out_x0 = ix0 - left
                out_x1 = ix1 - left
                src_y0 = iy0 - tile_y0
                src_y1 = iy1 - tile_y0
                src_x0 = ix0 - tile_x0
                src_x1 = ix1 - tile_x0
                out[out_y0:out_y1, out_x0:out_x1] = tile[src_y0:src_y1, src_x0:src_x1]
        return out


def read_geotiff_window(
    path: Path,
    left: int,
    top: int,
    right: int,
    bottom: int,
    metadata: GeoTiffMetadata | None = None,
) -> np.ndarray:
    metadata = metadata or inspect_geotiff_metadata(path)
    left = max(0, min(metadata.width, int(left)))
    right = max(left, min(metadata.width, int(right)))
    top = max(0, min(metadata.height, int(top)))
    bottom = max(top, min(metadata.height, int(bottom)))
    if right - left < 1 or bottom - top < 1:
        return np.empty((0, 0), dtype=np.float32)

    tiled = _read_tiled_window(path, metadata, left, top, right, bottom)
    if tiled is not None:
        data = tiled
    else:
        with Image.open(path) as image:
            window = image.crop((left, top, right, bottom))
            data = np.asarray(window, dtype=np.float32)
            if data.ndim == 3:
                data = data[..., 0]
    if metadata.nodata is not None:
        data = data.astype(np.float32, copy=True)
        data[np.isclose(data, metadata.nodata)] = np.nan
    return data.astype(np.float32, copy=False)


def _read_tiled_overview(path: Path, metadata: GeoTiffMetadata, factor: int) -> np.ndarray | None:
    try:
        import tifffile
    except Exception:
        return None

    with tifffile.TiffFile(str(path)) as tif:
        page = tif.pages[0]
        if not bool(getattr(page, "is_tiled", False)):
            return None
        tile_w = int(page.tilewidth)
        tile_h = int(page.tilelength)
        tiles_per_row = int(math.ceil(metadata.width / tile_w))
        tiles_per_col = int(math.ceil(metadata.height / tile_h))
        out_h = int(math.ceil(metadata.height / factor))
        out_w = int(math.ceil(metadata.width / factor))
        out = np.full((out_h, out_w), np.nan, dtype=np.float32)
        for ty in range(tiles_per_col):
            tile_y0 = ty * tile_h
            tile_y1 = min(tile_y0 + tile_h, metadata.height)
            out_y0 = int(math.ceil(tile_y0 / factor))
            out_y1 = int(math.floor((tile_y1 - 1) / factor)) + 1
            if out_y1 <= out_y0:
                continue
            src_rows = np.arange(out_y0, out_y1, dtype=int) * factor - tile_y0
            for tx in range(tiles_per_row):
                tile_x0 = tx * tile_w
                tile_x1 = min(tile_x0 + tile_w, metadata.width)
                out_x0 = int(math.ceil(tile_x0 / factor))
                out_x1 = int(math.floor((tile_x1 - 1) / factor)) + 1
                if out_x1 <= out_x0:
                    continue
                index = ty * tiles_per_row + tx
                if index < 0 or index >= len(page.dataoffsets):
                    continue
                tile = _decode_tiff_tile(tif, page, index)
                src_cols = np.arange(out_x0, out_x1, dtype=int) * factor - tile_x0
                out[out_y0:out_y1, out_x0:out_x1] = tile[np.ix_(src_rows, src_cols)]
        return out


def load_geotiff_dem(path: Path) -> GeoTiffDem:
    with Image.open(path) as image:
        if _is_visual_rgb_image(image):
            raise ValueError(
                "GeoTIFF содержит RGB-картинку, а не матрицу высот. "
                "Сначала подготовьте DEM: app.py --prepare-map-dem --source-geotiff <file.tif>"
            )
        data = np.asarray(image, dtype=np.float32)
        if data.ndim == 3:
            data = data[..., 0]
        nodata = _nodata_value(image)
        affine = _affine_from_tags(image)
        keys = _geokeys(image)
        model_type = keys.get(1024)
        epsg = keys.get(3072) or keys.get(2048)
        is_geographic = model_type == 2 or epsg == 4326

    if nodata is not None:
        data = data.astype(np.float32, copy=True)
        data[np.isclose(data, nodata)] = np.nan
    if data.ndim != 2 or min(data.shape) < 2:
        raise ValueError("GeoTIFF должен содержать двумерную матрицу высот")
    return GeoTiffDem(
        data=data.astype(np.float32, copy=False),
        affine=affine,
        path=path,
        nodata=nodata,
        epsg=epsg,
        is_geographic=bool(is_geographic),
    )


def load_geotiff_dem_overview(path: Path, max_pixels: int = 12_000_000) -> GeoTiffDem:
    metadata = inspect_geotiff_metadata(path)
    if metadata.is_rgb:
        raise ValueError(
            "GeoTIFF содержит RGB-картинку, а не матрицу высот. "
            "Сначала подготовьте DEM: app.py --prepare-map-dem --source-geotiff <file.tif>"
        )
    factor = max(1, int(np.ceil(np.sqrt(metadata.pixels / max(1, int(max_pixels))))))
    data: np.ndarray | None = None
    if factor > 1:
        data = _read_tiled_overview(path, metadata, factor)
    if data is None:
        with Image.open(path) as image:
            if factor > 1:
                reduced = image.reduce(factor)
                data = np.asarray(reduced, dtype=np.float32)
            else:
                data = np.asarray(image, dtype=np.float32)
            if data.ndim == 3:
                data = data[..., 0]
    nodata = metadata.nodata
    if nodata is not None:
        data = data.astype(np.float32, copy=True)
        data[np.isclose(data, nodata)] = np.nan
    if data.ndim != 2 or min(data.shape) < 2:
        raise ValueError("GeoTIFF должен содержать двумерную матрицу высот")
    return GeoTiffDem(
        data=data.astype(np.float32, copy=False),
        affine=_scale_affine(metadata.affine, factor),
        path=path,
        nodata=nodata,
        epsg=metadata.epsg,
        is_geographic=metadata.is_geographic,
        overview_factor=factor,
    )


def sample_array_bilinear(data: np.ndarray, col: np.ndarray, row: np.ndarray) -> np.ndarray:
    x = np.asarray(col, dtype=float)
    y = np.asarray(row, dtype=float)
    x0 = np.floor(x).astype(int)
    y0 = np.floor(y).astype(int)
    x1 = x0 + 1
    y1 = y0 + 1
    valid = (x0 >= 0) & (y0 >= 0) & (x1 < data.shape[1]) & (y1 < data.shape[0])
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
    top = data[y0v, x0v] * (1.0 - wx) + data[y0v, x1v] * wx
    bottom = data[y1v, x0v] * (1.0 - wx) + data[y1v, x1v] * wx
    out[valid] = top * (1.0 - wy) + bottom * wy
    return out
