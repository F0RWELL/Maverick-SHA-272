from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path


TILE_SIZE = 256
MAX_LAT = 85.05112878


def web_mercator_ground_scale(lat_deg: float) -> float:
    lat = max(-MAX_LAT, min(MAX_LAT, float(lat_deg)))
    return max(0.05, abs(math.cos(math.radians(lat))))


def lonlat_to_tile_float(lon_deg: float, lat_deg: float, zoom: int) -> tuple[float, float]:
    lat = max(-MAX_LAT, min(MAX_LAT, float(lat_deg)))
    lon = ((float(lon_deg) + 180.0) % 360.0) - 180.0
    scale = 2.0**int(zoom)
    x = (lon + 180.0) / 360.0 * scale
    lat_rad = math.radians(lat)
    y = (
        1.0
        - math.log(math.tan(lat_rad) + 1.0 / math.cos(lat_rad)) / math.pi
    ) / 2.0 * scale
    return x, y


def tile_float_to_lonlat(x: float, y: float, zoom: int) -> tuple[float, float]:
    scale = 2.0**int(zoom)
    lon = float(x) / scale * 360.0 - 180.0
    n = math.pi - 2.0 * math.pi * float(y) / scale
    lat = math.degrees(math.atan(math.sinh(n)))
    return lon, lat


@dataclass(frozen=True)
class WebMercatorDemGeoref:
    base_zoom: int
    tile_x_order: tuple[int, ...]
    tile_y_order: tuple[int, ...]
    cell_size_m: float

    @classmethod
    def from_dem_metadata(cls, dem_path: Path, fallback_cell_size_m: float) -> "WebMercatorDemGeoref | None":
        meta_path = dem_path.with_suffix(".json")
        if not meta_path.exists():
            return None
        try:
            metadata = json.loads(meta_path.read_text(encoding="utf-8"))
        except Exception:
            return None
        zoom = metadata.get("zoom")
        tile_x_order = metadata.get("tile_x_order")
        tile_y_order = metadata.get("tile_y_order")
        if zoom is None or not tile_x_order or not tile_y_order:
            return None
        return cls(
            base_zoom=int(zoom),
            tile_x_order=tuple(int(value) for value in tile_x_order),
            tile_y_order=tuple(int(value) for value in tile_y_order),
            cell_size_m=float(metadata.get("cell_size_m", fallback_cell_size_m)),
        )

    @property
    def width_px(self) -> int:
        return len(self.tile_x_order) * TILE_SIZE

    @property
    def height_px(self) -> int:
        return len(self.tile_y_order) * TILE_SIZE

    def local_tile_x_to_global(self, local_tile_x: float) -> float | None:
        tile_index = int(math.floor(float(local_tile_x)))
        if tile_index < 0 or tile_index >= len(self.tile_x_order):
            return None
        return float(self.tile_x_order[tile_index]) + (float(local_tile_x) - tile_index)

    def local_tile_y_to_global(self, local_tile_y: float) -> float | None:
        tile_index = int(math.floor(float(local_tile_y)))
        if tile_index < 0 or tile_index >= len(self.tile_y_order):
            return None
        return float(self.tile_y_order[tile_index]) + (float(local_tile_y) - tile_index)

    def global_tile_x_to_local(self, global_tile_x: float) -> float | None:
        scale = 2.0**self.base_zoom
        wrapped = float(global_tile_x) % scale
        tile_index = int(math.floor(wrapped))
        frac = wrapped - tile_index
        try:
            local_index = self.tile_x_order.index(tile_index)
        except ValueError:
            return None
        return float(local_index) + frac

    def global_tile_y_to_local(self, global_tile_y: float) -> float | None:
        tile_index = int(math.floor(float(global_tile_y)))
        frac = float(global_tile_y) - tile_index
        try:
            local_index = self.tile_y_order.index(tile_index)
        except ValueError:
            return None
        return float(local_index) + frac

    def lonlat_to_xy_m(self, lon_deg: float, lat_deg: float) -> tuple[float, float]:
        x_tile, y_tile = lonlat_to_tile_float(lon_deg, lat_deg, self.base_zoom)
        local_x_tile = self.global_tile_x_to_local(x_tile)
        local_y_tile = self.global_tile_y_to_local(y_tile)
        if local_x_tile is None or local_y_tile is None:
            raise ValueError("Координаты вне покрытия загруженной DEM")
        return (
            local_x_tile * TILE_SIZE * self.cell_size_m,
            local_y_tile * TILE_SIZE * self.cell_size_m,
        )

    def xy_m_to_lonlat(self, x_m: float, y_m: float) -> tuple[float, float] | None:
        local_x_tile = float(x_m) / max(1e-9, self.cell_size_m) / TILE_SIZE
        local_y_tile = float(y_m) / max(1e-9, self.cell_size_m) / TILE_SIZE
        global_x = self.local_tile_x_to_global(local_x_tile)
        global_y = self.local_tile_y_to_global(local_y_tile)
        if global_x is None or global_y is None:
            return None
        return tile_float_to_lonlat(global_x, global_y, self.base_zoom)

    def metric_scale_for_xy_pair(
        self,
        start_m: tuple[float, float],
        end_m: tuple[float, float],
    ) -> float:
        start_geo = self.xy_m_to_lonlat(*start_m)
        end_geo = self.xy_m_to_lonlat(*end_m)
        if start_geo is None or end_geo is None:
            return 1.0
        _, start_lat = start_geo
        _, end_lat = end_geo
        return web_mercator_ground_scale((float(start_lat) + float(end_lat)) / 2.0)

    def bounds_are_contiguous(self, x0_m: float, x1_m: float) -> bool:
        left_tile = int(max(0, math.floor(float(x0_m) / self.cell_size_m / TILE_SIZE)))
        right_tile = int(min(len(self.tile_x_order) - 1, math.floor(float(x1_m) / self.cell_size_m / TILE_SIZE)))
        if right_tile <= left_tile:
            return True
        previous = self.tile_x_order[left_tile]
        for tile in self.tile_x_order[left_tile + 1 : right_tile + 1]:
            if tile != previous + 1:
                return False
            previous = tile
        return True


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


@dataclass(frozen=True)
class GeographicDemGeoref:
    affine: tuple[float, float, float, float, float, float]
    width_px: int
    height_px: int
    overview_factor: int
    cell_size_m: float
    is_geographic: bool

    @classmethod
    def from_metadata(
        cls,
        metadata,
        display_width_px: int,
        display_height_px: int,
        overview_factor: int,
        cell_size_m: float,
    ) -> "GeographicDemGeoref | None":
        if metadata.affine is None:
            return None
        return cls(
            affine=tuple(float(value) for value in metadata.affine),
            width_px=int(display_width_px),
            height_px=int(display_height_px),
            overview_factor=max(1, int(overview_factor)),
            cell_size_m=float(cell_size_m),
            is_geographic=bool(metadata.is_geographic),
        )

    def _map_to_source_pixel(self, lon_deg: float, lat_deg: float) -> tuple[float, float]:
        a, b, c, d, e, f = self.affine
        det = a * e - b * d
        if abs(det) <= 1e-12:
            raise ValueError("GeoTIFF affine transform is degenerate")
        col = (e * (float(lon_deg) - c) - b * (float(lat_deg) - f)) / det
        row = (-d * (float(lon_deg) - c) + a * (float(lat_deg) - f)) / det
        return float(col), float(row)

    def _source_pixel_to_map(self, col: float, row: float) -> tuple[float, float]:
        a, b, c, d, e, f = self.affine
        return a * float(col) + b * float(row) + c, d * float(col) + e * float(row) + f

    def coverage_label(self) -> str:
        corners = [
            self._source_pixel_to_map(0.0, 0.0),
            self._source_pixel_to_map(self.width_px * self.overview_factor, 0.0),
            self._source_pixel_to_map(0.0, self.height_px * self.overview_factor),
            self._source_pixel_to_map(self.width_px * self.overview_factor, self.height_px * self.overview_factor),
        ]
        xs = [point[0] for point in corners]
        ys = [point[1] for point in corners]
        if self.is_geographic:
            return (
                f"lat {min(ys):.6f}..{max(ys):.6f}, "
                f"lon {min(xs):.6f}..{max(xs):.6f}"
            )
        return (
            f"Y {min(ys):.3f}..{max(ys):.3f}, "
            f"X {min(xs):.3f}..{max(xs):.3f}"
        )

    def lonlat_to_xy_m(self, lon_deg: float, lat_deg: float) -> tuple[float, float]:
        source_col, source_row = self._map_to_source_pixel(lon_deg, lat_deg)
        display_col = source_col / max(1, self.overview_factor)
        display_row = source_row / max(1, self.overview_factor)
        if (
            display_col < 0.0
            or display_row < 0.0
            or display_col > self.width_px - 1
            or display_row > self.height_px - 1
        ):
            raise ValueError(f"Координаты вне покрытия загруженной GeoTIFF DEM ({self.coverage_label()})")
        return display_col * self.cell_size_m, display_row * self.cell_size_m

    def xy_m_to_lonlat(self, x_m: float, y_m: float) -> tuple[float, float] | None:
        display_col = float(x_m) / max(1e-9, self.cell_size_m)
        display_row = float(y_m) / max(1e-9, self.cell_size_m)
        if (
            display_col < 0.0
            or display_row < 0.0
            or display_col > self.width_px - 1
            or display_row > self.height_px - 1
        ):
            return None
        source_col = display_col * max(1, self.overview_factor)
        source_row = display_row * max(1, self.overview_factor)
        return self._source_pixel_to_map(source_col, source_row)

    def destination_xy_m(
        self,
        start_m: tuple[float, float],
        azimuth_deg: float,
        distance_m: float,
    ) -> tuple[float, float]:
        start_geo = self.xy_m_to_lonlat(*start_m)
        if start_geo is None:
            raise ValueError("Стартовая точка вне GeoTIFF")
        rad = math.radians(float(azimuth_deg))
        east_m = float(distance_m) * math.sin(rad)
        north_m = float(distance_m) * math.cos(rad)
        lon, lat = start_geo
        if not self.is_geographic:
            return self.lonlat_to_xy_m(float(lon) + east_m, float(lat) + north_m)
        m_lon, m_lat = meters_per_degree(float(lat))
        return self.lonlat_to_xy_m(
            float(lon) + east_m / max(1e-9, m_lon),
            float(lat) + north_m / max(1e-9, m_lat),
        )

    def metric_scale_for_xy_pair(
        self,
        start_m: tuple[float, float],
        end_m: tuple[float, float],
    ) -> float:
        map_distance_m = math.hypot(float(end_m[0] - start_m[0]), float(end_m[1] - start_m[1]))
        if map_distance_m <= 1e-9:
            return 1.0
        start_geo = self.xy_m_to_lonlat(*start_m)
        end_geo = self.xy_m_to_lonlat(*end_m)
        if start_geo is None or end_geo is None:
            return 1.0
        start_lon, start_lat = start_geo
        end_lon, end_lat = end_geo
        if self.is_geographic:
            center_lat = (float(start_lat) + float(end_lat)) / 2.0
            m_lon, m_lat = meters_per_degree(center_lat)
            ground_distance_m = math.hypot(
                (float(end_lon) - float(start_lon)) * m_lon,
                (float(end_lat) - float(start_lat)) * m_lat,
            )
        else:
            ground_distance_m = math.hypot(
                float(end_lon) - float(start_lon),
                float(end_lat) - float(start_lat),
            )
        return ground_distance_m / max(1e-9, map_distance_m)

    def azimuth_deg_for_xy_pair(
        self,
        start_m: tuple[float, float],
        end_m: tuple[float, float],
    ) -> float:
        start_geo = self.xy_m_to_lonlat(*start_m)
        end_geo = self.xy_m_to_lonlat(*end_m)
        if start_geo is None or end_geo is None:
            return 0.0
        start_lon, start_lat = start_geo
        end_lon, end_lat = end_geo
        if self.is_geographic:
            center_lat = (float(start_lat) + float(end_lat)) / 2.0
            m_lon, m_lat = meters_per_degree(center_lat)
            east_m = (float(end_lon) - float(start_lon)) * m_lon
            north_m = (float(end_lat) - float(start_lat)) * m_lat
        else:
            east_m = float(end_lon) - float(start_lon)
            north_m = float(end_lat) - float(start_lat)
        return (math.degrees(math.atan2(east_m, north_m)) + 360.0) % 360.0

    def bounds_are_contiguous(self, _x0_m: float, _x1_m: float) -> bool:
        return True
