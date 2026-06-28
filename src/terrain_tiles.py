from __future__ import annotations

import json
import math
import ssl
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from .geospatial import WebMercatorDemGeoref
from .report import terrain_image


TILE_SIZE = 256


def terrarium_to_elevation(image_path: Path) -> np.ndarray:
    image = Image.open(image_path).convert("RGB")
    rgb = np.asarray(image, dtype=np.float32)
    return rgb[..., 0] * 256.0 + rgb[..., 1] + rgb[..., 2] / 256.0 - 32768.0


@dataclass
class RenderedTileLayer:
    image: Image.Image
    label: str


@dataclass(frozen=True)
class TileWindow:
    target_zoom: int
    scale: int
    hx0: int
    hy0: int
    hx1: int
    hy1: int
    tile_col0: int
    tile_row0: int
    tile_col1: int
    tile_row1: int


@dataclass
class TerrainTileSource:
    project_root: Path
    tile_template: str
    base_zoom: int
    tile_x_order: list[int]
    tile_y_order: list[int]
    max_zoom: int = 12
    max_tiles_per_frame: int = 24

    @classmethod
    def from_dem_metadata(cls, project_root: Path, dem_path: Path) -> "TerrainTileSource | None":
        meta_path = dem_path.with_suffix(".json")
        if not meta_path.exists():
            return None
        try:
            metadata = json.loads(meta_path.read_text(encoding="utf-8"))
        except Exception:
            return None
        tile_template = metadata.get("tile_template")
        tile_x_order = metadata.get("tile_x_order")
        tile_y_order = metadata.get("tile_y_order")
        zoom = metadata.get("zoom")
        if not tile_template or not tile_x_order or not tile_y_order or zoom is None:
            return None
        return cls(
            project_root=project_root,
            tile_template=str(tile_template),
            base_zoom=int(zoom),
            tile_x_order=[int(value) for value in tile_x_order],
            tile_y_order=[int(value) for value in tile_y_order],
        )

    def render(
        self,
        bounds_m: tuple[float, float, float, float],
        cell_size_m: float,
        rect_w: int,
        rect_h: int,
        allow_download: bool = False,
    ) -> RenderedTileLayer | None:
        window = self.tile_window(bounds_m, cell_size_m, rect_w, rect_h)
        if window is None:
            return None

        out_w = max(1, window.hx1 - window.hx0)
        out_h = max(1, window.hy1 - window.hy0)
        elevation = np.full((out_h, out_w), np.nan, dtype=np.float32)
        loaded = 0

        for local_tile_row, local_tile_col, global_x, global_y in self.iter_tiles(window):
            tile = self._load_tile(window.target_zoom, global_x, global_y, allow_download=allow_download)
            if tile is None:
                if not allow_download:
                    return None
                continue
            loaded += 1
            tile_x0 = local_tile_col * TILE_SIZE
            tile_y0 = local_tile_row * TILE_SIZE
            src_x0 = max(0, window.hx0 - tile_x0)
            src_y0 = max(0, window.hy0 - tile_y0)
            src_x1 = min(TILE_SIZE, window.hx1 - tile_x0)
            src_y1 = min(TILE_SIZE, window.hy1 - tile_y0)
            dst_x0 = tile_x0 + src_x0 - window.hx0
            dst_y0 = tile_y0 + src_y0 - window.hy0
            elevation[
                dst_y0 : dst_y0 + src_y1 - src_y0,
                dst_x0 : dst_x0 + src_x1 - src_x0,
            ] = tile[src_y0:src_y1, src_x0:src_x1]

        if loaded == 0 or not np.isfinite(elevation).any():
            return None
        finite = elevation[np.isfinite(elevation)]
        elevation = np.nan_to_num(elevation, nan=float(np.median(finite)))
        image = terrain_image(elevation, max_pixels=1_200_000).resize((rect_w, rect_h), Image.Resampling.LANCZOS)
        return RenderedTileLayer(image=image, label=f"Terrain tiles z{window.target_zoom}")

    def prefetch(
        self,
        bounds_m: tuple[float, float, float, float],
        cell_size_m: float,
        rect_w: int,
        rect_h: int,
    ) -> int:
        window = self.tile_window(bounds_m, cell_size_m, rect_w, rect_h)
        if window is None:
            return 0
        loaded = 0
        for _local_tile_row, _local_tile_col, global_x, global_y in self.iter_tiles(window):
            if self._load_tile(window.target_zoom, global_x, global_y, allow_download=True) is not None:
                loaded += 1
        return loaded

    def tile_window(
        self,
        bounds_m: tuple[float, float, float, float],
        cell_size_m: float,
        rect_w: int,
        rect_h: int,
    ) -> TileWindow | None:
        x0_m, y0_m, x1_m, y1_m = bounds_m
        if rect_w < 16 or rect_h < 16 or x1_m <= x0_m or y1_m <= y0_m:
            return None

        m_per_px = max((x1_m - x0_m) / rect_w, (y1_m - y0_m) / rect_h)
        source_scale = max(1.0, cell_size_m / max(1e-6, m_per_px))
        target_zoom = self.base_zoom + int(math.ceil(math.log2(source_scale)))
        target_zoom = max(self.base_zoom, min(self.max_zoom, target_zoom))
        while target_zoom > self.base_zoom:
            scale = 2 ** (target_zoom - self.base_zoom)
            hx0 = int(math.floor(x0_m / cell_size_m * scale))
            hy0 = int(math.floor(y0_m / cell_size_m * scale))
            hx1 = int(math.ceil(x1_m / cell_size_m * scale))
            hy1 = int(math.ceil(y1_m / cell_size_m * scale))
            tile_col0 = max(0, hx0 // TILE_SIZE)
            tile_row0 = max(0, hy0 // TILE_SIZE)
            tile_col1 = min(len(self.tile_x_order) * scale - 1, (hx1 - 1) // TILE_SIZE)
            tile_row1 = min(len(self.tile_y_order) * scale - 1, (hy1 - 1) // TILE_SIZE)
            tile_count = max(0, tile_col1 - tile_col0 + 1) * max(0, tile_row1 - tile_row0 + 1)
            out_pixels = max(0, hx1 - hx0) * max(0, hy1 - hy0)
            if 0 < tile_count <= self.max_tiles_per_frame and out_pixels <= 1_600_000:
                return TileWindow(
                    target_zoom=target_zoom,
                    scale=scale,
                    hx0=hx0,
                    hy0=hy0,
                    hx1=hx1,
                    hy1=hy1,
                    tile_col0=tile_col0,
                    tile_row0=tile_row0,
                    tile_col1=tile_col1,
                    tile_row1=tile_row1,
                )
            target_zoom -= 1
        return None

    def iter_tiles(self, window: TileWindow):
        for local_tile_row in range(window.tile_row0, window.tile_row1 + 1):
            base_row = local_tile_row // window.scale
            sub_row = local_tile_row % window.scale
            global_y = self.tile_y_order[base_row] * window.scale + sub_row
            for local_tile_col in range(window.tile_col0, window.tile_col1 + 1):
                base_col = local_tile_col // window.scale
                sub_col = local_tile_col % window.scale
                global_x = (self.tile_x_order[base_col] * window.scale + sub_col) % (2**window.target_zoom)
                yield local_tile_row, local_tile_col, global_x, global_y

    def _load_tile(self, z: int, x: int, y: int, allow_download: bool = False) -> np.ndarray | None:
        path = self.project_root / "data" / "terrain_tile_cache" / str(z) / str(x) / f"{y}.png"
        if not path.exists():
            if not allow_download:
                return None
            url = self.tile_template.format(z=z, x=x, y=y)
            try:
                path.parent.mkdir(parents=True, exist_ok=True)
                try:
                    with urllib.request.urlopen(url, timeout=2.0) as response:
                        path.write_bytes(response.read())
                except Exception:
                    context = ssl._create_unverified_context()
                    with urllib.request.urlopen(url, timeout=2.0, context=context) as response:
                        path.write_bytes(response.read())
            except Exception:
                if path.exists():
                    path.unlink(missing_ok=True)
                return None
        try:
            return terrarium_to_elevation(path)
        except Exception:
            return None


@dataclass
class WebMapTileSource:
    project_root: Path
    georef: WebMercatorDemGeoref
    tile_template: str = "https://tile.openstreetmap.org/{z}/{x}/{y}.png"
    label: str = "OpenStreetMap"
    min_zoom: int = 3
    max_zoom: int = 17
    max_tiles_per_frame: int = 36
    user_agent: str = "MAVERIK/1.0 (local terrain-navigation dashboard)"

    def render(
        self,
        bounds_m: tuple[float, float, float, float],
        rect_w: int,
        rect_h: int,
    ) -> RenderedTileLayer | None:
        x0_m, y0_m, x1_m, y1_m = bounds_m
        if rect_w < 16 or rect_h < 16 or x1_m <= x0_m or y1_m <= y0_m:
            return None
        if not self.georef.bounds_are_contiguous(x0_m, x1_m):
            return None

        target_zoom = self._target_zoom(bounds_m, rect_w, rect_h)
        while target_zoom >= self.min_zoom:
            pixel_bounds = self._global_pixel_bounds(bounds_m, target_zoom)
            if pixel_bounds is None:
                return None
            px0, py0, px1, py1 = pixel_bounds
            tile_x0 = int(math.floor(px0 / TILE_SIZE))
            tile_y0 = int(math.floor(py0 / TILE_SIZE))
            tile_x1 = int(math.floor((px1 - 1.0) / TILE_SIZE))
            tile_y1 = int(math.floor((py1 - 1.0) / TILE_SIZE))
            tile_count = max(0, tile_x1 - tile_x0 + 1) * max(0, tile_y1 - tile_y0 + 1)
            if 0 < tile_count <= self.max_tiles_per_frame:
                break
            target_zoom -= 1
        else:
            return None

        pixel_bounds = self._global_pixel_bounds(bounds_m, target_zoom)
        if pixel_bounds is None:
            return None
        px0, py0, px1, py1 = pixel_bounds
        tile_x0 = int(math.floor(px0 / TILE_SIZE))
        tile_y0 = int(math.floor(py0 / TILE_SIZE))
        tile_x1 = int(math.floor((px1 - 1.0) / TILE_SIZE))
        tile_y1 = int(math.floor((py1 - 1.0) / TILE_SIZE))
        source_w = max(1, int(math.ceil(px1 - px0)))
        source_h = max(1, int(math.ceil(py1 - py0)))
        mosaic = Image.new("RGB", (source_w, source_h), (236, 238, 232))
        loaded = 0
        world_tiles = 2**target_zoom

        for tile_y in range(tile_y0, tile_y1 + 1):
            if tile_y < 0 or tile_y >= world_tiles:
                continue
            for tile_x in range(tile_x0, tile_x1 + 1):
                wrapped_x = tile_x % world_tiles
                tile = self._load_tile(target_zoom, wrapped_x, tile_y, allow_download=False)
                if tile is None:
                    continue
                loaded += 1
                paste_x = int(round(tile_x * TILE_SIZE - px0))
                paste_y = int(round(tile_y * TILE_SIZE - py0))
                mosaic.paste(tile, (paste_x, paste_y))

        if loaded == 0:
            return None
        image = mosaic.resize((rect_w, rect_h), Image.Resampling.LANCZOS)
        return RenderedTileLayer(image=image, label=f"{self.label} z{target_zoom}")

    def prefetch(
        self,
        bounds_m: tuple[float, float, float, float],
        rect_w: int,
        rect_h: int,
    ) -> int:
        plan = self._tile_plan(bounds_m, rect_w, rect_h)
        if plan is None:
            return 0
        target_zoom, tile_x0, tile_y0, tile_x1, tile_y1 = plan
        loaded = 0
        world_tiles = 2**target_zoom
        for tile_y in range(tile_y0, tile_y1 + 1):
            if tile_y < 0 or tile_y >= world_tiles:
                continue
            for tile_x in range(tile_x0, tile_x1 + 1):
                wrapped_x = tile_x % world_tiles
                if self._load_tile(target_zoom, wrapped_x, tile_y, allow_download=True) is not None:
                    loaded += 1
        return loaded

    def prefetch_key(
        self,
        bounds_m: tuple[float, float, float, float],
        rect_w: int,
        rect_h: int,
    ) -> tuple[int, int, int, int, int] | None:
        plan = self._tile_plan(bounds_m, rect_w, rect_h)
        if plan is None:
            return None
        return plan

    def _tile_plan(
        self,
        bounds_m: tuple[float, float, float, float],
        rect_w: int,
        rect_h: int,
    ) -> tuple[int, int, int, int, int] | None:
        x0_m, y0_m, x1_m, y1_m = bounds_m
        if rect_w < 16 or rect_h < 16 or x1_m <= x0_m or y1_m <= y0_m:
            return None
        if not self.georef.bounds_are_contiguous(x0_m, x1_m):
            return None
        target_zoom = self._target_zoom(bounds_m, rect_w, rect_h)
        while target_zoom >= self.min_zoom:
            pixel_bounds = self._global_pixel_bounds(bounds_m, target_zoom)
            if pixel_bounds is None:
                return None
            px0, py0, px1, py1 = pixel_bounds
            tile_x0 = int(math.floor(px0 / TILE_SIZE))
            tile_y0 = int(math.floor(py0 / TILE_SIZE))
            tile_x1 = int(math.floor((px1 - 1.0) / TILE_SIZE))
            tile_y1 = int(math.floor((py1 - 1.0) / TILE_SIZE))
            tile_count = max(0, tile_x1 - tile_x0 + 1) * max(0, tile_y1 - tile_y0 + 1)
            if 0 < tile_count <= self.max_tiles_per_frame:
                return target_zoom, tile_x0, tile_y0, tile_x1, tile_y1
            target_zoom -= 1
        return None

    def _target_zoom(
        self,
        bounds_m: tuple[float, float, float, float],
        rect_w: int,
        rect_h: int,
    ) -> int:
        x0_m, y0_m, x1_m, y1_m = bounds_m
        m_per_px = max((x1_m - x0_m) / max(1, rect_w), (y1_m - y0_m) / max(1, rect_h))
        source_scale = max(0.25, self.georef.cell_size_m / max(1e-6, m_per_px))
        zoom = self.georef.base_zoom + int(math.ceil(math.log2(source_scale)))
        return max(self.min_zoom, min(self.max_zoom, zoom))

    def _global_pixel_bounds(
        self,
        bounds_m: tuple[float, float, float, float],
        target_zoom: int,
    ) -> tuple[float, float, float, float] | None:
        x0_m, y0_m, x1_m, y1_m = bounds_m
        max_x_m = self.georef.width_px * self.georef.cell_size_m
        max_y_m = self.georef.height_px * self.georef.cell_size_m
        eps = self.georef.cell_size_m * 0.001
        x0_m = max(0.0, min(max_x_m - eps, x0_m))
        x1_m = max(eps, min(max_x_m - eps, x1_m))
        y0_m = max(0.0, min(max_y_m - eps, y0_m))
        y1_m = max(eps, min(max_y_m - eps, y1_m))

        scale = 2.0 ** (int(target_zoom) - self.georef.base_zoom)

        def one(x_m: float, y_m: float) -> tuple[float, float] | None:
            local_tile_x = x_m / self.georef.cell_size_m / TILE_SIZE
            local_tile_y = y_m / self.georef.cell_size_m / TILE_SIZE
            global_tile_x = self.georef.local_tile_x_to_global(local_tile_x)
            global_tile_y = self.georef.local_tile_y_to_global(local_tile_y)
            if global_tile_x is None or global_tile_y is None:
                return None
            return global_tile_x * TILE_SIZE * scale, global_tile_y * TILE_SIZE * scale

        top_left = one(x0_m, y0_m)
        bottom_right = one(x1_m, y1_m)
        if top_left is None or bottom_right is None:
            return None
        px0, py0 = top_left
        px1, py1 = bottom_right
        if px1 <= px0 or py1 <= py0:
            return None
        return px0, py0, px1, py1

    def _load_tile(self, z: int, x: int, y: int, allow_download: bool = False) -> Image.Image | None:
        path = self.project_root / "data" / "osm_tile_cache" / str(z) / str(x) / f"{y}.png"
        if not path.exists():
            if not allow_download:
                return None
            url = self.tile_template.format(z=z, x=x, y=y)
            request = urllib.request.Request(url, headers={"User-Agent": self.user_agent})
            try:
                path.parent.mkdir(parents=True, exist_ok=True)
                try:
                    with urllib.request.urlopen(request, timeout=3.0) as response:
                        path.write_bytes(response.read())
                except Exception:
                    context = ssl._create_unverified_context()
                    with urllib.request.urlopen(request, timeout=3.0, context=context) as response:
                        path.write_bytes(response.read())
            except Exception:
                if path.exists():
                    path.unlink(missing_ok=True)
                return None
        try:
            return Image.open(path).convert("RGB")
        except Exception:
            return None
