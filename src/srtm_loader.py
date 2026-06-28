from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
import zipfile


_HGT_ZIP_RE = re.compile(r"([NS])(\d{2})([EW])(\d{3})\.hgt\.zip$", re.IGNORECASE)


@dataclass(frozen=True)
class SrtmCoverage:
    tile_count: int
    min_lat: int
    max_lat: int
    min_lon: int
    max_lon: int

    def contains(self, lat_deg: float, lon_deg: float) -> bool:
        return (
            float(self.min_lat) <= float(lat_deg) <= float(self.max_lat)
            and float(self.min_lon) <= float(lon_deg) <= float(self.max_lon)
        )

    def label(self) -> str:
        return (
            f"{self.tile_count} tiles, "
            f"lat {self.min_lat}..{self.max_lat}, "
            f"lon {self.min_lon}..{self.max_lon}"
        )


def _signed_tile_value(ns_or_ew: str, value: str) -> int:
    sign = -1 if ns_or_ew.upper() in {"S", "W"} else 1
    return sign * int(value)


def scan_srtm_zip(path: Path) -> SrtmCoverage:
    lats: list[int] = []
    lons: list[int] = []
    with zipfile.ZipFile(path) as archive:
        for name in archive.namelist():
            match = _HGT_ZIP_RE.search(name)
            if match is None:
                continue
            lat = _signed_tile_value(match.group(1), match.group(2))
            lon = _signed_tile_value(match.group(3), match.group(4))
            lats.append(lat)
            lons.append(lon)
    if not lats or not lons:
        raise ValueError("В архиве не найдены вложенные SRTM *.hgt.zip тайлы")
    return SrtmCoverage(
        tile_count=len(lats),
        min_lat=min(lats),
        max_lat=max(lat + 1 for lat in lats),
        min_lon=min(lons),
        max_lon=max(lon + 1 for lon in lons),
    )
