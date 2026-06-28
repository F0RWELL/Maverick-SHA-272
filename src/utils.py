from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np


def load_config(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def fixed_speed_mps(config: dict) -> float:
    if "fixed_speed_kmh" in config:
        return float(config["fixed_speed_kmh"]) / 3.6
    return float(config.get("fixed_speed_mps", 40.0 / 3.6))


def fixed_speed_kmh(config: dict) -> float:
    return fixed_speed_mps(config) * 3.6


def speed_candidates_mps(config: dict) -> np.ndarray:
    analysis = config.get("analysis", {})
    if "speed_candidates_kmh" in analysis:
        values = [float(value) / 3.6 for value in analysis["speed_candidates_kmh"]]
        return np.asarray(sorted({value for value in values if value > 0.0}), dtype=float)

    center_kmh = float(analysis.get("speed_center_kmh", config.get("fixed_speed_kmh", 40.0)))
    min_kmh = float(analysis.get("speed_min_kmh", max(5.0, center_kmh * 0.45)))
    max_kmh = float(analysis.get("speed_max_kmh", max(min_kmh, center_kmh * 1.8)))
    step_kmh = max(0.5, float(analysis.get("speed_step_kmh", 5.0)))
    values_kmh = np.arange(min_kmh, max_kmh + 0.5 * step_kmh, step_kmh, dtype=float)
    fixed = fixed_speed_mps(config)
    values = np.unique(np.append(values_kmh / 3.6, fixed))
    return values[values > 0.0]
