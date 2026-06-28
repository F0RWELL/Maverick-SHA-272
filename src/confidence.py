from __future__ import annotations

import numpy as np


def classify_confidence(score: float, observed_profile: np.ndarray) -> str:
    std = float(np.nanstd(observed_profile)) if observed_profile.size else 0.0
    if score >= 0.85:
        level = "HIGH"
    elif score >= 0.65:
        level = "MEDIUM"
    else:
        level = "LOW"

    if std < 5.0 and level == "HIGH":
        return "MEDIUM"
    if std < 5.0 and level == "MEDIUM":
        return "LOW"
    return level
