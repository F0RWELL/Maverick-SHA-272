from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class CrossTrackKalman:
    process_accel_mps2: float = 0.35
    initial_position_sigma_m: float = 250.0
    initial_rate_sigma_mps: float = 8.0

    def __post_init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.x = np.zeros((2, 1), dtype=float)
        self.p = np.diag(
            [
                self.initial_position_sigma_m**2,
                self.initial_rate_sigma_mps**2,
            ]
        ).astype(float)
        self.initialized = False

    @property
    def position_m(self) -> float:
        return float(self.x[0, 0])

    @property
    def rate_mps(self) -> float:
        return float(self.x[1, 0])

    def predict(self, dt_s: float) -> tuple[float, float]:
        dt = max(0.0, float(dt_s))
        if dt <= 0.0:
            return self.position_m, self.rate_mps
        f = np.array([[1.0, dt], [0.0, 1.0]], dtype=float)
        q_acc = max(1e-6, float(self.process_accel_mps2)) ** 2
        q = q_acc * np.array(
            [
                [0.25 * dt**4, 0.5 * dt**3],
                [0.5 * dt**3, dt**2],
            ],
            dtype=float,
        )
        self.x = f @ self.x
        self.p = f @ self.p @ f.T + q
        return self.position_m, self.rate_mps

    def update(self, measured_position_m: float, measurement_sigma_m: float) -> tuple[float, float]:
        z = np.array([[float(measured_position_m)]], dtype=float)
        h = np.array([[1.0, 0.0]], dtype=float)
        r = np.array([[max(1e-3, float(measurement_sigma_m)) ** 2]], dtype=float)
        y = z - h @ self.x
        s = h @ self.p @ h.T + r
        k = self.p @ h.T @ np.linalg.inv(s)
        self.x = self.x + k @ y
        self.p = (np.eye(2) - k @ h) @ self.p
        self.initialized = True
        return self.position_m, self.rate_mps

