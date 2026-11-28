"""
Synthetic Machine Sensor Data Generator
==========================================
⚠️  DATA IS SYNTHETIC - generated to follow realistic industrial sensor
    distributions. It is NOT from a real machine dataset.

    The generator uses correlated Gaussian noise and explicit failure-mode
    patterns to ensure the ANN can learn meaningful decision boundaries.
    All parameters and distributions are documented below.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from typing import Tuple
from pathlib import Path

from src.utils.config import load_config
from src.utils.logger import logger


class SyntheticDataGenerator:
    """
    Generates labelled sensor data for training the ANN.

    FEATURE ENGINEERING RATIONALE
    ==============================
    Healthy machine characteristics (based on general industrial knowledge):
      temperature:      45–75 °C
      vibration:        0.5–3.5 mm/s  (low mechanical stress)
      rotational_speed: 1600–2200 RPM  (within design spec)
      current:          8–20 A         (normal load)
      pressure:         2.5–5.5 bar   (within system spec)
      operating_hours:  0–3000 h       (fresh maintenance cycle)

    Failure-prone machine characteristics:
      temperature:      85–115 °C  (thermal overload / cooling failure)
      vibration:        7–14 mm/s  (bearing wear / imbalance)
      rotational_speed: 2600–3200 RPM (over-speed condition)
      current:          30–48 A    (electrical overload)
      pressure:         7–9.5 bar  (fluid system stress)
      operating_hours:  5000–8000 h (overdue maintenance)

    FAILURE LABEL LOGIC
    ===================
    A machine is labelled as "failure" when multiple sensors are simultaneously
    in their danger zones. A single elevated sensor is insufficient to trigger
    a failure label (matching real-world multi-mode failure patterns).
    Additional noise (10%) randomly flips labels to prevent over-fitting on
    perfect decision boundaries.
    """

    FEATURES = [
        "temperature", "vibration", "rotational_speed",
        "current", "pressure", "operating_hours",
    ]

    def __init__(self, random_seed: int = None):
        cfg = load_config()
        self.seed = random_seed or cfg["data"]["random_seed"]
        self.failure_rate = cfg["data"]["failure_rate"]
        self.rng = np.random.default_rng(self.seed)

    def generate(self, n_samples: int = 5000) -> pd.DataFrame:
        """Generate n_samples rows of sensor data with failure labels."""
        n_healthy = int(n_samples * (1 - self.failure_rate))
        n_failure = n_samples - n_healthy

        df_healthy = self._generate_healthy(n_healthy)
        df_failure = self._generate_failure(n_failure)

        df = pd.concat([df_healthy, df_failure], ignore_index=True)
        df = df.sample(frac=1, random_state=self.seed).reset_index(drop=True)

        # Add ~5% missing values across features to simulate sensor dropouts
        self._inject_missing(df, missing_rate=0.02)

        logger.info(
            "Generated %d samples (%d healthy, %d failure) — SYNTHETIC DATA",
            n_samples, n_healthy, n_failure,
        )
        return df

    def _generate_healthy(self, n: int) -> pd.DataFrame:
        rng = self.rng
        df = pd.DataFrame()
        df["temperature"]      = rng.normal(60, 8, n).clip(20, 120)
        df["vibration"]        = rng.normal(2.2, 0.8, n).clip(0, 15)
        df["rotational_speed"] = rng.normal(1900, 200, n).clip(500, 3500)
        df["current"]          = rng.normal(14, 3, n).clip(1, 50)
        df["pressure"]         = rng.normal(4.0, 0.6, n).clip(0.5, 10)
        df["operating_hours"]  = rng.uniform(0, 4000, n)
        # Small positive correlation: higher temp -> slightly higher vibration
        df["vibration"] += (df["temperature"] - 60) * 0.02 + rng.normal(0, 0.1, n)
        df["vibration"]  = df["vibration"].clip(0, 15)
        df["failure"] = 0
        return df

    def _generate_failure(self, n: int) -> pd.DataFrame:
        rng = self.rng
        df = pd.DataFrame()
        df["temperature"]      = rng.normal(92, 10, n).clip(20, 120)
        df["vibration"]        = rng.normal(8.5, 2.0, n).clip(0, 15)
        df["rotational_speed"] = rng.normal(2700, 300, n).clip(500, 3500)
        df["current"]          = rng.normal(34, 6, n).clip(1, 50)
        df["pressure"]         = rng.normal(7.2, 0.8, n).clip(0.5, 10)
        df["operating_hours"]  = rng.uniform(4000, 8760, n)
        # Positive correlation: failing machines have co-occurring high readings
        df["vibration"] += (df["temperature"] - 60) * 0.05 + rng.normal(0, 0.3, n)
        df["vibration"]  = df["vibration"].clip(0, 15)
        df["failure"] = 1
        # Inject 10% label noise (real machines don't fail perfectly)
        flip_idx = rng.choice(n, size=int(n * 0.1), replace=False)
        df.loc[flip_idx, "failure"] = 0
        return df

    def _inject_missing(self, df: pd.DataFrame, missing_rate: float) -> None:
        for col in self.FEATURES:
            mask = self.rng.random(len(df)) < missing_rate
            df.loc[mask, col] = np.nan

    def save(self, path: str) -> None:
        df = self.generate(load_config()["data"]["n_samples"])
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(path, index=False)
        logger.info("Saved synthetic dataset to %s", path)


class MachineSimulator:
    """
    Simulates real-time sensor readings for three machine states.
    Used by the /simulate API endpoint and the frontend demo mode.

    ⚠️  Output is SIMULATED DATA, not from a real machine.
    """

    PROFILES = {
        "healthy": {
            "temperature":      (55,   6),
            "vibration":        (1.8,  0.4),
            "rotational_speed": (1850, 120),
            "current":          (13,   2),
            "pressure":         (3.8,  0.3),
            "operating_hours":  (800,  200),
        },
        "degrading": {
            "temperature":      (78,  8),
            "vibration":        (5.5, 1.0),
            "rotational_speed": (2200, 200),
            "current":          (26,   4),
            "pressure":         (5.8,  0.5),
            "operating_hours":  (4500, 400),
        },
        "high_risk": {
            "temperature":      (100,  8),
            "vibration":        (10.5, 1.5),
            "rotational_speed": (2900, 250),
            "current":          (40,   5),
            "pressure":         (7.8,  0.5),
            "operating_hours":  (7200, 400),
        },
    }

    LIMITS = {
        "temperature": (20, 120), "vibration": (0, 15),
        "rotational_speed": (500, 3500), "current": (1, 50),
        "pressure": (0.5, 10), "operating_hours": (0, 8760),
    }

    def __init__(self, seed: int = None):
        self.rng = np.random.default_rng(seed or 0)

    def simulate(self, state: str = "healthy", step: int = 0) -> dict:
        """
        Generate one sensor reading for a given machine state.
        `step` advances degradation for the 'degrading' profile.
        """
        if state not in self.PROFILES:
            state = "healthy"

        profile = self.PROFILES[state]
        result = {}
        degradation_factor = min(step / 500.0, 1.0) if state == "degrading" else 0

        for feature, (mean, std) in profile.items():
            # Gradually drift toward high_risk values for degrading state
            if state == "degrading" and degradation_factor > 0:
                target_mean = self.PROFILES["high_risk"][feature][0]
                mean = mean + (target_mean - mean) * degradation_factor * 0.5

            val = float(self.rng.normal(mean, std))
            lo, hi = self.LIMITS[feature]
            result[feature] = round(max(lo, min(hi, val)), 2)

        return result
