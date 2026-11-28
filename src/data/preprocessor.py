"""
Preprocessing Pipeline
=======================
Handles missing values, scales features, and saves the fitted pipeline.

KEY DESIGN DECISIONS
=====================
1. SimpleImputer (median strategy): median is robust to outliers,
   which is important for sensor data with occasional spikes.
2. StandardScaler: neural networks converge faster when inputs have
   zero mean and unit variance. We fit on train data only to prevent
   data leakage.
3. Pipeline is saved with pickle so the exact same transformation
   can be applied at inference time without re-fitting.
"""
from __future__ import annotations

import pickle
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer

from src.utils.logger import logger


FEATURES = [
    "temperature", "vibration", "rotational_speed",
    "current", "pressure", "operating_hours",
]


class DataPreprocessor:
    """
    Stateful preprocessing pipeline: impute → scale.
    Must be fitted on training data ONLY before calling transform.
    """

    def __init__(self):
        self.imputer = SimpleImputer(strategy="median")
        self.scaler  = StandardScaler()
        self._fitted = False
        self.feature_names = FEATURES

    def fit(self, X: pd.DataFrame) -> "DataPreprocessor":
        """Fit the imputer and scaler on training data."""
        X_arr = X[self.feature_names].values.astype(float)
        X_imp = self.imputer.fit_transform(X_arr)
        self.scaler.fit(X_imp)
        self._fitted = True
        logger.info("Preprocessor fitted on %d samples, %d features.", *X_arr.shape)
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        """Apply fitted pipeline to a DataFrame."""
        if not self._fitted:
            raise RuntimeError("Preprocessor must be fitted before transform.")
        X_arr = X[self.feature_names].values.astype(float)
        return self.scaler.transform(self.imputer.transform(X_arr))

    def fit_transform(self, X: pd.DataFrame) -> np.ndarray:
        return self.fit(X).transform(X)

    def transform_single(self, row: dict) -> np.ndarray:
        """Transform a single dict of sensor values (for inference)."""
        # Fill missing keys with NaN so imputer can handle them
        arr = np.array([[row.get(f, np.nan) for f in self.feature_names]], dtype=float)
        arr_imp = self.imputer.transform(arr)
        return self.scaler.transform(arr_imp)

    def save(self, path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as fh:
            pickle.dump(self, fh)
        logger.info("Preprocessor saved to %s", path)

    @classmethod
    def load(cls, path) -> "DataPreprocessor":
        with open(path, "rb") as fh:
            obj = pickle.load(fh)
        logger.info("Preprocessor loaded from %s", path)
        return obj

    def get_split(self, df: pd.DataFrame, test_size: float = 0.2,
                  val_size: float = 0.1, random_seed: int = 42):
        """Return stratified (X_train, X_val, X_test, y_train, y_val, y_test)."""
        from sklearn.model_selection import train_test_split
        X = df[self.feature_names]
        y = df["failure"].values
        X_temp, X_test, y_temp, y_test = train_test_split(
            X, y, test_size=test_size, stratify=y, random_state=random_seed)
        val_frac = val_size / (1 - test_size)
        X_train, X_val, y_train, y_val = train_test_split(
            X_temp, y_temp, test_size=val_frac, stratify=y_temp, random_state=random_seed)
        self.fit(X_train)
        return (
            self.transform(X_train), self.transform(X_val), self.transform(X_test),
            y_train, y_val, y_test,
        )
