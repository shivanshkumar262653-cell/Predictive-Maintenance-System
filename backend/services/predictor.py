"""
Prediction Service
==================
Loads the trained ANN model + preprocessor and the fuzzy inference engine,
then runs the full hybrid prediction pipeline for a single input.

This service is the integration point between the two SC08 techniques:
  ANN   -> failure_probability (data-driven, learned)
  Fuzzy -> risk_score + recommendation (interpretable, rule-based)
"""
from __future__ import annotations

import pickle
from functools import lru_cache
from pathlib import Path
from typing import Optional

import numpy as np

from src.models.ann import ANNModel
from src.data.preprocessor import DataPreprocessor
from src.fuzzy.inference import FuzzyInferenceEngine
from src.explainability.importance import PermutationImportance
from src.utils.config import load_config
from src.utils.logger import logger


class PredictionService:
    """
    Stateful service that encapsulates the full prediction pipeline.

    Lifecycle:
      PredictionService.get_instance()  -> singleton (model loaded once)
      service.predict(sensor_dict)       -> full result dict
      service.is_ready()                 -> bool (model loaded?)
    """

    _instance: Optional["PredictionService"] = None

    def __init__(self):
        self.cfg    = load_config()
        self.ann:   Optional[ANNModel]          = None
        self.prep:  Optional[DataPreprocessor]  = None
        self.fuzzy: FuzzyInferenceEngine        = FuzzyInferenceEngine()
        self._importance: dict                  = {}
        self._metrics:    dict                  = {}
        self._model_info: dict                  = {}
        self._loaded = False
        self._load()

    @classmethod
    def get_instance(cls) -> "PredictionService":
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    # ------------------------------------------------------------------

    def is_ready(self) -> bool:
        """Return True if the model is loaded and ready for inference."""
        return self._loaded

    def predict(self, sensor_dict: dict) -> dict:
        """
        Run the full hybrid ANN + Fuzzy inference pipeline.

        Parameters
        ----------
        sensor_dict : dict
            Keys: temperature, vibration, rotational_speed, current,
                  pressure, operating_hours.

        Returns
        -------
        dict with keys: failure_probability, risk_score, risk_level,
                        recommendation, key_factors, rule_activations,
                        memberships, model_used.
        """
        if not self._loaded:
            raise RuntimeError(
                "Model not loaded. Run 'python scripts/train.py' first."
            )

        # Step 1: Preprocess sensor values
        X = self.prep.transform_single(sensor_dict)

        # Step 2: ANN failure probability
        failure_prob = float(self.ann.predict_proba(X)[0])

        # Step 3: Fuzzy inference (uses raw sensor values + ANN output)
        fuzzy_inputs = {**sensor_dict, "ann_probability": failure_prob}
        fuzzy_result = self.fuzzy.infer(fuzzy_inputs)

        # Step 4: Determine key factors from feature importance
        key_factors = self._get_key_factors(sensor_dict, failure_prob)

        return {
            "failure_probability": round(failure_prob, 4),
            "risk_score":          fuzzy_result["risk_score"],
            "risk_level":          fuzzy_result["risk_level"],
            "risk_color":          fuzzy_result["risk_color"],
            "recommendation":      fuzzy_result["recommendation"],
            "key_factors":         key_factors,
            "rule_activations":    fuzzy_result["rule_activations"][:5],  # top 5
            "memberships":         fuzzy_result["memberships"],
            "model_used":          "ANN + Fuzzy Logic (Hybrid)",
        }

    def get_metrics(self) -> dict:
        """Return cached evaluation metrics from training."""
        return self._metrics

    def get_model_info(self) -> dict:
        """Return model architecture info."""
        return self._model_info

    def get_feature_importance(self) -> dict:
        """Return feature importance dict (feature -> score)."""
        return self._importance

    def get_fuzzy_rules(self) -> list:
        """Return human-readable fuzzy rule descriptions."""
        return self.fuzzy.get_rules_description()

    def get_membership_functions(self) -> dict:
        """Return membership function data for frontend plotting."""
        return self.fuzzy.get_membership_functions()

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _load(self) -> None:
        """Attempt to load the model and preprocessor from disk."""
        model_path  = Path(self.cfg["ann"]["paths"]["model"])
        scaler_path = Path(self.cfg["ann"]["paths"]["scaler"])
        metrics_path = Path(self.cfg["ann"]["paths"]["metrics"])
        imp_path    = Path(self.cfg["explainability"]["importance_path"])

        if not model_path.exists():
            logger.warning(
                "Model not found at %s. Prediction unavailable until training is run.",
                model_path,
            )
            return

        try:
            self.ann  = ANNModel.load(model_path)
            self.prep = DataPreprocessor.load(scaler_path)

            if metrics_path.exists():
                with open(metrics_path, "rb") as fh:
                    self._metrics = pickle.load(fh)

            if imp_path.exists():
                with open(imp_path, "rb") as fh:
                    self._importance = pickle.load(fh)

            self._model_info = self.ann.get_model_info()
            self._loaded = True
            logger.info("Prediction service ready.")

        except Exception as exc:
            logger.error("Failed to load model: %s", exc)
            self._loaded = False

    def _get_key_factors(self, sensor_dict: dict, failure_prob: float) -> list[dict]:
        """
        Build a list of key contributing factors for the frontend.

        Uses feature importance if available; otherwise uses a heuristic
        based on how far each sensor reading is from the healthy range.
        """
        factors = []

        if self._importance:
            for feature, score in list(self._importance.items())[:4]:
                value = sensor_dict.get(feature, 0)
                factors.append({
                    "feature":    feature.replace("_", " ").title(),
                    "value":      round(value, 2),
                    "importance": round(score, 4),
                })
        else:
            # Heuristic fallback: rank by deviation from healthy centre
            healthy_centres = {
                "temperature": 55, "vibration": 2, "rotational_speed": 1800,
                "current": 15, "pressure": 4, "operating_hours": 500,
            }
            healthy_ranges = {
                "temperature": 30, "vibration": 3, "rotational_speed": 600,
                "current": 15, "pressure": 2, "operating_hours": 3000,
            }
            deviations = []
            for f, v in sensor_dict.items():
                centre = healthy_centres.get(f, v)
                spread = healthy_ranges.get(f, max(abs(v), 1))
                dev = abs(v - centre) / spread
                deviations.append((f, v, dev))
            deviations.sort(key=lambda x: x[2], reverse=True)
            for f, v, dev in deviations[:4]:
                factors.append({
                    "feature":    f.replace("_", " ").title(),
                    "value":      round(v, 2),
                    "importance": round(dev, 4),
                })

        return factors
