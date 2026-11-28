"""
Artificial Neural Network Model
=================================
Binary classifier for machine failure prediction.

ARCHITECTURE RATIONALE
=======================
Input (6 features) → Dense(64, ReLU) → BatchNorm → Dropout(0.3)
                   → Dense(32, ReLU) → BatchNorm → Dropout(0.3)
                   → Dense(16, ReLU) → Dropout(0.2)
                   → Dense(1, Sigmoid)

WHY THIS ARCHITECTURE?
  - 3 hidden layers: enough depth to capture non-linear sensor interactions
    without being so deep it overfits a 5000-sample dataset.
  - BatchNormalisation: stabilises training and allows higher learning rates.
  - Dropout: the primary regulariser. Prevents co-adaptation of neurons.
  - Sigmoid output: needed for calibrated probability (used by Fuzzy Logic).

LOSS FUNCTION
  Binary cross-entropy measures the log-likelihood difference between the
  predicted probability and the true binary label. It penalises confident
  wrong predictions more heavily than uncertain ones.

WHY BINARY CROSS-ENTROPY FOR MAINTENANCE?
  In predictive maintenance false negatives (missed failures) are more costly
  than false positives. Cross-entropy's logarithmic penalty encourages the
  model to be well-calibrated, and we can adjust the threshold to favour
  recall over precision if needed.

METRICS AND THEIR MEANING IN MAINTENANCE
  Accuracy:  % of all predictions correct. Can be misleading with imbalanced data.
  Precision: When we predict failure, how often are we right? (avoids false alarms)
  Recall:    Of all real failures, how many did we catch? (safety-critical)
  F1-score:  Harmonic mean of precision and recall. Balances both concerns.
  ROC-AUC:   Overall discrimination ability, threshold-independent.
  MAINTENANCE PRIORITY: Recall > Precision (missing a failure is worse than
  a false alarm that wastes inspection time).
"""
from __future__ import annotations

import pickle
from pathlib import Path
from typing import Optional

import numpy as np

from src.utils.config import load_config
from src.utils.logger import logger

try:
    os_tf_suppress = True
    import os
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    import tensorflow as tf
    from tensorflow import keras
    TF_AVAILABLE = True
except ImportError:
    TF_AVAILABLE = False
    logger.warning("TensorFlow not installed. ANN model will not be available.")


class ANNModel:
    """
    Wrapper around a Keras binary-classification neural network.
    """

    def __init__(self):
        self.cfg    = load_config()["ann"]
        self.model: Optional["keras.Model"] = None
        self._n_features: int = 6

    # ------------------------------------------------------------------
    # Build
    # ------------------------------------------------------------------

    def build(self, n_features: int = 6) -> None:
        """Construct the Keras model graph."""
        if not TF_AVAILABLE:
            raise ImportError("TensorFlow is required to build the ANN.")

        self._n_features = n_features
        tf.random.set_seed(self.cfg["random_seed"])

        hidden = self.cfg["hidden_layers"]
        dr     = self.cfg["dropout_rate"]

        inputs = keras.Input(shape=(n_features,), name="sensor_input")
        x = inputs
        for i, units in enumerate(hidden):
            x = keras.layers.Dense(units, name=f"hidden_{i+1}")(x)
            x = keras.layers.BatchNormalization()(x)
            x = keras.layers.Activation("relu")(x)
            x = keras.layers.Dropout(dr if i < len(hidden)-1 else dr * 0.7)(x)
        output = keras.layers.Dense(1, activation="sigmoid", name="output")(x)

        self.model = keras.Model(inputs, output, name="ANN_Failure_Predictor")
        self.model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=self.cfg["learning_rate"]),
            loss="binary_crossentropy",
            metrics=["accuracy", keras.metrics.AUC(name="auc")],
        )
        logger.info("ANN built: %d params", self.model.count_params())

    # ------------------------------------------------------------------
    # Train
    # ------------------------------------------------------------------

    def train(
        self,
        X_train: np.ndarray, y_train: np.ndarray,
        X_val:   np.ndarray, y_val:   np.ndarray,
    ) -> "keras.callbacks.History":
        """Train the ANN with early stopping and LR reduction."""
        if self.model is None:
            self.build(X_train.shape[1])

        callbacks = [
            keras.callbacks.EarlyStopping(
                monitor="val_loss", patience=self.cfg["patience"],
                restore_best_weights=True, verbose=1,
            ),
            keras.callbacks.ReduceLROnPlateau(
                monitor="val_loss", factor=0.5, patience=7, verbose=1,
            ),
        ]

        history = self.model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=self.cfg["epochs"],
            batch_size=self.cfg["batch_size"],
            callbacks=callbacks,
            verbose=2,
        )
        logger.info("Training finished after %d epochs.", len(history.history["loss"]))
        return history

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Return failure probabilities in [0, 1]."""
        if self.model is None:
            raise RuntimeError("Model not built or loaded.")
        return self.model.predict(X, verbose=0).flatten()

    def predict(self, X: np.ndarray, threshold: float = None) -> np.ndarray:
        """Return binary predictions (0 = healthy, 1 = failure)."""
        t = threshold or self.cfg["threshold"]
        return (self.predict_proba(X) >= t).astype(int)

    # ------------------------------------------------------------------
    # Save / load
    # ------------------------------------------------------------------

    def save(self, path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.model.save(path)
        logger.info("ANN model saved to %s", path)

    @classmethod
    def load(cls, path) -> "ANNModel":
        if not TF_AVAILABLE:
            raise ImportError("TensorFlow is required to load the ANN.")
        obj = cls()
        obj.model = keras.models.load_model(str(path))
        obj._n_features = obj.model.input_shape[-1]
        logger.info("ANN model loaded from %s", path)
        return obj

    # ------------------------------------------------------------------
    # Metadata
    # ------------------------------------------------------------------

    def get_model_info(self) -> dict:
        if self.model is None:
            return {"name": "ANN_Failure_Predictor", "is_ready": False}
        cfg = self.cfg
        return {
            "name":         self.model.name,
            "n_parameters": int(self.model.count_params()),
            "n_features":   self._n_features,
            "hidden_layers":cfg["hidden_layers"],
            "activation":   "relu",
            "dropout_rate": cfg["dropout_rate"],
            "optimizer":    "adam",
            "loss":         "binary_crossentropy",
            "is_ready":     True,
        }
