"""
Permutation Feature Importance
================================
Measures how much each feature contributes to the ANN predictions.

METHOD
======
For each feature:
  1. Record baseline accuracy on the test set.
  2. Randomly shuffle the values of that feature (breaking its relationship
     with the label).
  3. Re-evaluate accuracy with the shuffled feature.
  4. Importance = baseline_accuracy - shuffled_accuracy.

A large drop means the model heavily relies on that feature.
A small or negative drop means the feature has little influence.

WHY PERMUTATION IMPORTANCE FOR NEURAL NETWORKS?
  Unlike tree-based importance (which uses impurity), permutation importance
  is model-agnostic and measures the actual impact on prediction performance.
  It does not require modifying the model architecture.
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import accuracy_score

from src.utils.logger import logger


class PermutationImportance:
    def __init__(self, ann, feature_names: list, cfg: dict):
        self.ann = ann
        self.feature_names = feature_names
        self.n_repeats = cfg["explainability"]["n_repeats"]
        self.rng = np.random.default_rng(cfg["explainability"]["random_seed"])

    def compute(self, X_test: np.ndarray, y_test: np.ndarray) -> dict:
        """Return {feature_name: importance_score} dict."""
        baseline_acc = accuracy_score(y_test, self.ann.predict(X_test))
        importances  = {}

        for i, feature in enumerate(self.feature_names):
            drops = []
            for _ in range(self.n_repeats):
                X_perm = X_test.copy()
                self.rng.shuffle(X_perm[:, i])
                perm_acc = accuracy_score(y_test, self.ann.predict(X_perm))
                drops.append(baseline_acc - perm_acc)
            importances[feature] = float(np.mean(drops))
            logger.debug("Importance [%s]: %.4f", feature, importances[feature])

        # Sort descending
        importances = dict(
            sorted(importances.items(), key=lambda x: x[1], reverse=True)
        )
        logger.info("Feature importance computed: %s", importances)
        return importances
