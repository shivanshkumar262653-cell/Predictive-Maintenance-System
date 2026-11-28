"""
Training Pipeline
==================
Orchestrates: data generation → preprocessing → ANN training → evaluation → plots.
"""
from __future__ import annotations

import pickle
import numpy as np
import matplotlib
matplotlib.use("Agg")  # headless backend
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix,
)

from src.data.generator import SyntheticDataGenerator
from src.data.preprocessor import DataPreprocessor
from src.models.ann import ANNModel
from src.explainability.importance import PermutationImportance
from src.utils.config import load_config
from src.utils.logger import logger


class ModelTrainer:
    def __init__(self):
        self.cfg = load_config()

    def run(self) -> dict:
        """Full end-to-end training pipeline. Returns metrics dict."""
        cfg = self.cfg

        # 1. Generate data
        gen = SyntheticDataGenerator()
        df  = gen.generate(cfg["data"]["n_samples"])
        raw_path = Path(cfg["data"]["raw_path"])
        raw_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(raw_path, index=False)
        logger.info("Dataset saved to %s", raw_path)

        # 2. Preprocess
        prep = DataPreprocessor()
        X_train, X_val, X_test, y_train, y_val, y_test = prep.get_split(
            df,
            test_size=cfg["data"]["test_size"],
            val_size=cfg["data"]["val_size"],
            random_seed=cfg["data"]["random_seed"],
        )
        prep.save(cfg["ann"]["paths"]["scaler"])

        # 3. Build + train ANN
        ann = ANNModel()
        ann.build(n_features=X_train.shape[1])
        history = ann.train(X_train, y_train, X_val, y_val)
        ann.save(cfg["ann"]["paths"]["model"])

        # 4. Evaluate
        metrics = self._evaluate(ann, X_test, y_test, history)

        # 5. Feature importance
        pi = PermutationImportance(ann, prep.feature_names, cfg)
        importance = pi.compute(X_test, y_test)
        imp_path = Path(cfg["explainability"]["importance_path"])
        imp_path.parent.mkdir(parents=True, exist_ok=True)
        with open(imp_path, "wb") as fh:
            pickle.dump(importance, fh)

        # 6. Plots
        plot_dir = Path(cfg["ann"]["paths"]["plots"])
        plot_dir.mkdir(parents=True, exist_ok=True)
        self._plot_training(history, plot_dir)
        self._plot_confusion_matrix(metrics["confusion_matrix"], plot_dir)
        self._plot_feature_importance(importance, plot_dir)

        # 7. Save metrics
        metrics_path = Path(cfg["ann"]["paths"]["metrics"])
        metrics_path.parent.mkdir(parents=True, exist_ok=True)
        with open(metrics_path, "wb") as fh:
            pickle.dump(metrics, fh)

        logger.info("Training complete. Metrics: %s", {
            k: round(v, 4) for k, v in metrics.items() if isinstance(v, float)
        })
        return metrics

    def _evaluate(self, ann: ANNModel, X_test, y_test, history) -> dict:
        proba = ann.predict_proba(X_test)
        preds = (proba >= self.cfg["ann"]["threshold"]).astype(int)
        cm = confusion_matrix(y_test, preds).tolist()
        return {
            "accuracy":          float(accuracy_score(y_test, preds)),
            "precision":         float(precision_score(y_test, preds, zero_division=0)),
            "recall":            float(recall_score(y_test, preds, zero_division=0)),
            "f1_score":          float(f1_score(y_test, preds, zero_division=0)),
            "roc_auc":           float(roc_auc_score(y_test, proba)),
            "threshold":         float(self.cfg["ann"]["threshold"]),
            "confusion_matrix":  cm,
            "val_loss_history":  history.history.get("val_loss", []),
            "train_loss_history":history.history.get("loss", []),
        }

    def _plot_training(self, history, plot_dir: Path):
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        axes[0].plot(history.history["loss"],     label="Train loss")
        axes[0].plot(history.history["val_loss"],  label="Val loss")
        axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("Loss")
        axes[0].set_title("Training and Validation Loss")
        axes[0].legend(); axes[0].grid(True)
        axes[1].plot(history.history["accuracy"],     label="Train acc")
        axes[1].plot(history.history["val_accuracy"],  label="Val acc")
        axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("Accuracy")
        axes[1].set_title("Training and Validation Accuracy")
        axes[1].legend(); axes[1].grid(True)
        plt.tight_layout()
        fig.savefig(plot_dir / "training_curves.png", dpi=120, bbox_inches="tight")
        plt.close(fig)

    def _plot_confusion_matrix(self, cm: list, plot_dir: Path):
        cm_arr = np.array(cm)
        fig, ax = plt.subplots(figsize=(5, 4))
        im = ax.imshow(cm_arr, interpolation="nearest", cmap="Blues")
        fig.colorbar(im, ax=ax)
        classes = ["Healthy", "Failure"]
        ax.set(xticks=[0, 1], yticks=[0, 1],
               xticklabels=classes, yticklabels=classes,
               xlabel="Predicted", ylabel="True",
               title="Confusion Matrix (Test Set)")
        thresh = cm_arr.max() / 2
        for i in range(2):
            for j in range(2):
                ax.text(j, i, str(cm_arr[i, j]),
                        ha="center", va="center",
                        color="white" if cm_arr[i, j] > thresh else "black")
        plt.tight_layout()
        fig.savefig(plot_dir / "confusion_matrix.png", dpi=120, bbox_inches="tight")
        plt.close(fig)

    def _plot_feature_importance(self, importance: dict, plot_dir: Path):
        names  = list(importance.keys())
        scores = list(importance.values())
        sorted_pairs = sorted(zip(names, scores), key=lambda x: x[1])
        names, scores = zip(*sorted_pairs)
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.barh(names, scores, color="steelblue")
        ax.set_xlabel("Permutation Importance (mean accuracy drop)")
        ax.set_title("Feature Importance (Permutation Method)")
        ax.grid(axis="x", alpha=0.4)
        plt.tight_layout()
        fig.savefig(plot_dir / "feature_importance.png", dpi=120, bbox_inches="tight")
        plt.close(fig)
