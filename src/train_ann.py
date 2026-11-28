import json
import joblib
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    ConfusionMatrixDisplay
)

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data" / "processed"
RESULTS_DIR = ROOT / "results"
REPORTS_DIR = DATA_DIR / "reports"
MODEL_DIR = ROOT / "models"

for folder in [RESULTS_DIR, REPORTS_DIR, MODEL_DIR]:
    folder.mkdir(parents=True, exist_ok=True)

FEATURES = [
    "temperature",
    "vibration",
    "rotational_speed",
    "current",
    "pressure",
    "operating_hours"
]

TARGET = "failure"

train = pd.read_csv(DATA_DIR / "train.csv")
validation = pd.read_csv(DATA_DIR / "validation.csv")
test = pd.read_csv(DATA_DIR / "test.csv")

X_train = train[FEATURES]
y_train = train[TARGET]

X_val = validation[FEATURES]
y_val = validation[TARGET]

X_test = test[FEATURES]
y_test = test[TARGET]

model = MLPClassifier(
    hidden_layer_sizes=(32, 16),
    activation="relu",
    solver="adam",
    learning_rate_init=0.001,
    max_iter=300,
    early_stopping=True,
    validation_fraction=0.15,
    n_iter_no_change=20,
    random_state=42
)

print("Training ANN model...")

model.fit(X_train, y_train)

print("Training completed.")
print("Iterations:", model.n_iter_)
print("Final training loss:", model.loss_)

metrics = []

for name, X, y in [
    ("validation", X_val, y_val),
    ("test", X_test, y_test)
]:
    predictions = model.predict(X)

    scores = {
        "dataset": name,
        "accuracy": accuracy_score(y, predictions),
        "precision": precision_score(y, predictions, zero_division=0),
        "recall": recall_score(y, predictions, zero_division=0),
        "f1_score": f1_score(y, predictions, zero_division=0)
    }

    metrics.append(scores)

    print(f"\n{name.upper()} RESULTS")

    for key, value in scores.items():
        if key != "dataset":
            print(f"{key}: {value:.4f}")

    prediction_df = pd.DataFrame({
        "actual_failure": y.values,
        "predicted_failure": predictions
    })

    prediction_df.to_csv(
        REPORTS_DIR / f"step3_ann_{name}_predictions.csv",
        index=False
    )

    cm = confusion_matrix(y, predictions)

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=["No Failure", "Failure"]
    )

    display.plot(cmap="Blues")
    plt.title(f"ANN {name.capitalize()} Confusion Matrix")
    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR / f"step3_ann_{name}_confusion_matrix.png"
    )

    plt.close()

metrics_df = pd.DataFrame(metrics)

metrics_df.to_csv(
    REPORTS_DIR / "step3_ann_metrics.csv",
    index=False
)

plt.plot(model.loss_curve_)
plt.title("ANN Training Loss Curve")
plt.xlabel("Iterations")
plt.ylabel("Loss")
plt.grid(True)
plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "step3_ann_loss_curve.png"
)

plt.close()

joblib.dump(
    model,
    MODEL_DIR / "predictive_maintenance_ann.pkl"
)

metadata = {
    "model": "MLPClassifier",
    "architecture": [6, 32, 16, 1],
    "activation": "relu",
    "optimizer": "adam",
    "random_state": 42,
    "features": FEATURES,
    "target": TARGET,
    "training_iterations": model.n_iter_,
    "final_training_loss": model.loss_,
    "data_source": "SyntheticDataGenerator",
    "synthetic_data": True
}

with open(
    MODEL_DIR / "ann_model_metadata.json",
    "w"
) as file:
    json.dump(metadata, file, indent=4)

print("\nAll ANN results and model files saved successfully.")