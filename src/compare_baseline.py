import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

ROOT = Path(__file__).resolve().parents[1]

DATA = ROOT / "data" / "processed"
REPORTS = DATA / "reports"
RESULTS = ROOT / "results"

RESULTS.mkdir(exist_ok=True)

train = pd.read_csv(DATA / "train.csv")
validation = pd.read_csv(DATA / "validation.csv")
test = pd.read_csv(DATA / "test.csv")

val_ann = pd.read_csv(REPORTS / "step3_ann_validation_predictions.csv")
test_ann = pd.read_csv(REPORTS / "step3_ann_test_predictions.csv")

baseline_label = int(train["failure"].value_counts().idxmax())

print("Baseline majority class:", baseline_label)

def evaluate(actual, predicted):
    return {
        "accuracy": accuracy_score(actual, predicted),
        "precision": precision_score(actual, predicted, zero_division=0),
        "recall": recall_score(actual, predicted, zero_division=0),
        "f1_score": f1_score(actual, predicted, zero_division=0)
    }

results = []
prediction_files = {}

for name, split, ann in [
    ("validation", validation, val_ann),
    ("test", test, test_ann)
]:
    actual = split["failure"].to_numpy()
    ann_actual = ann["actual_failure"].to_numpy()
    ann_predicted = ann["predicted_failure"].to_numpy()

    if not np.array_equal(actual, ann_actual):
        raise ValueError(f"{name}: Actual labels do not match Step 3 predictions.")

    if len(actual) != len(ann_predicted):
        raise ValueError(f"{name}: Prediction count mismatch.")

    baseline_predictions = np.full(len(actual), baseline_label)

    for model_name, predictions in [
        ("Baseline", baseline_predictions),
        ("ANN", ann_predicted)
    ]:
        scores = evaluate(actual, predictions)
        results.append({
            "dataset": name,
            "model": model_name,
            **scores
        })

    prediction_files[name] = pd.DataFrame({
        "actual_failure": actual,
        "baseline_prediction": baseline_predictions,
        "ann_prediction": ann_predicted
    })

    prediction_files[name].to_csv(
        REPORTS / f"step4_{name}_predictions.csv", index=False
    )

comparison = pd.DataFrame(results)

comparison.to_csv(
    REPORTS / "step4_baseline_comparison.csv", index=False
)

print("\nBASELINE AND ANN COMPARISON")
print(comparison.to_string(index=False))

metrics = ["accuracy", "precision", "recall", "f1_score"]

for metric in metrics:
    comparison.pivot(
        index="dataset", columns="model", values=metric
    ).plot(kind="bar", figsize=(8, 5))

    plt.title(f"Baseline vs ANN - {metric}")
    plt.ylabel(metric)
    plt.ylim(0, 1.05)
    plt.xticks(rotation=0)
    plt.tight_layout()
    plt.savefig(RESULTS / f"step4_{metric}_comparison.png")
    plt.close()

print("\nStep 4 comparison completed successfully!")
print("Reports saved in:", REPORTS)
print("Graphs saved in:", RESULTS)