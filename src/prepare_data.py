"""Reproducible Step 2 data pipeline for the synthetic predictive-maintenance dataset.

Run from the repository root: python src/prepare_data.py
The raw CSV is never modified. Imputation/scaling are fitted on training data only.
"""
from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
RAW_PATH = ROOT / "data" / "raw" / "sensor_data.csv"
OUT_DIR = ROOT / "data" / "processed"
REPORT_PATH = ROOT / "data" / "reports" / "data_quality_report.md"
FEATURES = ["temperature", "vibration", "rotational_speed", "current", "pressure", "operating_hours"]
TARGET = "failure"
SEED = 42
TEST_SIZE = 0.20
VAL_SIZE = 0.10


def inspect_data(df: pd.DataFrame) -> dict:
    required = FEATURES + [TARGET]
    missing_columns = sorted(set(required) - set(df.columns))
    if missing_columns:
        raise ValueError(f"Missing required columns: {missing_columns}")
    non_numeric = [c for c in required if not pd.api.types.is_numeric_dtype(df[c])]
    if non_numeric:
        raise ValueError(f"Non-numeric required columns: {non_numeric}")
    invalid_labels = sorted(set(df[TARGET].dropna().unique()) - {0, 1})
    if df[TARGET].isna().any() or invalid_labels:
        raise ValueError(f"Invalid target labels; missing={int(df[TARGET].isna().sum())}, values={invalid_labels}")
    bounds = {
        "temperature": (20, 120), "vibration": (0, 15),
        "rotational_speed": (500, 3500), "current": (1, 50),
        "pressure": (0.5, 10), "operating_hours": (0, 8760),
    }
    range_violations = {c: int(((df[c].dropna() < lo) | (df[c].dropna() > hi)).sum()) for c, (lo, hi) in bounds.items()}
    if any(range_violations.values()):
        raise ValueError(f"Sensor values outside documented generator bounds: {range_violations}")
    return {
        "rows": int(len(df)), "columns": int(len(df.columns)),
        "missing_by_column": {k: int(v) for k, v in df.isna().sum().items()},
        "duplicate_rows": int(df.duplicated().sum()),
        "class_counts": {str(k): int(v) for k, v in df[TARGET].value_counts().sort_index().items()},
        "range_violations": range_violations,
    }


def run_pipeline() -> dict:
    if not RAW_PATH.exists():
        raise FileNotFoundError(f"Raw dataset not found: {RAW_PATH}. Generate it with src.data.generator.SyntheticDataGenerator.")
    raw = pd.read_csv(RAW_PATH)
    before = inspect_data(raw)
    df = raw.copy().drop_duplicates().reset_index(drop=True)
    # Split before fitting any preprocessing object to prevent leakage.
    X = df[FEATURES]
    y = df[TARGET].astype(int)
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=TEST_SIZE + VAL_SIZE, stratify=y, random_state=SEED
    )
    relative_val = VAL_SIZE / (TEST_SIZE + VAL_SIZE)
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=1-relative_val, stratify=y_temp, random_state=SEED
    )
    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()
    X_train_i = imputer.fit_transform(X_train)
    X_val_i = imputer.transform(X_val)
    X_test_i = imputer.transform(X_test)
    X_train_s = scaler.fit_transform(X_train_i)
    X_val_s = scaler.transform(X_val_i)
    X_test_s = scaler.transform(X_test_i)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    # Save clean, imputed sensor values and labels in original units for auditability.
    full_clean = df.copy()
    full_clean[FEATURES] = imputer.fit_transform(full_clean[FEATURES])
    full_clean.to_csv(OUT_DIR / "cleaned_sensor_data.csv", index=False)
    for name, xx, yy in [
        ("train", X_train_s, y_train), ("validation", X_val_s, y_val), ("test", X_test_s, y_test)
    ]:
        part = pd.DataFrame(xx, columns=FEATURES, index=yy.index)
        part[TARGET] = yy
        part.sort_index().to_csv(OUT_DIR / f"{name}.csv", index=False)

    split_info = {
        "train": {"rows": len(y_train), "class_counts": {str(k): int(v) for k, v in y_train.value_counts().sort_index().items()}},
        "validation": {"rows": len(y_val), "class_counts": {str(k): int(v) for k, v in y_val.value_counts().sort_index().items()}},
        "test": {"rows": len(y_test), "class_counts": {str(k): int(v) for k, v in y_test.value_counts().sort_index().items()}},
    }
    report = {
        "source": "Project's own SyntheticDataGenerator (src/data/generator.py)",
        "synthetic": True, "seed": SEED, "inspection": before,
        "rows_after_duplicate_removal": int(len(df)), "duplicates_removed": int(before["duplicate_rows"]),
        "split": split_info,
        "preprocessing": "Median imputation and StandardScaler; fit on training features only for split transforms.",
        "note": "Generated data is not real machine telemetry and cannot establish real-world predictive performance.",
    }
    (OUT_DIR / "pipeline_summary.json").write_text(json.dumps(report, indent=2))
    REPORT_PATH.write_text(render_report(report), encoding="utf-8")
    print("PREDICTIVE MAINTENANCE STEP 2 PIPELINE COMPLETED")
    print(f"Raw dataset: {RAW_PATH.relative_to(ROOT)}")
    print(f"Rows inspected: {before['rows']}")
    print(f"Duplicate rows removed: {before['duplicate_rows']}")
    print(f"Missing values before imputation: {sum(before['missing_by_column'].values())}")
    print(f"Train rows: {len(y_train)} | Validation rows: {len(y_val)} | Test rows: {len(y_test)}")
    print("Validation: PASS (required fields, numeric types, binary labels, sensor bounds)")
    print(f"Outputs: {OUT_DIR.relative_to(ROOT)}")
    return report


def render_report(r: dict) -> str:
    i = r["inspection"]
    lines = [
        "# Predictive Maintenance Data Quality Report", "",
        "> **Data status: SYNTHETIC.** Records are generated by this repository's `SyntheticDataGenerator`; they are not measurements from operating industrial equipment.", "",
        "## Source and provenance", "",
        "- Source: project code at `src/data/generator.py` and settings in `config/config.yaml`.",
        "- External dataset URL: Not applicable; no third-party dataset is used in this version.",
        "- Licence: The generated CSV is produced by this project; the repository code is distributed under the repository's MIT licence. This does not imply an external data licence.",
        f"- Generator seed: `{r['seed']}`.", f"- Raw records: **{i['rows']:,}**.",
        "", "## Fields and units", "",
        "| Field | Unit | Meaning |", "|---|---|---|",
        "| `temperature` | °C | Machine surface/coolant temperature (simulated) |",
        "| `vibration` | mm/s | Mechanical vibration amplitude (simulated) |",
        "| `rotational_speed` | RPM | Shaft/motor rotational speed (simulated) |",
        "| `current` | A | Electrical current draw (simulated) |",
        "| `pressure` | bar | Hydraulic/pneumatic pressure (simulated) |",
        "| `operating_hours` | hours | Simulated hours since maintenance/overhaul |",
        "| `failure` | binary label | 0 = healthy, 1 = failure-prone sample in the generator |",
        "", "## Inspection results", "",
        f"- Rows: {i['rows']}; columns: {i['columns']}; duplicate rows: {i['duplicate_rows']}.",
        "- Missing values by field:", "",
    ]
    lines += [f"  - `{k}`: {v}" for k, v in i["missing_by_column"].items()]
    lines += ["", "## Cleaning and validation", "",
              "- The raw CSV is preserved unchanged.", "- Exact duplicate rows are removed from the working copy.",
              "- Missing numeric sensor values are imputed with the median. The target label is never imputed.",
              "- Required columns, numeric types, binary target labels, and documented sensor bounds are checked.",
              "- **Validation result: PASS** for this generated raw dataset.",
              "- The imputer and scaler used for split outputs are fitted on training features only to avoid leakage.",
              "", "## Reproducible split", "", "| Split | Rows | Healthy (0) | Failure (1) |", "|---|---:|---:|---:|"]
    for name, val in r["split"].items():
        lines.append(f"| {name.title()} | {val['rows']} | {val['class_counts'].get('0', 0)} | {val['class_counts'].get('1', 0)} |")
    lines += ["", "Random seed: `42`. Ratios: 70% train / 10% validation / 20% test.",
              "", "## Output files", "", "- `data/processed/cleaned_sensor_data.csv` — imputed data in original sensor units.",
              "- `data/processed/train.csv`, `validation.csv`, `test.csv` — standardized features and binary target.",
              "- `data/processed/pipeline_summary.json` — machine-readable run summary.",
              "", "## Limitations", "",
              "These are simulated independent snapshots, not time-series readings or real industrial measurements. The generator's distributions and thresholds are assumptions for software/pipeline development. Results must not be used for real equipment decisions without validation on representative, calibrated machine data.", ""]
    return "\n".join(lines)


if __name__ == "__main__":
    try:
        run_pipeline()
    except Exception as exc:
        print(f"PIPELINE FAILED: {exc}", file=sys.stderr)
        raise
