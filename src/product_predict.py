import json
import joblib
import numpy as np
import pandas as pd

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "models"

MODEL_PATH = MODEL_DIR / "predictive_maintenance_ann.pkl"
METADATA_PATH = MODEL_DIR / "ann_model_metadata.json"
IMPUTER_PATH = MODEL_DIR / "sensor_imputer.pkl"
SCALER_PATH = MODEL_DIR / "sensor_scaler.pkl"

with open(METADATA_PATH, "r") as file:
    METADATA = json.load(file)

FEATURES = METADATA["features"]

BOUNDS = {
    "temperature": (20, 120),
    "vibration": (0, 15),
    "rotational_speed": (500, 3500),
    "current": (1, 50),
    "pressure": (0.5, 10),
    "operating_hours": (0, 8760)
}


def validate_input(values):
    if not isinstance(values, dict):
        raise ValueError("Input must be a dictionary.")

    missing = [f for f in FEATURES if f not in values]

    if missing:
        raise ValueError(f"Missing readings: {', '.join(missing)}")

    validated = {}

    for feature in FEATURES:
        value = values[feature]

        if value is None or value == "":
            validated[feature] = np.nan
            continue

        try:
            number = float(value)
        except (TypeError, ValueError):
            raise ValueError(f"{feature} must be a valid number.")

        if not np.isfinite(number):
            raise ValueError(f"{feature} must be finite.")

        lower, upper = BOUNDS[feature]

        if number < lower or number > upper:
            raise ValueError(
                f"{feature} must be between {lower} and {upper}."
            )

        validated[feature] = number

    return validated


def predict_one(values):
    validated = validate_input(values)

    for path in [MODEL_PATH, IMPUTER_PATH, SCALER_PATH]:
        if not path.exists():
            raise FileNotFoundError(
                f"Required file not found: {path.name}"
            )

    model = joblib.load(MODEL_PATH)
    imputer = joblib.load(IMPUTER_PATH)
    scaler = joblib.load(SCALER_PATH)

    input_data = pd.DataFrame(
        [[validated[f] for f in FEATURES]],
        columns=FEATURES
    )

    imputed_data = pd.DataFrame(
        imputer.transform(input_data),
        columns=FEATURES
    )

    scaled_values = scaler.transform(imputed_data.values)

    scaled_data = pd.DataFrame(
        scaled_values,
        columns=FEATURES
    )

    prediction = int(model.predict(scaled_data)[0])

    imputed_features = [
        f for f in FEATURES if np.isnan(validated[f])
    ]

    return {
        "prediction": prediction,
        "label": (
            "Failure Predicted"
            if prediction == 1
            else "No Failure Predicted"
        ),
        "inputs": validated,
        "imputed_features": imputed_features,
        "limitation": (
            "Educational demonstration using synthetic data. "
            "Not validated for real industrial use."
        )
    }