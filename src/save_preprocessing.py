import joblib
import pandas as pd
import numpy as np

from pathlib import Path
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]

RAW_PATH = ROOT / "data" / "raw" / "sensor_data.csv"
TRAIN_PATH = ROOT / "data" / "processed" / "train.csv"
MODEL_DIR = ROOT / "models"

FEATURES = [
    "temperature",
    "vibration",
    "rotational_speed",
    "current",
    "pressure",
    "operating_hours"
]

SEED = 42

df = pd.read_csv(RAW_PATH).drop_duplicates().reset_index(drop=True)

X = df[FEATURES]
y = df["failure"].astype(int)

X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.20 + 0.10, stratify=y, random_state=SEED
)

imputer = SimpleImputer(strategy="median")
scaler = StandardScaler()

X_train_i = imputer.fit_transform(X_train)
X_train_s = scaler.fit_transform(X_train_i)

existing_train = pd.read_csv(TRAIN_PATH)

recreated = pd.DataFrame(
    X_train_s,
    columns=FEATURES,
    index=y_train.index
).sort_index()

if not np.allclose(
    recreated[FEATURES].values,
    existing_train[FEATURES].values,
    atol=1e-10
):
    raise ValueError("Preprocessing verification failed. Nothing was saved.")

MODEL_DIR.mkdir(parents=True, exist_ok=True)

joblib.dump(imputer, MODEL_DIR / "sensor_imputer.pkl")
joblib.dump(scaler, MODEL_DIR / "sensor_scaler.pkl")

print("Preprocessing verification: PASSED")
print("Imputer and scaler saved successfully.")