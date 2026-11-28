# System Architecture
## Predictive Maintenance Intelligence System

---

## Overview

The system uses a **hybrid Soft Computing architecture** that combines:
- **Artificial Neural Network (ANN)**: learns failure patterns from historical sensor data
- **Fuzzy Logic Inference Engine**: converts raw sensor readings and ANN output into interpretable risk scores

---

## Component Diagram

```
┌─────────────────────────────────────────────────────────────────┐
│                    SENSOR INPUT LAYER                           │
│  Temperature | Vibration | RPM | Current | Pressure | Op.Hours │
└──────────────────────────┬──────────────────────────────────────┘
                           │
                           ▼
┌─────────────────────────────────────────────────────────────────┐
│                    DATA VALIDATION                              │
│          Range checks │ Missing value detection                 │
│              (FastAPI Pydantic schemas)                         │
└──────────────────────────┬──────────────────────────────────────┘
                           │
                           ▼
┌─────────────────────────────────────────────────────────────────┐
│                  PREPROCESSING PIPELINE                         │
│   SimpleImputer (median) → StandardScaler                       │
│              Saved as scaler.pkl                                │
└──────────────────────────┬──────────────────────────────────────┘
                           │
                           ▼
┌─────────────────────────────────────────────────────────────────┐
│              ARTIFICIAL NEURAL NETWORK (ANN)                    │
│   Input(6) → Dense(64,ReLU)+BN+Drop → Dense(32,ReLU)+BN+Drop   │
│           → Dense(16,ReLU)+Drop → Dense(1,Sigmoid)             │
│                  Output: failure_probability                    │
└──────────────────────────┬──────────────────────────────────────┘
                           │
                 failure_probability ∈ [0,1]
                           │
              ┌────────────┴─────────────┐
              │    (also: raw sensors)   │
              ▼                         ▼
┌──────────────────────────────────────────────────────────────┐
│              FUZZY INFERENCE ENGINE (Mamdani)                │
│                                                              │
│  Fuzzification → Rule Evaluation → Aggregation → Defuzz     │
│                                                              │
│  Inputs: temperature, vibration, current,                    │
│          pressure, ann_probability                           │
│                                                              │
│  17 IF-THEN rules (see docs/fuzzy_logic.md)                 │
│                                                              │
│  Output: risk_score [0,100], risk_level, recommendation      │
└──────────────────────────┬───────────────────────────────────┘
                           │
                           ▼
┌─────────────────────────────────────────────────────────────────┐
│                    FASTAPI BACKEND                              │
│   POST /predict │ POST /simulate │ GET /metrics │ GET /history  │
│                      SQLite persistence                        │
└──────────────────────────┬──────────────────────────────────────┘
                           │
                           ▼
┌─────────────────────────────────────────────────────────────────┐
│                  REACT DASHBOARD                                │
│   Overview │ Predict │ Simulate │ Analytics │ Model Info        │
└─────────────────────────────────────────────────────────────────┘
```

---

## Module Responsibilities

| Module | File | Responsibility |
|--------|------|----------------|
| Data Generator | `src/data/generator.py` | Creates synthetic training data |
| Preprocessor | `src/data/preprocessor.py` | Imputation + scaling |
| ANN Model | `src/models/ann.py` | Neural network architecture |
| Model Trainer | `src/models/trainer.py` | Training pipeline + evaluation |
| Fuzzy Engine | `src/fuzzy/inference.py` | Mamdani fuzzy inference |
| Permutation Imp. | `src/explainability/importance.py` | Feature importance |
| Prediction Service | `backend/services/predictor.py` | Integrates ANN + Fuzzy |
| API | `backend/main.py` | FastAPI REST endpoints |
| Database | `backend/database.py` | SQLite history |
| Frontend | `frontend/src/` | React TypeScript dashboard |

---

## Data Flow

### Training
```
SyntheticDataGenerator.generate()
  └─► DataPreprocessor.get_split()  ← fit on TRAIN only
        └─► ANNModel.train()
              └─► ModelTrainer._evaluate()
                    └─► PermutationImportance.compute()
                          └─► Save: model.keras, scaler.pkl, metrics.pkl
```

### Inference
```
POST /predict {sensor_dict}
  └─► DataPreprocessor.transform_single()  ← uses saved scaler
        └─► ANNModel.predict_proba()  ← uses saved model
              └─► FuzzyInferenceEngine.infer()
                    └─► PredictionResponse → SQLite → Frontend
```
