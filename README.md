# 🔧 Predictive Maintenance Intelligence System

> **SC08 Soft Computing Project** — Hybrid ANN + Fuzzy Logic system for predicting machine failure before it happens.

[![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.110+-green.svg)](https://fastapi.tiangolo.com/)
[![React](https://img.shields.io/badge/React-18+-61DAFB.svg)](https://react.dev/)
[![TypeScript](https://img.shields.io/badge/TypeScript-5+-3178C6.svg)](https://www.typescriptlang.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

---

## ⚠️ Data Disclaimer

**All data used in this project is SYNTHETIC.** The `SyntheticDataGenerator` creates machine sensor readings following realistic industrial distributions. No real machine data is used or claimed. Performance metrics reflect results on this synthetic dataset only and should not be extrapolated to real machines without validation.

---

## 📋 Project Overview

The **Predictive Maintenance Intelligence System (PMIS)** predicts machine failure risk *before* failure occurs using a hybrid Soft Computing approach:

1. **Artificial Neural Network (ANN)** — learns non-linear patterns from historical sensor data to produce a failure probability.
2. **Fuzzy Logic Inference Engine** — converts raw sensor readings + ANN output into an interpretable risk score and maintenance recommendation using human-readable IF-THEN rules.

The two techniques complement each other: the ANN provides data-driven predictive power; the Fuzzy Logic provides explainability and domain-knowledge integration.

---

## 🎯 Problem Statement

Industrial machines fail unexpectedly, causing costly unplanned downtime. A single hour of downtime in a large manufacturing plant can cost $100,000–$300,000. Existing approaches:

| Approach | Problem |
|----------|--------|
| Reactive maintenance | Waits until failure — costly damage, unsafe |
| Scheduled maintenance | Fixed intervals — wastes resources, misses developing failures |
| **Predictive maintenance** | **Uses real-time sensor data to predict failure window** |

Predictive maintenance reduces downtime by 30–50% and maintenance costs by 10–25% in real-world studies.

---

## ✨ Features

- 🧠 **ANN Predictor** — 3-layer neural network with BatchNorm + Dropout
- 🔀 **Fuzzy Logic Engine** — 17 interpretable IF-THEN rules with Mamdani inference
- 📊 **Real-time Dashboard** — React + TypeScript + Tailwind CSS
- 📈 **Explainability** — Permutation Feature Importance
- 🤖 **Machine Simulator** — Healthy / Degrading / High-Risk profiles
- 💾 **History Tracking** — SQLite persistence of all predictions
- 🔌 **REST API** — FastAPI with full Swagger/OpenAPI documentation
- 🐳 **Docker Support** — Dockerfile + docker-compose.yml
- ✅ **Real Tests** — pytest suite covering ML pipeline + API

---

## 🏗️ Architecture

```mermaid
flowchart TD
    A[Sensor Input\nTemp · Vibration · RPM · Current · Pressure · Hours] --> B[Data Validation\nPydantic schemas]
    B --> C[Preprocessing Pipeline\nSimpleImputer + StandardScaler]
    C --> D[ANN\n64→32→16→1 Sigmoid]
    D --> E[failure_probability ∈ 0,1]
    E --> F[Fuzzy Inference Engine\nMamdani · 17 IF-THEN rules]
    A --> F
    F --> G[Risk Score 0–100\nRisk Level · Recommendation]
    G --> H[FastAPI Backend]
    H --> I[React Dashboard]
    H --> J[SQLite History]
```

---

## 🧠 ANN Explanation

### Architecture
```
Input  (6 features)
  ↓
Dense(64, ReLU) + BatchNorm + Dropout(0.3)
  ↓
Dense(32, ReLU) + BatchNorm + Dropout(0.3)
  ↓
Dense(16, ReLU) + Dropout(0.21)
  ↓
Dense(1, Sigmoid) → failure_probability
```

### Why this architecture?
- **3 hidden layers**: enough depth to capture non-linear sensor interactions without overfitting a 5000-sample dataset
- **BatchNormalisation**: stabilises training, allows higher learning rates
- **Dropout**: primary regulariser — prevents co-adaptation of neurons
- **Sigmoid output**: produces calibrated probability, directly usable by Fuzzy Logic

### Loss Function
**Binary Cross-Entropy**: BCE = −[y·log(p) + (1−y)·log(1−p)]

Penalises confident wrong predictions heavily. Appropriate for binary probabilistic outputs.

### Why ANN for Predictive Maintenance?
- Captures complex non-linear relationships between sensor readings
- Learns automatically from historical failure data
- Produces a continuous probability, not just a binary flag
- Scales well with more data

---

## 🔀 Fuzzy Logic Explanation

### Why Fuzzy Logic?
Sensor readings are continuous and uncertain. A hard threshold (e.g. "fail if temp > 80°C") is brittle at the boundary. Fuzzy Logic allows **partial membership**:

- Temperature 79°C might be 60% HIGH and 40% MEDIUM
- This better models real uncertainty and gradual degradation

### Membership Functions
Each input variable is described by three linguistic sets: LOW, MEDIUM, HIGH.

```
Temperature membership functions:

μ(x)  
1.0 ┤    /\          /\         /▔▔
    │   /  \        /  \       /
0.5 ┤  /    \      /    \     /
    │ /      \    /      \   /
0.0 ┼────────────────────────────→ °C
    20  40  55  70  85  100  120
        LOW     MED     HIGH
```

### Fuzzy Rules (17 total)

**Healthy:**
- IF Temperature LOW AND Vibration LOW → Risk HEALTHY
- IF ANN Probability LOW AND Vibration LOW → Risk HEALTHY

**Moderate:**
- IF Temperature MEDIUM AND Vibration MEDIUM → Risk MODERATE
- IF Current HIGH AND Vibration LOW → Risk MODERATE

**High:**
- IF Temperature HIGH AND Vibration HIGH → Risk HIGH
- IF ANN Probability HIGH AND Vibration MEDIUM → Risk HIGH

**Critical:**
- IF ANN Probability HIGH AND Vibration HIGH → Risk CRITICAL
- IF Temp HIGH AND Vibration HIGH AND Current HIGH → Risk CRITICAL

### Inference Process (Mamdani)
1. **Fuzzification** — map sensor values to membership degrees [0,1]
2. **Rule Evaluation** — AND = min(), OR = max()
3. **Aggregation** — combine consequents with element-wise max
4. **Defuzzification** — centroid: score = Σ(u·μ(u)) / Σ(μ(u))

---

## 🔄 Hybrid ANN + Fuzzy Workflow

```
1. Sensor readings arrive (real or simulated)
2. Pydantic validates ranges
3. SimpleImputer fills any missing values
4. StandardScaler normalises features
5. ANN outputs failure_probability ∈ [0, 1]
6. Fuzzy engine receives (raw sensor values + failure_probability)
7. 17 IF-THEN rules are evaluated
8. Risk score [0, 100] is computed via centroid defuzzification
9. Risk level and recommendation are generated
10. Result is stored in SQLite and returned to dashboard
```

**Why both?**
| | ANN | Fuzzy Logic |
|--|-----|-------------|
| Learns from data | ✅ | ❌ |
| Interpretable | ❌ Black box | ✅ Human rules |
| Handles uncertainty | Partially | ✅ By design |
| Combined | **Predictive power** | **Explainability** |

---

## 📂 Project Structure

```
predictive-maintenance/
├── config/
│   └── config.yaml              # All hyperparameters and paths
├── data/
│   ├── raw/                     # Generated synthetic CSV
│   └── history.db               # SQLite prediction history
├── models/
│   ├── ann_model.keras          # Trained ANN
│   ├── scaler.pkl               # Fitted preprocessor
│   ├── metrics.pkl              # Evaluation metrics
│   ├── feature_importance.pkl   # Permutation importance
│   └── plots/                   # Training curves, confusion matrix
├── src/
│   ├── data/
│   │   ├── generator.py         # Synthetic data generator ⚠️ SYNTHETIC
│   │   └── preprocessor.py      # Imputation + scaling pipeline
│   ├── models/
│   │   ├── ann.py               # ANN model (Keras)
│   │   └── trainer.py           # Training pipeline
│   ├── fuzzy/
│   │   └── inference.py         # Mamdani fuzzy inference engine
│   ├── explainability/
│   │   └── importance.py        # Permutation feature importance
│   └── utils/
│       ├── config.py            # Config loader
│       └── logger.py            # Structured logging
├── backend/
│   ├── main.py                  # FastAPI app entry point
│   ├── models.py                # Pydantic request/response schemas
│   ├── database.py              # SQLite persistence layer
│   └── services/
│       └── predictor.py         # ANN + Fuzzy integration service
├── frontend/
│   ├── src/
│   │   ├── App.tsx              # React app root
│   │   ├── pages/               # Page components
│   │   └── components/          # Reusable UI components
│   ├── package.json
│   └── tailwind.config.js
├── tests/
│   ├── test_fuzzy.py            # Fuzzy engine tests
│   ├── test_preprocessing.py    # Preprocessing pipeline tests
│   └── test_api.py              # FastAPI endpoint tests
├── docs/
│   ├── architecture.md
│   ├── api.md
│   ├── dataset.md
│   └── viva_questions.md        # Technical interview guide
├── scripts/
│   ├── train.py                 # Run full training pipeline
│   ├── run_server.py            # Start backend
│   └── run.sh                   # One-shot setup + run
├── notebooks/                   # Jupyter notebooks
├── requirements.txt
├── Dockerfile
├── docker-compose.yml
└── .env.example
```

---

## 🚀 Installation

### Prerequisites
- Python 3.10+
- Node.js 18+ (for frontend)

### Backend Setup

```bash
# Clone the repository
git clone https://github.com/your-username/predictive-maintenance
cd predictive-maintenance

# Create virtual environment (recommended)
python -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate

# Install Python dependencies
pip install -r requirements.txt
```

### Frontend Setup

```bash
cd frontend
npm install
cd ..
```

---

## 🏋️ How to Train

```bash
# From the project root:
python scripts/train.py
```

This will:
1. Generate 5,000 synthetic sensor readings (labelled SYNTHETIC)
2. Split into train (70%) / val (10%) / test (20%) — stratified, no data leakage
3. Train the ANN with early stopping
4. Evaluate on the test set (accuracy, precision, recall, F1, ROC-AUC)
5. Compute permutation feature importance
6. Save: `models/ann_model.keras`, `models/scaler.pkl`, `models/metrics.pkl`
7. Save plots to `models/plots/`

**Training time:** ~2–5 minutes on CPU.

---

## ▶️ How to Run

### Option 1: One-shot script
```bash
bash scripts/run.sh
```

### Option 2: Manual
```bash
# Terminal 1: Backend
python scripts/run_server.py
# → API at http://localhost:8000
# → Swagger UI at http://localhost:8000/docs

# Terminal 2: Frontend
cd frontend && npm run dev
# → Dashboard at http://localhost:5173
```

### Option 3: Docker
```bash
docker-compose up --build
# Backend: http://localhost:8000
# Frontend: http://localhost:5173
```

---

## 📡 API Documentation

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/health` | Liveness check + model status |
| `POST` | `/predict` | Run ANN + Fuzzy prediction |
| `POST` | `/simulate` | Generate simulated sensor data |
| `GET` | `/metrics` | Model evaluation metrics |
| `GET` | `/model-info` | ANN architecture details |
| `GET` | `/history` | Recent prediction history |
| `GET` | `/stats` | Aggregate statistics |
| `GET` | `/fuzzy-rules` | Human-readable fuzzy rules |
| `GET` | `/membership-functions` | MF data for plotting |

Full docs: **[docs/api.md](docs/api.md)** or Swagger UI at `/docs`

### Example request
```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "temperature": 85.0,
    "vibration": 7.0,
    "rotational_speed": 2500.0,
    "current": 32.0,
    "pressure": 6.5,
    "operating_hours": 4200.0
  }'
```

```json
{
  "failure_probability": 0.7234,
  "risk_score": 68.5,
  "risk_level": "HIGH",
  "recommendation": "High maintenance risk. Schedule maintenance within 24–48 hours...",
  "key_factors": [...],
  "rule_activations": [...]
}
```

---

## 📊 Model Evaluation

> ⚠️ Metrics below are indicative values on SYNTHETIC data. Real-world performance requires validation on actual machine sensor logs.

| Metric | Typical Range (synthetic) | Meaning |
|--------|--------------------------|--------|
| Accuracy | 85–92% | % predictions correct |
| Precision | 80–90% | When we predict failure, how often right? |
| Recall | 85–95% | Of real failures, how many caught? |
| F1-Score | 83–92% | Harmonic mean of precision + recall |
| ROC-AUC | 90–97% | Discrimination ability |

**Priority: Recall > Precision** — missing a real failure is more costly than a false alarm.

Actual metrics are computed on the test set during training and visible in the dashboard under **Model Info**.

---

## 🔍 Explainability

### Permutation Feature Importance
For each feature, we randomly shuffle its values and measure the accuracy drop.
A large drop = the model relies heavily on that feature.

Typical ranking on synthetic data:
1. `temperature` — highest impact
2. `vibration`
3. `operating_hours`
4. `current`
5. `pressure`
6. `rotational_speed`

### Fuzzy Rule Transparency
All 17 fuzzy rules are visible in the dashboard under **Fuzzy Rules** and in `docs/viva_questions.md`. Each rule includes:
- The IF-THEN condition
- The physical reasoning behind it
- The activation strength for the current reading

---

## ⚡ 2-Minute Demo Flow

1. Open dashboard → **Overview** shows prediction statistics
2. Click **Predict** → enter sensor values → click **Run Prediction**
3. See ANN failure probability + Fuzzy risk score + colour-coded risk level
4. Read the maintenance recommendation
5. Click **Fired Rules** to see which fuzzy rules activated and why
6. Click **Simulate** → select "Degrading Machine" → watch risk increase with each step
7. Click **Analytics** → see history chart and feature importance
8. Click **Model Info** → see ANN architecture + evaluation metrics

---

## ⚠️ Limitations

1. **Synthetic data** — performance on real machines requires re-training with real sensor logs
2. **No time-series modelling** — treats each reading independently; an LSTM would capture degradation trends
3. **Fixed ANN architecture** — not hyperparameter-tuned; a grid search may improve performance
4. **Hand-crafted fuzzy rules** — encode general engineering knowledge, not machine-specific behaviour
5. **No uncertainty quantification** — point estimate only; Bayesian methods would give confidence intervals
6. **No sensor drift** — real sensors degrade and require calibration over time

---

## 🚀 Future Improvements

- [ ] LSTM / Transformer for time-series sensor data
- [ ] SHAP explanations per prediction
- [ ] Real dataset integration (e.g. NASA CMAPSS, UCI Predictive Maintenance)
- [ ] Anomaly detection layer (Autoencoder)
- [ ] Multi-machine support with per-machine baseline calibration
- [ ] Alerting system (email/SMS when risk > threshold)
- [ ] OPC-UA / MQTT integration for live PLC data
- [ ] Bayesian Neural Network for uncertainty quantification
- [ ] Adaptive fuzzy rules that update with new failure data

---

## 🎓 How This Demonstrates Soft Computing

### Neural Networks (Learning)
The ANN learns the non-linear mapping from sensor readings to failure probability without explicit programming of rules. This embodies the **learning** principle of Soft Computing.

### Fuzzy Logic (Uncertainty Handling)
Sensor readings are inherently uncertain and continuous. Fuzzy Logic's linguistic variables (LOW, MEDIUM, HIGH) and partial membership naturally handle this **uncertainty** without artificial hard boundaries.

### Hybrid Intelligent System
Combining ANN + Fuzzy Logic demonstrates that **soft computing techniques complement each other**: the ANN compensates for fuzzy logic's inability to learn; fuzzy logic compensates for the ANN's lack of interpretability.

### Decision-Making Under Uncertainty
The system makes maintenance decisions (HEALTHY / WARNING / HIGH / CRITICAL) from noisy, incomplete sensor data — the core challenge Soft Computing addresses.

---

## 🧪 Running Tests

```bash
pytest tests/ -v
```

Test coverage:
- Fuzzy membership functions (unit)
- Fuzzy inference sanity checks (healthy → low score, critical → high score)
- Preprocessing (imputation, scaling, save/load)
- FastAPI endpoints (valid inputs, invalid inputs, edge cases)

---

## 👥 Team / Contributors

- **Shivansh Kumar** — Project Author, ML Engineering, Fuzzy Logic Design

Soft Computing Project SC08 | B.Tech / M.Tech Computer Science

---

## 📄 License

MIT License — see [LICENSE](LICENSE)

---

## 📚 References

- Zadeh, L.A. (1965). Fuzzy sets. *Information and Control*, 8(3), 338-353.
- Mamdani, E.H. (1974). Application of fuzzy algorithms for control of simple dynamic plant. *Proceedings of the IEE*, 121(12), 1585-1588.
- Chollet, F. (2021). *Deep Learning with Python* (2nd ed.). Manning.
- Sklearn documentation: Permutation Feature Importance
- NASA CMAPSS dataset (referenced for future real-data integration)

---

## Step 2 — Data preparation and validation

The current Step 2 workflow uses the repository's documented **synthetic** sensor-data generator. It does not use a third-party or real-factory dataset. See [`data/README.md`](data/README.md) for provenance, sensor units/assumptions, limitations and the reproducible plan.

To regenerate the raw data (if needed) and run the pipeline from the repository root:

```bash
python -c "from src.data.generator import SyntheticDataGenerator; SyntheticDataGenerator(random_seed=42).save('data/raw/sensor_data.csv')"
python src/prepare_data.py
```

The executed inspection notebook is [`notebooks/01_data_inspection.ipynb`](notebooks/01_data_inspection.ipynb). The pipeline writes cleaned data and stratified train/validation/test CSVs to `data/processed/`, with the quality report at `data/reports/data_quality_report.md`. All outputs remain synthetic and are for reproducible academic/software testing, not real equipment decisions.
# Predictive Maintenance System — BhaicharaLabs

Educational predictive-maintenance demonstration using synthetic sensor data and a saved ANN classifier.

## Environment

- Python 3.11.9 (recorded development environment)
- Streamlit application
- Dependencies: `requirements-product-v1.txt`

## Quick start

From the repository root in PowerShell:

```powershell
python -m pip install -r requirements-product-v1.txt
python -m streamlit run src/app.py
```

Open the local Streamlit URL printed in the terminal. Enter the six sensor readings and select **Predict Machine Condition**. The application validates values, applies saved median imputation/scaling artifacts, and displays a binary prediction with an educational-use notice.

## Automated tests

```powershell
python -m unittest src.test_product_predict -v
```

The shared Step 6 run recorded 7 passing tests. Re-run this command on the final commit before submission.

## Project structure

- `src/app.py` — Streamlit entry point
- `src/product_predict.py` — input validation and saved-model inference
- `src/test_product_predict.py` — product tests
- `notebooks/` — data inspection and ANN notebook
- `data/` — raw and processed synthetic data
- `models/` — saved ANN, imputer, scaler and metadata
- `data/processed/reports/` — metrics and prediction/comparison CSVs
- `results/` — plots and comparison figures
- `report/` — final report
- `presentation/` — editable slides and PDF

## Important limitation

The data is synthetic. This project is an educational demonstration and is not validated for real industrial use. Sensor units should be interpreted only where explicitly documented by the project.

## Team

BhaicharaLabs — Harsh Dedha (Team Leader), Shivansh Kumar (Team Member).
