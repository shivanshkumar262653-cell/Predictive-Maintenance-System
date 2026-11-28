# API Documentation
## Predictive Maintenance Intelligence System

Base URL: `http://localhost:8000`

Interactive docs (Swagger UI): `http://localhost:8000/docs`

---

## Endpoints

### GET /health
Liveness check. Returns model readiness.

**Response 200:**
```json
{
  "status": "ok",
  "model_ready": true,
  "version": "1.0.0"
}
```

---

### POST /predict
Run the full ANN + Fuzzy Logic prediction pipeline.

**Request body:**
```json
{
  "temperature": 85.0,
  "vibration": 7.0,
  "rotational_speed": 2500.0,
  "current": 32.0,
  "pressure": 6.5,
  "operating_hours": 4200.0,
  "machine_id": "M-001"
}
```

| Field | Type | Range | Description |
|-------|------|-------|-------------|
| `temperature` | float | [20, 120] °C | Required |
| `vibration` | float | [0, 15] mm/s | Required |
| `rotational_speed` | float | [500, 3500] RPM | Required |
| `current` | float | [1, 50] A | Required |
| `pressure` | float | [0.5, 10] bar | Required |
| `operating_hours` | float | [0, 8760] h | Required |
| `machine_id` | string | — | Optional, default "M-001" |

**Response 200:**
```json
{
  "machine_id": "M-001",
  "failure_probability": 0.7234,
  "risk_score": 68.5,
  "risk_level": "HIGH",
  "risk_color": "#f97316",
  "recommendation": "High maintenance risk. Schedule maintenance within 24–48 hours...",
  "key_factors": [
    {"feature": "Temperature", "value": 85.0, "importance": 0.35},
    {"feature": "Vibration", "value": 7.0, "importance": 0.28}
  ],
  "rule_activations": [
    {
      "rule_id": 11,
      "strength": 0.7,
      "consequent": "HIGH",
      "condition": "Temperature is HIGH AND Vibration is HIGH",
      "consequence": "Risk is HIGH",
      "reasoning": "Severe thermal and mechanical stress acting simultaneously."
    }
  ],
  "model_used": "ANN + Fuzzy Logic (Hybrid)",
  "sensor_values": { ... }
}
```

**Error 422:** Invalid input (e.g. temperature out of range)
**Error 503:** Model not trained yet

---

### POST /simulate
Generate realistic simulated sensor data.

**Request body:**
```json
{
  "state": "degrading",
  "step": 150,
  "predict": true
}
```

| Field | Values | Description |
|-------|--------|-------------|
| `state` | `healthy`, `degrading`, `high_risk` | Machine state to simulate |
| `step` | 0–1000 | Time step for degradation modelling |
| `predict` | bool | If true, also run prediction |

**Response 200:**
```json
{
  "state": "degrading",
  "step": 150,
  "sensor_values": { "temperature": 81.2, "vibration": 6.4, ... },
  "is_simulated": true,
  "prediction": { ... }  // null if predict=false
}
```

---

### GET /metrics
Return ANN evaluation metrics from the last training run.

**Response 200:**
```json
{
  "accuracy": 0.886,
  "precision": 0.847,
  "recall": 0.903,
  "f1_score": 0.874,
  "roc_auc": 0.931,
  "threshold": 0.5,
  "confusion_matrix": [[752, 50], [35, 163]],
  "feature_importance": {
    "temperature": 0.068,
    "vibration": 0.055,
    "operating_hours": 0.041,
    "current": 0.033,
    "pressure": 0.021,
    "rotational_speed": 0.018
  },
  "message": "Metrics from the last training run on synthetic data."
}
```

---

### GET /model-info
Return ANN architecture metadata.

**Response 200:**
```json
{
  "model_name": "ANN_Failure_Predictor",
  "n_parameters": 4929,
  "n_features": 6,
  "hidden_layers": [64, 32, 16],
  "activation": "relu",
  "dropout_rate": 0.3,
  "optimizer": "adam",
  "loss_function": "binary_crossentropy",
  "is_ready": true
}
```

---

### GET /history?limit=50
Return recent predictions from the SQLite database.

**Response 200:**
```json
{
  "records": [
    {
      "id": 42,
      "timestamp": "2024-01-15T10:30:00Z",
      "machine_id": "M-001",
      "temperature": 85.0,
      "risk_level": "HIGH",
      ...
    }
  ],
  "total": 42
}
```

---

### GET /stats
Return aggregate statistics over all stored predictions.

**Response 200:**
```json
{
  "total": 150,
  "healthy": 80,
  "low_risk": 35,
  "moderate": 20,
  "high_risk": 10,
  "critical": 5,
  "avg_failure_probability": 0.312,
  "avg_risk_score": 38.7
}
```

---

### GET /fuzzy-rules
Return all fuzzy IF-THEN rules in human-readable form.

**Response 200:**
```json
{
  "rules": [
    {
      "condition": "Temperature is LOW AND Vibration is LOW",
      "consequence": "Risk is HEALTHY",
      "reasoning": "Low thermal and mechanical stress indicates normal operation."
    },
    ...
  ],
  "total": 17
}
```

---

### GET /membership-functions
Return data for plotting fuzzy membership functions.

**Response 200:**
```json
{
  "temperature": {
    "low": [{"x": 20, "y": 1.0}, {"x": 40, "y": 0.5}, ...],
    "medium": [...],
    "high": [...]
  },
  ...
}
```
