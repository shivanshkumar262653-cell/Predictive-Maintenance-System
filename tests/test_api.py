"""
pytest tests for FastAPI endpoints.

Uses TestClient so no live server is needed.
Model-dependent endpoints are tested with a mock service to keep tests
fast and independent of training.
"""
from __future__ import annotations

import json
from unittest.mock import patch, MagicMock
import pytest
from fastapi.testclient import TestClient

from backend.main import app

client = TestClient(app)


# ---------------------------------------------------------------------------
# Mocked prediction result (returned by PredictionService.predict)
# ---------------------------------------------------------------------------

MOCK_RESULT = {
    "failure_probability": 0.72,
    "risk_score":          68.5,
    "risk_level":          "HIGH",
    "risk_color":          "#f97316",
    "recommendation":      "Schedule maintenance within 48 hours.",
    "key_factors":         [
        {"feature": "Temperature", "value": 85.0, "importance": 0.35},
        {"feature": "Vibration",   "value": 7.0,  "importance": 0.28},
    ],
    "rule_activations":    [
        {
            "rule_id": 11, "strength": 0.7,
            "consequent": "HIGH",
            "condition": "Temperature is HIGH AND Vibration is HIGH",
            "consequence": "Risk is HIGH",
            "reasoning": "Severe thermal and mechanical stress."
        }
    ],
    "model_used": "ANN + Fuzzy Logic (Hybrid)",
}

VALID_SENSOR = {
    "temperature":      85.0,
    "vibration":        7.0,
    "rotational_speed": 2500.0,
    "current":          32.0,
    "pressure":         6.5,
    "operating_hours":  4200.0,
    "machine_id":       "M-001",
}


# ---------------------------------------------------------------------------
# Helper: patch the prediction service
# ---------------------------------------------------------------------------

def _mock_service(result=None):
    svc = MagicMock()
    svc.is_ready.return_value = True
    svc.predict.return_value = result or MOCK_RESULT
    svc.get_metrics.return_value = {
        "accuracy": 0.88, "precision": 0.85, "recall": 0.90,
        "f1_score": 0.87, "roc_auc": 0.93, "threshold": 0.5,
        "confusion_matrix": [[80, 10], [8, 102]],
    }
    svc.get_model_info.return_value = {
        "name": "ANN_Failure_Predictor", "n_parameters": 4929,
        "n_features": 6, "hidden_layers": [64, 32, 16],
        "activation": "relu", "dropout_rate": 0.3,
        "optimizer": "adam", "loss": "binary_crossentropy",
    }
    svc.get_feature_importance.return_value = {
        "temperature": 0.35, "vibration": 0.28
    }
    return svc


# ---------------------------------------------------------------------------
# /health
# ---------------------------------------------------------------------------

class TestHealthEndpoint:
    def test_health_returns_200(self):
        resp = client.get("/health")
        assert resp.status_code == 200

    def test_health_has_status_field(self):
        resp = client.get("/health")
        assert resp.json()["status"] == "ok"

    def test_health_has_model_ready_field(self):
        resp = client.get("/health")
        assert "model_ready" in resp.json()


# ---------------------------------------------------------------------------
# /predict
# ---------------------------------------------------------------------------

class TestPredictEndpoint:
    def test_predict_valid_input(self):
        with patch("backend.main.PredictionService.get_instance") as mock_get:
            mock_get.return_value = _mock_service()
            resp = client.post("/predict", json=VALID_SENSOR)
        assert resp.status_code == 200
        data = resp.json()
        assert "failure_probability" in data
        assert "risk_score" in data
        assert "risk_level" in data
        assert "recommendation" in data

    def test_predict_failure_probability_in_range(self):
        with patch("backend.main.PredictionService.get_instance") as mock_get:
            mock_get.return_value = _mock_service()
            resp = client.post("/predict", json=VALID_SENSOR)
        prob = resp.json()["failure_probability"]
        assert 0.0 <= prob <= 1.0

    def test_predict_risk_score_in_range(self):
        with patch("backend.main.PredictionService.get_instance") as mock_get:
            mock_get.return_value = _mock_service()
            resp = client.post("/predict", json=VALID_SENSOR)
        score = resp.json()["risk_score"]
        assert 0.0 <= score <= 100.0

    def test_predict_temperature_too_low(self):
        bad = {**VALID_SENSOR, "temperature": 5.0}  # below 20.0 minimum
        resp = client.post("/predict", json=bad)
        assert resp.status_code == 422

    def test_predict_temperature_too_high(self):
        bad = {**VALID_SENSOR, "temperature": 200.0}  # above 120.0 maximum
        resp = client.post("/predict", json=bad)
        assert resp.status_code == 422

    def test_predict_negative_vibration(self):
        bad = {**VALID_SENSOR, "vibration": -1.0}
        resp = client.post("/predict", json=bad)
        assert resp.status_code == 422

    def test_predict_missing_field(self):
        incomplete = {k: v for k, v in VALID_SENSOR.items() if k != "temperature"}
        resp = client.post("/predict", json=incomplete)
        assert resp.status_code == 422

    def test_predict_key_factors_is_list(self):
        with patch("backend.main.PredictionService.get_instance") as mock_get:
            mock_get.return_value = _mock_service()
            resp = client.post("/predict", json=VALID_SENSOR)
        assert isinstance(resp.json()["key_factors"], list)


# ---------------------------------------------------------------------------
# /simulate
# ---------------------------------------------------------------------------

class TestSimulateEndpoint:
    def test_simulate_healthy_state(self):
        with patch("backend.main.PredictionService.get_instance") as mock_get:
            mock_get.return_value = _mock_service()
            resp = client.post("/simulate", json={"state": "healthy", "predict": False})
        assert resp.status_code == 200
        data = resp.json()
        assert data["is_simulated"] is True
        assert "sensor_values" in data

    def test_simulate_degrading_state(self):
        with patch("backend.main.PredictionService.get_instance") as mock_get:
            mock_get.return_value = _mock_service()
            resp = client.post("/simulate", json={"state": "degrading", "step": 50, "predict": False})
        assert resp.status_code == 200

    def test_simulate_high_risk_state(self):
        with patch("backend.main.PredictionService.get_instance") as mock_get:
            mock_get.return_value = _mock_service()
            resp = client.post("/simulate", json={"state": "high_risk", "predict": False})
        assert resp.status_code == 200

    def test_simulate_invalid_state(self):
        resp = client.post("/simulate", json={"state": "exploding"})
        assert resp.status_code == 422

    def test_simulate_sensor_values_not_empty(self):
        with patch("backend.main.PredictionService.get_instance") as mock_get:
            mock_get.return_value = _mock_service()
            resp = client.post("/simulate", json={"state": "healthy", "predict": False})
        assert len(resp.json()["sensor_values"]) > 0


# ---------------------------------------------------------------------------
# /fuzzy-rules
# ---------------------------------------------------------------------------

class TestFuzzyRulesEndpoint:
    def test_returns_200(self):
        resp = client.get("/fuzzy-rules")
        assert resp.status_code == 200

    def test_rules_is_list(self):
        resp = client.get("/fuzzy-rules")
        assert isinstance(resp.json()["rules"], list)

    def test_rules_not_empty(self):
        resp = client.get("/fuzzy-rules")
        assert len(resp.json()["rules"]) > 0


# ---------------------------------------------------------------------------
# /history and /stats
# ---------------------------------------------------------------------------

class TestHistoryEndpoint:
    def test_history_returns_200(self):
        resp = client.get("/history")
        assert resp.status_code == 200

    def test_history_has_records_key(self):
        resp = client.get("/history")
        assert "records" in resp.json()

    def test_stats_returns_200(self):
        resp = client.get("/stats")
        assert resp.status_code == 200

    def test_stats_has_total_key(self):
        resp = client.get("/stats")
        assert "total" in resp.json()

    def test_history_invalid_limit(self):
        resp = client.get("/history?limit=600")  # above 500 max
        assert resp.status_code == 400
