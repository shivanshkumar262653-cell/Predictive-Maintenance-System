"""
FastAPI Application Entry Point
================================
Starts the REST API server for the Predictive Maintenance Intelligence System.

Endpoints:
  GET  /health           — liveness check
  GET  /model-info       — ANN architecture summary
  GET  /metrics          — evaluation metrics + feature importance
  GET  /history          — recent prediction history
  GET  /stats            — aggregate dashboard statistics
  GET  /fuzzy-rules      — human-readable fuzzy rule descriptions
  GET  /membership-functions  — data for plotting fuzzy MFs
  POST /predict          — run full ANN + Fuzzy prediction
  POST /simulate         — generate simulated sensor data (optionally predict)
"""
from __future__ import annotations

import os
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pathlib import Path

from backend.models import (
    SensorInput, SimulateRequest,
    PredictionResponse, SimulateResponse,
    ModelInfoResponse, MetricsResponse,
    HistoryResponse, StatsResponse, HealthResponse,
)
from backend.database import init_db, insert_prediction, fetch_recent_predictions, fetch_stats
from backend.services.predictor import PredictionService
from src.data.generator import MachineSimulator
from src.utils.config import load_config
from src.utils.logger import logger


# ---------------------------------------------------------------------------
# Lifespan (startup / shutdown)
# ---------------------------------------------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Starting Predictive Maintenance API...")
    init_db()
    # Pre-load the model so the first request is fast
    svc = PredictionService.get_instance()
    if svc.is_ready():
        logger.info("Model loaded successfully.")
    else:
        logger.warning("Model not ready. Run training first: python scripts/train.py")
    yield
    logger.info("Shutting down API.")


# ---------------------------------------------------------------------------
# App factory
# ---------------------------------------------------------------------------

cfg = load_config()

app = FastAPI(
    title="Predictive Maintenance Intelligence System",
    description=(
        "Hybrid ANN + Fuzzy Logic system for predicting machine failure risk.\n\n"
        "SC08 Soft Computing Project"
    ),
    version="1.0.0",
    lifespan=lifespan,
)

# CORS — allow the React dev server
app.add_middleware(
    CORSMiddleware,
    allow_origins=cfg["api"]["cors_origins"] + ["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _get_service() -> PredictionService:
    svc = PredictionService.get_instance()
    if not svc.is_ready():
        raise HTTPException(
            status_code=503,
            detail="Model not loaded. Run 'python scripts/train.py' to train the model first."
        )
    return svc


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.get("/health", response_model=HealthResponse, tags=["System"])
def health_check():
    """Liveness probe. Returns model readiness status."""
    svc = PredictionService.get_instance()
    return HealthResponse(
        status="ok",
        model_ready=svc.is_ready(),
        version="1.0.0",
    )


@app.get("/model-info", response_model=ModelInfoResponse, tags=["Model"])
def get_model_info():
    """Return ANN architecture metadata."""
    svc = _get_service()
    info = svc.get_model_info()
    return ModelInfoResponse(
        model_name=info.get("name", "ANN_Failure_Predictor"),
        n_parameters=info.get("n_parameters", 0),
        n_features=info.get("n_features", 6),
        hidden_layers=info.get("hidden_layers", []),
        activation=info.get("activation", "relu"),
        dropout_rate=info.get("dropout_rate", 0.3),
        optimizer=info.get("optimizer", "adam"),
        loss_function=info.get("loss", "binary_crossentropy"),
        is_ready=True,
    )


@app.get("/metrics", response_model=MetricsResponse, tags=["Model"])
def get_metrics():
    """Return evaluation metrics from the most recent training run."""
    svc = _get_service()
    m = svc.get_metrics()
    imp = svc.get_feature_importance()
    if not m:
        return MetricsResponse(message="No metrics available. Train the model first.")
    return MetricsResponse(
        accuracy=m.get("accuracy"),
        precision=m.get("precision"),
        recall=m.get("recall"),
        f1_score=m.get("f1_score"),
        roc_auc=m.get("roc_auc"),
        threshold=m.get("threshold"),
        confusion_matrix=m.get("confusion_matrix"),
        feature_importance=imp,
        message="Metrics from the last training run on synthetic data.",
    )


@app.get("/history", response_model=HistoryResponse, tags=["History"])
def get_history(limit: int = 50):
    """Return the most recent predictions from the SQLite database."""
    if limit < 1 or limit > 500:
        raise HTTPException(status_code=400, detail="limit must be between 1 and 500")
    records = fetch_recent_predictions(limit=limit)
    return HistoryResponse(records=records, total=len(records))


@app.get("/stats", response_model=StatsResponse, tags=["History"])
def get_stats():
    """Return aggregate statistics over all stored predictions."""
    s = fetch_stats()
    return StatsResponse(
        total=s.get("total", 0) or 0,
        healthy=s.get("healthy", 0) or 0,
        low_risk=s.get("low_risk", 0) or 0,
        moderate=s.get("moderate", 0) or 0,
        high_risk=s.get("high_risk", 0) or 0,
        critical=s.get("critical", 0) or 0,
        avg_failure_probability=s.get("avg_failure_prob"),
        avg_risk_score=s.get("avg_risk_score"),
    )


@app.get("/fuzzy-rules", tags=["Fuzzy Logic"])
def get_fuzzy_rules():
    """Return all fuzzy IF-THEN rules in human-readable form."""
    # Fuzzy engine doesn’t need the ANN so we can call it directly
    from src.fuzzy.inference import FuzzyInferenceEngine
    engine = FuzzyInferenceEngine()
    return {"rules": engine.get_rules_description(), "total": 17}


@app.get("/membership-functions", tags=["Fuzzy Logic"])
def get_membership_functions():
    """Return data points for plotting fuzzy membership functions."""
    from src.fuzzy.inference import FuzzyInferenceEngine
    engine = FuzzyInferenceEngine()
    return engine.get_membership_functions()


@app.post("/predict", response_model=PredictionResponse, tags=["Prediction"])
def predict(sensor: SensorInput):
    """
    Run the full ANN + Fuzzy Logic prediction pipeline.

    Accepts a set of machine sensor readings and returns:
    - ANN failure probability
    - Fuzzy risk score and level
    - Maintenance recommendation
    - Key contributing factors
    - Activated fuzzy rules
    """
    svc = _get_service()

    sensor_dict = {
        "temperature":      sensor.temperature,
        "vibration":        sensor.vibration,
        "rotational_speed": sensor.rotational_speed,
        "current":          sensor.current,
        "pressure":         sensor.pressure,
        "operating_hours":  sensor.operating_hours,
    }

    result = svc.predict(sensor_dict)

    # Persist to database
    try:
        insert_prediction({
            **sensor_dict,
            "machine_id":          sensor.machine_id,
            "failure_probability": result["failure_probability"],
            "risk_score":          result["risk_score"],
            "risk_level":          result["risk_level"],
            "recommendation":      result["recommendation"],
            "key_factors":         [f["feature"] for f in result["key_factors"]],
            "is_simulated":        False,
        })
    except Exception as exc:
        logger.warning("Could not persist prediction: %s", exc)

    return PredictionResponse(
        machine_id=sensor.machine_id,
        failure_probability=result["failure_probability"],
        risk_score=result["risk_score"],
        risk_level=result["risk_level"],
        risk_color=result["risk_color"],
        recommendation=result["recommendation"],
        key_factors=result["key_factors"],
        rule_activations=result["rule_activations"],
        model_used=result["model_used"],
        sensor_values=sensor_dict,
    )


@app.post("/simulate", response_model=SimulateResponse, tags=["Simulation"])
def simulate(req: SimulateRequest):
    """
    Generate realistic simulated sensor data for a given machine state.

    ⚠️  Data returned by this endpoint is SIMULATED — not from a real machine.
    """
    sim = MachineSimulator()
    sensor_values = sim.simulate(state=req.state, step=req.step)

    prediction = None
    if req.predict:
        try:
            svc = _get_service()
            result = svc.predict(sensor_values)

            # Persist simulated prediction
            try:
                insert_prediction({
                    **sensor_values,
                    "machine_id":          f"SIM-{req.state.upper()}",
                    "failure_probability": result["failure_probability"],
                    "risk_score":          result["risk_score"],
                    "risk_level":          result["risk_level"],
                    "recommendation":      result["recommendation"],
                    "key_factors":         [f["feature"] for f in result["key_factors"]],
                    "is_simulated":        True,
                })
            except Exception:
                pass

            prediction = PredictionResponse(
                machine_id=f"SIM-{req.state.upper()}",
                failure_probability=result["failure_probability"],
                risk_score=result["risk_score"],
                risk_level=result["risk_level"],
                risk_color=result["risk_color"],
                recommendation=result["recommendation"],
                key_factors=result["key_factors"],
                rule_activations=result["rule_activations"],
                model_used=result["model_used"],
                sensor_values=sensor_values,
            )
        except HTTPException:
            prediction = None  # model not ready; still return sensor values

    return SimulateResponse(
        state=req.state,
        step=req.step,
        sensor_values=sensor_values,
        is_simulated=True,
        prediction=prediction,
    )


# ---------------------------------------------------------------------------
# Serve React build (production only)
# ---------------------------------------------------------------------------

_FRONTEND_BUILD = Path(__file__).resolve().parents[1] / "frontend" / "dist"

if _FRONTEND_BUILD.exists():
    app.mount("/assets", StaticFiles(directory=str(_FRONTEND_BUILD / "assets")), name="assets")

    @app.get("/{full_path:path}", include_in_schema=False)
    def serve_react(full_path: str):
        index = _FRONTEND_BUILD / "index.html"
        if index.exists():
            return FileResponse(str(index))
        raise HTTPException(status_code=404, detail="Frontend build not found.")
