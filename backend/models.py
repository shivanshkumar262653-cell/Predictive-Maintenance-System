"""
Pydantic models for API request/response validation.

All numeric fields include explicit range validation matching the physical
sensor limits defined in config.yaml so bad inputs are caught at the boundary.
"""
from __future__ import annotations

from typing import List, Optional
from pydantic import BaseModel, Field, model_validator


# ---------------------------------------------------------------------------
# Input schemas
# ---------------------------------------------------------------------------

class SensorInput(BaseModel):
    """Validated sensor reading for a single prediction."""
    temperature:      float = Field(..., ge=20.0,   le=120.0, description="Temperature in °C")
    vibration:        float = Field(..., ge=0.0,    le=15.0,  description="Vibration in mm/s")
    rotational_speed: float = Field(..., ge=500.0,  le=3500.0,description="Rotational speed in RPM")
    current:          float = Field(..., ge=1.0,    le=50.0,  description="Electrical current in Amperes")
    pressure:         float = Field(..., ge=0.5,    le=10.0,  description="Pressure in bar")
    operating_hours:  float = Field(..., ge=0.0,    le=8760.0,description="Hours since last maintenance")
    machine_id:       str   = Field(default="M-001", description="Machine identifier")

    model_config = {"json_schema_extra": {
        "example": {
            "temperature": 75.0, "vibration": 5.5, "rotational_speed": 2200.0,
            "current": 28.0, "pressure": 6.0, "operating_hours": 3500.0,
            "machine_id": "M-001"
        }
    }}


class SimulateRequest(BaseModel):
    """Request body for the /simulate endpoint."""
    state: str  = Field(
        default="healthy",
        description="Machine state: 'healthy', 'degrading', or 'high_risk'"
    )
    step:  int  = Field(default=0, ge=0, le=1000,
                        description="Time step for degradation modelling")
    predict: bool = Field(default=True,
                          description="If true, also run prediction on the simulated reading")

    @model_validator(mode="after")
    def validate_state(self) -> "SimulateRequest":
        allowed = {"healthy", "degrading", "high_risk"}
        if self.state not in allowed:
            raise ValueError(f"state must be one of {allowed}")
        return self


# ---------------------------------------------------------------------------
# Output schemas
# ---------------------------------------------------------------------------

class KeyFactor(BaseModel):
    feature:    str
    value:      float
    importance: float


class RuleActivation(BaseModel):
    rule_id:    int
    strength:   float
    consequent: str
    condition:  str
    consequence:str
    reasoning:  str


class PredictionResponse(BaseModel):
    """Structured prediction result returned by POST /predict."""
    machine_id:          str
    failure_probability: float   = Field(description="ANN output: probability of failure [0, 1]")
    risk_score:          float   = Field(description="Fuzzy Logic risk score [0, 100]")
    risk_level:          str     = Field(description="HEALTHY | LOW | MODERATE | HIGH | CRITICAL")
    risk_color:          str     = Field(description="Hex colour for the risk level")
    recommendation:      str
    key_factors:         List[KeyFactor]
    rule_activations:    List[RuleActivation]
    model_used:          str
    sensor_values:       dict


class SimulateResponse(BaseModel):
    """Response from POST /simulate."""
    state:          str
    step:           int
    sensor_values:  dict
    is_simulated:   bool = True
    prediction:     Optional[PredictionResponse] = None


class ModelInfoResponse(BaseModel):
    """Response from GET /model-info."""
    model_name:      str
    n_parameters:    int
    n_features:      int
    hidden_layers:   List[int]
    activation:      str
    dropout_rate:    float
    optimizer:       str
    loss_function:   str
    is_ready:        bool


class MetricsResponse(BaseModel):
    """Response from GET /metrics."""
    accuracy:        Optional[float] = None
    precision:       Optional[float] = None
    recall:          Optional[float] = None
    f1_score:        Optional[float] = None
    roc_auc:         Optional[float] = None
    threshold:       Optional[float] = None
    confusion_matrix:Optional[list]  = None
    feature_importance: Optional[dict] = None
    message:         str = ""


class HistoryResponse(BaseModel):
    """Response from GET /history."""
    records: list
    total:   int


class StatsResponse(BaseModel):
    """Response from GET /stats."""
    total:         int
    healthy:       int
    low_risk:      int
    moderate:      int
    high_risk:     int
    critical:      int
    avg_failure_probability: Optional[float] = None
    avg_risk_score:          Optional[float] = None


class HealthResponse(BaseModel):
    """Response from GET /health."""
    status:      str
    model_ready: bool
    version:     str
