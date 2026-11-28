# Future Improvements

This document outlines planned enhancements, ordered by priority and feasibility.

---

## High Priority

### 1. Real Dataset Integration
- **What**: Replace synthetic data with real industrial sensor datasets such as NASA CMAPSS Turbofan Engine Degradation Simulation or the UCI Machine Learning Repository Predictive Maintenance dataset.
- **Why**: Real data has authentic failure patterns, calibration drift, and environmental noise that synthetic data cannot replicate.
- **How**: Add a `data/loader.py` module with adapters for CSV-based public datasets.

### 2. Time-Series Modelling (LSTM)
- **What**: Add an LSTM or Transformer layer to model temporal sensor patterns.
- **Why**: Current ANN treats each reading as independent. Real degradation is a sequence: gradual increase over many hours. An LSTM can detect the *rate of change*, not just the current value.
- **How**: Restructure `generator.py` to produce multi-step sequences; replace ANN with LSTM in `ann.py`.

### 3. SHAP Explainability
- **What**: Replace permutation importance with SHAP (SHapley Additive exPlanations).
- **Why**: SHAP provides per-prediction feature contributions, not just global importance. Each prediction shows exactly which sensor drove the risk score.
- **How**: `pip install shap`; call `shap.DeepExplainer` on the Keras model; add SHAP waterfall chart to the frontend.

---

## Medium Priority

### 4. Bayesian Neural Network (Uncertainty Quantification)
- **What**: Use MC Dropout or TensorFlow Probability to produce confidence intervals on predictions.
- **Why**: Knowing that the prediction is "0.72 ± 0.15" is more useful than "0.72". High uncertainty = increase monitoring frequency.
- **Implementation**: Use `model.predict(..., training=True)` with multiple forward passes (MC Dropout).

### 5. Hyperparameter Tuning
- **What**: Use Keras Tuner or Optuna to search over architecture hyperparameters.
- **Why**: Current architecture was designed manually. Automated search may find a better accuracy/size tradeoff.
- **Candidates**: Number of layers, units, dropout rate, learning rate, batch size.

### 6. Multi-Machine Support
- **What**: Allow the system to track multiple machines with different calibration baselines.
- **Why**: Machine M-001 and M-002 may have different healthy operating ranges.
- **How**: Store per-machine baseline statistics in SQLite; normalise relative to machine baseline.

### 7. Alert System
- **What**: Send email / SMS when risk exceeds a threshold.
- **How**: Add a background worker (FastAPI lifespan + asyncio) that polls the latest prediction and triggers alerts via SMTP or Twilio.

---

## Lower Priority

### 8. Adaptive Fuzzy Rules
- **What**: Allow fuzzy membership function parameters to be tuned based on machine-specific data.
- **Why**: Current MF parameters are hand-crafted from general engineering knowledge. Machine-specific tuning improves precision.
- **How**: Use ANFIS (Adaptive Neuro-Fuzzy Inference System) approach to learn MF parameters.

### 9. OPC-UA / MQTT Integration
- **What**: Connect directly to industrial PLC/SCADA systems for live sensor feeds.
- **Why**: For production deployment, data should stream automatically rather than being entered manually.
- **How**: Use `asyncua` (Python OPC-UA client) or `paho-mqtt`; adapt the API to accept streaming input.

### 10. Anomaly Detection Layer
- **What**: Add an Autoencoder trained on healthy data to flag anomalies before the ANN classification.
- **Why**: Detects novel failure modes not seen during training. The ANN may predict "healthy" for an unseen failure mode; an autoencoder would flag the reconstruction error.

### 11. API Authentication
- **What**: Add JWT-based authentication to the FastAPI backend.
- **Why**: Required for any non-local deployment to prevent unauthorised access.
- **How**: Use `fastapi-users` or a simple JWT middleware.

### 12. Progressive Web App (PWA)
- **What**: Add service worker and manifest to make the dashboard installable on mobile.
- **Why**: Maintenance engineers often use tablets on the factory floor.
