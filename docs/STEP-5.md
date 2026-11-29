# Step 5: Predictive Maintenance Product V1

## 1. Project Overview

The Predictive Maintenance System is an educational machine-learning application that predicts potential equipment failure using machine sensor readings.

The application uses a previously trained Artificial Neural Network (ANN) model and provides a Streamlit interface where users can enter sensor readings and receive predictions.

The model was trained using synthetic data. Therefore, this application is a demonstration and is not validated for real industrial use.

## 2. Project Objective

The main objectives are:

- Provide a simple interface for entering machine sensor readings.
- Predict potential machine failure using a trained ANN model.
- Validate user inputs before prediction.
- Handle missing sensor readings using median imputation.
- Display prediction results in an understandable format.
- Reuse saved model and preprocessing artifacts without retraining.

## 3. Input Features

The application accepts six sensor readings.

| Feature | Minimum | Maximum |
|---|---:|---:|
| Temperature | 20 | 120 |
| Vibration | 0 | 15 |
| Rotational Speed | 500 | 3500 |
| Current | 1 | 50 |
| Pressure | 0.5 | 10 |
| Operating Hours | 0 | 8760 |

Users can leave a sensor field empty. Missing readings are handled using the saved median imputer.

## 4. Model and Preprocessing

The application uses the trained ANN model developed in Step 3.

Model details:

- Algorithm: MLPClassifier
- Architecture: 6 input features, 32 neurons, 16 neurons, 1 output
- Activation: ReLU
- Optimizer: Adam
- Random state: 42
- Training iterations: 24

Saved artifacts:

- `models/predictive_maintenance_ann.pkl`
- `models/ann_model_metadata.json`
- `models/sensor_imputer.pkl`
- `models/sensor_scaler.pkl`

### Prediction Workflow

1. User enters sensor readings.
2. The application validates the input.
3. Missing values are handled using median imputation.
4. The saved scaler transforms the input features.
5. The trained ANN model generates a prediction.
6. The application displays the result.

The application does not retrain the model when a user requests a prediction.

## 5. Application Interface

The product interface is developed using Streamlit.

Main application file:

`src/app.py`

Prediction controller:

`src/product_predict.py`

The interface provides:

- Sensor input fields.
- Prediction button.
- Input validation.
- Failure prediction results.
- Missing-value imputation information.
- Educational-use limitation notice.

## 6. Installation and Execution

### Requirements

- Python 3.11.9
- NumPy 1.26.4
- Pandas 3.0.6
- Scikit-learn 1.9.1
- Joblib 1.6.0
- Streamlit 1.67.0

Dependency file:

`requirements-product-v1.txt`

Install dependencies:

```bash
python -m pip install -r requirements-product-v1.txt
```

### Run the Application

From the project root directory, execute:

```bash
python -m streamlit run src/app.py
```

Streamlit will provide a local URL to open the application in a browser.

## 7. Testing and Validation

Automated tests were implemented in:

`src/test_product_predict.py`

Run the tests using:

```bash
python -m unittest src.test_product_predict -v
```

### Automated Test Results

| Test Case | Result |
|---|---|
| Valid input | PASS |
| Boundary values | PASS |
| Invalid text input | PASS |
| Negative measurement | PASS |
| Missing feature | PASS |

Total automated tests: 5

Passed: 5

Failed: 0

### Manual Application Testing

The following application checks were performed:

| Test | Observed Result |
|---|---|
| Normal sensor readings | Prediction generated successfully |
| Empty temperature field | Median imputation applied successfully |
| Invalid temperature text (`abc`) | Validation error displayed |

The application successfully handled the tested missing and invalid input cases.

## 8. Output

The model produces a binary prediction:

- 0: No Failure Predicted
- 1: Failure Predicted

The Streamlit interface displays the prediction and relevant sensor information.

## 9. Limitations

- The model was trained using synthetic data.
- The predictions do not establish real-world industrial reliability.
- Actual machine performance may differ from the generated dataset.
- The system should not be used as the sole basis for industrial maintenance decisions.
- Further validation using real-world machine sensor data is necessary.

## 10. Project Structure

Important Step 5 files:

```text
Predictive-Maintenance-System/
│
├── models/
│   ├── predictive_maintenance_ann.pkl
│   ├── ann_model_metadata.json
│   ├── sensor_imputer.pkl
│   └── sensor_scaler.pkl
│
├── src/
│   ├── app.py
│   ├── product_predict.py
│   ├── save_preprocessing.py
│   └── test_product_predict.py
│
├── docs/
│   └── STEP-5.md
│
└── requirements-product-v1.txt
```

## 11. Team Information

- Team Leader: Harsh Dedha
- Team Member: Shivansh Kumar

## 12. Conclusion

The Predictive Maintenance Product V1 provides a working interface for machine failure prediction using a previously trained ANN model.

The application integrates input validation, missing-value handling, preprocessing, prediction and result display.

The five automated tests passed, and the tested manual input scenarios worked successfully.

The product is an educational demonstration based on synthetic data and requires real-world validation before industrial deployment.