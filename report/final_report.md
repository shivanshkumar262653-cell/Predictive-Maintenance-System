# Predictive Maintenance System
## Final Project Report — BhaicharaLabs

**Course:** Soft Computing  
**Team leader:** Harsh Dedha  
**Team member:** Shivansh Kumar  
**Repository:** https://github.com/shivanshkumar262653-cell/Predictive-Maintenance-System  
**Documentation branch:** `step-7-final-documentation`  
**Environment recorded:** Python 3.11.9

> **Evidence note:** This report consolidates the project records and command outputs shared by the team. It does not claim that unperformed checks, a live rehearsal, or unimplemented features have passed. Update the open items after verifying them on the final commit.

## 1. Executive summary

The Predictive Maintenance System is an educational demonstration that uses six machine-sensor features and a trained artificial neural network (ANN) to classify whether a machine record is associated with a predicted failure. A Streamlit interface accepts sensor readings, validates them, applies saved preprocessing artifacts, and displays the prediction. A majority-class baseline is used as a simple comparison.

The data is synthetic. The reported scores measure performance on the project's generated dataset and must not be interpreted as evidence of performance on real industrial equipment.

## 2. Problem and objectives

Unexpected equipment failure can interrupt operations and increase maintenance costs. This project demonstrates a basic predictive-maintenance workflow:

- inspect and prepare sensor-like data;
- train and save an ANN classifier;
- compare it with a simple majority-class baseline;
- expose a single-record prediction workflow through Streamlit;
- validate inputs and handle missing model artifacts explicitly.

## 3. Dataset and features

The pipeline summary identifies the source as the project's own `SyntheticDataGenerator` (`src/data/generator.py`), with random seed 42. The generated dataset contains 5,000 rows and seven columns: six input features and the `failure` target.

| Feature | Unit / interpretation |
|---|---|
| `temperature` | °C (as displayed by the application) |
| `vibration` | Unit not established in the supplied project evidence |
| `rotational_speed` | RPM |
| `current` | Unit not established in the supplied project evidence |
| `pressure` | Unit not established in the supplied project evidence |
| `operating_hours` | hours |
| `failure` | Binary target: 0 or 1 |

Do not assign vibration, current, or pressure units without confirming the generator/data dictionary. The UI currently labels temperature as °C and rotational speed as RPM; the other three measurement labels are currently unitless.

Dataset inspection recorded:
- 5,000 rows, 7 columns;
- class counts: 3,875 class 0 and 1,125 class 1;
- no duplicate rows;
- missing values: temperature 100, vibration 92, rotational_speed 96, current 111, pressure 90, operating_hours 84; target had no missing values;
- zero range violations according to the project's configured checks.

## 4. Data preparation

The recorded split is:
- training: 3,499 rows (2,712 class 0; 787 class 1);
- validation: 500 rows (387 class 0; 113 class 1);
- test: 1,001 rows (776 class 0; 225 class 1).

The pipeline summary records median imputation and `StandardScaler`, fitted on training features only for split transforms. The product inference module loads saved imputer and scaler artifacts before prediction.

## 5. ANN method

The saved project record describes a multilayer perceptron with six input features and hidden layers of 32 and 16 units, followed by the binary output. Recorded settings include ReLU activation, Adam optimizer, `random_state=42`, and 24 iterations. The product interface uses the saved model; it does not train the model during a user prediction.

## 6. Baseline and comparison

The baseline predicts the majority class from the training set. The comparison script evaluates baseline and ANN predictions on the same validation/test split arrays and checks that the actual labels in the saved ANN prediction files match the corresponding split labels and that prediction counts match.

**Recorded metrics from `step4_baseline_comparison.csv`:**

| Split | Model | Accuracy | Precision | Recall | F1 |
|---|---|---:|---:|---:|---:|
| Validation | Majority baseline | 77.40% | 0.00% | 0.00% | 0.00% |
| Validation | ANN | 99.20% | 96.58% | 100.00% | 98.26% |
| Test | Majority baseline | 77.52% | 0.00% | 0.00% | 0.00% |
| Test | ANN | 97.60% | 90.69% | 99.56% | 94.92% |

The zero baseline precision/recall/F1 values occur because the majority-class baseline predicts class 0 and never predicts the positive class. Accuracy alone would conceal this weakness.

**Comparison caveat:** The provided comparison script checks the actual-label sequence and prediction counts, but the available CSV snippets do not establish a persistent row identifier linking each prediction to the exact original sensor record. Record-level alignment should be strengthened with stable row IDs if the pipeline is revised.

## 7. Product interface and validation

The Streamlit entry point is `src/app.py`. The prediction logic is `src/product_predict.py`. The product module checks for the ANN model, imputer, and scaler files; validates that all six feature keys are present; rejects non-numeric, non-finite, and out-of-range values; and allows blank values to be median-imputed.

The configured input bounds are:
- temperature: 20–120;
- vibration: 0–15;
- rotational speed: 500–3500;
- current: 1–50;
- pressure: 0.5–10;
- operating hours: 0–8760.

The application displays an educational-use limitation: the system uses synthetic data and is not validated for real industrial use.

### Automated tests

The team shared a successful run of:

`python -m unittest src.test_product_predict -v`

Recorded result: **7 tests passed, 0 failed**. Tests cover valid prediction, boundary values, invalid text, negative measurement, missing input, missing model file, and prediction after the model is available again.

The missing-model automated test mocks the model path's existence check; it verifies the error-handling branch but is not a substitute for a separate manual browser test with the file physically renamed.

## 8. Known limitations and risks

1. The dataset is synthetic, not real machine telemetry.
2. The model's high recorded metrics do not establish real-world predictive performance.
3. Sensor units for vibration, current, and pressure remain unverified in the supplied evidence.
4. The comparison artifacts do not visibly include stable record IDs in the snippets reviewed; exact record-level correspondence should be confirmed or added.
5. The project evidence shared so far does not establish a completed clean-environment installation, end-to-end notebook rerun, manual missing-model browser test, CSV export feature, or final live rehearsal. These must remain open until actually completed.
6. The current Streamlit source shared for review does not show a CSV download control. Do not describe CSV export as implemented until it is added and tested.

## 9. Reproducibility and run instructions

Recorded environment: Python 3.11.9. From the repository root, install the project's product dependencies and launch the application:

```powershell
python -m pip install -r requirements-product-v1.txt
python -m streamlit run src/app.py
```

Run the automated product tests:

```powershell
python -m unittest src.test_product_predict -v
```

The repository also contains:
- `notebooks/01_data_inspection.ipynb`
- `notebooks/02_ann_model.ipynb`
- `data/raw/sensor_data.csv`
- `data/processed/train.csv`, `validation.csv`, `test.csv`
- `data/processed/pipeline_summary.json`
- `data/processed/reports/`
- `models/predictive_maintenance_ann.pkl`
- `models/sensor_imputer.pkl`
- `models/sensor_scaler.pkl`
- `results/`

These paths were listed in the team's local terminal output. A full clean-checkout rerun remains to be recorded.

## 10. Team and contributions

| Member | Approved role | Evidence-backed contribution recorded in project history |
|---|---|---|
| Harsh Dedha | Team leader | Team leader named in the project roster. Specific file-level contribution needs confirmation by the team. |
| Shivansh Kumar | Team member | Worked on product interface/prediction validation, automated tests, project branch workflow and milestone documentation as reflected in the shared work history. |

The team should amend this table if the approved roster contains additional members or if the faculty-approved contribution allocation differs. Do not claim unverified work for any member.

## 11. Conclusion and future work

The project demonstrates a complete educational workflow from synthetic sensor data preparation through ANN training, baseline comparison, saved-artifact inference, and a Streamlit interface. The recorded test metrics show that the ANN outperformed the majority-class baseline on the generated validation and test splits. The next important steps are validation on real, representative machine telemetry; verified sensor units; stable row identifiers in evaluation outputs; stronger external testing; and a tested CSV export workflow.

## 12. References and project artifacts

- Project repository: https://github.com/shivanshkumar262653-cell/Predictive-Maintenance-System
- Pipeline summary: `data/processed/pipeline_summary.json`
- Comparison implementation: `src/compare_baseline.py`
- ANN metrics: `data/processed/reports/step3_ann_metrics.csv`
- Baseline comparison: `data/processed/reports/step4_baseline_comparison.csv`
- Product inference: `src/product_predict.py`
- Streamlit UI: `src/app.py`
- Automated tests: `src/test_product_predict.py`
