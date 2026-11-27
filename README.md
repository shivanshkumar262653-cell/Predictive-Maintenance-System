# Predictive Maintenance System

An intelligent machine failure prediction system designed to identify potential equipment failures before they occur using machine sensor data and machine learning.

## 1. Project Overview

Traditional maintenance approaches often depend on fixed maintenance schedules or repairing machines after failure. These approaches can increase operational costs and machine downtime.

Our Predictive Maintenance System aims to analyze machine sensor readings, identify potential faults, and assign maintenance priorities so that maintenance can be performed before serious failures occur.

## 2. Project Objectives

- Monitor machine sensor readings.
- Identify abnormal operating conditions.
- Predict potential machine failures.
- Classify fault conditions.
- Assign maintenance priorities.
- Reduce unexpected machine downtime.
- Support data-driven maintenance decisions.

## 3. System Inputs

The system accepts machine sensor measurements as input.

| Input Parameter | Description | Unit |
|---|---|---|
| Machine ID | Unique machine identifier | N/A |
| Sensor 1 | First machine sensor measurement | As specified by dataset |
| Sensor 2 | Second machine sensor measurement | As specified by dataset |
| Sensor 3 | Third machine sensor measurement | As specified by dataset |
| Sensor 4 | Fourth machine sensor measurement | As specified by dataset |

**Note:** The exact sensor names, measurement units, acceptable ranges, and data types must follow the selected dataset's original documentation. The final sensor contract is maintained in the project documentation.

## 4. Expected System Outputs

The system produces the following outputs:

| Output | Description |
|---|---|
| Fault Prediction | Indicates whether a machine failure is predicted |
| Fault Type | Identifies the predicted fault category |
| Maintenance Priority | Assigns a priority level |
| Status | Displays the overall machine condition |

### Maintenance Priority Levels

- **Low:** Machine is operating under normal conditions.
- **Medium:** Abnormal readings require monitoring.
- **High:** Potential failure requires maintenance attention.
- **Critical:** Immediate inspection or maintenance is recommended.

## 5. Threshold-Based Baseline

Before implementing an advanced machine learning model, the project uses a threshold-based baseline.

The baseline compares incoming sensor readings against predefined operating limits.

Basic logic:

1. Receive machine sensor readings.
2. Compare readings with configured thresholds.
3. Detect abnormal sensor values.
4. Generate a fault indication.
5. Assign a maintenance priority.

The actual threshold values will be documented according to the selected dataset and its operating specifications.

## 6. Starter Dataset and Test Cases

The project includes starter data for testing and validation.

Two types of test cases are considered:

**Valid Starter Data**
- Contains correctly formatted sensor readings.
- Follows the defined input contract.
- Contains acceptable data types.
- Should pass validation.

**Invalid Starter Data**
- Contains missing or invalid values.
- Tests incorrect input formats.
- Tests data validation rules.
- Should fail validation when applicable.

## 7. Data Validation

A validation script is used to verify the quality and correctness of the input data.

The validation process checks:

- Required columns.
- Missing values.
- Invalid data types.
- Incorrect input formats.
- Sensor value constraints.

Validation results are documented in:

`docs/validation-results.txt`

Both successful and unsuccessful validation cases are included as evidence.

## 8. Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Machine Learning | Failure prediction |
| TensorFlow | Model development |
| FastAPI | Backend API |
| SQLite | Data storage |
| HTML, CSS, TypeScript | Frontend development |
| Git & GitHub | Version control |

## 9. Product Concept

The proposed product is a predictive maintenance dashboard.

The dashboard is designed to provide:

- Machine health monitoring.
- Sensor readings visualization.
- Fault prediction results.
- Maintenance priority indicators.
- Historical prediction records.
- Maintenance alerts.

The initial product sketch is included in the project documentation.

## 10. Project Structure

```text
Predictive-Maintenance-System/
│
├── README.md
├── data/
│   ├── starter.csv
│   └── invalid.csv
│
├── docs/
│   ├── STEP-1.md
│   ├── validation-results.txt
│   └── product-sketch.png
│
├── src/
│   └── validate_data.py
│
├── requirements.txt
└── .gitignore
```

This is the proposed documentation structure; retain the actual filenames and folders already present in the repository.

## 11. Team Information

**Project:** Predictive Maintenance System
**Team leader:**
- Harsh dedha
**Team Member:**
- Shivansh Kumar

## 12. Project Status

**Current Phase:** Step 1 – Problem Definition and Initial System Design

Completed work:
- Initial system contract.
- Starter and invalid test data.
- Data validation script.
- Threshold-based baseline logic.
- Product concept sketch.

Pending improvements:
- Validation execution evidence.
- Final sensor unit verification.
- Updated team information.

## 13. Future Scope

- Improve prediction accuracy using machine learning.
- Integrate real-time sensor monitoring.
- Develop an interactive monitoring dashboard.
- Implement automated maintenance alerts.
- Store and analyze historical machine performance.

---

**Project:** Predictive Maintenance System  
**Domain:** Artificial Intelligence and Machine Learning  
**Course:** Soft Computing  
**Repository:** Predictive-Maintenance-System
