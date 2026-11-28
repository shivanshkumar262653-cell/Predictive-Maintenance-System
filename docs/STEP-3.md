# Step 3: Artificial Neural Network (ANN) Model

## 1. Objective
The objective of this step is to develop an Artificial Neural Network model to predict machine failures using sensor data.

## 2. Dataset
The model uses the following six features:
- Temperature
- Vibration
- Rotational Speed
- Current
- Pressure
- Operating Hours

The target variable is `failure`:
- 0 = No Failure
- 1 = Failure

Dataset split:
- Training: 3,499 rows
- Validation: 500 rows
- Testing: 1,001 rows

## 3. Model Architecture
The ANN model was developed using Scikit-learn's MLPClassifier.

Architecture:
- Input layer: 6 features
- Hidden layer 1: 32 neurons
- Hidden layer 2: 16 neurons
- Activation: ReLU
- Optimizer: Adam
- Early stopping: Enabled

## 4. Validation Results

| Metric | Score |
|---|---:|
| Accuracy | 99.20% |
| Precision | 96.58% |
| Recall | 100% |
| F1 Score | 98.26% |

## 5. Test Results

| Metric | Score |
|---|---:|
| Accuracy | 97.60% |
| Precision | 90.69% |
| Recall | 99.56% |
| F1 Score | 94.92% |

## 6. Generated Outputs
- Trained ANN model
- Model metadata
- Training loss curve
- Validation confusion matrix
- Test confusion matrix
- Validation predictions CSV
- Test predictions CSV
- Metrics report

## 7. Conclusion
The ANN model successfully learned patterns from the prepared dataset and achieved strong validation and test results. It can identify potential machine failures based on sensor readings.

## 8. Limitations
The current dataset is synthetic and generated for this project. Therefore, these results do not guarantee the same performance on real industrial machines. Testing with real-world machine data is required before practical deployment.