# Step 4 - Fair Comparison Report

## 1. Team and Project
**Project:** Predictive Maintenance System  
**Team Leader:** Harsh Dedha  
**Team Member:** Shivansh Kumar

## 2. Objective
To compare the performance of the Artificial Neural Network (ANN) model with a simple majority-class baseline for predicting machine failures.

## 3. Baseline Rule
The baseline model always predicts the most frequent failure class in the training dataset.

The majority class was 0 (No Failure).

## 4. Results

### Validation Results
- Baseline Accuracy: 77.40%
- ANN Accuracy: 99.20%
- ANN Precision: 96.58%
- ANN Recall: 100%
- ANN F1 Score: 98.26%

### Test Results
- Baseline Accuracy: 77.52%
- ANN Accuracy: 97.60%
- ANN Precision: 90.69%
- ANN Recall: 99.56%
- ANN F1 Score: 94.92%

## 5. Interpretation
The ANN model significantly outperformed the majority-class baseline.

The baseline achieved reasonable accuracy because most records belong to the no-failure class. However, it failed to identify actual machine failures, resulting in zero precision and recall.

The ANN achieved much better accuracy, precision, recall, and F1 score, demonstrating its ability to identify machine failures in the test dataset.

## 6. Fair Comparison Checks
- Both models were evaluated on the same validation and test datasets.
- The baseline class was selected using training data only.
- ANN predictions were reused from Step 3.
- Actual labels were checked for consistency.
- No generated scenarios were used for evaluation.

## 7. Limitations
The dataset used in this project is synthetic. Therefore, the results should not be considered proof of performance on real industrial machines.

Real-world testing and validation are required before deployment.

## 8. Conclusion
The comparison demonstrates that the ANN model performs substantially better than the simple majority-class baseline for machine failure prediction.

Step 4 successfully completed.