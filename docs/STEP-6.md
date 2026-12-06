# Step 6: Testing and Validation

## 1. Project Information

- Project: Predictive Maintenance System
- Team Leader: Harsh Dedha
- Team Member: Shivansh Kumar
- Branch: step-6-testing

## 2. Testing Environment

- Operating System: Windows
- Python Version: 3.11
- Interface: Streamlit
- Testing Framework: Python unittest

## 3. Automated Testing

Command used:

`python -m unittest src.test_product_predict -v`

### Test Results

| Test Case | Result |
|---|---|
| Valid sensor input | PASS |
| Boundary values | PASS |
| Invalid text input | PASS |
| Negative measurement | PASS |
| Missing sensor input | PASS |
| Missing model file | PASS |
| Model recovery | PASS |

Total Tests: 7

Passed: 7

Failed: 0

## 4. Model File Validation

The application checks whether the ANN model and preprocessing files exist before loading them.

The missing-model test simulates an unavailable model file and verifies that a FileNotFoundError is raised.

The recovery test verifies that normal prediction works when the original model files are available.

## 5. Application Testing

The Streamlit application was launched using:

`python -m streamlit run src/app.py`

The application interface and prediction functionality were checked.

## 6. Known Limitations

- The project uses synthetic data.
- The model has not been validated in a real industrial environment.
- Predictions should be treated as educational demonstrations.

## 7. Conclusion

The project passed all seven automated tests. Input validation, prediction functionality, missing-model handling, and model recovery were tested successfully.
