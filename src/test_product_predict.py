import unittest
from unittest.mock import patch
from src.product_predict import predict_one, validate_input


class TestProductPredict(unittest.TestCase):

    def setUp(self):
        self.valid_input = {
            "temperature": 75,
            "vibration": 5,
            "rotational_speed": 1500,
            "current": 20,
            "pressure": 5,
            "operating_hours": 3000
        }

    def test_valid_input(self):
        result = predict_one(self.valid_input)
        self.assertIn(result["prediction"], [0, 1])
        self.assertIn("label", result)

    def test_boundary_values(self):
        boundary_input = {
            "temperature": 120,
            "vibration": 15,
            "rotational_speed": 3500,
            "current": 50,
            "pressure": 10,
            "operating_hours": 8760
        }
        result = predict_one(boundary_input)
        self.assertIn(result["prediction"], [0, 1])

    def test_invalid_text_input(self):
        invalid_input = self.valid_input.copy()
        invalid_input["temperature"] = "abc"

        with self.assertRaises(ValueError):
            validate_input(invalid_input)

    def test_negative_measurement(self):
        invalid_input = self.valid_input.copy()
        invalid_input["vibration"] = -5

        with self.assertRaises(ValueError):
            validate_input(invalid_input)

    def test_missing_input(self):
        invalid_input = self.valid_input.copy()
        del invalid_input["temperature"]

        with self.assertRaises(ValueError):
            validate_input(invalid_input)

    def test_missing_model_file(self):
        with patch("src.product_predict.MODEL_PATH") as mock_path:
            mock_path.exists.return_value = False

            with self.assertRaises(FileNotFoundError):
                predict_one(self.valid_input)

    def test_model_recovery(self):
        result = predict_one(self.valid_input)

        self.assertIn(result["prediction"], [0, 1])
        self.assertIn(result["label"], [
            "Failure Predicted",
            "No Failure Predicted"
        ])


if __name__ == "__main__":
    unittest.main()