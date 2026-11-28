"""
pytest tests for the ANN model.

These tests do NOT require TensorFlow to be installed on the test runner.
If TF is unavailable, ANN tests are skipped.

Covers:
  - Model build (layer count, output shape)
  - predict_proba returns values in [0, 1]
  - predict returns binary labels
  - Save / load round-trip
  - Edge cases: all-zero input, all-one input
"""
from __future__ import annotations

import numpy as np
import pytest
import tempfile
from pathlib import Path

try:
    from src.models.ann import ANNModel, TF_AVAILABLE
except ImportError:
    TF_AVAILABLE = False

pytestmark = pytest.mark.skipif(not TF_AVAILABLE, reason="TensorFlow not installed")


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def built_ann():
    ann = ANNModel()
    ann.build(n_features=6)
    return ann


@pytest.fixture(scope="module")
def trained_ann():
    """A very short training run for testing purposes."""
    ann = ANNModel()
    ann.build(n_features=6)
    ann.cfg["epochs"] = 3  # fast for CI
    X = np.random.rand(200, 6).astype(np.float32)
    y = np.random.randint(0, 2, 200)
    X_val = np.random.rand(50, 6).astype(np.float32)
    y_val = np.random.randint(0, 2, 50)
    ann.train(X, y, X_val, y_val)
    return ann


# ---------------------------------------------------------------------------
# Build tests
# ---------------------------------------------------------------------------

class TestANNBuild:
    def test_build_does_not_raise(self, built_ann):
        assert built_ann.model is not None

    def test_model_has_correct_input_shape(self, built_ann):
        assert built_ann.model.input_shape == (None, 6)

    def test_model_has_correct_output_shape(self, built_ann):
        assert built_ann.model.output_shape == (None, 1)

    def test_model_has_parameters(self, built_ann):
        assert built_ann.model.count_params() > 0

    def test_get_model_info_returns_dict(self, built_ann):
        info = built_ann.get_model_info()
        assert isinstance(info, dict)
        assert 'n_parameters' in info
        assert 'hidden_layers' in info


# ---------------------------------------------------------------------------
# Inference tests
# ---------------------------------------------------------------------------

class TestANNInference:
    def test_predict_proba_shape(self, built_ann):
        X = np.random.rand(10, 6).astype(np.float32)
        proba = built_ann.predict_proba(X)
        assert proba.shape == (10,)

    def test_predict_proba_in_unit_interval(self, built_ann):
        X = np.random.rand(50, 6).astype(np.float32)
        proba = built_ann.predict_proba(X)
        assert (proba >= 0.0).all() and (proba <= 1.0).all()

    def test_predict_returns_binary(self, built_ann):
        X = np.random.rand(20, 6).astype(np.float32)
        preds = built_ann.predict(X)
        assert set(preds).issubset({0, 1})

    def test_predict_all_zeros(self, built_ann):
        X = np.zeros((5, 6), dtype=np.float32)
        proba = built_ann.predict_proba(X)
        assert not np.isnan(proba).any()

    def test_predict_all_ones(self, built_ann):
        X = np.ones((5, 6), dtype=np.float32)
        proba = built_ann.predict_proba(X)
        assert not np.isnan(proba).any()

    def test_threshold_controls_prediction(self, built_ann):
        X = np.random.rand(30, 6).astype(np.float32)
        preds_low  = built_ann.predict(X, threshold=0.1)
        preds_high = built_ann.predict(X, threshold=0.9)
        # Low threshold should produce more 1s than high threshold
        assert preds_low.sum() >= preds_high.sum()


# ---------------------------------------------------------------------------
# Save / load tests
# ---------------------------------------------------------------------------

class TestANNSaveLoad:
    def test_save_and_load_roundtrip(self, trained_ann):
        X = np.random.rand(10, 6).astype(np.float32)
        proba_before = trained_ann.predict_proba(X)

        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / 'model.keras'
            trained_ann.save(path)
            loaded = ANNModel.load(path)

        proba_after = loaded.predict_proba(X)
        np.testing.assert_allclose(proba_before, proba_after, rtol=1e-5)

    def test_loaded_model_info(self, trained_ann):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / 'model.keras'
            trained_ann.save(path)
            loaded = ANNModel.load(path)
        info = loaded.get_model_info()
        assert info['is_ready'] is True
        assert info['n_features'] == 6
