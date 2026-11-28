"""
pytest tests for the Fuzzy Inference Engine.

Covers:
  - Fuzzification (membership functions return values in [0, 1])
  - Defuzzification (output in [0, 100])
  - Risk level classification
  - Sanity checks: healthy input -> low risk; critical input -> high risk
  - Rule activations structure
"""
from __future__ import annotations

import pytest
from src.fuzzy.inference import FuzzyInferenceEngine, trimf, trapmf


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def engine():
    return FuzzyInferenceEngine()


HEALTHY_INPUT = {
    "temperature": 45.0,
    "vibration": 1.5,
    "rotational_speed": 1800.0,
    "current": 10.0,
    "pressure": 3.0,
    "ann_probability": 0.05,
}

CRITICAL_INPUT = {
    "temperature": 110.0,
    "vibration": 12.0,
    "rotational_speed": 3000.0,
    "current": 45.0,
    "pressure": 8.0,
    "ann_probability": 0.95,
}

MODERATE_INPUT = {
    "temperature": 72.0,
    "vibration": 5.0,
    "rotational_speed": 2200.0,
    "current": 25.0,
    "pressure": 5.5,
    "ann_probability": 0.45,
}


# ---------------------------------------------------------------------------
# Membership function tests
# ---------------------------------------------------------------------------

class TestMembershipFunctions:
    def test_trimf_at_peak(self):
        """At the peak the membership must be 1.0."""
        assert trimf(60.0, [20.0, 60.0, 100.0]) == pytest.approx(1.0)

    def test_trimf_at_feet(self):
        """At the feet the membership must be 0.0."""
        assert trimf(20.0, [20.0, 60.0, 100.0]) == pytest.approx(0.0)
        assert trimf(100.0, [20.0, 60.0, 100.0]) == pytest.approx(0.0)

    def test_trimf_below_range(self):
        assert trimf(0.0, [20.0, 60.0, 100.0]) == 0.0

    def test_trimf_above_range(self):
        assert trimf(200.0, [20.0, 60.0, 100.0]) == 0.0

    def test_trimf_left_slope(self):
        val = trimf(40.0, [20.0, 60.0, 100.0])
        assert 0.0 < val < 1.0

    def test_trimf_right_slope(self):
        val = trimf(80.0, [20.0, 60.0, 100.0])
        assert 0.0 < val < 1.0

    def test_trapmf_flat_top(self):
        val = trapmf(50.0, [20.0, 40.0, 70.0, 90.0])
        assert val == pytest.approx(1.0)

    def test_trapmf_outside(self):
        assert trapmf(10.0, [20.0, 40.0, 70.0, 90.0]) == 0.0
        assert trapmf(100.0, [20.0, 40.0, 70.0, 90.0]) == 0.0


# ---------------------------------------------------------------------------
# Fuzzification tests
# ---------------------------------------------------------------------------

class TestFuzzification:
    def test_all_memberships_in_unit_interval(self, engine):
        """Every membership degree must be in [0, 1]."""
        m = engine._fuzzify(HEALTHY_INPUT)
        for var, levels in m.items():
            for lvl, deg in levels.items():
                assert 0.0 <= deg <= 1.0, (
                    f"{var}.{lvl} = {deg} is outside [0, 1]"
                )

    def test_healthy_low_temperature_is_high_low(self, engine):
        m = engine._fuzzify(HEALTHY_INPUT)
        # Healthy input: temp = 45 -> should have high 'low' membership
        assert m["temperature"]["low"] > 0.4

    def test_critical_high_temperature(self, engine):
        m = engine._fuzzify(CRITICAL_INPUT)
        assert m["temperature"]["high"] > 0.5

    def test_critical_high_vibration(self, engine):
        m = engine._fuzzify(CRITICAL_INPUT)
        assert m["vibration"]["high"] > 0.5

    def test_ann_probability_low_for_healthy(self, engine):
        m = engine._fuzzify(HEALTHY_INPUT)
        assert m["ann_probability"]["low"] > 0.5

    def test_ann_probability_high_for_critical(self, engine):
        m = engine._fuzzify(CRITICAL_INPUT)
        assert m["ann_probability"]["high"] > 0.5


# ---------------------------------------------------------------------------
# Full inference tests
# ---------------------------------------------------------------------------

class TestInference:
    def test_output_has_required_keys(self, engine):
        result = engine.infer(HEALTHY_INPUT)
        required = {"risk_score", "risk_level", "recommendation", "rule_activations", "memberships"}
        assert required.issubset(result.keys())

    def test_risk_score_in_range(self, engine):
        for inp in (HEALTHY_INPUT, MODERATE_INPUT, CRITICAL_INPUT):
            result = engine.infer(inp)
            assert 0.0 <= result["risk_score"] <= 100.0, (
                f"risk_score={result['risk_score']} out of range for input {inp}"
            )

    def test_healthy_input_gives_low_risk_score(self, engine):
        result = engine.infer(HEALTHY_INPUT)
        assert result["risk_score"] < 50.0, (
            f"Expected low score for healthy input, got {result['risk_score']}"
        )

    def test_critical_input_gives_high_risk_score(self, engine):
        result = engine.infer(CRITICAL_INPUT)
        assert result["risk_score"] > 50.0, (
            f"Expected high score for critical input, got {result['risk_score']}"
        )

    def test_critical_risk_level(self, engine):
        result = engine.infer(CRITICAL_INPUT)
        assert result["risk_level"] in {"HIGH", "CRITICAL"}

    def test_healthy_risk_level(self, engine):
        result = engine.infer(HEALTHY_INPUT)
        assert result["risk_level"] in {"HEALTHY", "LOW"}

    def test_risk_level_is_string(self, engine):
        result = engine.infer(MODERATE_INPUT)
        assert isinstance(result["risk_level"], str)

    def test_recommendation_is_non_empty(self, engine):
        result = engine.infer(MODERATE_INPUT)
        assert len(result["recommendation"]) > 10

    def test_rule_activations_are_list(self, engine):
        result = engine.infer(HEALTHY_INPUT)
        assert isinstance(result["rule_activations"], list)

    def test_rule_activations_have_required_fields(self, engine):
        result = engine.infer(CRITICAL_INPUT)
        if result["rule_activations"]:
            rule = result["rule_activations"][0]
            assert "condition" in rule
            assert "strength" in rule
            assert "consequent" in rule

    def test_monotonicity_healthy_less_than_critical(self, engine):
        """Healthy input must yield strictly lower risk than critical."""
        r_healthy  = engine.infer(HEALTHY_INPUT)["risk_score"]
        r_critical = engine.infer(CRITICAL_INPUT)["risk_score"]
        assert r_healthy < r_critical

    def test_risk_color_is_hex(self, engine):
        result = engine.infer(CRITICAL_INPUT)
        assert result["risk_color"].startswith("#")


# ---------------------------------------------------------------------------
# Edge-case tests
# ---------------------------------------------------------------------------

class TestEdgeCases:
    def test_zero_probability(self, engine):
        inp = {**HEALTHY_INPUT, "ann_probability": 0.0}
        result = engine.infer(inp)
        assert 0.0 <= result["risk_score"] <= 100.0

    def test_max_probability(self, engine):
        inp = {**HEALTHY_INPUT, "ann_probability": 1.0}
        result = engine.infer(inp)
        assert 0.0 <= result["risk_score"] <= 100.0

    def test_boundary_temperature(self, engine):
        for temp in (20.0, 120.0):
            inp = {**HEALTHY_INPUT, "temperature": temp}
            result = engine.infer(inp)
            assert 0.0 <= result["risk_score"] <= 100.0

    def test_get_rules_description_returns_list(self, engine):
        rules = engine.get_rules_description()
        assert isinstance(rules, list)
        assert len(rules) > 0

    def test_membership_functions_api(self, engine):
        mf_data = engine.get_membership_functions()
        assert "temperature" in mf_data
        assert "vibration" in mf_data
