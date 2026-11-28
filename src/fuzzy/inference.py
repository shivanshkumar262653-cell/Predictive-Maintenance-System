"""
Fuzzy Logic Inference Engine
==============================
Implements a Mamdani-style fuzzy inference system for machine maintenance risk.

WHY FUZZY LOGIC?
  Sensor readings are inherently uncertain and continuous. A crisp threshold
  (e.g. "fail if temperature > 80°C") loses information at the boundary and
  cannot express nuance like "slightly high" vs "very high". Fuzzy logic:
    - Models linguistic uncertainty with membership functions (MFs).
    - Allows human-readable IF–THEN rules.
    - Produces a continuous risk score instead of a binary flag.
    - Complements the ANN by providing explainable reasoning.

WHY ANN + FUZZY TOGETHER?
  The ANN learns complex non-linear patterns from historical data but is a
  black box. The fuzzy system takes the ANN’s output (failure probability)
  plus raw sensor readings and produces an interpretable risk assessment.
  Together they give BOTH predictive power AND explainability.

Fuzzy workflow:
  1. Fuzzification    — map crisp sensor values to membership degrees.
  2. Rule Evaluation  — apply IF-THEN rules using min (AND) / max (OR).
  3. Aggregation      — combine rule consequents with max.
  4. Defuzzification  — centroid method → crisp risk score [0, 100].
"""
from __future__ import annotations

import numpy as np
from typing import Callable

from src.utils.config import load_config
from src.utils.logger import logger


# ---------------------------------------------------------------------------
# Membership function primitives
# ---------------------------------------------------------------------------

def trimf(x: float, abc: list) -> float:
    """
    Triangular membership function.
    abc = [a, b, c] where a=left foot, b=peak, c=right foot.
    """
    a, b, c = abc
    if x <= a or x >= c:
        return 0.0
    if a < x <= b:
        return (x - a) / (b - a)
    return (c - x) / (c - b)


def trapmf(x: float, abcd: list) -> float:
    """
    Trapezoidal membership function.
    abcd = [a, b, c, d] where [b, c] is the flat top.
    """
    a, b, c, d = abcd
    if x <= a or x >= d:
        return 0.0
    if b <= x <= c:
        return 1.0
    if a < x < b:
        return (x - a) / (b - a)
    return (d - x) / (d - c)


def sigmf(x: float, center: float, width: float) -> float:
    """Sigmoidal membership function."""
    return 1.0 / (1.0 + np.exp(-width * (x - center)))


# ---------------------------------------------------------------------------
# Main Fuzzy Inference Engine
# ---------------------------------------------------------------------------

class FuzzyInferenceEngine:
    """
    Mamdani Fuzzy Inference Engine for Predictive Maintenance Risk Assessment.

    Inputs (crisp values from sensors + ANN):
      - temperature      (°C)
      - vibration        (mm/s)
      - rotational_speed (RPM)  — used for additional context
      - current          (A)
      - pressure         (bar)
      - ann_probability  ([0, 1])

    Output:
      - risk_score  [0, 100]  (defuzzified)
      - risk_level  string    (Healthy / Low / Moderate / High / Critical)
      - recommendation string
      - rule_activations  list (for explainability)
    """

    RISK_LEVELS = [
        ("HEALTHY",  0,  25,  "#22c55e"),
        ("LOW",     26,  44,  "#84cc16"),
        ("MODERATE",45,  64,  "#f59e0b"),
        ("HIGH",    65,  79,  "#f97316"),
        ("CRITICAL",80, 100,  "#ef4444"),
    ]

    RECOMMENDATIONS = {
        "HEALTHY":  "Machine is operating normally. Continue scheduled monitoring.",
        "LOW":      "Minor anomaly detected. Monitor closely over the next 48 hours.",
        "MODERATE": "Elevated risk detected. Schedule preventive inspection within 1 week. "
                    "Check lubrication, seals, and bearing condition.",
        "HIGH":     "High maintenance risk. Schedule maintenance within 24–48 hours. "
                    "Inspect vibration dampers, cooling system, and electrical load.",
        "CRITICAL": "CRITICAL: Immediate shutdown risk. Halt machine operation and perform "
                    "emergency inspection of all mechanical and electrical components.",
    }

    def __init__(self):
        self.cfg = load_config()["fuzzy"]
        self._n_points = 200  # resolution of defuzzification universe
        self._risk_universe = np.linspace(
            self.cfg["risk_output"]["universe"][0],
            self.cfg["risk_output"]["universe"][1],
            self._n_points,
        )
        self._rules = self._define_rules()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def infer(self, inputs: dict) -> dict:
        """
        Run full fuzzy inference on a set of sensor readings.

        Parameters
        ----------
        inputs : dict with keys:
            temperature, vibration, rotational_speed, current, pressure,
            ann_probability (all as plain floats)

        Returns
        -------
        dict:
            risk_score        float  [0, 100]
            risk_level        str
            risk_color        str    hex color
            recommendation    str
            rule_activations  list[dict]  (for UI explainability)
            memberships       dict        (fuzzified values)
        """
        # Step 1: Fuzzification
        memberships = self._fuzzify(inputs)

        # Step 2 + 3: Rule evaluation + aggregation
        aggregated, rule_activations = self._evaluate_rules(memberships)

        # Step 4: Defuzzification (centroid)
        risk_score = self._defuzzify(aggregated)

        # Step 5: Map score to level + recommendation
        risk_level, risk_color = self._score_to_level(risk_score)
        recommendation = self.RECOMMENDATIONS[risk_level]

        return {
            "risk_score":       round(risk_score, 2),
            "risk_level":       risk_level,
            "risk_color":       risk_color,
            "recommendation":   recommendation,
            "rule_activations": rule_activations,
            "memberships":      memberships,
        }

    def get_rules_description(self) -> list[dict]:
        """Return all rules as human-readable strings (for the UI rules panel)."""
        return [r["description"] for r in self._rules]

    def get_membership_functions(self) -> dict:
        """
        Return membership function data for plotting.
        Returns dict of {variable: {level: [(x, y), ...]}}
        """
        result = {}
        variables = {
            "temperature": (np.linspace(20, 120, 200), self.cfg["temperature"]),
            "vibration":   (np.linspace(0, 15, 200),   self.cfg["vibration"]),
            "current":     (np.linspace(1, 50, 200),   self.cfg["current"]),
            "ann_probability": (np.linspace(0, 1, 200), self.cfg["ann_probability"]),
        }
        for var, (universe, mfs) in variables.items():
            result[var] = {}
            for level, params in mfs.items():
                result[var][level] = [
                    {"x": float(x), "y": float(trimf(x, params))}
                    for x in universe
                ]
        return result

    # ------------------------------------------------------------------
    # Fuzzification
    # ------------------------------------------------------------------

    def _fuzzify(self, inputs: dict) -> dict:
        """
        Convert crisp sensor values to fuzzy membership degrees.

        Returns dict: {variable: {level: degree}}
        """
        t  = float(inputs.get("temperature",      60))
        v  = float(inputs.get("vibration",         2))
        rs = float(inputs.get("rotational_speed", 1800))
        c  = float(inputs.get("current",           15))
        p  = float(inputs.get("pressure",           4))
        ap = float(inputs.get("ann_probability",  0.2))

        cfg = self.cfg

        memberships = {
            "temperature": {
                "low":    trimf(t,  cfg["temperature"]["low"]),
                "medium": trimf(t,  cfg["temperature"]["medium"]),
                "high":   trimf(t,  cfg["temperature"]["high"]),
            },
            "vibration": {
                "low":    trimf(v,  cfg["vibration"]["low"]),
                "medium": trimf(v,  cfg["vibration"]["medium"]),
                "high":   trimf(v,  cfg["vibration"]["high"]),
            },
            "rotational_speed": {
                "low":    trimf(rs, cfg["rotational_speed"]["low"]),
                "medium": trimf(rs, cfg["rotational_speed"]["medium"]),
                "high":   trimf(rs, cfg["rotational_speed"]["high"]),
            },
            "current": {
                "low":    trimf(c,  cfg["current"]["low"]),
                "medium": trimf(c,  cfg["current"]["medium"]),
                "high":   trimf(c,  cfg["current"]["high"]),
            },
            "pressure": {
                "low":    trimf(p,  cfg["pressure"]["low"]),
                "medium": trimf(p,  cfg["pressure"]["medium"]),
                "high":   trimf(p,  cfg["pressure"]["high"]),
            },
            "ann_probability": {
                "low":    trimf(ap, cfg["ann_probability"]["low"]),
                "medium": trimf(ap, cfg["ann_probability"]["medium"]),
                "high":   trimf(ap, cfg["ann_probability"]["high"]),
            },
        }
        return memberships

    # ------------------------------------------------------------------
    # Rule definitions
    # ------------------------------------------------------------------

    def _define_rules(self) -> list[dict]:
        """
        Define the fuzzy IF-THEN rule base.

        Each rule is a dict:
          antecedent : callable(memberships) -> activation_strength (float)
          consequent : str  (risk output level)
          description: human-readable IF-THEN string

        Rules are grouped by risk severity for clarity.
        Design principle: Rules should be explainable in a viva —
        they model the physical intuition of a maintenance engineer.
        """
        rules = [
            # ---- HEALTHY / LOW RISK ----
            {
                "id": 1,
                "description": {
                    "condition": "Temperature is LOW AND Vibration is LOW",
                    "consequence": "Risk is HEALTHY",
                    "reasoning": "Low thermal and mechanical stress indicates normal operation."
                },
                "antecedent": lambda m: min(
                    m["temperature"]["low"], m["vibration"]["low"]
                ),
                "consequent": "healthy",
            },
            {
                "id": 2,
                "description": {
                    "condition": "ANN Probability is LOW AND Vibration is LOW",
                    "consequence": "Risk is HEALTHY",
                    "reasoning": "Neural network indicates low failure probability; vibration confirms."
                },
                "antecedent": lambda m: min(
                    m["ann_probability"]["low"], m["vibration"]["low"]
                ),
                "consequent": "healthy",
            },
            {
                "id": 3,
                "description": {
                    "condition": "Temperature is LOW AND Current is LOW",
                    "consequence": "Risk is HEALTHY",
                    "reasoning": "Low electrical and thermal load — machine running lightly."
                },
                "antecedent": lambda m: min(
                    m["temperature"]["low"], m["current"]["low"]
                ),
                "consequent": "healthy",
            },

            # ---- LOW RISK ----
            {
                "id": 4,
                "description": {
                    "condition": "Temperature is MEDIUM AND Vibration is LOW",
                    "consequence": "Risk is LOW",
                    "reasoning": "Slightly elevated temperature with normal vibration."
                },
                "antecedent": lambda m: min(
                    m["temperature"]["medium"], m["vibration"]["low"]
                ),
                "consequent": "low",
            },
            {
                "id": 5,
                "description": {
                    "condition": "ANN Probability is MEDIUM AND Vibration is LOW",
                    "consequence": "Risk is LOW",
                    "reasoning": "Model uncertainty remains manageable; vibration is acceptable."
                },
                "antecedent": lambda m: min(
                    m["ann_probability"]["medium"], m["vibration"]["low"]
                ),
                "consequent": "low",
            },
            {
                "id": 6,
                "description": {
                    "condition": "Current is MEDIUM AND Temperature is LOW",
                    "consequence": "Risk is LOW",
                    "reasoning": "Load increasing but thermal condition still acceptable."
                },
                "antecedent": lambda m: min(
                    m["current"]["medium"], m["temperature"]["low"]
                ),
                "consequent": "low",
            },

            # ---- MODERATE RISK ----
            {
                "id": 7,
                "description": {
                    "condition": "Temperature is MEDIUM AND Vibration is MEDIUM",
                    "consequence": "Risk is MODERATE",
                    "reasoning": "Both thermal and mechanical stress are elevated simultaneously."
                },
                "antecedent": lambda m: min(
                    m["temperature"]["medium"], m["vibration"]["medium"]
                ),
                "consequent": "moderate",
            },
            {
                "id": 8,
                "description": {
                    "condition": "ANN Probability is MEDIUM AND Vibration is MEDIUM",
                    "consequence": "Risk is MODERATE",
                    "reasoning": "Neural network and vibration sensor both signal developing issues."
                },
                "antecedent": lambda m: min(
                    m["ann_probability"]["medium"], m["vibration"]["medium"]
                ),
                "consequent": "moderate",
            },
            {
                "id": 9,
                "description": {
                    "condition": "Temperature is HIGH AND Current is MEDIUM",
                    "consequence": "Risk is MODERATE",
                    "reasoning": "High temperature with moderate electrical load suggests thermal degradation."
                },
                "antecedent": lambda m: min(
                    m["temperature"]["high"], m["current"]["medium"]
                ),
                "consequent": "moderate",
            },
            {
                "id": 10,
                "description": {
                    "condition": "Current is HIGH AND Vibration is LOW",
                    "consequence": "Risk is MODERATE",
                    "reasoning": "High electrical load without visible mechanical symptoms — early warning."
                },
                "antecedent": lambda m: min(
                    m["current"]["high"], m["vibration"]["low"]
                ),
                "consequent": "moderate",
            },

            # ---- HIGH RISK ----
            {
                "id": 11,
                "description": {
                    "condition": "Temperature is HIGH AND Vibration is HIGH",
                    "consequence": "Risk is HIGH",
                    "reasoning": "Severe thermal and mechanical stress acting simultaneously."
                },
                "antecedent": lambda m: min(
                    m["temperature"]["high"], m["vibration"]["high"]
                ),
                "consequent": "high",
            },
            {
                "id": 12,
                "description": {
                    "condition": "ANN Probability is HIGH AND Vibration is MEDIUM",
                    "consequence": "Risk is HIGH",
                    "reasoning": "Neural network strongly predicts failure; vibration confirms trend."
                },
                "antecedent": lambda m: min(
                    m["ann_probability"]["high"], m["vibration"]["medium"]
                ),
                "consequent": "high",
            },
            {
                "id": 13,
                "description": {
                    "condition": "Current is HIGH AND Vibration is MEDIUM",
                    "consequence": "Risk is HIGH",
                    "reasoning": "Excessive load combined with abnormal vibration."
                },
                "antecedent": lambda m: min(
                    m["current"]["high"], m["vibration"]["medium"]
                ),
                "consequent": "high",
            },
            {
                "id": 14,
                "description": {
                    "condition": "Temperature is HIGH AND Current is HIGH AND Vibration is MEDIUM",
                    "consequence": "Risk is HIGH",
                    "reasoning": "Multiple systems under stress — imminent component failure likely."
                },
                "antecedent": lambda m: min(
                    m["temperature"]["high"],
                    m["current"]["high"],
                    m["vibration"]["medium"],
                ),
                "consequent": "high",
            },

            # ---- CRITICAL RISK ----
            {
                "id": 15,
                "description": {
                    "condition": "ANN Probability is HIGH AND Vibration is HIGH",
                    "consequence": "Risk is CRITICAL",
                    "reasoning": "Neural network confirms failure; severe mechanical vibration detected."
                },
                "antecedent": lambda m: min(
                    m["ann_probability"]["high"], m["vibration"]["high"]
                ),
                "consequent": "critical",
            },
            {
                "id": 16,
                "description": {
                    "condition": "Temperature is HIGH AND Vibration is HIGH AND Current is HIGH",
                    "consequence": "Risk is CRITICAL",
                    "reasoning": "All key indicators in the danger zone — emergency shutdown warranted."
                },
                "antecedent": lambda m: min(
                    m["temperature"]["high"],
                    m["vibration"]["high"],
                    m["current"]["high"],
                ),
                "consequent": "critical",
            },
            {
                "id": 17,
                "description": {
                    "condition": "ANN Probability is HIGH AND Temperature is HIGH AND Current is HIGH",
                    "consequence": "Risk is CRITICAL",
                    "reasoning": "Combined ANN signal with thermal and electrical overload."
                },
                "antecedent": lambda m: min(
                    m["ann_probability"]["high"],
                    m["temperature"]["high"],
                    m["current"]["high"],
                ),
                "consequent": "critical",
            },
        ]
        return rules

    # ------------------------------------------------------------------
    # Rule evaluation + aggregation
    # ------------------------------------------------------------------

    def _evaluate_rules(
        self, memberships: dict
    ) -> tuple[np.ndarray, list[dict]]:
        """
        Evaluate all rules and aggregate consequents.

        Returns
        -------
        aggregated : np.ndarray  (shape=n_points) — the combined output MF.
        rule_activations : list[dict]  — each rule’s activation strength.
        """
        aggregated = np.zeros(self._n_points)
        rule_activations = []

        risk_mf_params = {
            "healthy":  self.cfg["risk_output"]["healthy"],
            "low":      self.cfg["risk_output"]["low"],
            "moderate": self.cfg["risk_output"]["moderate"],
            "high":     self.cfg["risk_output"]["high"],
            "critical": self.cfg["risk_output"]["critical"],
        }

        for rule in self._rules:
            strength = rule["antecedent"](memberships)
            if strength < 1e-6:
                continue  # skip rules with negligible activation

            # Clip the consequent MF at the rule strength (Mamdani implication)
            consequent_level = rule["consequent"]
            params = risk_mf_params[consequent_level]

            consequent_mf = np.array(
                [min(strength, trimf(x, params)) for x in self._risk_universe]
            )

            # Aggregation: element-wise maximum
            aggregated = np.maximum(aggregated, consequent_mf)

            rule_activations.append(
                {
                    "rule_id":    rule["id"],
                    "strength":   round(strength, 4),
                    "consequent": consequent_level.upper(),
                    "condition":  rule["description"]["condition"],
                    "consequence":rule["description"]["consequence"],
                    "reasoning":  rule["description"]["reasoning"],
                }
            )

        # Sort by activation strength descending
        rule_activations.sort(key=lambda x: x["strength"], reverse=True)
        return aggregated, rule_activations

    # ------------------------------------------------------------------
    # Defuzzification
    # ------------------------------------------------------------------

    def _defuzzify(self, aggregated: np.ndarray) -> float:
        """
        Centroid defuzzification (centre of gravity).
        If the aggregated MF is all zeros (no rules fired), return 0.
        """
        total = aggregated.sum()
        if total < 1e-10:
            return 0.0
        return float(np.dot(self._risk_universe, aggregated) / total)

    # ------------------------------------------------------------------
    # Score → level mapping
    # ------------------------------------------------------------------

    def _score_to_level(self, score: float) -> tuple[str, str]:
        """Map a crisp risk score to a risk level string and colour."""
        thresholds = self.cfg["thresholds"]
        if score <= thresholds["healthy"]:
            return "HEALTHY",  "#22c55e"
        if score <= thresholds["warning"]:
            return "LOW",      "#84cc16"
        if score <= thresholds["high"]:
            return "MODERATE", "#f59e0b"
        if score <= thresholds["critical"]:
            return "HIGH",     "#f97316"
        return "CRITICAL", "#ef4444"
