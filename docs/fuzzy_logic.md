# Fuzzy Logic Documentation
## SC08 Predictive Maintenance System

---

## What is Fuzzy Logic?

Classical (crisp) logic assigns Boolean membership: a temperature is either HIGH or NOT HIGH.
This creates brittle boundaries. A temperature of 79°C and 80°C should not produce wildly different risk assessments.

Fuzzy Logic allows *degrees* of membership:
- Temperature 79°C might be **60% HIGH** and **40% MEDIUM**
- This models the gradual, continuous nature of machine degradation

---

## Membership Functions

Each input variable is described by three fuzzy sets: **LOW**, **MEDIUM**, **HIGH**.

All sets use triangular membership functions:
```
μ(x; a, b, c) = max(0, min((x-a)/(b-a), (c-x)/(c-b)))
```

### Temperature (°C)
| Set | Parameters [a, b, c] | Peak at |
|-----|----------------------|---------|
| LOW | [20, 20, 55, 70] | 20°C |
| MEDIUM | [55, 72, 85] | 72°C |
| HIGH | [78, 95, 120] | 95°C |

### Vibration (mm/s)
| Set | Parameters | Peak at |
|-----|------------|---------|
| LOW | [0, 0, 2, 4] | 0 |
| MEDIUM | [3, 5, 8] | 5 |
| HIGH | [7, 10, 15] | 10 |

### Current (A)
| Set | Parameters | Peak at |
|-----|------------|---------|
| LOW | [1, 1, 10, 18] | 1 |
| MEDIUM | [15, 24, 32] | 24 |
| HIGH | [28, 38, 50] | 38 |

### ANN Probability
| Set | Parameters | Peak at |
|-----|------------|---------|
| LOW | [0, 0, 0.25, 0.40] | 0 |
| MEDIUM | [0.30, 0.50, 0.70] | 0.50 |
| HIGH | [0.60, 0.80, 1.0] | 0.80 |

---

## Output Fuzzy Sets (Risk Score 0–100)

| Set | Parameters | Centre |
|-----|------------|--------|
| HEALTHY | [0, 0, 15, 25] | ~12 |
| LOW | [15, 30, 44] | 30 |
| MODERATE | [38, 52, 65] | 52 |
| HIGH | [58, 72, 82] | 72 |
| CRITICAL | [75, 88, 100] | ~90 |

---

## Inference Process (Mamdani Method)

### Step 1: Fuzzification
Map each crisp sensor value to membership degrees in all linguistic sets.

Example: temperature = 82°C
- μ(82, MEDIUM) = trimf(82, [55, 72, 85]) = (85-82)/(85-72) ≈ 0.23
- μ(82, HIGH)   = trimf(82, [78, 95, 120]) = (82-78)/(95-78) ≈ 0.24

### Step 2: Rule Evaluation (AND = min)
For each rule, compute activation strength:
```
Rule 11: IF Temp HIGH AND Vib HIGH → HIGH
strength = min(μ_temp(HIGH), μ_vib(HIGH)) = min(0.24, 0.85) = 0.24
```

### Step 3: Implication (Mamdani)
Clip the consequent membership function at the rule strength:
```
consq_HIGH(x) = min(strength, μ_risk(HIGH, x))
```

### Step 4: Aggregation (OR = max)
Combine all rule consequents using element-wise maximum:
```
aggregated(x) = max over all rules[clipped_consequent_i(x)]
```

### Step 5: Defuzzification (Centroid)
Convert the aggregated fuzzy set back to a crisp risk score:
```
score = Σ(x · μ(x)) / Σ(μ(x))
```

---

## Complete Rule Base (17 Rules)

### HEALTHY Risk Rules
| # | IF | THEN | Physical Reasoning |
|---|-----|------|---------------------|
| 1 | Temp LOW AND Vib LOW | HEALTHY | Low thermal + mechanical stress = normal operation |
| 2 | ANN Prob LOW AND Vib LOW | HEALTHY | NN confirms low risk; vibration is normal |
| 3 | Temp LOW AND Current LOW | HEALTHY | Low electrical and thermal load |

### LOW Risk Rules
| # | IF | THEN | Physical Reasoning |
|---|-----|------|---------------------|
| 4 | Temp MEDIUM AND Vib LOW | LOW | Slightly elevated temp, mechanical is fine |
| 5 | ANN Prob MEDIUM AND Vib LOW | LOW | Model uncertainty manageable; vib acceptable |
| 6 | Current MEDIUM AND Temp LOW | LOW | Load increasing but thermal condition fine |

### MODERATE Risk Rules
| # | IF | THEN | Physical Reasoning |
|---|-----|------|---------------------|
| 7 | Temp MEDIUM AND Vib MEDIUM | MODERATE | Both thermal and mechanical stress elevated |
| 8 | ANN Prob MEDIUM AND Vib MEDIUM | MODERATE | NN and vibration both signal developing issues |
| 9 | Temp HIGH AND Current MEDIUM | MODERATE | High temp with moderate load = thermal degradation |
| 10 | Current HIGH AND Vib LOW | MODERATE | High load without mechanical symptoms = early warning |

### HIGH Risk Rules
| # | IF | THEN | Physical Reasoning |
|---|-----|------|---------------------|
| 11 | Temp HIGH AND Vib HIGH | HIGH | Severe thermal + mechanical stress simultaneously |
| 12 | ANN Prob HIGH AND Vib MEDIUM | HIGH | NN strongly predicts failure; vibration confirms |
| 13 | Current HIGH AND Vib MEDIUM | HIGH | Excessive load + abnormal vibration |
| 14 | Temp HIGH AND Current HIGH AND Vib MEDIUM | HIGH | Multiple systems under stress |

### CRITICAL Risk Rules
| # | IF | THEN | Physical Reasoning |
|---|-----|------|---------------------|
| 15 | ANN Prob HIGH AND Vib HIGH | CRITICAL | NN confirms failure; severe vibration detected |
| 16 | Temp HIGH AND Vib HIGH AND Current HIGH | CRITICAL | All indicators in danger zone |
| 17 | ANN Prob HIGH AND Temp HIGH AND Current HIGH | CRITICAL | Combined NN signal with thermal + electrical overload |

---

## Risk Thresholds

| Score Range | Level | Action |
|-------------|-------|--------|
| 0 – 25 | HEALTHY | Continue scheduled monitoring |
| 26 – 44 | LOW | Monitor closely over 48 hours |
| 45 – 64 | MODERATE | Inspect within 1 week |
| 65 – 79 | HIGH | Maintenance within 24–48 hours |
| 80 – 100 | CRITICAL | Immediate shutdown risk |
