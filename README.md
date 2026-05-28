````md
# Temporal VR Exposure-State Classification Using Gaze Dynamics

## Overview

This project presents a leakage-aware deep learning framework for temporal VR exposure-state classification using gaze dynamics extracted from eye movement behavior.

The system analyzes temporal gaze motion patterns such as:
- velocity,
- acceleration,
- instability,
- fixation-like behavior,
- rolling motion variability,

to classify progressive VR exposure states from sequential gaze windows.

Unlike traditional physiological fatigue systems requiring EEG or wearable biosensors, this framework focuses on non-invasive behavioral analysis using only gaze-derived temporal features.

The project additionally proposes a real-time deployment pipeline using Raspberry Pi camera integration, enabling practical low-cost VR behavioral monitoring systems.

---

# Problem Statement

Prolonged VR exposure may influence gaze behavior, visual stability, and temporal eye movement dynamics.

The objective of this work is:

> To determine whether temporal gaze dynamics contain distinguishable behavioral patterns associated with progressive VR exposure sessions.

This work does **not** claim direct medical fatigue diagnosis or physiological exhaustion prediction.

Instead, the system models:
- behavioral drift,
- gaze instability,
- motion variability,
- temporal visual engagement changes

across VR exposure conditions.

---

# Dataset

The project uses the GazeBase eye movement dataset.

Only VID-based visual task recordings were utilized to maintain consistency with continuous visual engagement conditions.

## Session Framing

The experimental setup uses:
- Session S1 → Earlier exposure state
- Session S2 → Later exposure state

These sessions were treated as proxy exposure-state labels rather than direct physiological fatigue annotations.

---

# Final Feature Set

The finalized model uses only dynamic gaze-derived features.

## Features Used

| Feature | Description |
|---|---|
| vx | Horizontal gaze velocity |
| vy | Vertical gaze velocity |
| ax | Horizontal acceleration |
| ay | Vertical acceleration |
| speed | Overall gaze motion magnitude |
| instability | Rolling gaze variability |
| fixation | Low-motion gaze stabilization behavior |
| speed_std_10 | Rolling speed standard deviation |

## Important Design Decision

The directional feature was intentionally removed from the final model after interpretability analysis showed disproportionate dominance.

This reduced the possibility of shortcut learning and improved scientific defensibility.

---

# Data Preprocessing Pipeline

## 1. CSV Loading

VID session files are loaded and cleaned.

## 2. Missing Value Removal

Rows containing invalid or missing values are removed.

## 3. Feature Engineering

Dynamic temporal gaze features are computed from sequential gaze coordinates.

## 4. Temporal Window Generation

The sequence is segmented into fixed non-overlapping windows:
- Window Size = 240
- Step Size = 240

This avoids overlap leakage.

## 5. Standardization

A `StandardScaler` fitted only on training data is used for normalization.

## 6. Participant-wise Splitting

`GroupShuffleSplit` is used to ensure:
- no participant overlap,
- no identity memorization,
- realistic evaluation.

---

# Deep Learning Architecture

The final model uses a Conv1D-based temporal neural network.

## Architecture Components

- Conv1D layers
- BatchNormalization
- ReLU activation
- GlobalAveragePooling1D
- Dense layers
- Dropout regularization

## Input Shape

```python
(240, 8)
````

where:

* `240` = temporal sequence length
* `8` = dynamic gaze features

---

# Leakage Prevention and Validation

A major focus of this project was ensuring scientifically reliable evaluation.

## Validation Strategies Used

### Participant-wise Split

No participant appears in both training and testing data.

### Non-overlapping Windows

Temporal overlap was completely removed.

### Random Label Sanity Test

Labels were randomized intentionally.

The model collapsed to near-random accuracy (~50%), suggesting absence of hidden leakage.

### Subject-wise Variance Analysis

Subject-level evaluation showed:

* Mean Subject Accuracy ≈ 84%
* Std Deviation ≈ 0.08

indicating relatively stable cross-subject performance.

### SHAP Interpretability

SHAP analysis was used to identify feature importance and reduce dependence on potentially shortcut-heavy features.

---

# Final Experimental Results

## Performance Metrics

| Metric                    | Value   |
| ------------------------- | ------- |
| Accuracy                  | ~84–85% |
| ROC-AUC                   | ~0.91   |
| Balanced Precision/Recall | Yes     |

## Observations

The final model demonstrated:

* stable participant-wise performance,
* realistic uncertainty,
* meaningful temporal representation learning,
* strong behavioral separability.

t-SNE visualization additionally showed partial but realistic clustering behavior rather than artificial deterministic separation.

---

# SHAP Interpretability Results

The final SHAP analysis showed that the model primarily relied on:

* horizontal velocity (`vx`),
* fixation-like behavior,
* gaze speed,
* instability metrics.

This suggests the model learned temporal gaze motion dynamics rather than static positional shortcuts.

---

# Real-Time Deployment Architecture

The project additionally supports future real-time deployment using Raspberry Pi hardware.

## Proposed End-to-End Pipeline

```text
Raspberry Pi Camera
        ↓
Frame Capture
        ↓
Eye / Gaze Extraction
        ↓
Feature Engineering
        ↓
Sliding Window Buffer
        ↓
Scaler
        ↓
Trained DL Model
        ↓
Exposure-State Prediction
        ↓
Backend API / Dashboard
```

---

# Real-Time Inference Workflow

## Step 1 — Frame Capture

A Raspberry Pi camera continuously captures visual frames.

## Step 2 — Eye/Gaze Extraction

MediaPipe FaceMesh or OpenCV-based landmark extraction is used to estimate gaze coordinates.

## Step 3 — Feature Engineering

The same dynamic gaze features used during training are computed in real time.

## Step 4 — Sliding Window Buffer

Live features are accumulated into temporal windows of shape:

```python
(240, 8)
```

## Step 5 — Scaling

The saved `StandardScaler` is applied using the same normalization statistics from training.

## Step 6 — Deep Learning Inference

The trained Conv1D model performs temporal classification.

## Step 7 — Backend/API Output

Predictions may be:

* displayed on dashboards,
* streamed through APIs,
* logged for analytics,
* integrated into VR systems.

---

# Saved Model Artifacts

| File                   | Purpose                  |
| ---------------------- | ------------------------ |
| `.keras`               | Primary TensorFlow model |
| `.h5`                  | Compatibility format     |
| `scaler.pkl`           | Feature normalization    |
| `feature_columns.json` | Reproducibility          |
| `training_history.csv` | Training metrics         |
| `final_metrics.json`   | Evaluation summary       |
| `.tflite`              | Edge-device deployment   |

---

# Technologies Used

| Category        | Tools               |
| --------------- | ------------------- |
| Deep Learning   | TensorFlow / Keras  |
| Data Processing | NumPy, Pandas       |
| Visualization   | Matplotlib, Seaborn |
| Explainability  | SHAP                |
| Deployment      | Flask / FastAPI     |
| Computer Vision | OpenCV, MediaPipe   |
| Hardware        | Raspberry Pi Camera |

---

# Limitations

This work has several limitations:

1. The dataset does not provide direct physiological fatigue measurements.
2. Exposure states were inferred using session progression.
3. Real-world VR headset calibration differences may influence deployment.
4. MediaPipe-based gaze extraction is approximate compared to dedicated eye trackers.

---

# Future Work

Potential future improvements include:

* transformer-based temporal architectures,
* multimodal physiological integration,
* blink-rate analysis,
* head-motion fusion,
* real-time VR headset integration,
* edge-optimized inference systems.

---

# Conclusion

This project demonstrates that temporal gaze dynamics contain distinguishable behavioral patterns associated with progressive VR exposure sessions.

Using leakage-aware deep learning methods, participant-wise validation, explainability analysis, and non-overlapping temporal modeling, the framework achieved strong and scientifically defensible performance while maintaining practical deployment potential.

The resulting system provides a scalable foundation for future behavioral VR monitoring and gaze-based temporal analysis research.

```
```
