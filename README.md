# MSCS 634 Lab 2 — KNN vs Radius Neighbors (Wine Dataset)

## Purpose
The goal of this lab is to compare **K-Nearest Neighbors (KNN)** and **Radius Neighbors (RNN)** classifiers using the **Wine dataset** from scikit-learn. I tested different **k values** for KNN and different **radius values** for RNN, then compared their accuracy on a 20% test set.

## Dataset and Setup
- Dataset: Wine dataset (178 samples, 13 features, 3 classes)
- Split: 80% training (142) / 20% testing (36) using `stratify=y`
- Scaling: Used `StandardScaler` to normalize feature values before running both models

## Key Insights (Accuracy Trends)
### KNN Results
- Accuracy was high even with small k:
  - k = 1 and 5 → ~0.9722
- Accuracy became perfect with moderate/larger k:
  - k = 11, 15, 21 → **1.0**
- Best KNN: **k = 11**, accuracy **1.0**
- Insight: Using a larger k helped make the model more stable and reduced sensitivity to noise.

### RNN Results
- Best accuracy happened with the smallest radius tested:
  - radius = 3.5 → ~0.9722
- Accuracy dropped steadily as radius increased:
  - radius 4.0 → ~0.9444
  - radius 6.0 → ~0.75
- Best RNN: **radius = 3.5**, accuracy **0.9722**
- Insight: A larger radius starts mixing neighbors from different classes, which reduces accuracy.

## Comparison (What I Observed)
- **KNN performed slightly better overall** (perfect accuracy at k = 11).
- **RNN was more sensitive to parameter choice**, and accuracy decreased when radius got too large.
- For this dataset, KNN was easier to tune and gave more consistent results.

## Challenges / Decisions
- RNN produced a warning because `outlier_label = -1` is not a training class. This happens when a point has no neighbors within the radius. I kept `outlier_label=-1` to avoid errors and allow the model to run normally.
- I used `StandardScaler` because distance-based models (KNN/RNN) work better when features are on similar scales.
