# MSCS 634 Lab 2 — KNN vs Radius Neighbors (Wine Dataset)

**Name:** Suresh Ghimire  
**Course:** Advanced Big Data and Data Mining (MSCS-634-M20)  
**Lab Assignment:** Lab2- Classification Using KNN and RNN Algorithms (Wine Dataset) 
**Tools Used:** Python, Pandas, sklearn

## Purpose
The purpose of this lab is to compare **K-Nearest Neighbors (KNN)** and **Radius Neighbors (RNN)** classifiers using the **Wine dataset** from scikit-learn. I tested different **k values** for KNN and different **radius values** for RNN, recorded accuracy, and visualized accuracy trends.

## Steps Completed

### Step 1: Load and Prepare the Dataset
- Created a Jupyter Notebook and added a title/info cell at the top.
- Loaded the Wine dataset from `sklearn`.
- Performed basic exploration:
  - Dataset size: **178 rows**, **13 features**, **3 classes**
  - Class distribution: Class 0 = **59**, Class 1 = **71**, Class 2 = **48**
- Split the data into **80% training (142)** and **20% testing (36)** using `stratify=y`.
- Used a DataFrame view to preview features and confirm data shape.

**Screenshot :**
- ![Data Collection](screenshots/data_collection.png)
---

### Step 2: Implement K-Nearest Neighbors (KNN)
- Tested KNN with **k = 1, 5, 11, 15, 21**
- Used `StandardScaler` because KNN is distance-based and scaling improves fairness across features.
- Trained using the training set and evaluated using the test set.
- Recorded accuracy for each k value.

**Screenshot :**
- ![K-nearest](screenshots/k_nearest.png)
---

### Step 3: Implement Radius Neighbors (RNN)
- Tested Radius Neighbors with radii **350, 400, 450, 500, 550, 600** (converted to **3.5, 4.0, 4.5, 5.0, 5.5, 6.0**).
- Used `StandardScaler` for the same reason (distance-based model).
- Trained using the training set and evaluated using the test set.
- Recorded accuracy for each radius value.
- Used `outlier_label = -1` to handle cases where a point has no neighbors within the radius.


**Screenshot :**
- ![RNN](screenshots/rnn.png)
---

### Step 4: Visualize and Compare Results
- Plotted accuracy trend for different k values in KNN.
- Plotted accuracy trend for different radius values in RNN.
- Identified best-performing parameters and compared both models.

## Key Insights (Accuracy Trends)

### KNN Results
- k = 1 and 5 → accuracy **0.9722**
- k = 11, 15, 21 → accuracy **1.0**
- Best KNN: **k = 11**, accuracy **1.0**
- Insight: Increasing k to a moderate value improved stability and reduced the effect of noisy points.



**Screenshot :**
- ![KNN Accuracy](screenshots/knn_accuracy.png)
- ![RNN Accuracy](screenshots/rnn_accuracy.png)
- ![Compare Result](screenhots/compare_result.png)
---

### RNN Results
- radius = 3.5 → accuracy **0.9722** (best)
- radius increases caused accuracy to drop:
  - 4.0 → **0.9444**
  - 4.5 → **0.9167**
  - 5.0 → **0.8611**
  - 5.5 → **0.8333**
  - 6.0 → **0.75**
- Best RNN: **radius = 3.5**, accuracy **0.9722**
- Insight: Larger radius likely pulls in too many mixed-class neighbors, which lowers accuracy.

## Overall Comparison (Observation)
- **KNN performed slightly better** than RNN in this lab (perfect accuracy at k = 11).
- KNN was easier to tune and stayed consistent once k was moderate.
- RNN was more sensitive to parameter selection, and performance dropped as radius increased.

## Challenges / Decisions
- RNN produced a warning because `outlier_label = -1` is not part of training classes. This is expected when the model cannot find neighbors within the radius for some points.
- I used **StandardScaler** for both models because scaling is important for distance-based methods.
- I converted radius values from the lab list (350–600) into decimal form (3.5–6.0) so they work correctly with scaled data.

## Files
- `MSCS_634_Lab_2.ipynb` — notebook with code, results, and plots
- `README.md` — summary of purpose, steps, insights, and challenges
- `pyproject.toml` / `uv.lock` — environment setup (uv)
