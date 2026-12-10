# Predictive Maintenance for Trackless Mobile Machinery (TMM)

Code for my M.S. Big Data Analytics dissertation (Chinhoyi University of Technology, 2024): predicting failures in underground mining machines such as LHDs, dump trucks and drill rigs from IoT sensor readings.

📄 **Dissertation (PDF):** [flora-phiri-msc-dissertation.pdf](https://florap277.github.io/portfolio/assets/docs/flora-phiri-msc-dissertation.pdf)

The pipeline follows the dissertation's method. It cleans and transforms the sensor data, balances the classes with SMOTE, and compares Random Forest, SVM, Gradient Boosting and a neural network using 5-fold cross-validation and a held-out test set.

> **About the data.** The original sensor data came from Mupani Mine and is not public. This repository uses a **simulated dataset** built to match the dissertation's Table 1: 5,000 records with the same four sensors, units, ranges, means and standard deviations, and the same 20% failure rate. The link between sensors and failure is simulated too. It is weighted to follow the dissertation's feature-importance ranking (pressure, then vibration, temperature and operating hours). The numbers below show that the **method** works end to end. They are not the dissertation's original results, which are listed separately for reference.

## Results on the simulated data

Held-out test set (1,000 rows, real 20% failure rate kept; SMOTE applied to training data only):

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | 5-fold CV ROC-AUC |
|---|---|---|---|---|---|---|
| Random Forest | 90.2% | 71.8% | 84.0% | 77.4% | 94.7% | 94.9% ± 0.7 |
| SVM | 90.4% | 71.3% | 87.0% | 78.4% | 95.3% | 95.5% ± 0.7 |
| Gradient Boosting | 89.5% | 68.8% | 87.0% | 76.8% | 95.4% | 95.6% ± 0.6 |
| **Neural Network** | **90.6%** | **71.4%** | **88.5%** | **79.0%** | **95.8%** | **95.9% ± 0.9** |

As in the dissertation, the neural network comes out on top, with all four models close together. Precision is lower than recall because the test set keeps the true imbalance (four healthy machines for every failure). For maintenance that is usually the right trade-off: an extra inspection costs far less than a missed breakdown.

<p align="center">
  <img src="reports/figures/roc_curves.png" width="45%" alt="ROC curves for the four models">
  <img src="reports/figures/feature_importance.png" width="45%" alt="Feature importance">
</p>

**Feature importance** (Random Forest, permutation importance on the test set): pressure 39%, vibration 31%, temperature 19%, operating hours 10%. The correlation heatmap shows almost no *linear* link between pressure and failure (r = 0.03), but pressure is the strongest predictor. In this simulation, machines fail when hydraulic pressure drifts either too high or too low. Tree-based and neural models pick up that U-shaped pattern, which a correlation check alone would miss.

### Reported in the dissertation (original mine data)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Neural Networks | 94.2% | 94.7% | 92.8% | 93.7% | 95.4% |
| Gradient Boosting | 92.1% | 93.5% | 90.2% | 91.8% | 92.8% |
| Random Forest | 89.7% | see dissertation Table 2 | | | |

Feature importance in the dissertation (Table 3): pressure 35%, vibration 28%, temperature 22%, operation hours 15%.

## Method (mapped to the dissertation)

| Step | What the code does | Dissertation |
|---|---|---|
| Missing values | Median imputation for sensor readings; KNN imputation for records missing two or more readings; mode for equipment type | §3.7.1 |
| Transformations | `log(x + 1)` on vibration (right-skewed); Box-Cox on hydraulic pressure | §3.7.3 |
| Encoding | One-hot encoding of equipment type | §3.7.4 |
| Outliers | IQR (1.5×) and \|z\| > 3 checks, kept as an `any_outlier` flag rather than deleted | §3.7.6, §4.3.2 |
| Scaling | Z-score normalisation of the continuous features | §3.7.2, §4.4.2 |
| Class imbalance | SMOTE to a 50/50 split, applied inside each training fold only | Ch. 4 |
| Validation | 80/20 stratified split + 5-fold stratified cross-validation | §4.4.1, §4.4.2 |
| Models | Random Forest, SVM, Gradient Boosting, Neural Network | Ch. 4 |
| Metrics | Accuracy, precision, recall, F1, ROC-AUC | Table 2 |

Every cleaning step is fitted on training data only, inside one `imblearn` pipeline, so the test set never leaks into training. The neural network here is scikit-learn's `MLPClassifier` (two hidden layers, 64 and 32 units, early stopping), which keeps the project light; the dissertation used TensorFlow.

## Run it

```bash
pip install -r requirements.txt
python data/generate_data.py      # writes data/tmm_sensor_data.csv (5,000 rows)
python -m src.train               # trains all four models, writes reports/ and figures
python -m pytest -q               # 6 tests for the data and cleaning steps
```

To use real sensor data, provide a CSV with the columns `vibration_mm_s`, `temperature_c`, `pressure_bar`, `operation_hours`, `equipment_type` and `failure` (0/1), save it as `data/tmm_sensor_data.csv`, and run `python -m src.train`.

## Project layout

```
data/generate_data.py    simulated dataset matching dissertation Table 1
src/features.py          cleaning and feature engineering (Ch. 3.7)
src/train.py             SMOTE, cross-validation, four models, metrics and figures (Ch. 4)
tests/                   pytest checks for the data and each cleaning step
reports/                 model_comparison.csv, summary.json and figures
```

## Tools

Python, pandas, NumPy, scikit-learn, imbalanced-learn (SMOTE), matplotlib, seaborn, pytest.
