"""Train and compare the four models from dissertation Chapter 4.

  * 80/20 stratified train/test split (Ch. 4.4.1)
  * SMOTE on the training folds only, raising failures to 50% (Ch. 4)
  * 5-fold stratified cross-validation on the training set (Ch. 4.4.2)
  * Models: Random Forest, SVM, Gradient Boosting, Neural Network
  * Metrics: accuracy, precision, recall, F1, ROC-AUC (Table 2)
  * Figures: correlation heatmap, feature importance, ROC curves (Figures 8, 10, 11)

Run from the repository root:  python -m src.train
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC

from src.features import SENSORS, build_preprocessor_steps, split_xy

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "tmm_sensor_data.csv"
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"
SEED = 42

MODELS = {
    "Random Forest": RandomForestClassifier(n_estimators=300, min_samples_leaf=2, random_state=SEED, n_jobs=-1),
    # SVM scores are calibrated into probabilities so ROC curves compare like with like
    "SVM": CalibratedClassifierCV(SVC(kernel="rbf", C=2.0, gamma="scale", random_state=SEED), ensemble=False),
    "Gradient Boosting": GradientBoostingClassifier(n_estimators=300, learning_rate=0.05, max_depth=3, random_state=SEED),
    "Neural Network": MLPClassifier(
        hidden_layer_sizes=(64, 32), alpha=1e-3, learning_rate_init=1e-3,
        max_iter=600, early_stopping=True, random_state=SEED,
    ),
}
SCORING = {"accuracy": "accuracy", "precision": "precision", "recall": "recall", "f1": "f1", "roc_auc": "roc_auc"}


def make_pipeline(model) -> Pipeline:
    # sampling_strategy=1.0 -> as many failures as non-failures (50/50) in each training fold
    return Pipeline([
        *build_preprocessor_steps(),
        ("smote", SMOTE(sampling_strategy=1.0, random_state=SEED)),
        ("model", model),
    ])


def test_metrics(y_true, y_pred, y_score) -> dict:
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred),
        "recall": recall_score(y_true, y_pred),
        "f1": f1_score(y_true, y_pred),
        "roc_auc": roc_auc_score(y_true, y_score),
    }


def plot_correlation(df: pd.DataFrame) -> None:
    corr = df[SENSORS + ["failure"]].corr()
    plt.figure(figsize=(6, 5))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdBu_r", vmin=-1, vmax=1, square=True)
    plt.title("Correlation heatmap")
    plt.tight_layout()
    plt.savefig(FIGURES / "correlation_heatmap.png", dpi=150)
    plt.close()


def plot_importance(fitted: Pipeline, X_test, y_test) -> pd.Series:
    """Permutation importance on the raw sensor columns, so it reads in plain feature names."""
    result = permutation_importance(fitted, X_test, y_test, scoring="roc_auc", n_repeats=10, random_state=SEED)
    imp = pd.Series(result.importances_mean, index=X_test.columns)
    imp = imp.clip(lower=0)
    share = (imp / imp.sum() * 100).sort_values()
    plt.figure(figsize=(6, 3.5))
    share.plot.barh(color="#2f6f9f")
    plt.xlabel("Share of importance (%)")
    plt.title("Feature importance (Random Forest, permutation)")
    plt.tight_layout()
    plt.savefig(FIGURES / "feature_importance.png", dpi=150)
    plt.close()
    return share.sort_values(ascending=False)


def main() -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(DATA)
    X, y = split_xy(df)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

    plot_correlation(df)
    rows, fitted = [], {}
    fig, ax = plt.subplots(figsize=(6, 5))
    for name, model in MODELS.items():
        pipe = make_pipeline(model)
        cv_res = cross_validate(pipe, X_train, y_train, cv=cv, scoring=SCORING, n_jobs=-1)
        pipe.fit(X_train, y_train)
        fitted[name] = pipe
        y_score = pipe.predict_proba(X_test)[:, 1]
        m = test_metrics(y_test, pipe.predict(X_test), y_score)
        rows.append({
            "model": name,
            **{f"test_{k}": v for k, v in m.items()},
            **{f"cv_{k}_mean": cv_res[f"test_{k}"].mean() for k in SCORING},
            **{f"cv_{k}_std": cv_res[f"test_{k}"].std() for k in SCORING},
        })
        RocCurveDisplay.from_predictions(y_test, y_score, name=name, ax=ax)
        print(f"{name:18s} test accuracy {m['accuracy']:.3f}  ROC-AUC {m['roc_auc']:.3f}")

    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.set_title("ROC curves on the held-out test set")
    fig.tight_layout()
    fig.savefig(FIGURES / "roc_curves.png", dpi=150)
    plt.close(fig)

    results = pd.DataFrame(rows).set_index("model")
    results.to_csv(REPORTS / "model_comparison.csv", float_format="%.4f")
    best = results["test_roc_auc"].idxmax()
    ConfusionMatrixDisplay.from_estimator(fitted[best], X_test, y_test, display_labels=["No failure", "Failure"])
    plt.title(f"Confusion matrix: {best}")
    plt.tight_layout()
    plt.savefig(FIGURES / "confusion_matrix_best.png", dpi=150)
    plt.close()

    importance = plot_importance(fitted["Random Forest"], X_test, y_test)
    summary = {
        "rows": len(df),
        "failure_rate": round(float(y.mean()), 4),
        "train_rows": len(X_train),
        "test_rows": len(X_test),
        "best_model_by_test_roc_auc": best,
        "feature_importance_pct": importance.round(1).to_dict(),
    }
    (REPORTS / "summary.json").write_text(json.dumps(summary, indent=2))
    print(results[[c for c in results.columns if c.startswith("test_")]].round(3))
    print("importance %:", importance.round(1).to_dict())


if __name__ == "__main__":
    main()
