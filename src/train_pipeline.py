# -*- coding: utf-8 -*-
"""
Train and evaluate gender-specific XGBoost thalassemia-screening models.

This script demonstrates a full, reproducible workflow:

1. Load a CBC dataset (by default, the synthetic demo dataset in
   ``data/synthetic``).
2. Split it by gender, since prior hematology literature reports that
   several discrimination indices behave differently between male and
   female patients, motivating separate models per gender.
3. Build a scikit-learn Pipeline combining index generation, reference-range
   clipping, and an XGBoost classifier.
4. Tune hyperparameters with grid search under stratified cross-validation.
5. Pick a classification threshold that maximizes F1 on the held-out set.
6. Report standard classification metrics plus sensitivity, specificity,
   Youden's index, and likelihood ratios, which are the metrics
   conventionally reported for a screening test in the hematology
   literature.
7. Save the confusion matrix and SHAP explanation plots, and persist the
   trained pipeline and threshold with joblib.

Run from the repository root:

    python src/train_pipeline.py

By default this trains on the bundled synthetic dataset. To point it at
your own data, edit the paths in ``main()`` below; the pipeline itself
is data-agnostic as long as the input has the columns GENDER, RBC, HB,
HTO, MCV, MCH, MCHC, RDW, and label.
"""

from __future__ import annotations

import os
from typing import Tuple

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import shap
import xgboost as xgb
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline

from clinical_reference_ranges import build_clip_ranges
from custom_transformers import ClinicalRangeClipper, HematologicalIndexGenerator

plt.style.use("seaborn-v0_8-darkgrid")


def build_model_pipeline(clip_ranges: dict) -> Pipeline:
    """Assemble the feature-engineering plus XGBoost pipeline.

    Args:
        clip_ranges: Reference-range bounds passed to ClinicalRangeClipper.

    Returns:
        An unfitted scikit-learn Pipeline.
    """
    return Pipeline(
        [
            ("index_generator", HematologicalIndexGenerator()),
            ("range_clipper", ClinicalRangeClipper(clip_ranges=clip_ranges)),
            (
                "classifier",
                xgb.XGBClassifier(
                    objective="binary:logistic",
                    eval_metric="logloss",
                    random_state=42,
                ),
            ),
        ]
    )


def tune_pipeline(
    pipeline: Pipeline,
    X_train: pd.DataFrame,
    y_train: pd.Series,
) -> Pipeline:
    """Run grid search with stratified cross-validation, optimizing recall.

    Recall is used as the scoring metric because, in a screening context,
    missing a true thalassemia trait case is generally costlier than a
    false positive that gets ruled out on follow-up testing.

    Args:
        pipeline: The unfitted pipeline to tune.
        X_train: Training features.
        y_train: Training labels.

    Returns:
        The best fitted pipeline found by grid search.
    """
    param_grid = {
        "classifier__n_estimators": [100, 200],
        "classifier__max_depth": [3, 5],
        "classifier__learning_rate": [0.1, 0.2],
        "classifier__subsample": [0.8, 1.0],
        "classifier__colsample_bytree": [0.8, 1.0],
    }
    cv_strategy = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    grid_search = GridSearchCV(
        estimator=pipeline,
        param_grid=param_grid,
        scoring="recall",
        cv=cv_strategy,
        n_jobs=-1,
    )
    grid_search.fit(X_train, y_train)

    print(f"Best parameters: {grid_search.best_params_}")
    print(f"Best cross-validated recall: {grid_search.best_score_:.4f}")

    return grid_search.best_estimator_


def find_optimal_threshold(y_true: pd.Series, y_proba: np.ndarray) -> float:
    """Find the probability threshold that maximizes F1 on precision-recall curve.

    Args:
        y_true: Ground-truth binary labels.
        y_proba: Predicted probability of the positive class.

    Returns:
        The threshold value that maximizes F1-score.
    """
    precision, recall, thresholds = precision_recall_curve(y_true, y_proba)
    f1_scores = (2 * precision * recall) / (precision + recall)
    f1_scores = np.nan_to_num(f1_scores)
    return float(thresholds[np.argmax(f1_scores)])


def evaluate_and_report(
    y_true: pd.Series,
    y_pred: np.ndarray,
    y_proba: np.ndarray,
    gender_label: str,
) -> np.ndarray:
    """Print standard and screening-specific evaluation metrics.

    Args:
        y_true: Ground-truth labels.
        y_pred: Thresholded predictions.
        y_proba: Predicted probabilities of the positive class.
        gender_label: "Male" or "Female", used only for print labels.

    Returns:
        The confusion matrix as a 2x2 numpy array.
    """
    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred, zero_division=0)
    recall = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    roc_auc = roc_auc_score(y_true, y_proba)

    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel()
    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else float("nan")
    specificity = tn / (tn + fp) if (tn + fp) > 0 else float("nan")
    youden = sensitivity + specificity - 1
    plr = sensitivity / (1 - specificity) if specificity < 1 else float("inf")
    nlr = (1 - sensitivity) / specificity if specificity > 0 else float("inf")

    print(f"\n--- {gender_label} model evaluation ---")
    print(f"Accuracy:  {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1-score:  {f1:.4f}")
    print(f"ROC AUC:   {roc_auc:.4f}")
    print(f"Sensitivity: {sensitivity:.4f}")
    print(f"Specificity: {specificity:.4f}")
    print(f"Youden's index: {youden:.4f}")
    print(f"Positive likelihood ratio: {plr:.4f}")
    print(f"Negative likelihood ratio: {nlr:.4f}")

    return cm


def plot_confusion_matrix(cm: np.ndarray, gender_label: str, output_dir: str) -> str:
    """Save a confusion matrix heatmap and return the output path."""
    fig_path = os.path.join(output_dir, f"confusion_matrix_{gender_label.lower()}.png")
    plt.figure(figsize=(6, 4))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Greens",
        xticklabels=["Predicted non-thalassemia", "Predicted thalassemia"],
        yticklabels=["Actual non-thalassemia", "Actual thalassemia"],
    )
    plt.title(f"Confusion matrix, tuned {gender_label} XGBoost model")
    plt.ylabel("Actual label")
    plt.xlabel("Predicted label")
    plt.tight_layout()
    plt.savefig(fig_path)
    plt.close()
    return fig_path


def plot_shap_summary(
    pipeline: Pipeline,
    X_test: pd.DataFrame,
    gender_label: str,
    output_dir: str,
) -> Tuple[str, str]:
    """Generate and save SHAP bar and beeswarm plots for a fitted pipeline.

    Args:
        pipeline: A fitted pipeline whose final step is an XGBoost classifier.
        X_test: Raw test features (pre-feature-engineering).
        gender_label: "Male" or "Female", used for titles and filenames.
        output_dir: Directory to save the figures into.

    Returns:
        A tuple of (bar plot path, beeswarm plot path).
    """
    processed = pipeline.named_steps["index_generator"].transform(X_test)
    processed = pipeline.named_steps["range_clipper"].transform(processed)

    explainer = shap.TreeExplainer(pipeline.named_steps["classifier"])
    shap_values = explainer.shap_values(processed)

    bar_path = os.path.join(output_dir, f"shap_feature_importance_{gender_label.lower()}.png")
    plt.figure(figsize=(8, 6))
    shap.summary_plot(shap_values, processed, plot_type="bar", show=False)
    plt.title(f"Overall feature importance, {gender_label} model")
    plt.tight_layout()
    plt.savefig(bar_path)
    plt.close()

    beeswarm_path = os.path.join(output_dir, f"shap_beeswarm_{gender_label.lower()}.png")
    plt.figure(figsize=(8, 6))
    shap.summary_plot(shap_values, processed, show=False)
    plt.title(f"Feature effects, {gender_label} model")
    plt.tight_layout()
    plt.savefig(beeswarm_path)
    plt.close()

    return bar_path, beeswarm_path


def run_for_gender(
    df_train: pd.DataFrame,
    df_test: pd.DataFrame,
    gender_code: int,
    gender_label: str,
    clip_ranges: dict,
    output_dir: str,
    model_dir: str,
) -> None:
    """Train, tune, evaluate, explain, and save a model for one gender subset."""
    train_subset = df_train[df_train["GENDER"] == gender_code]
    test_subset = df_test[df_test["GENDER"] == gender_code]

    X_train = train_subset.drop(columns=["GENDER", "label"])
    y_train = train_subset["label"]
    X_test = test_subset.drop(columns=["GENDER", "label"])
    y_test = test_subset["label"]

    pipeline = build_model_pipeline(clip_ranges)
    best_pipeline = tune_pipeline(pipeline, X_train, y_train)

    y_proba = best_pipeline.predict_proba(X_test)[:, 1]
    threshold = find_optimal_threshold(y_test, y_proba)
    y_pred = (y_proba >= threshold).astype(int)
    print(f"Optimal decision threshold ({gender_label}): {threshold:.4f}")

    cm = evaluate_and_report(y_test, y_pred, y_proba, gender_label)
    plot_confusion_matrix(cm, gender_label, output_dir)
    plot_shap_summary(best_pipeline, X_test, gender_label, output_dir)

    joblib.dump(best_pipeline, os.path.join(model_dir, f"thalassemia_pipeline_{gender_label.lower()}.pkl"))
    joblib.dump(threshold, os.path.join(model_dir, f"thalassemia_threshold_{gender_label.lower()}.pkl"))
    print(f"Saved {gender_label} pipeline and threshold to {model_dir}")


def main() -> None:
    """Load the synthetic dataset, train both gender models, and save outputs."""
    df_train = pd.read_csv("data/synthetic/synthetic_train.csv")
    df_test = pd.read_csv("data/synthetic/synthetic_test.csv")

    output_dir = "figures"
    model_dir = "models"
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(model_dir, exist_ok=True)

    clip_ranges = build_clip_ranges()

    run_for_gender(df_train, df_test, gender_code=1, gender_label="Male",
                   clip_ranges=clip_ranges, output_dir=output_dir, model_dir=model_dir)
    run_for_gender(df_train, df_test, gender_code=0, gender_label="Female",
                   clip_ranges=clip_ranges, output_dir=output_dir, model_dir=model_dir)


if __name__ == "__main__":
    main()
