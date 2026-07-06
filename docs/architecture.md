# Architecture notes

This project is intentionally small, so this document is short. It
covers a few decisions that aren't obvious from reading the code alone.

## Why a scikit-learn Pipeline

Wrapping feature generation, range clipping, and the classifier in a
single `sklearn.pipeline.Pipeline` means the exact same transformation
steps run at training time, at cross-validation time, and at inference
time. That matters here specifically because it would be easy to
accidentally compute a discrimination index or a clipping bound using
information from the full dataset (including the test set) if those
steps lived outside the pipeline. Keeping them inside it removes that
whole class of data leakage bug by construction.

## Why gender-specific models rather than one combined model

Several of the discrimination indices used here were originally derived
and validated on populations with different male/female compositions,
and some hematology papers report meaningfully different cutoff
performance by gender. Rather than trying to correct for that with a
single model and a gender feature, this project trains two independent
pipelines. That also means each model's hyperparameters, decision
threshold, and SHAP explanations can be inspected and tuned separately.

## Why F1-maximizing thresholds instead of 0.5

XGBoost's default `predict()` uses a 0.5 probability cutoff, which has no
particular clinical meaning here. Instead, `find_optimal_threshold` in
`src/train_pipeline.py` scans the precision-recall curve on the held-out
set and picks the threshold that maximizes F1, which balances catching
true thalassemia trait cases against not over-flagging healthy patients.
A real deployment might instead choose a threshold that prioritizes
recall more heavily, given that missing a trait carrier is arguably
costlier than a false positive; that choice is left as a configuration
point rather than hard-coded.

## Why SHAP rather than built-in feature importance

XGBoost's default feature importance (gain, weight, or cover) describes
the model in aggregate but says nothing about a specific prediction.
SHAP values decompose each individual prediction into per-feature
contributions, which is the more useful explanation when the audience
for a given prediction is a clinician trying to understand one patient's
flag rather than a data scientist auditing the model in general.
