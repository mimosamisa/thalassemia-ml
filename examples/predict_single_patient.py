# -*- coding: utf-8 -*-
"""
Minimal example: load a trained pipeline and score one CBC record.

This is a demonstration of the inference API only. The bundled model was
trained on synthetic data (see the main README) and must not be used to
make any real clinical decision.

Run from the repository root after training a model:

    PYTHONPATH=src python examples/predict_single_patient.py
"""

from __future__ import annotations

import joblib
import pandas as pd


def main() -> None:
    """Load the male pipeline and threshold, then score one example record."""
    pipeline = joblib.load("models/thalassemia_pipeline_male.pkl")
    threshold = joblib.load("models/thalassemia_threshold_male.pkl")

    # An illustrative, hand-picked CBC profile, not a real patient record.
    example_patient = pd.DataFrame(
        [
            {
                "RBC": 5.8,
                "HB": 10.5,
                "HTO": 33.0,
                "MCV": 60.0,
                "MCH": 19.0,
                "MCHC": 30.0,
                "RDW": 16.0,
            }
        ]
    )

    probability = pipeline.predict_proba(example_patient)[:, 1][0]
    flagged = probability >= threshold

    print(f"Predicted probability of thalassemia trait: {probability:.4f}")
    print(f"Decision threshold: {threshold:.4f}")
    print(f"Flagged for follow-up testing: {flagged}")


if __name__ == "__main__":
    main()
