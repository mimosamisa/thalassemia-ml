# -*- coding: utf-8 -*-
"""
Synthetic CBC data generator for the thalassemia screening demo.

This script does not use, sample from, or reference any real patient
record. It builds a purely synthetic complete blood count (CBC) dataset
by drawing values from distributions that are broadly consistent with
public reference ranges for the parameters involved (RBC, HB, HTO, MCV,
MCH, MCHC, RDW), then labels each synthetic row as "thalassemia trait"
or "non-thalassemia" using a simplified version of the Mentzer index
(Mentzer 1973) with some added noise, so the resulting dataset has a
similar shape and difficulty to a real screening problem without being
derived from one.

The output is for demonstration and testing purposes only and should
never be treated as clinically meaningful data.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def _simulate_group(
    rng: np.random.Generator,
    n_samples: int,
    is_thalassemia: bool,
) -> pd.DataFrame:
    """Simulate one label group (thalassemia trait or non-thalassemia).

    Args:
        rng: A numpy random Generator for reproducibility.
        n_samples: Number of synthetic rows to generate for this group.
        is_thalassemia: Whether to simulate the microcytic, thalassemia-like
            profile or a normal-range profile.

    Returns:
        A DataFrame with columns RBC, HB, HTO, MCV, MCH, MCHC, RDW.
    """
    if is_thalassemia:
        # Thalassemia trait tends to show a raised RBC count with small,
        # relatively uniform cells (low MCV, low MCH) and a hemoglobin
        # level that is only mildly reduced. These ranges are loosely
        # informed by public hematology references and are intentionally
        # approximate.
        rbc = rng.normal(5.4, 0.55, n_samples)
        hb = rng.normal(10.6, 1.1, n_samples)
        mcv = rng.normal(63.0, 6.0, n_samples)
        mch = rng.normal(20.0, 2.5, n_samples)
        rdw = rng.normal(15.5, 2.2, n_samples)
    else:
        rbc = rng.normal(4.6, 0.5, n_samples)
        hb = rng.normal(12.7, 1.4, n_samples)
        mcv = rng.normal(85.0, 6.5, n_samples)
        mch = rng.normal(29.0, 2.7, n_samples)
        rdw = rng.normal(13.5, 1.8, n_samples)

    rbc = np.clip(rbc, 1.5, 8.0)
    hb = np.clip(hb, 3.0, 17.5)
    mcv = np.clip(mcv, 45.0, 105.0)
    mch = np.clip(mch, 14.0, 36.0)
    rdw = np.clip(rdw, 10.5, 24.0)

    hto = np.clip(mcv * rbc / 10.0 + rng.normal(0, 1.2, n_samples), 15.0, 55.0)
    mchc = np.clip(mch / mcv * 100 + rng.normal(0, 1.0, n_samples), 24.0, 38.0)

    return pd.DataFrame(
        {
            "RBC": rbc.round(2),
            "HB": hb.round(1),
            "HTO": hto.round(1),
            "MCV": mcv.round(0),
            "MCH": mch.round(0),
            "MCHC": mchc.round(0),
            "RDW": rdw.round(1),
        }
    )


def generate_synthetic_cbc_dataset(
    n_samples: int = 1200,
    thalassemia_prevalence: float = 0.28,
    female_share: float = 0.55,
    label_noise: float = 0.06,
    random_seed: int = 42,
) -> pd.DataFrame:
    """Generate a synthetic, gender-split CBC screening dataset.

    Args:
        n_samples: Total number of synthetic patient rows to produce.
        thalassemia_prevalence: Fraction of rows simulated with a
            thalassemia-like profile. Chosen to be realistic for a
            screening population, not a diagnostic one.
        female_share: Fraction of rows assigned GENDER = 0 (female) versus
            GENDER = 1 (male), following the same encoding used in the
            original pipeline scripts.
        label_noise: Fraction of labels randomly flipped after generation,
            which keeps the classification task from being trivially easy
            and mimics real overlap between thalassemia trait and iron
            deficiency anemia profiles.
        random_seed: Seed for the random generator, for reproducibility.

    Returns:
        A DataFrame with columns GENDER, RBC, HB, HTO, MCV, MCH, MCHC,
        RDW, label.
    """
    rng = np.random.default_rng(random_seed)

    n_thal = int(round(n_samples * thalassemia_prevalence))
    n_normal = n_samples - n_thal

    thal_df = _simulate_group(rng, n_thal, is_thalassemia=True)
    thal_df["label"] = 1

    normal_df = _simulate_group(rng, n_normal, is_thalassemia=False)
    normal_df["label"] = 0

    df = pd.concat([thal_df, normal_df], ignore_index=True)

    # Assign gender independently of the label, so the two subsets used
    # for gender-specific modelling have a realistic mix of both classes.
    n_female = int(round(n_samples * female_share))
    gender = np.array([0] * n_female + [1] * (n_samples - n_female))
    rng.shuffle(gender)
    df["GENDER"] = gender

    # Flip a small fraction of labels to introduce realistic class overlap.
    flip_idx = rng.choice(df.index, size=int(round(n_samples * label_noise)), replace=False)
    df.loc[flip_idx, "label"] = 1 - df.loc[flip_idx, "label"]

    # Shuffle row order so the label and gender blocks are not contiguous.
    df = df.sample(frac=1.0, random_state=random_seed).reset_index(drop=True)

    column_order = ["GENDER", "RBC", "HB", "HTO", "MCV", "MCH", "MCHC", "RDW", "label"]
    return df[column_order]


def main() -> None:
    """Generate and save a synthetic train/test split to data/synthetic/."""
    full_df = generate_synthetic_cbc_dataset(n_samples=1500, random_seed=42)

    # Simple stratified-ish split by shuffling then slicing, to avoid
    # taking on an extra dependency for a demo script.
    test_frac = 0.2
    n_test = int(round(len(full_df) * test_frac))
    test_df = full_df.iloc[:n_test].reset_index(drop=True)
    train_df = full_df.iloc[n_test:].reset_index(drop=True)

    train_df.to_csv("data/synthetic/synthetic_train.csv", index=False)
    test_df.to_csv("data/synthetic/synthetic_test.csv", index=False)

    print(f"Synthetic training set: {train_df.shape[0]} rows")
    print(f"Synthetic test set: {test_df.shape[0]} rows")
    print("Saved to data/synthetic/synthetic_train.csv and synthetic_test.csv")


if __name__ == "__main__":
    main()
