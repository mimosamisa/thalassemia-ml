# -*- coding: utf-8 -*-
"""
Custom scikit-learn transformers for the thalassemia screening pipeline.

This module implements two pipeline steps used to turn a raw complete
blood count (CBC) table into model-ready features:

1. ``HematologicalIndexGenerator`` computes a set of published red blood
   cell (RBC) discrimination indices that are routinely used in the
   hematology literature to help separate thalassemia trait from iron
   deficiency anemia and other microcytic anemias.
2. ``ClinicalRangeClipper`` clips each feature to literature-derived
   reference bounds, which limits the influence of measurement outliers
   without deleting rows.

None of the formulas or cutoffs below are original to this repository.
They are reproduced from published hematology research, cited inline,
and are provided here purely for educational and portfolio purposes.
This code has not been validated for clinical use.
"""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

# A small constant to avoid division-by-zero when a CBC value is 0 or
# missing. It has no clinical meaning; it purely guards the arithmetic.
_EPSILON = 1e-10

# Required raw CBC columns for index generation.
_REQUIRED_COLUMNS = ("RBC", "HB", "HTO", "MCV", "MCH", "MCHC", "RDW")


class HematologicalIndexGenerator(BaseEstimator, TransformerMixin):
    """Generate published RBC discrimination indices from raw CBC values.

    Each formula reproduced here was originally proposed to help
    distinguish beta-thalassemia trait from iron deficiency anemia using
    routine automated blood counts. Sources:

    - Mentzer index (MCV / RBC): Mentzer WC. "Differentiation of iron
      deficiency from thalassaemia trait." Lancet. 1973;1(7808):882.
    - Shine and Lal index (MCV^2 x MCH / 100): Shine I, Lal S. "A strategy
      to detect beta-thalassaemia minor." Lancet. 1977;1(8013):692-694.
    - Srivastava index (MCH / RBC): Srivastava PC, Bevington JM.
      "Iron deficiency and beta thalassaemia trait." Acta Haematol.
      1973;49(6):318-322.
    - Green and King index (MCV^2 x RDW / (HB x 100)): Green R, King R.
      "A new red cell discriminant incorporating volume dispersion for
      differentiating iron deficiency anemia from thalassemia minor."
      Blood Cells. 1989;15(3):481-495.
    - Sehgal index (MCV^2 / RBC): Sehgal K et al. "Sehgal index and its
      comparison with Mentzer's index and Green and King index in
      assessment of peripheral blood smear with marked
      anisopoikilocytosis." Int J Res Med Sci. 2016.
    - Ehsani index (MCV - 10 x RBC): Ehsani MA, Shahgholi E, Rahiminejad
      MS, Seighali F, Rashidi A. "A New Index for Discrimination Between
      Iron Deficiency Anemia and Beta-Thalassemia Minor: Results in 284
      Patients." Pakistan Journal of Biological Sciences. 2009;12:473-475.

    A useful secondary reference that tabulates several of these
    formulas and their originally reported cutoffs side by side is:
    Sehgal K, et al., Int J Res Med Sci, 2016 (see full formula table),
    and Yonathan et al., "Comparison of Erythrocyte Indices...",
    International Journal of Laboratory Hematology, 2026.
    """

    def __init__(self) -> None:
        pass

    def fit(self, X: pd.DataFrame, y: Optional[pd.Series] = None) -> "HematologicalIndexGenerator":
        """No fitting is required; present for scikit-learn API compatibility."""
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Add derived hematological indices to a copy of ``X``.

        Args:
            X: DataFrame containing at least the columns RBC, HB, MCV,
                MCH, and RDW.

        Returns:
            A new DataFrame with the original columns plus Mentzer,
            ShineLal, GreenKing, Srivastava, Sehgal, and Ehsani.

        Raises:
            ValueError: If a required source column is missing.
        """
        X_out = X.copy()

        missing = [c for c in ("RBC", "HB", "MCV", "MCH", "RDW") if c not in X_out.columns]
        if missing:
            raise ValueError(f"Missing required column(s) for index generation: {missing}")

        rbc = X_out["RBC"] + _EPSILON

        # Mentzer index. Values below roughly 13 suggest thalassemia
        # trait rather than iron deficiency anemia (Mentzer, 1973).
        X_out["Mentzer"] = X_out["MCV"] / rbc

        # Shine and Lal index (Shine & Lal, 1977).
        X_out["ShineLal"] = (X_out["MCV"] ** 2) * X_out["MCH"] / 100.0

        # Green and King index (Green & King, 1989).
        X_out["GreenKing"] = (X_out["MCV"] ** 2) * X_out["RDW"] / (X_out["HB"] * 100.0 + _EPSILON)

        # Srivastava index (Srivastava & Bevington, 1973).
        X_out["Srivastava"] = X_out["MCH"] / rbc

        # Sehgal index (Sehgal et al., 2016).
        X_out["Sehgal"] = (X_out["MCV"] ** 2) / rbc

        # Ehsani index (Ehsani et al., 2009).
        X_out["Ehsani"] = X_out["MCV"] - (10.0 * X_out["RBC"])

        return X_out


class ClinicalRangeClipper(BaseEstimator, TransformerMixin):
    """Clip CBC and derived-index values to literature-derived reference bounds.

    This is a light-touch outlier control step: instead of deleting rows
    that fall outside a plausible physiological or diagnostic range, it
    caps ("winsorizes") them at the boundary value. That keeps the row
    count stable through the pipeline while limiting the influence of
    extreme or likely-erroneous measurements on the downstream model.

    The bounds passed in via ``clip_ranges`` are expected to be informed
    by published reference ranges for each parameter (see the project
    README for the specific sources used in this repository's example
    configuration) rather than being fitted from any single dataset.
    """

    def __init__(self, clip_ranges: Optional[Dict[str, Dict[str, float]]] = None) -> None:
        self.clip_ranges = clip_ranges if clip_ranges is not None else {}

    def fit(self, X: pd.DataFrame, y: Optional[pd.Series] = None) -> "ClinicalRangeClipper":
        """No fitting is required; bounds are supplied at construction time."""
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Clip each configured column to its lower and/or upper bound.

        Args:
            X: DataFrame to clip. Columns not present in ``clip_ranges``
                are left unchanged.

        Returns:
            A new, clipped copy of ``X``.
        """
        X_out = X.copy()

        for column, bounds in self.clip_ranges.items():
            if column not in X_out.columns:
                continue
            lower = bounds.get("lower")
            upper = bounds.get("upper")
            if lower is not None:
                X_out[column] = np.maximum(X_out[column], lower)
            if upper is not None:
                X_out[column] = np.minimum(X_out[column], upper)

        return X_out


# Backwards-compatible aliases matching the names used in earlier
# versions of this pipeline, kept so example notebooks and scripts
# written against the old names keep working.
FeatureGenerator = HematologicalIndexGenerator
OutlierWinsorizer = ClinicalRangeClipper
