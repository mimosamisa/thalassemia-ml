# -*- coding: utf-8 -*-
"""Unit tests for the hematological index generator and range clipper."""

import os
import sys

import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from custom_transformers import ClinicalRangeClipper, HematologicalIndexGenerator


@pytest.fixture
def sample_cbc():
    """A tiny, hand-computable CBC sample for checking formula outputs."""
    return pd.DataFrame(
        {
            "RBC": [5.0],
            "HB": [10.0],
            "HTO": [30.0],
            "MCV": [60.0],
            "MCH": [20.0],
            "MCHC": [30.0],
            "RDW": [15.0],
        }
    )


def test_mentzer_index_value(sample_cbc):
    """Mentzer = MCV / RBC."""
    result = HematologicalIndexGenerator().transform(sample_cbc)
    assert result.loc[0, "Mentzer"] == pytest.approx(60.0 / 5.0, rel=1e-6)


def test_shine_lal_index_value(sample_cbc):
    """Shine and Lal = MCV^2 * MCH / 100."""
    result = HematologicalIndexGenerator().transform(sample_cbc)
    expected = (60.0 ** 2) * 20.0 / 100.0
    assert result.loc[0, "ShineLal"] == pytest.approx(expected, rel=1e-6)


def test_green_king_index_value(sample_cbc):
    """Green and King = MCV^2 * RDW / (HB * 100)."""
    result = HematologicalIndexGenerator().transform(sample_cbc)
    expected = (60.0 ** 2) * 15.0 / (10.0 * 100.0)
    assert result.loc[0, "GreenKing"] == pytest.approx(expected, rel=1e-6)


def test_srivastava_index_value(sample_cbc):
    """Srivastava = MCH / RBC."""
    result = HematologicalIndexGenerator().transform(sample_cbc)
    assert result.loc[0, "Srivastava"] == pytest.approx(20.0 / 5.0, rel=1e-6)


def test_sehgal_index_value(sample_cbc):
    """Sehgal = MCV^2 / RBC."""
    result = HematologicalIndexGenerator().transform(sample_cbc)
    expected = (60.0 ** 2) / 5.0
    assert result.loc[0, "Sehgal"] == pytest.approx(expected, rel=1e-6)


def test_ehsani_index_value(sample_cbc):
    """Ehsani = MCV - (10 * RBC)."""
    result = HematologicalIndexGenerator().transform(sample_cbc)
    expected = 60.0 - (10.0 * 5.0)
    assert result.loc[0, "Ehsani"] == pytest.approx(expected, rel=1e-6)


def test_index_generator_missing_column_raises():
    """A DataFrame missing a required column should raise ValueError."""
    incomplete = pd.DataFrame({"RBC": [5.0], "HB": [10.0]})
    with pytest.raises(ValueError):
        HematologicalIndexGenerator().transform(incomplete)


def test_range_clipper_upper_bound():
    """Values above the configured upper bound should be clipped down to it."""
    df = pd.DataFrame({"HB": [20.0, 8.0]})
    clipper = ClinicalRangeClipper(clip_ranges={"HB": {"upper": 15.0}})
    result = clipper.transform(df)
    assert result["HB"].tolist() == [15.0, 8.0]


def test_range_clipper_lower_bound():
    """Values below the configured lower bound should be clipped up to it."""
    df = pd.DataFrame({"RBC": [1.0, 5.0]})
    clipper = ClinicalRangeClipper(clip_ranges={"RBC": {"lower": 2.0}})
    result = clipper.transform(df)
    assert result["RBC"].tolist() == [2.0, 5.0]


def test_range_clipper_ignores_unconfigured_columns():
    """Columns not present in clip_ranges should pass through unchanged."""
    df = pd.DataFrame({"MCV": [999.0]})
    clipper = ClinicalRangeClipper(clip_ranges={"HB": {"upper": 15.0}})
    result = clipper.transform(df)
    assert result["MCV"].tolist() == [999.0]
