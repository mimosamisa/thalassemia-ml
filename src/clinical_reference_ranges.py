# -*- coding: utf-8 -*-
"""
Published reference ranges and discrimination-index cutoffs used as
illustrative clipping bounds in this project's demo pipeline.

All numeric values below are taken from previously published sources,
cited next to each value, rather than being derived from any private
dataset. They are provided for educational and demonstration purposes.
This is not medical advice and none of these thresholds should be used
to make a clinical decision about a real patient.

Two kinds of bounds are included:

1. Discrimination index cutoffs, i.e. the value each published index
   is conventionally compared against when screening for thalassemia
   trait versus iron deficiency anemia.
2. General CBC reference-range bounds, used only to clip implausible
   outlier measurements before feature generation. These are typical
   adult reference intervals and are deliberately generic; a real
   clinical deployment would use ranges validated against its own
   patient population and instrument calibration.
"""

# Discrimination index cutoffs. Where a single, commonly cited cutoff
# value exists in the literature, it is used directly; some indices are
# repeated across several comparative studies with the same reported
# threshold.
#
# Sources:
#   Mentzer, ShineLal, GreenKing, Srivastava, Sehgal, Ehsani cutoffs
#   as tabulated in Sehgal K, et al. "Sehgal index and its comparison
#   with Mentzer's index and Green and King index in assessment of
#   peripheral blood smear with marked anisopoikilocytosis."
#   Int J Res Med Sci. 2016 (summary table of discrimination formulas
#   and their reported cutoffs).
#   Ehsani cutoff cross-checked against Ehsani MA, et al. Pakistan
#   Journal of Biological Sciences. 2009;12:473-475.
DISCRIMINATION_INDEX_CUTOFFS = {
    "Mentzer": {"upper": 13.0},       # Mentzer, 1973
    "ShineLal": {"upper": 1530.0},    # Shine & Lal, 1977
    "GreenKing": {"upper": 65.0},     # Green & King, 1989
    "Srivastava": {"upper": 3.8},     # Srivastava & Bevington, 1973
    "Sehgal": {"upper": 972.0},       # Sehgal et al., 2016
    "Ehsani": {"upper": 15.0},        # Ehsani et al., 2009
}

# Generic adult CBC reference-interval bounds, used only to clip
# implausible outliers rather than to make any diagnostic claim. These
# are broad, generic bounds and are not gender- or population-specific;
# a real deployment should substitute locally validated reference
# intervals for its own patient population and analyzer.
GENERIC_CBC_CLIP_BOUNDS = {
    "HB": {"lower": 3.0, "upper": 18.0},
    "RBC": {"lower": 1.5, "upper": 7.5},
    "HTO": {"lower": 15.0, "upper": 55.0},
    "MCV": {"lower": 45.0, "upper": 105.0},
    "MCH": {"lower": 14.0, "upper": 36.0},
    "MCHC": {"lower": 24.0, "upper": 38.0},
    "RDW": {"lower": 10.5, "upper": 24.0},
}


def build_clip_ranges() -> dict:
    """Combine the generic CBC bounds and discrimination index cutoffs.

    Returns:
        A single dict suitable for passing to
        ``src.custom_transformers.ClinicalRangeClipper``.
    """
    combined = {}
    combined.update(GENERIC_CBC_CLIP_BOUNDS)
    combined.update(DISCRIMINATION_INDEX_CUTOFFS)
    return combined
