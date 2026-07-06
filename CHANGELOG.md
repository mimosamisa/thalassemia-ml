# Changelog

All notable changes to this project are documented in this file.

## [1.0.0] - 2026-07-06

### Added
- Initial public release.
- Synthetic CBC data generator (`scripts/generate_synthetic_data.py`).
- Hematological index generator and reference-range clipper
  (`src/custom_transformers.py`), covering the Mentzer, Shine and Lal,
  Green and King, Srivastava, Sehgal, and Ehsani indices.
- Published index cutoffs and generic CBC reference ranges
  (`src/clinical_reference_ranges.py`), with literature citations.
- Gender-specific XGBoost training, tuning, evaluation, and SHAP
  explanation pipeline (`src/train_pipeline.py`).
- Notebook walkthrough of the full pipeline (`notebooks/`).
- Unit tests for the custom transformers (`tests/`).
- Full GitHub project scaffolding: README, LICENSE, requirements,
  conda environment file, CITATION.cff, CONTRIBUTING, code of conduct.
