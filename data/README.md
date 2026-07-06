# Data policy for this repository

- `raw/` and `processed/` are kept empty on purpose. This project does
  not include and will never include real patient data, since the
  original internship data is covered by a non-disclosure agreement.
- `synthetic/` holds the only data actually used to train and evaluate
  the models in this repository. It is generated entirely by
  `scripts/generate_synthetic_data.py` from parametric distributions,
  with no real patient records as input.
- If you want to run this pipeline on your own CBC data, place it in
  `raw/` (it will be ignored by git; see `.gitignore`) with columns
  GENDER, RBC, HB, HTO, MCV, MCH, MCHC, RDW, and label, and point
  `src/train_pipeline.py` at it.
