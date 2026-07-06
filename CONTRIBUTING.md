# Contributing

Thanks for considering a contribution to this project. It started as a
portfolio piece, but issues and pull requests are genuinely welcome.

## Ways to contribute

- Report a bug or unclear documentation by opening an issue.
- Suggest a new discrimination index or evaluation metric.
- Improve test coverage in `tests/`.
- Improve the synthetic data generator so it better mimics real CBC
  distributions (still without using any real patient data).

## Getting set up

```bash
git clone https://github.com/<your-username>/thalassemia-ml-portfolio.git
cd thalassemia-ml-portfolio
pip install -r requirements.txt
pytest tests/
```

## Pull request guidelines

- Keep pull requests focused on a single change where possible.
- Add or update tests for any change in `src/`.
- Do not add any real patient data, real clinical figures, or
  proprietary thresholds to this repository under any circumstances.
- Follow the existing docstring style (Google-style docstrings) for any
  new functions or classes.

## Code of conduct

By participating in this project, you agree to abide by the
[Code of Conduct](CODE_OF_CONDUCT.md).
