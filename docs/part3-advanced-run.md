# Add-on installation (Part 3 only)

> Integration status: these files are now committed on `part-3-evaluation`. The repository's tested Part 3 environment (`requirements-part3.txt`, which now lists `scipy`) reproduces the results; see section 7a of `docs/part3-advanced-report.md`. The notes below are the original delivery instructions.

This ZIP is an overlay, not a Git clone. Copy src/part3_advanced.py, tests/test_part3_advanced.py, docs and results/part3_advanced into a local checkout of part-3-evaluation (or the integrated part-4-dashboard branch). No overwrite of old Part 3 files is necessary. Review before staging. No merge/commit/push was done.

The new report uses the first 2497 rows of the existing repository file part1_output/data/processed/hourly_features.csv. Do not open or rerun the old final holdout for this extension. The existing selected SVR and original results/part3 remain untouched.

Use the repository environment (numpy, pandas, scipy, scikit-learn, matplotlib). This analysis was run under the versions recorded in provenance.json. Reproduction with different versions may differ slightly. To rerun into a NEW folder:
```sh
python -m src.part3_advanced --out results/part3_advanced_reproduction
python -m pytest -q tests/test_part3_advanced.py
```
Do not overwrite existing evidence. The module refuses a directory with completed provenance.json. Runtime depends on hardware; the grid for each of nine models uses inner TimeSeriesSplit with 3 folds, within each of three outer folds. No model artifacts are saved or selected anew for the dashboard.

The old 624-hour holdout was already used before this study. Its previously published metrics remain historical evidence, not an independent validation of new exploratory alternatives. A new chronological dataset would be required for genuinely confirmatory testing.
