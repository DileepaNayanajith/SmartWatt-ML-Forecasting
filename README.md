# SmartWatt

Next-hour appliance energy forecasting using classical machine learning.

EC5203 — Machine Learning, University of Ruhuna

Group 19 — EnergyScope

## Status

On `part-3-evaluation`, real Part 1 data and Part 2 training outputs are integrated.
Part 3 evaluation, comparison, feature ablations, importance, robustness and
one-time final-test scoring are complete. The selected SVR uses 17 energy-history
and calendar features. Final-test MAE is 0.153341 kWh, RMSE 0.299045 kWh and
R² 0.447905 over 624 hours, with 18.52% MAE improvement over the locked Persistence
baseline. High-consumption underprediction remains a limitation.

See [measured Part 3 results](docs/part3-results.md) and
[setup, commands and dashboard handoff](docs/part3.md). The full fitted pipeline
is generated locally; reproduce it with `python -m src.part3 refit` without
reopening final-test targets. The Part 4 Streamlit dashboard replays the locked
model's next-hour forecasts; see [Run the dashboard](#run-the-dashboard).

The project handover says initial exploration has started in Jupyter, including
data inspection and a correlation heatmap. Those notebooks were not available
when this structure was created and still need to be added by the team.

## Project scope

Use the [UCI Appliances Energy Prediction dataset](https://archive.ics.uci.edu/dataset/374/appliances+energy+prediction)
(`energydata_complete.csv`) to forecast total appliance energy during the next
hour in kWh. The handover describes 10-minute readings from one Belgian house.
Verify timestamp meaning and energy units before hourly aggregation.

The planned models are Ridge Regression, Decision Tree, Random Forest,
Gradient Boosting and SVR. Compare them with persistence, same-hour-yesterday
and same-hour-last-week baselines. The application will demonstrate historical
forecast replay; it is not a live electricity monitoring system.

## Layout

```text
data/raw/          Original dataset, stored locally
data/processed/    Generated hourly data, stored locally
src/               Preprocessing, features, baselines, training and evaluation
notebooks/         Existing exploration and later experiment notebooks
models/            Generated pipelines, stored locally
results/           Measured tables, plots and experiment records
dashboard/        Streamlit historical-replay dashboard (Part 4)
docs/             Team tasks and integration notes
```

## Local setup

Use Python 3.11 or newer. The dependency list is an initial set, not a tested or
locked environment. Record tested versions when implementation begins.

```bash
python3 -m venv .venv
source .venv/bin/activate
# Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
```

Place the dataset at `data/raw/energydata_complete.csv`. Data and generated model
files are ignored by Git. Record the source, download date and any cleaning
choices when preparing the data. Part 2 training is in `src/train.py`; Part 3 staged run and model-refit commands
are documented in `docs/part3.md`.

## Run the dashboard

Tested on Windows with Python 3.10 and the pinned versions in
`requirements-dashboard.txt` (Part 3's pins plus Streamlit). From the repository root:

Create the environment with Python 3.10 explicitly. If `.venv` was ever made with a
newer Python, the pinned numpy 2.0.2 fails to import, so stop the dashboard and
recreate it with `--clear`.

```bash
py -3.10 -m venv --clear .venv
.venv\Scripts\python -m pip install -r requirements-dashboard.txt
.venv\Scripts\python -m src.part3 refit --run results/part3 --model-output models/smartwatt_final.joblib
.venv\Scripts\streamlit run dashboard/app.py
```

The refit step rebuilds the locked SVR from development data only (the model file
is not stored in Git). The dashboard then opens at http://localhost:8501 with:

- **Single hour**: pick a target hour H; see the forecast issued at the start of H,
  the actual energy, the error, the persistence baseline and the 17 inputs used.
- **Replay a period**: actual vs forecast vs persistence over a date range, with
  MAE/RMSE/R² for that range. Development hours are flagged as seen in training.
- **Measured results**: Part 3's one-time final-test scores, read from
  `results/part3/final/` and never recomputed, plus the high-consumption limitation.
- **Input scenario** (sidebar): simulate missing inputs (filled with the training
  median, as in training) or energy history arriving one hour late. Negative or
  non-finite energy values are treated as missing.

If the model has not been rebuilt, the dashboard shows the refit command instead
of any forecast. `tests/test_dashboard.py` checks that the replayed final-test
forecasts equal Part 3's recorded predictions for all 624 hours.

## Four-member workflow

The team can allocate one member to each part. Names are deliberately left open.
All four branches start from the same scaffold on `main`.

| Part | Branch | Main responsibility |
| --- | --- | --- |
| 1 | `part-1-preprocessing` | Hourly data, next-hour target, features and leakage checks |
| 2 | `part-2-training` | Chronological folds, three baselines and five ML models |
| 3 | `part-3-evaluation` | Fair comparison, error analysis and final model selection |
| 4 | `part-4-dashboard` | Historical replay dashboard, integration and testing |

See [team tasks](docs/team-tasks.md) for deliverables and
[integration notes](docs/integration.md) for the handoffs to agree before coding.

Clone the repository, then switch to your assigned branch:

```bash
git clone https://github.com/DileepaNayanajith/SmartWatt-ML-Forecasting.git
cd SmartWatt-ML-Forecasting
git switch part-1-preprocessing
```

Commit your actual work on your branch and open a pull request into `main` for
review. After shared changes are merged, bring the updated `main` into your
branch before continuing. Add teammates through repository Settings →
Collaborators using their GitHub usernames.

## Evaluation rules

Keep observations in time order. Fit learned preprocessing within training
folds, use only inputs available at forecast time, and reserve an untouched
chronological final-test period. Do not tune against final-test results.
Exclude `rv1` and `rv2`, and check weather availability and interpolation for
leakage. Use classical ML only, as required by the handover.

Report actual experiments, including limitations. Do not name a winning model
until validation has been completed. The final report and presentation are
shared team responsibilities.
