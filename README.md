# SmartWatt

Next-hour appliance energy forecasting using classical machine learning.

EC5203 — Machine Learning, University of Ruhuna

Group 19 — EnergyScope

## Status — Part 1 preprocessing branch

Data preparation, hourly aggregation, leakage-safe feature engineering and EDA
are implemented on this branch. The frozen handover dataset contains **3,121
usable hourly rows and 40 primary features**. Part 2–4 work lives on separate
branches; this branch does not train or select models.

- [Part 1 report, figure guide and viva notes](docs/part1-report.md)
- [Feature definitions](part1_output/docs/FEATURES.md)
- [Verified handover results](results/part1/handover_verification.json)
- [EDA figures](results/part1/figures) and [tables](results/part1/tables)

### Run Part 1

From the repository root, install the requirements, then run the handover
validator and offline tests against the committed processed tables:

```bash
python -m src.part1_verify
python -m unittest discover -s tests -p test_part1_handover.py -v
```

For the full raw-data reproduction and EDA, download the dataset from the UCI
link below and place the original CSV at `data/raw/energydata_complete.csv`.
The validator optionally checks its SHA256 and rebuilds the hourly table.
It reports explicitly when raw verification is skipped. Run:

```bash
python -m src.part1_verify
python -m src.part1_eda
python -m pip install pytest
python -m pytest tests/test_part1_features.py
```

The original handover is under `part1_output/`; do not replace it casually
because later parts depend on its fingerprints and locked chronological split
(2,497 development / 624 final test). The verifier is read-only by default.
EDA outputs are written to `results/part1/`.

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
dashboard/        Streamlit application placeholder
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
choices when preparing the data. See the respective team branches for training and dashboard commands.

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
