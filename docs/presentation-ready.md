# Part 3 — presentation-ready slide content

Use the PNG charts from results/part3_advanced and label all new figures "Exploratory development evaluation; 1,872 paired forecast hours." The older test metrics are explicitly historical. These notes are slide content, not a PowerPoint file.

## 1 • Evaluation design
Visual: chronological strip — train sizes 625, 1,249, 1,873; validation windows 624 each; old 624 holdout excluded.
Say: "We used expanding temporal windows and nested tuning, fitting transformations inside training data. We did not reopen the historical final test."

## 2 • More algorithms, fair comparison
Visual: model_comparison.png
Say: "Ten regression algorithms were compared with three naive benchmarks, using the same 17 inputs. Nested SVR recorded MAE 0.1974 kWh, while Random Forest had lower RMSE (0.3550) and higher mean R² (0.4525)."

## 3 • Hypothesis testing
Visual: hypotheses.png
Say: "The null hypothesis states that the mean paired absolute-loss difference is zero. We applied a two-sided Diebold–Mariano statistic with HAC standard errors, Holm correction for seven comparisons, and block-bootstrap intervals."
Highlight: Locked SVR vs persistence: 0.04090 kWh gain, 95% marginal CI 0.03120–0.05094; adjusted p = 8.40×10^-16. Retrospective evidence only, not independent confirmation.

## 4 • Feature group ablation
Visual: ablation.png
Say: "The locked SVR had MAE 0.1927 using history and calendar, versus 0.2352 with all 40 features. More features did not necessarily improve MAE under these settings."

## 5 • Learning curves
Visual: learning_curves.png
Say: "Validation MAE decreased as the chronological training window grew, but the gap from training remains. Season coverage may also explain the changes."

## 6 • Hyperparameter sensitivity
Visual: sensitivity.png
Say: "The historic C=1 and epsilon=0.01 settings produced the lowest MAE in the tested grid. We preserve the locked configuration rather than retuning from old test results."

## 7 • Residual analysis and limitations
Visual: residuals.png
Say: "Positive mean residual of 0.0654 kWh suggests underprediction. High peaks are missed; the model is not suitable for claiming peak forecasting success. Residual dependence motivates the HAC and block bootstrap."

## 8 • Historical final score and conclusion
Use a compact two-row table: SVR MAE 0.153341, RMSE 0.299045, R² 0.447905; Persistence MAE 0.188205, RMSE 0.351666, R² 0.236515. Historical 624-hour holdout only; MAE reduction 18.52%.
Say: "Our statistical extension is exploratory and does not change the selected deployed model. New unseen chronological data are needed for confirmatory evidence."
