# Model Card — Medical Insurance Cost Prediction

Following Mitchell et al. (2019), *Model Cards for Model Reporting*.

## Model details
- **Developer:** Jobanpreet Gill ([@JOBANPREET20](https://github.com/JOBANPREET20)), 2026.
- **Model:** Stacking Ensemble, selected from 7 candidates by 5-fold x 3 repeats cross-validated RMSE.
- **Hyper-parameters:** tuned with Optuna (30 trials); see `reports/best_params.json`.
- **Output:** point estimate of Estimated Annual Insurance Cost.
- **License:** Apache 2.0.

## Intended use
- **Primary use:** education, research and demonstration of a rigorous ML workflow in health-insurance pricing.
- **Out of scope:** real-world financial, lending or pricing decisions; use on populations unlike the training data.

## Factors
- Training population: simulated U.S. beneficiaries (based on U.S. Census demographics).
- Performance has not been audited across demographic subgroups; subgroup sample sizes are small.

## Metrics
RMSE, MAE, MAPE and R². Uncertainty is quantified with 95% bootstrap confidence intervals.

## Training and evaluation data
- Medical Cost Personal Dataset (Machine Learning with R) — n = 1,337; 1,069 training / 268 held-out test rows (seed 42).
- See [DATASHEET.md](DATASHEET.md).

## Quantitative analysis (held-out test set)
| Metric | Value |
|---|---|
| RMSE | 4,242 (95% CI 3,407–4,963) |
| MAE | 2,410 (95% CI 2,026–2,837) |
| MAPE | 31.2% (95% CI 27.1%–35.8%) |
| R² | 0.902 (95% CI 0.861–0.934) |

## Ethical considerations
- The dataset is simulated from U.S. census demographics and does not reflect any real insurer's book of business.
- Charges are heavy-tailed; errors are much larger for smokers and high-BMI individuals.
- Sex and region are used as rating factors here; regulators restrict such factors in many markets.

## Caveats and recommendations
- Internal validation only; validate externally before any real-world use.
- Re-check calibration when applying to a new population.
- SHAP values explain model behaviour, not causal mechanisms.
