# 💰 Medical Insurance Cost Prediction: a reproducible machine-learning study

[![CI](https://github.com/JOBANPREET20/Medical_Insurance_Cost_Prediction/actions/workflows/ci.yml/badge.svg)](https://github.com/JOBANPREET20/Medical_Insurance_Cost_Prediction/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.7.2-orange)
![License](https://img.shields.io/badge/license-Apache%202.0-green)

> **Abstract.** Estimate yearly medical insurance charges from age, BMI, smoking habits and region. We study regression of **Estimated Annual Insurance Cost** on the public *Medical Cost Personal Dataset (Machine Learning with R)* dataset
> (n = 1,337, 6 features). 7 model families — from a dummy baseline and
> ridge regression to gradient-boosted trees (XGBoost, LightGBM, CatBoost)
> and a stacking ensemble — were tuned with Bayesian optimisation (Optuna TPE) and compared with
> 5-fold x 3 repeats cross-validation. The best model by mean CV RMSE, **Stacking Ensemble**, achieved a held-out
> R² of **0.902 (95% CI 0.861–0.934)**, RMSE 4,242 (95% CI 3,407–4,963) and MAE 2,410. All results are reported with 95% bootstrap confidence intervals, and predictions are explained
> with SHAP. The most influential features were Smoker, Age, Body Mass Index (BMI), Number of Children and Region (U.S.).

<p align="center"><img src="reports/figures/cv_model_comparison.png" width="80%"></p>

## Contents

1. [Introduction](#1-introduction)
2. [Data](#2-data)
3. [Methods](#3-methods)
4. [Results](#4-results)
5. [Explainability](#5-explainability)
6. [Limitations and ethical considerations](#6-limitations-and-ethical-considerations)
7. [Reproducing this study](#7-reproducing-this-study)
8. [Interactive app](#8-interactive-app)
9. [Citation](#9-citation)
10. [References](#10-references)

## 1. Introduction

Machine-learning models in health-insurance pricing are often reported with a single accuracy number from a single
train/test split, which hides variance, miscalibration and the gap to simple baselines. This repository applies a
more rigorous protocol, following the TRIPOD reporting guideline (Collins et al., 2015) where applicable:

- every model is compared against a **dummy baseline** and a **linear model**;
- hyper-parameters are tuned **inside** the training data only; the test set is used **once**;
- performance is reported as **mean ± SD over repeated cross-validation** and with **bootstrap confidence intervals**;
- differences between models are tested with the **corrected resampled t-test** (Nadeau & Bengio, 2003);
- the deployed model is **calibrated** and is **explained with SHAP**;
- a [model card](docs/MODEL_CARD.md) and a [datasheet](docs/DATASHEET.md) document intended use and data provenance.

## 2. Data

| Property | Value |
|---|---|
| Source | [Medical Cost Personal Dataset (Machine Learning with R)](https://github.com/stedy/Machine-Learning-with-R-datasets) |
| Population | simulated U.S. beneficiaries (based on U.S. Census demographics) |
| Rows / features | 1,337 / 6 (3 numeric, 3 categorical) |
| Target | `charges` — regression of **Estimated Annual Insurance Cost** |
| Missing values | 0.0% of feature cells (imputed inside the CV pipeline) |
| Split | stratified (random) 80% train (n = 1,069) / 20% test (n = 268), seed 42 |

![target distribution](reports/figures/target_distribution.png)

See [`docs/DATASHEET.md`](docs/DATASHEET.md) for collection details and known biases.

## 3. Methods

**Pre-processing.** Median imputation and standardisation for numeric features; most-frequent imputation and
one-hot encoding for categorical features. All steps are fitted inside each CV fold (scikit-learn `Pipeline`) to
avoid information leakage.

**Models.** Dummy baseline, Ridge Regression, Random Forest, XGBoost, LightGBM, CatBoost, Stacking Ensemble. The stacking ensemble combines the tuned base learners with a
ridge meta-learner trained on out-of-fold predictions.

**Hyper-parameter optimisation.** Optuna TPE sampler (Akiba et al., 2019), 30 trials per model,
3-fold CV on the training set, objective = RMSE.

**Model selection.** 5-fold x 3 repeats cross-validation on the training set; the model with
the best mean RMSE is selected and refitted on the full training set.

**Evaluation.**
- Held-out test metrics with 95% percentile bootstrap confidence intervals (1,000 resamples).
- Corrected resampled t-test comparing the selected model with every other model on CV RMSE.
- **Error analysis.** Predicted-vs-actual and residual plots on the held-out test set.
- **Caveats.** Hyper-parameters were tuned on the same training data used for repeated CV, so CV scores are
  mildly optimistic and are used only to rank models; the held-out test set gives the unbiased estimate.
  Percentile bootstrap intervals collapse to a single value when a rate is 0% or 100% on the test set
  (e.g. no false positives); such intervals understate uncertainty. The t-test p-values compare the CV winner on
  the same folds that selected it and are not adjusted for selection or multiple comparisons, so treat them as
  descriptive.

**Explainability.** Model-agnostic SHAP values (Lundberg & Lee, 2017) computed in the original feature space for the
complete deployed pipeline, using a background sample of 50 training rows.

All settings live in [`config.yaml`](config.yaml); the full pipeline is in [`src/train.py`](src/train.py).

## 4. Results

Selected model: **Stacking Ensemble** (highest mean CV RMSE).

### Cross-validation (5-fold x 3 repeats, training set, n=1069)

| Model | RMSE | MAE | MAPE | R² | Fit time (s) |
|---|---|---|---|---|---|
| **Stacking Ensemble** | 4,528 ± 395 | 2,500 ± 139 | 0.313 ± 0.034 | 0.848 ± 0.027 | 7.40 |
| CatBoost | 4,560 ± 392 | 2,563 ± 128 | 0.322 ± 0.033 | 0.846 ± 0.027 | 0.05 |
| XGBoost | 4,561 ± 387 | 2,625 ± 132 | 0.329 ± 0.034 | 0.846 ± 0.026 | 0.12 |
| Random Forest | 4,605 ± 368 | 2,628 ± 119 | 0.348 ± 0.036 | 0.843 ± 0.026 | 0.28 |
| LightGBM | 4,630 ± 387 | 2,644 ± 155 | 0.300 ± 0.031 | 0.841 ± 0.027 | 0.11 |
| Ridge Regression | 6,127 ± 377 | 4,235 ± 273 | 0.426 ± 0.038 | 0.723 ± 0.035 | 0.01 |
| Dummy baseline | 11,697 ± 578 | 8,794 ± 274 | 1.473 ± 0.145 | -0.004 ± 0.004 | 0.01 |

### Held-out test set (n=268), 95% bootstrap CI

| Model | RMSE | MAE | MAPE | R² |
|---|---|---|---|---|
| Stacking Ensemble | 4,242 (3,407–4,963) | 2,410 (2,026–2,837) | 0.312 (0.271–0.358) | 0.902 (0.861–0.934) |
| CatBoost | 4,266 (3,433–5,006) | 2,436 (2,034–2,870) | 0.322 (0.280–0.369) | 0.901 (0.860–0.933) |
| XGBoost | 4,318 (3,496–5,068) | 2,546 (2,141–2,976) | 0.332 (0.288–0.383) | 0.899 (0.859–0.931) |
| Random Forest | 4,354 (3,505–5,095) | 2,531 (2,135–2,960) | 0.344 (0.295–0.397) | 0.897 (0.856–0.929) |
| LightGBM | 4,307 (3,512–5,028) | 2,587 (2,191–3,015) | 0.320 (0.275–0.372) | 0.899 (0.859–0.930) |
| Ridge Regression | 5,965 (5,192–6,729) | 4,186 (3,674–4,682) | 0.415 (0.357–0.478) | 0.806 (0.761–0.838) |
| Dummy baseline | 13,612 (12,059–15,057) | 9,862 (8,711–10,889) | 1.512 (1.274–1.766) | -0.008 (-0.037–-0.000) |
| **Final: Stacking Ensemble** | 4,242 (3,407–4,963) | 2,410 (2,026–2,837) | 0.312 (0.271–0.358) | 0.902 (0.861–0.934) |

### Statistical comparison (corrected resampled t-test on CV RMSE)

| Comparison | t | p-value |
|---|---|---|
| Stacking Ensemble vs Dummy baseline | -20.06 | <0.0001 |
| Stacking Ensemble vs Ridge Regression | -12.62 | <0.0001 |
| Stacking Ensemble vs Random Forest | -2.81 | 0.0138 |
| Stacking Ensemble vs XGBoost | -1.35 | 0.1985 |
| Stacking Ensemble vs LightGBM | -3.28 | 0.0055 |
| Stacking Ensemble vs CatBoost | -1.42 | 0.1762 |


| | |
|---|---|
| ![predicted vs actual](reports/figures/predicted_vs_actual.png) | ![residuals](reports/figures/residuals.png) |

Machine-readable results: [`reports/metrics.json`](reports/metrics.json), [`reports/cv_results.csv`](reports/cv_results.csv),
[`reports/test_metrics.csv`](reports/test_metrics.csv), [`reports/best_params.json`](reports/best_params.json).

## 5. Explainability

| Global importance (mean \|SHAP\|) | SHAP summary (beeswarm) |
|---|---|
| ![SHAP importance](reports/figures/shap_importance.png) | ![SHAP summary](reports/figures/shap_summary.png) |

The five most important features were **Smoker**, **Age**, **Body Mass Index (BMI)**, **Number of Children**, **Region (U.S.)**. SHAP values describe the model's behaviour, not
causal effects. The app shows a per-prediction SHAP waterfall for every input.

## 6. Limitations and ethical considerations

- The dataset is simulated from U.S. census demographics and does not reflect any real insurer's book of business.
- Charges are heavy-tailed; errors are much larger for smokers and high-BMI individuals.
- Sex and region are used as rating factors here; regulators restrict such factors in many markets.
- Results come from a single public dataset with internal validation only; **external validation** on an independent cohort has not been performed.
- This is a research and educational project and must not be used for real financial decisions.

## 7. Reproducing this study

```bash
git clone https://github.com/JOBANPREET20/Medical_Insurance_Cost_Prediction.git && cd Medical_Insurance_Cost_Prediction
python -m venv .venv && source .venv/bin/activate
make install     # pip install -r requirements.txt
make train       # full study: tuning, repeated CV, bootstrap CIs, SHAP (~4 min on 2 CPUs)
make test        # unit, data, model and app tests (pytest)
make app         # streamlit run app.py
```

`python -m src.train --fast --output-dir /tmp/run` runs a quick smoke version (used in CI). Results are
deterministic for a fixed `seed` in `config.yaml`. The study was run with Python 3.10.12,
scikit-learn 1.7.2, XGBoost 3.2.0, LightGBM
4.7.0, CatBoost 1.2.10, Optuna 5.1.0 and
SHAP 0.49.1.

```
Medical_Insurance_Cost_Prediction/
├── app.py                 # Streamlit app (prediction + SHAP, model comparison, dataset, model card)
├── config.yaml            # experiment configuration (features, models, tuning, evaluation)
├── dataset/               # raw public dataset
├── src/
│   ├── data.py            # loading, target mapping, stratified split
│   ├── features.py        # leakage-safe preprocessing pipeline
│   ├── models.py          # model zoo, search spaces, stacking, Platt calibration
│   ├── tuning.py          # Optuna hyper-parameter search
│   ├── evaluation.py      # metrics, repeated CV, bootstrap CIs, corrected t-test, decision curves
│   ├── explain.py         # SHAP in the raw feature space
│   ├── plots.py           # publication-style figures
│   ├── predict.py         # inference API
│   └── train.py           # end-to-end experiment
├── reports/               # generated tables, metrics and figures
├── saved_models/          # final model bundle (joblib)
├── docs/                  # model card, datasheet, references
├── tests/                 # pytest suite
└── .github/workflows/     # continuous integration
```

## 8. Interactive app

`streamlit run app.py` opens an app with five pages: **Prediction** (with a calibrated
estimate and a per-prediction SHAP explanation), **Model Comparison**, **Explainability**,
**Dataset** and **Model Card**.

## 9. Citation

If you use this code, please cite it (see also [`CITATION.cff`](CITATION.cff)) and the original dataset:

```bibtex
@software{gill2026medical,
  author = {Gill, Jobanpreet},
  title = {Medical Insurance Cost Prediction: a reproducible machine-learning study},
  year = {2026},
  url = {https://github.com/JOBANPREET20/Medical_Insurance_Cost_Prediction},
  license = {Apache-2.0}
}

@book{lantz2013machine,
  author = {Lantz, Brett},
  title = {Machine Learning with R},
  publisher = {Packt Publishing},
  year = {2013},
  isbn = {978-1782162148}
}
```

## 10. References

- Akiba, T., Sano, S., Yanase, T., Ohta, T., & Koyama, M. (2019). Optuna: A next-generation hyperparameter optimization framework. *KDD*.
- Chen, T., & Guestrin, C. (2016). XGBoost: A scalable tree boosting system. *KDD*.
- Collins, G. S., Reitsma, J. B., Altman, D. G., & Moons, K. G. M. (2015). Transparent reporting of a multivariable prediction model for individual prognosis or diagnosis (TRIPOD). *BMJ*, 350, g7594.
- Gebru, T., et al. (2021). Datasheets for datasets. *Communications of the ACM*, 64(12).
- Ke, G., et al. (2017). LightGBM: A highly efficient gradient boosting decision tree. *NeurIPS*.
- Lundberg, S. M., & Lee, S.-I. (2017). A unified approach to interpreting model predictions. *NeurIPS*.
- Mitchell, M., et al. (2019). Model cards for model reporting. *FAT\**.
- Nadeau, C., & Bengio, Y. (2003). Inference for the generalization error. *Machine Learning*, 52(3).
- Platt, J. (1999). Probabilistic outputs for support vector machines. *Advances in Large Margin Classifiers*.
- Prokhorenkova, L., et al. (2018). CatBoost: unbiased boosting with categorical features. *NeurIPS*.
- Dataset: see [`docs/references.bib`](docs/references.bib).

## License

Code is released under the [Apache 2.0 License](LICENSE). The dataset is redistributed under its original terms; see the source link above.
