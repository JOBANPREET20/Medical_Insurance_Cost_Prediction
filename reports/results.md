# Results — Medical Insurance Cost Prediction

Selected model: **Stacking Ensemble** (highest mean CV RMSE).

## Cross-validation (5-fold x 3 repeats, training set, n=1069)

| Model | RMSE | MAE | MAPE | R² | Fit time (s) |
|---|---|---|---|---|---|
| **Stacking Ensemble** | 4,528 ± 395 | 2,500 ± 139 | 0.313 ± 0.034 | 0.848 ± 0.027 | 7.40 |
| CatBoost | 4,560 ± 392 | 2,563 ± 128 | 0.322 ± 0.033 | 0.846 ± 0.027 | 0.05 |
| XGBoost | 4,561 ± 387 | 2,625 ± 132 | 0.329 ± 0.034 | 0.846 ± 0.026 | 0.12 |
| Random Forest | 4,605 ± 368 | 2,628 ± 119 | 0.348 ± 0.036 | 0.843 ± 0.026 | 0.28 |
| LightGBM | 4,630 ± 387 | 2,644 ± 155 | 0.300 ± 0.031 | 0.841 ± 0.027 | 0.11 |
| Ridge Regression | 6,127 ± 377 | 4,235 ± 273 | 0.426 ± 0.038 | 0.723 ± 0.035 | 0.01 |
| Dummy baseline | 11,697 ± 578 | 8,794 ± 274 | 1.473 ± 0.145 | -0.004 ± 0.004 | 0.01 |

## Held-out test set (n=268), 95% bootstrap CI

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

## Statistical comparison (corrected resampled t-test on CV RMSE)

| Comparison | t | p-value |
|---|---|---|
| Stacking Ensemble vs Dummy baseline | -20.06 | <0.0001 |
| Stacking Ensemble vs Ridge Regression | -12.62 | <0.0001 |
| Stacking Ensemble vs Random Forest | -2.81 | 0.0138 |
| Stacking Ensemble vs XGBoost | -1.35 | 0.1985 |
| Stacking Ensemble vs LightGBM | -3.28 | 0.0055 |
| Stacking Ensemble vs CatBoost | -1.42 | 0.1762 |
