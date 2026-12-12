# 💰 Medical Insurance Cost Prediction

Estimate yearly medical insurance charges from age, BMI, smoking habits and region. Built with **Streamlit** and **scikit-learn**.

## Features

- Interactive prediction form with sensible default values
- Instant price/cost estimate
- Insights page: model metrics, feature importance, target distribution, correlation heatmap and dataset explorer
- Single scikit-learn `Pipeline` (imputation, scaling, one-hot encoding and model) saved as one pickle file

## Project Structure

```
Medical_Insurance_Cost_Prediction/
│
├── app.py                 # Streamlit web application
├── train_model.py         # Trains the model and saves it to saved_models/
├── requirements.txt       # Python dependencies
├── dataset/
│   └── insurance.csv       # Dataset
├── saved_models/
│   ├── model.pkl          # Trained pipeline
│   └── metrics.json       # Test metrics and feature importance
└── README.md
```

## Setup and Installation

1. **Clone the repository**
   ```
   git clone https://github.com/JOBANPREET20/Medical_Insurance_Cost_Prediction.git
   cd Medical_Insurance_Cost_Prediction
   ```

2. **Create and activate a virtual environment**
   ```
   python -m venv .venv
   .\.venv\Scripts\activate     # Windows
   source .venv/bin/activate    # Linux/Mac
   ```

3. **Install required packages**
   ```
   pip install -r requirements.txt
   ```

4. **(Optional) Retrain the model**
   ```
   python train_model.py
   ```

5. **Run the application**
   ```
   streamlit run app.py
   ```

## Inputs

- Age
- Sex
- Body Mass Index (BMI)
- Number of Children
- Smoker
- Region (U.S.)

## Model

- **Task:** Regression of `charges`
- **Algorithm:** Gradient Boosting Regressor
- **Train/test split:** 80/20 (1070 / 268 rows)
- **Most important features:** Smoker, Body Mass Index (BMI), Age, Number of Children, Region (U.S.)

| Metric | Test score |
|---|---|
| R2 Score | 0.8781 |
| MAE | 2,392 |
| RMSE | 4,350 |

## Dataset

[Medical Cost Personal Dataset (Machine Learning with R)](https://github.com/stedy/Machine-Learning-with-R-datasets) — 1,338 rows, 7 columns.

## Disclaimer

This project is for educational purposes only and must not be used as financial advice.

## Acknowledgements

- Dataset: Medical Cost Personal Dataset (Machine Learning with R)
- Streamlit for the interactive web interface
- Scikit-learn for machine learning models
