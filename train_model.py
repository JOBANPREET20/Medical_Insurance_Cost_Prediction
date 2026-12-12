"""Train the Medical Insurance Cost Prediction model and save it to saved_models/."""
import json
import os
import pickle

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "dataset", "insurance.csv")
MODEL_DIR = os.path.join(BASE_DIR, "saved_models")

TARGET = "charges"
NUMERIC_FEATURES = [
    "age",
    "bmi",
    "children"
]
CATEGORICAL_FEATURES = [
    "sex",
    "smoker",
    "region"
]


def load_data():
    df = pd.read_csv(DATA_PATH)
    return df.dropna(subset=[TARGET])


def build_pipeline():
    transformers = [
        (
            "num",
            Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]),
            NUMERIC_FEATURES,
        )
    ]
    if CATEGORICAL_FEATURES:
        transformers.append(
            (
                "cat",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                CATEGORICAL_FEATURES,
            )
        )
    return Pipeline(
        [
            ("preprocessor", ColumnTransformer(transformers)),
            ("model", GradientBoostingRegressor(n_estimators=300, max_depth=3, learning_rate=0.05, random_state=42)),
        ]
    )


def evaluate(pipeline, X_test, y_test):
    y_pred = pipeline.predict(X_test)
    return {
        "R2 Score": round(r2_score(y_test, y_pred), 4),
        "MAE": round(mean_absolute_error(y_test, y_pred), 2),
        "RMSE": round(mean_squared_error(y_test, y_pred) ** 0.5, 2),
    }


def main():
    print("Loading dataset...")
    df = load_data()
    X = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    y = df[TARGET]
    print(f"Dataset shape: {df.shape}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    print("Training model...")
    pipeline = build_pipeline()
    pipeline.fit(X_train, y_train)

    metrics = evaluate(pipeline, X_test, y_test)
    for name, value in metrics.items():
        print(f"{name}: {value:.4f}")

    print("Computing feature importance...")
    importance = permutation_importance(
        pipeline, X_test, y_test, n_repeats=5, random_state=42, scoring="r2"
    )
    feature_importance = dict(
        sorted(
            zip(X.columns, importance.importances_mean.round(5).tolist()),
            key=lambda item: item[1],
            reverse=True,
        )
    )

    os.makedirs(MODEL_DIR, exist_ok=True)
    with open(os.path.join(MODEL_DIR, "model.pkl"), "wb") as f:
        pickle.dump(pipeline, f)
    with open(os.path.join(MODEL_DIR, "metrics.json"), "w") as f:
        json.dump(
            {
                "metrics": metrics,
                "feature_importance": feature_importance,
                "train_size": len(X_train),
                "test_size": len(X_test),
            },
            f,
            indent=2,
        )
    print("Model saved to saved_models/model.pkl")


if __name__ == "__main__":
    main()
