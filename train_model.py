import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_score,
)
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier


RANDOM_STATE = 42
PROJECT_ROOT = Path(__file__).parent
DATA_PATH = PROJECT_ROOT / "food_adulteration_data.csv"
MODEL_DIR = PROJECT_ROOT / "models"
MODEL_PATH = MODEL_DIR / "best_adulterant_model.joblib"


def load_data(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found at {path}")
    df = pd.read_csv(path)
    return df


def preprocess_dates(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    if "detection_date" in df.columns:
        parsed = pd.to_datetime(df["detection_date"], errors="coerce", dayfirst=False)
        df["detection_date_ordinal"] = parsed.map(
            lambda d: d.toordinal() if pd.notnull(d) else np.nan
        )
        df = df.drop(columns=["detection_date"])

    return df


def build_pipeline(feature_df: pd.DataFrame) -> Pipeline:
    # Drop purely identifier columns if present
    id_cols = [c for c in feature_df.columns if c.lower().endswith("_id")]
    feature_df = feature_df.drop(columns=id_cols, errors="ignore")

    numeric_features = [
        c
        for c in feature_df.columns
        if pd.api.types.is_numeric_dtype(feature_df[c])
    ]
    categorical_features = [
        c
        for c in feature_df.columns
        if c not in numeric_features
    ]

    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("cat", categorical_transformer, categorical_features),
        ]
    )

    xgb_clf = XGBClassifier(
        objective="multi:softprob",
        eval_metric="mlogloss",
        tree_method="hist",
        random_state=RANDOM_STATE,
        n_estimators=300,
        learning_rate=0.05,
        max_depth=5,
        subsample=0.8,
        colsample_bytree=0.8,
        n_jobs=-1,
    )

    model = Pipeline(
        steps=[
            ("preprocess", preprocessor),
            ("clf", xgb_clf),
        ]
    )
    return model


def tune_hyperparameters(model: Pipeline, X_train, y_train) -> Pipeline:
    param_distributions = {
        "clf__n_estimators": [150, 250, 300, 400, 500],
        "clf__max_depth": [3, 4, 5, 6],
        "clf__learning_rate": [0.03, 0.05, 0.07, 0.1],
        "clf__subsample": [0.7, 0.8, 0.9, 1.0],
        "clf__colsample_bytree": [0.7, 0.8, 0.9, 1.0],
        "clf__min_child_weight": [1, 2, 3, 4],
        "clf__gamma": [0.0, 0.1, 0.2],
    }

    # Ensure we don't ask for more folds than the smallest class size,
    # otherwise StratifiedKFold will raise an error.
    class_counts = pd.Series(y_train).value_counts()
    min_class_count = int(class_counts.min())
    n_splits = max(2, min(5, min_class_count))
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)

    search = RandomizedSearchCV(
        estimator=model,
        param_distributions=param_distributions,
        n_iter=25,
        scoring={
            "precision_macro": "precision_macro",
            "accuracy": "accuracy",
        },
        refit="precision_macro",
        n_jobs=-1,
        cv=cv,
        verbose=1,
        random_state=RANDOM_STATE,
    )

    search.fit(X_train, y_train)

    print("\nBest parameters (optimized for macro precision):")
    print(search.best_params_)
    print(f"\nBest CV macro precision: {search.best_score_:.4f}")

    return search.best_estimator_


def evaluate(model: Pipeline, X_test, y_test, label_name: str = "adulterant") -> None:
    y_pred = model.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    precision_macro = precision_score(y_test, y_pred, average="macro", zero_division=0)

    print("\n=== Test Set Performance ===")
    print(f"Accuracy:          {acc:.4f}")
    print(f"Macro Precision:   {precision_macro:.4f}")

    print("\nClassification report:")
    print(classification_report(y_test, y_pred, zero_division=0))

    print("\nConfusion matrix:")
    print(confusion_matrix(y_test, y_pred))


def main():
    print(f"Loading data from: {DATA_PATH}")
    df = load_data(DATA_PATH)

    target_col = "adulterant"
    if target_col not in df.columns:
        raise KeyError(f"Target column '{target_col}' not found in dataset columns.")

    df = preprocess_dates(df)

    X = df.drop(columns=[target_col])
    y = df[target_col]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    print(f"Train size: {X_train.shape[0]}, Test size: {X_test.shape[0]}")

    base_model = build_pipeline(X_train)
    print("\nTuning hyperparameters (this may take a few minutes)...")
    best_model = tune_hyperparameters(base_model, X_train, y_train)

    print("\nEvaluating on test set...")
    evaluate(best_model, X_test, y_test, label_name=target_col)

    os.makedirs(MODEL_DIR, exist_ok=True)
    joblib.dump(best_model, MODEL_PATH)
    print(f"\nSaved best model to: {MODEL_PATH}")


if __name__ == "__main__":
    main()

