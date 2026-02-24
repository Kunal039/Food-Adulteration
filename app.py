import os
from pathlib import Path
from typing import Dict, Any, List

import joblib
from flask import Flask, render_template, request, redirect, url_for, flash
import pandas as pd

from train_model import (
    DATA_PATH,
    MODEL_PATH,
    load_data,
    preprocess_dates,
)


BASE_DIR = Path(__file__).parent

app = Flask(__name__)
app.secret_key = os.environ.get("FLASK_SECRET_KEY", "dev-secret-key")


def load_dataset_options() -> Dict[str, List[str]]:
    """Load unique value options from the dataset for form dropdowns."""
    df = load_data(DATA_PATH)

    options = {}
    for col in [
        "product_name",
        "brand",
        "category",
        "detection_method",
        "severity",
        "health_risk",
        "action_taken",
    ]:
        if col in df.columns:
            values = sorted(df[col].dropna().unique().tolist())
            options[col] = values
        else:
            options[col] = []

    return options


def load_trained_model():
    """Load the trained model from disk."""
    if not MODEL_PATH.exists():
        return None
    return joblib.load(MODEL_PATH)


@app.route("/")
def index():
    model_exists = MODEL_PATH.exists()
    return render_template("index.html", model_exists=model_exists)


@app.route("/train", methods=["GET", "POST"])
def train():
    if request.method == "GET":
        return render_template("train.html")

    # POST: trigger training by running train_model.main in a subprocess-like way
    from train_model import main as train_main

    try:
        train_main()
        flash("Model training completed successfully.", "success")
    except Exception as exc:
        flash(f"Error during training: {exc}", "danger")

    return redirect(url_for("index"))


@app.route("/predict", methods=["GET", "POST"])
def predict():
    model = load_trained_model()
    if model is None:
        flash(
            "No trained model found. Please train the model first from the 'Train Model' page.",
            "warning",
        )
        return redirect(url_for("train"))

    options = load_dataset_options()

    if request.method == "GET":
        return render_template("predict.html", options=options, result=None)

    # POST: make a prediction from form input
    form_data: Dict[str, Any] = {
        "adulteration_id": 0,  # placeholder, dropped by the pipeline
        "product_name": request.form.get("product_name") or None,
        "brand": request.form.get("brand") or None,
        "category": request.form.get("category") or None,
        "detection_date": request.form.get("detection_date") or None,
        "detection_method": request.form.get("detection_method") or None,
        "severity": request.form.get("severity") or None,
        "health_risk": request.form.get("health_risk") or None,
        "action_taken": request.form.get("action_taken") or None,
    }

    input_df = pd.DataFrame([form_data])
    input_df = preprocess_dates(input_df)

    try:
        predicted_label = model.predict(input_df)[0]
        proba = None
        try:
            proba_raw = model.predict_proba(input_df)[0]
            classes = model.classes_
            proba = sorted(
                [
                    {"label": label, "probability": float(p)}
                    for label, p in zip(classes, proba_raw)
                ],
                key=lambda x: x["probability"],
                reverse=True,
            )
        except Exception:
            proba = None

        result = {
            "predicted_adulterant": predicted_label,
            "proba": proba,
        }

        return render_template("predict.html", options=options, result=result)
    except Exception as exc:
        flash(f"Error during prediction: {exc}", "danger")
        return render_template("predict.html", options=options, result=None)


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=True)

