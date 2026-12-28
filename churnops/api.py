"""REST API: /health, /model-info, /predict (one customer) and /predict-batch."""
import os

import pandas as pd
from flask import Flask, jsonify, request

from .data import CATEGORICAL, FEATURES, NUMERIC
from .modeling import load

app = Flask(__name__)
_bundle = None
ALLOWED = {"contract": {"month-to-month", "one-year", "two-year"},
           "internet_service": {"fiber", "dsl", "none"},
           "payment_method": {"electronic-check", "card", "bank-transfer", "mailed-check"},
           "paperless_billing": {"yes", "no"}, "has_partner": {"yes", "no"}}


def bundle():
    global _bundle
    if _bundle is None:
        _bundle = load(os.environ.get("MODEL_PATH", "model.joblib"))
    return _bundle


def validate(record):
    if not isinstance(record, dict):
        raise ValueError("each customer must be a JSON object")
    missing = [f for f in FEATURES if f not in record]
    if missing:
        raise ValueError(f"missing fields: {missing}")
    for f in NUMERIC:
        if isinstance(record[f], bool) or not isinstance(record[f], (int, float)) or record[f] < 0:
            raise ValueError(f"{f} must be a non-negative number")
    for f in CATEGORICAL:
        if record[f] not in ALLOWED[f]:
            raise ValueError(f"{f} must be one of {sorted(ALLOWED[f])}")
    return {f: record[f] for f in FEATURES}


def score(records):
    b = bundle()
    df = pd.DataFrame(records, columns=FEATURES)
    p = b["model"].predict_proba(df)[:, 1]
    return [{"churn_probability": round(float(x), 4), "flag_for_retention": bool(x >= b["threshold"])}
            for x in p]


@app.get("/health")
def health():
    return jsonify(status="ok")


@app.get("/model-info")
def model_info():
    b = bundle()
    return jsonify(threshold=b["threshold"], metrics=b["metrics"], features=b["features"])


@app.post("/predict")
def predict():
    try:
        rec = validate(request.get_json(silent=True))
    except ValueError as e:
        return jsonify(error=str(e)), 400
    return jsonify(score([rec])[0])


@app.post("/predict-batch")
def predict_batch():
    body = request.get_json(silent=True)
    if not isinstance(body, dict) or not isinstance(body.get("customers"), list) or not body["customers"]:
        return jsonify(error="body must be {'customers': [ ... ]} with at least one customer"), 400
    if len(body["customers"]) > 1000:
        return jsonify(error="at most 1000 customers per request"), 400
    try:
        recs = [validate(r) for r in body["customers"]]
    except ValueError as e:
        return jsonify(error=str(e)), 400
    return jsonify(predictions=score(recs))
