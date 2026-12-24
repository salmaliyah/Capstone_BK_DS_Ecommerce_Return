"""Single source of truth for prediction: raw CSV schema -> clean() -> 26 features -> saved pipeline."""
import json
import joblib
import numpy as np
import pandas as pd
from preprocessing import clean

NUMERIC = ["product_weight_kg", "promised_delivery_days", "warehouse_processing_hours", "customer_rating",
           "delivery_attempts", "survey_satisfaction_score", "order_amount_hike_pct",
           "support_contact_count", "locker_distance_km"]
TEXT = ["customer_city", "customer_segment", "account_age_months", "preferred_contact_channel",
        "product_category", "package_size", "product_certification", "order_priority", "order_value_band",
        "order_date", "delivery_status", "shipping_method", "origin_zone_code", "payment_method"]
REQUIRED = TEXT + NUMERIC
bundle = joblib.load("model.joblib")


def read(name):
    with open(name) as f:
        return json.load(f)


def prepare(raw):
    missing = [c for c in REQUIRED if c not in raw.columns]
    if missing:
        raise ValueError("Missing columns: " + ", ".join(missing))
    d = raw[REQUIRED].copy()
    for c in TEXT:
        d[c] = d[c].astype("str").str.strip().replace({"": np.nan, "?": np.nan, "-": np.nan})
    for c in NUMERIC:
        text = d[c].astype("str").str.strip().replace({"": np.nan, "?": np.nan, "-": np.nan, "tidak diisi": np.nan})
        d[c] = pd.to_numeric(text, errors="coerce")
        bad = text.notna() & d[c].isna()
        if bad.any():
            raise ValueError(f"{c}: {bad.sum()} non-numeric value(s)")
    age = d["account_age_months"].str.lower()
    if (age.notna() & age.ne("tidak diisi") & ~age.fillna("").str.match(r"^(<1|>20|\d+( months)?)$")).any():
        raise ValueError("account_age_months must be a number, '<1' or '>20'")
    return clean(d)[bundle["columns"]]


def predict(raw):
    X = prepare(raw)
    proba = bundle["model"].predict_proba(X)[:, 1]
    label = bundle["model"].predict(X)
    return pd.DataFrame({"prediction": np.where(label == 1, "Return", "No Return"),
                         "return_probability": proba}, index=raw.index)


def metrics():
    best = next(r for r in read("stages.json")["results"] if r["skenario"] == "Tuning" and r["model"] == "Voting")
    return {k: best[k] for k in ["Accuracy", "Precision", "Recall", "F1", "CV F1"]}


def importance():
    return read("modeling.json")["importance"]
