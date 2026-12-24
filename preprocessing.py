"""Preprocessing bersama untuk pelatihan dan aplikasi (sama dengan Tugas 3 dan 4)."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, OrdinalEncoder, StandardScaler

TARGET = "return_requested"
SUSPECT = ["support_contact_count", "survey_satisfaction_score", "customer_rating"]
ORDINAL = {"order_priority": ["low", "normal", "high", "urgent"],
           "package_size": ["small", "medium", "large", "oversized"],
           "order_value_band": ["10-49", "50-99", "100-499", "500-999", "1000+"]}
SKEWED = ["product_weight_kg", "locker_distance_km"]


def clean(frame):
    """Pembersihan data mentah berbasis aturan (tanpa mempelajari statistik)."""
    d = frame.copy()
    for col in d.select_dtypes(include=["object", "string"]).columns.drop("order_id", errors="ignore"):
        s = d[col].astype(object).str.strip().str.lower()
        d[col] = s.where(~s.isin(["?", "-", "tidak diisi", ""]), np.nan)
    d["order_value_band"] = d["order_value_band"].replace({"oct-49": "10-49"})
    d["account_age_over_20"] = (d["account_age_months"] == ">20").astype(int)
    d["account_age_months"] = pd.to_numeric(
        d["account_age_months"].str.replace(" months", "", regex=False).replace({"<1": "0", ">20": "21"}))
    for col in ["product_weight_kg", "promised_delivery_days", "customer_rating", "delivery_attempts"]:
        d[col] = pd.to_numeric(d[col])
    d.loc[~d["customer_rating"].between(1, 5), "customer_rating"] = np.nan
    d.loc[~d["warehouse_processing_hours"].between(0, 100), "warehouse_processing_hours"] = np.nan
    date = pd.to_datetime(d["order_date"], format="%m/%d/%Y")
    d["order_month"] = date.dt.month
    d["order_dayofweek"] = date.dt.dayofweek
    zone = d["origin_zone_code"].str.replace("_", "-", regex=False).str.split("-")
    d["zone_unit"] = zone.str[0]
    d["zone_region"] = zone.str[1]
    d["has_certification"] = d["product_certification"].notna().astype(int)
    return d


DROP = [TARGET, "order_id", "return_reason", "order_date", "origin_zone_code",
        "product_certification", "estimated_monthly_spend_usd"]


class QuantileClipper(TransformerMixin, BaseEstimator):
    def __init__(self, lower=0.01, upper=0.99):
        self.lower, self.upper = lower, upper

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        self.low_ = np.nanquantile(X, self.lower, axis=0)
        self.high_ = np.nanquantile(X, self.upper, axis=0)
        return self

    def transform(self, X):
        return np.clip(np.asarray(X, dtype=float), self.low_, self.high_)


def make_preprocessor(X_ref):
    ordinal = list(ORDINAL)
    numeric = [c for c in X_ref.select_dtypes(include="number").columns if c not in SKEWED]
    nominal = [c for c in X_ref.columns if c not in SKEWED + ordinal + numeric]

    def num_steps():
        return [("impute", SimpleImputer(strategy="median", add_indicator=True)), ("scale", StandardScaler())]

    return ColumnTransformer([
        ("num", Pipeline(num_steps()), numeric),
        ("skew", Pipeline([("clip", QuantileClipper()), ("log", FunctionTransformer(np.log1p))] + num_steps()), SKEWED),
        ("ord", Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                          ("encode", OrdinalEncoder(categories=[ORDINAL[c] for c in ordinal])),
                          ("scale", StandardScaler())]), ordinal),
        ("nom", Pipeline([("impute", SimpleImputer(strategy="constant", fill_value="missing")),
                          ("encode", OneHotEncoder(handle_unknown="ignore"))]), nominal),
    ], sparse_threshold=0)
