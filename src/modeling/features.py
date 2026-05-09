"""Build the modeling dataset by joining parsed + extracted + geo.

The model predicts log(price_eur / area_m2). Log-transform tames the
heavy right tail of price-per-m² (luxury listings are 3–5× the median),
which otherwise dominates the loss and warps SHAP attributions.

Public API:
    load_dataset()              -> pandas DataFrame, raw joined rows
    build_features(df)          -> (X, y, feature_names) ready for sklearn

The split is deliberate: load_dataset is reusable from the EDA notebook
and the Streamlit app, while build_features is what the trainer wants.
"""
from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.storage import db


NUMERIC_FEATURES: list[str] = [
    "area_m2",
    "rooms",
    "floor",
    "construction_year",
    "renovation_year",
    "bedrooms",
    "bathrooms",
    "lat",
    "lon",
]
BOOLEAN_FEATURES: list[str] = [
    "has_parking",
    "has_elevator",
    "has_storage",
    "is_furnished",
]
CATEGORICAL_FEATURES: list[str] = [
    "neighborhood",
    "heating_type",
    "energy_class",
    "source",
]


@dataclass
class Dataset:
    df: pd.DataFrame                        # joined raw rows
    X: pd.DataFrame                         # model input
    y: pd.Series                            # log(price/m²)
    feature_names: list[str]


def load_dataset() -> pd.DataFrame:
    """Join parsed + extracted + geo into one DataFrame.

    Filters to listings with both price_eur and area_m2 (you can't compute
    price/m² without both). Listings missing extracted features are kept
    — XGBoost handles NaNs natively, and we want to maximize sample size.
    """
    sql = """
        SELECT
            p.source, p.listing_id, p.url,
            p.title, p.description, p.attributes_json,
            p.price_eur, p.area_m2, p.rooms,
            p.address_text, p.neighborhood,
            e.floor, e.construction_year, e.renovation_year,
            e.heating_type, e.has_parking, e.has_elevator,
            e.has_storage, e.is_furnished, e.energy_class,
            e.bedrooms, e.bathrooms,
            g.lat, g.lon,
            p.parsed_at
        FROM listings_parsed p
   LEFT JOIN listings_extracted e
          ON e.source = p.source AND e.listing_id = p.listing_id
   LEFT JOIN listings_geo g
          ON g.source = p.source AND g.listing_id = p.listing_id
       WHERE p.price_eur IS NOT NULL
         AND p.area_m2 IS NOT NULL
         AND p.area_m2 > 5
         AND p.price_eur > 50
    """
    with db.connect() as conn:
        df = pd.read_sql_query(sql, conn)

    # price/m² target — clip absurd values that are almost certainly bad data
    df["price_per_m2"] = df["price_eur"] / df["area_m2"]
    df = df[df["price_per_m2"].between(2, 100)].reset_index(drop=True)

    # SQLite gives us 0/1 ints for booleans; let pandas treat them as such.
    for col in BOOLEAN_FEATURES:
        if col in df.columns:
            df[col] = df[col].astype("Int64")

    return df


def build_features(df: pd.DataFrame) -> Dataset:
    """Turn the joined frame into model inputs.

    XGBoost can swallow NaNs and one-hot-encoded categoricals, so we keep
    preprocessing minimal: cast booleans, one-hot the small set of
    categoricals, and pass numerics through. Linear regression in train.py
    runs through a sklearn ColumnTransformer that imputes + scales — we
    don't bake that pipeline into X here.
    """
    parts: list[pd.DataFrame] = []

    parts.append(df[NUMERIC_FEATURES].astype("float64"))

    bools = df[BOOLEAN_FEATURES].astype("float64")  # NaN preserved
    parts.append(bools)

    cats = df[CATEGORICAL_FEATURES].fillna("__missing__")
    parts.append(pd.get_dummies(cats, drop_first=False, dtype="float64"))

    X = pd.concat(parts, axis=1)
    y = np.log(df["price_per_m2"])

    return Dataset(df=df, X=X, y=y, feature_names=X.columns.tolist())
