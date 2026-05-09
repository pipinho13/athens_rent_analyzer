"""Inference + SHAP for the Streamlit "Fair Price" page.

Loads the trained XGBoost model and SHAP explainer once (cached at module
level) and exposes two helpers:

  predict(features)   -> point estimate of price/m² in €
  explain(features)   -> (prediction €/m², per-feature SHAP contributions
                          on the log scale)

`features` is a dict of the same shape that build_features outputs. The
caller (Streamlit form, or a re-scrape of a pasted URL → extractor) is
responsible for assembling it.
"""
from __future__ import annotations

from functools import lru_cache

import joblib
import numpy as np
import pandas as pd

from config import MODELS_DIR


@lru_cache(maxsize=1)
def _load() -> tuple:
    bundle = joblib.load(MODELS_DIR / "xgboost.joblib")
    explainer = joblib.load(MODELS_DIR / "shap_explainer.joblib")
    return bundle["model"], bundle["feature_names"], explainer, bundle["metrics"]


def _row_from_features(features: dict, feature_names: list[str]) -> pd.DataFrame:
    """Coerce a feature dict into the exact column order the model expects."""
    row = {name: features.get(name, np.nan) for name in feature_names}
    return pd.DataFrame([row], columns=feature_names)


def predict(features: dict) -> float:
    """Predict price per m² in €."""
    model, feature_names, _, _ = _load()
    X = _row_from_features(features, feature_names)
    log_pred = float(model.predict(X)[0])
    return float(np.exp(log_pred))


def explain(features: dict) -> dict:
    """Predict and break the prediction down with SHAP.

    Returns a dict with:
      - prediction_eur_per_m2: float
      - base_value_log: float (model's mean prediction on log scale)
      - contributions: list of (feature, value, shap_log) tuples sorted by
        absolute SHAP magnitude, on the LOG scale (additive there).

    SHAP values are additive on the log scale because that's what we
    trained on; converting to € would break additivity, so we return logs
    and let the UI describe them as % effects (exp(shap) − 1).
    """
    model, feature_names, explainer, metrics = _load()
    X = _row_from_features(features, feature_names)

    log_pred = float(model.predict(X)[0])
    shap_values = explainer.shap_values(X)[0]
    base_value = float(explainer.expected_value)

    contributions = sorted(
        (
            (name, float(X.iloc[0][name]) if not pd.isna(X.iloc[0][name]) else None,
             float(shap_values[i]))
            for i, name in enumerate(feature_names)
        ),
        key=lambda t: abs(t[2]),
        reverse=True,
    )

    return {
        "prediction_eur_per_m2": float(np.exp(log_pred)),
        "base_value_log": base_value,
        "log_prediction": log_pred,
        "contributions": contributions,
        "model_metrics": metrics,
    }


def assess(asking_price_eur: float, area_m2: float, features: dict) -> dict:
    """Compare an asking price to the model and return a verdict.

    Useful for the 'Fair Price' page: takes the asking price and the
    feature dict, returns the predicted price/m², the asking price/m²,
    the % over/under fair, and the SHAP breakdown.
    """
    breakdown = explain(features)
    pred_per_m2 = breakdown["prediction_eur_per_m2"]
    asking_per_m2 = asking_price_eur / area_m2
    delta_pct = (asking_per_m2 - pred_per_m2) / pred_per_m2 * 100

    return {
        "asking_eur_per_m2": asking_per_m2,
        "predicted_eur_per_m2": pred_per_m2,
        "delta_pct": delta_pct,            # +ve = overpriced vs model
        "predicted_total_eur": pred_per_m2 * area_m2,
        "shap": breakdown,
    }
