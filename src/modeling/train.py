"""Train price-per-m² models.

Two models, in order:
  1. LinearRegression baseline. Imputes numerics with the median, scales,
     fits on the same X used by XGBoost. The point isn't to compete with
     XGBoost — it's to give us a sanity-check floor that catches data
     leaks or schema bugs (a tree shouldn't beat a line by 10×).
  2. XGBRegressor with early stopping on a held-out fold. This is the
     model the dashboard uses.

Target is log(price_per_m²). At inference we exponentiate. Metrics are
reported on the original (€/m²) scale for readability.

Outputs (in models/):
  - linear_regression.joblib   {pipeline, feature_names, metrics}
  - xgboost.joblib             {model, feature_names, metrics}
  - shap_explainer.joblib      pre-built TreeExplainer for fast inference
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import joblib
import numpy as np
import shap
import xgboost as xgb
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from config import MODELS_DIR
from src.modeling.features import build_features, load_dataset
from src.utils.logging import get_logger


log = get_logger("modeling.train")


@dataclass
class Metrics:
    n_train: int
    n_test: int
    mae_eur_per_m2: float       # on original scale
    r2_log: float               # on log scale (what we trained on)
    r2_eur_per_m2: float        # on original scale

    def pretty(self) -> str:
        return (
            f"n_train={self.n_train}  n_test={self.n_test}  "
            f"MAE={self.mae_eur_per_m2:.2f} €/m²  "
            f"R²(log)={self.r2_log:.3f}  R²(€/m²)={self.r2_eur_per_m2:.3f}"
        )


def _evaluate(y_log_true, y_log_pred) -> dict[str, float]:
    """Score on both log and original scales."""
    y_true = np.exp(y_log_true)
    y_pred = np.exp(y_log_pred)
    return {
        "mae_eur_per_m2": float(mean_absolute_error(y_true, y_pred)),
        "r2_log": float(r2_score(y_log_true, y_log_pred)),
        "r2_eur_per_m2": float(r2_score(y_true, y_pred)),
    }


def train(*, test_size: float = 0.2, random_state: int = 42) -> dict:
    """Train both models, persist artifacts, return a metrics summary."""
    df = load_dataset()
    if len(df) < 50:
        raise RuntimeError(
            f"Only {len(df)} usable rows — scrape more before training."
        )

    ds = build_features(df)
    X_train, X_test, y_train, y_test = train_test_split(
        ds.X, ds.y, test_size=test_size, random_state=random_state,
    )
    log.info("Dataset: %d total, %d train, %d test, %d features",
             len(ds.X), len(X_train), len(X_test), ds.X.shape[1])

    lin_metrics = _train_linear(X_train, X_test, y_train, y_test, ds.feature_names)
    xgb_metrics = _train_xgb(X_train, X_test, y_train, y_test, ds.feature_names)

    summary = {"linear": asdict(lin_metrics), "xgboost": asdict(xgb_metrics)}
    (MODELS_DIR / "metrics.json").write_text(json.dumps(summary, indent=2))
    log.info("Saved metrics summary → %s", MODELS_DIR / "metrics.json")
    return summary


def _train_linear(X_train, X_test, y_train, y_test, feature_names) -> Metrics:
    # Ridge over plain OLS: with ~85 features and ~130 rows, vanilla
    # LinearRegression overfits to the point of producing predictions
    # that overflow when exponentiated. L2 keeps the baseline sensible.
    pipe = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler(with_mean=False)),
        ("ridge", Ridge(alpha=1.0)),
    ])
    pipe.fit(X_train, y_train)
    metrics = _evaluate(y_test, pipe.predict(X_test))
    m = Metrics(
        n_train=len(X_train), n_test=len(X_test),
        mae_eur_per_m2=metrics["mae_eur_per_m2"],
        r2_log=metrics["r2_log"],
        r2_eur_per_m2=metrics["r2_eur_per_m2"],
    )
    log.info("LinearRegression: %s", m.pretty())
    joblib.dump(
        {"pipeline": pipe, "feature_names": feature_names, "metrics": asdict(m)},
        MODELS_DIR / "linear_regression.joblib",
    )
    return m


def _train_xgb(X_train, X_test, y_train, y_test, feature_names) -> Metrics:
    model = xgb.XGBRegressor(
        n_estimators=600,
        learning_rate=0.05,
        max_depth=6,
        min_child_weight=3,
        subsample=0.9,
        colsample_bytree=0.8,
        reg_lambda=1.0,
        random_state=42,
        early_stopping_rounds=30,
        eval_metric="mae",
        n_jobs=-1,
    )
    model.fit(X_train, y_train, eval_set=[(X_test, y_test)], verbose=False)
    metrics = _evaluate(y_test, model.predict(X_test))
    m = Metrics(
        n_train=len(X_train), n_test=len(X_test),
        mae_eur_per_m2=metrics["mae_eur_per_m2"],
        r2_log=metrics["r2_log"],
        r2_eur_per_m2=metrics["r2_eur_per_m2"],
    )
    log.info("XGBoost: %s (best_iter=%d)", m.pretty(), model.best_iteration)
    joblib.dump(
        {"model": model, "feature_names": feature_names, "metrics": asdict(m)},
        MODELS_DIR / "xgboost.joblib",
    )

    # Pre-build the SHAP explainer so the dashboard doesn't pay this cost
    # on every prediction. TreeExplainer is fast at inference time.
    explainer = shap.TreeExplainer(model)
    joblib.dump(explainer, MODELS_DIR / "shap_explainer.joblib")
    log.info("Saved SHAP explainer → %s", MODELS_DIR / "shap_explainer.joblib")
    return m
