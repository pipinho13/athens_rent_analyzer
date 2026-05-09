"""Streamlit dashboard for the Athens Rent Analyzer.

Two pages, picked from a sidebar:
  - EDA: distributions, neighborhood comparison, map of price/m².
  - Fair Price: enter listing features, see the XGBoost prediction vs
    your asking price plus the SHAP breakdown of why.

Run:
    streamlit run app/streamlit_app.py

Notes:
  - load_dataset and the trained model are wrapped in @st.cache_data /
    @st.cache_resource so reruns inside one session are instant.
  - We deliberately do NOT re-scrape from the URL field — that's a future
    enhancement. For now, Fair Price is a feature form.
"""
from __future__ import annotations

import sys
from pathlib import Path

# Make the project root importable when run via `streamlit run`.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from config import MODELS_DIR
from src.modeling.features import load_dataset
from src.modeling.predict import assess


st.set_page_config(page_title="Athens Rent Analyzer", layout="wide")


@st.cache_data(show_spinner="Loading listings…")
def cached_dataset() -> pd.DataFrame:
    return load_dataset()


def page_eda(df: pd.DataFrame) -> None:
    st.title("Athens rentals — EDA")
    st.caption(
        f"{len(df):,} listings, "
        f"{df['source'].nunique()} source(s), "
        f"price/m² range {df['price_per_m2'].min():.1f}–"
        f"{df['price_per_m2'].max():.1f} €/m²"
    )

    # ---- top-level numbers ---------------------------------------------
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Listings", f"{len(df):,}")
    c2.metric("Median price/m²", f"{df['price_per_m2'].median():.1f} €")
    c3.metric("Median price",   f"{df['price_eur'].median():.0f} €")
    c4.metric("Median area",    f"{df['area_m2'].median():.0f} m²")

    # ---- distributions --------------------------------------------------
    left, right = st.columns(2)
    with left:
        st.subheader("Price per m² (€)")
        fig = px.histogram(df, x="price_per_m2", nbins=40)
        fig.update_layout(bargap=0.02, height=350)
        st.plotly_chart(fig, use_container_width=True)
    with right:
        st.subheader("Area (m²)")
        fig = px.histogram(df, x="area_m2", nbins=40)
        fig.update_layout(bargap=0.02, height=350)
        st.plotly_chart(fig, use_container_width=True)

    # ---- neighborhoods --------------------------------------------------
    st.subheader("Median price/m² by neighborhood")
    by_n = (
        df.dropna(subset=["neighborhood"])
          .groupby("neighborhood")
          .agg(median_eur_per_m2=("price_per_m2", "median"),
               n_listings=("listing_id", "count"))
          .query("n_listings >= 3")
          .sort_values("median_eur_per_m2", ascending=False)
          .reset_index()
    )
    if by_n.empty:
        st.info("Not enough data per neighborhood yet.")
    else:
        fig = px.bar(
            by_n.head(25),
            x="median_eur_per_m2", y="neighborhood",
            orientation="h",
            hover_data=["n_listings"],
        )
        fig.update_layout(height=600, yaxis={"categoryorder": "total ascending"})
        st.plotly_chart(fig, use_container_width=True)

    # ---- map ------------------------------------------------------------
    st.subheader("Map (geocoded listings)")
    geo = df.dropna(subset=["lat", "lon"])
    if geo.empty:
        st.info("No geocoded listings yet — run `scripts/run_geocoding.py`.")
    else:
        fig = px.scatter_mapbox(
            geo,
            lat="lat", lon="lon",
            color="price_per_m2",
            color_continuous_scale="Viridis",
            range_color=(geo["price_per_m2"].quantile(0.05),
                         geo["price_per_m2"].quantile(0.95)),
            size_max=10,
            zoom=11,
            hover_data=["price_eur", "area_m2", "neighborhood"],
            mapbox_style="open-street-map",
            height=600,
        )
        st.plotly_chart(fig, use_container_width=True)


def page_fair_price(df: pd.DataFrame) -> None:
    st.title("Fair-price checker")
    st.caption(
        "Enter listing features. The model returns its predicted price/m² "
        "and a SHAP breakdown of the drivers."
    )

    if not (MODELS_DIR / "xgboost.joblib").exists():
        st.warning(
            "No trained model found. Run `python -m scripts.train_model` "
            "after you have ~50+ listings in the DB."
        )
        return

    # Use the dataset to pick sensible defaults / option lists
    neighborhoods = sorted(df["neighborhood"].dropna().unique().tolist())
    heating_opts = ["central", "autonomous", "ac", "gas", "oil", "none", "other"]
    energy_opts = ["A+", "A", "B+", "B", "C", "D", "E", "F", "G"]

    with st.form("fair_price"):
        c1, c2, c3 = st.columns(3)
        asking_price = c1.number_input("Asking price (€)", min_value=100, value=800, step=50)
        area = c2.number_input("Area (m²)", min_value=10, value=70)
        rooms = c3.number_input("Rooms", min_value=1, value=2)

        c1, c2, c3 = st.columns(3)
        floor = c1.number_input("Floor (0=ground, -1=basement)", value=2)
        bedrooms = c2.number_input("Bedrooms", min_value=0, value=2)
        bathrooms = c3.number_input("Bathrooms", min_value=0, value=1)

        c1, c2, c3 = st.columns(3)
        construction_year = c1.number_input("Construction year", min_value=1900, max_value=2030, value=1990)
        renovation_year = c2.number_input("Renovation year (0 = none)", min_value=0, max_value=2030, value=0)
        neighborhood = c3.selectbox("Neighborhood", neighborhoods or ["__missing__"])

        c1, c2, c3 = st.columns(3)
        heating = c1.selectbox("Heating", heating_opts, index=1)
        energy = c2.selectbox("Energy class", energy_opts, index=4)
        source = c3.selectbox("Source", sorted(df["source"].unique().tolist()))

        c1, c2, c3, c4 = st.columns(4)
        has_parking = c1.checkbox("Parking")
        has_elevator = c2.checkbox("Elevator", value=True)
        has_storage = c3.checkbox("Storage")
        is_furnished = c4.checkbox("Furnished")

        submitted = st.form_submit_button("Check fair price")

    if not submitted:
        return

    features = _build_feature_dict(
        df=df,
        area=area, rooms=rooms, floor=floor, bedrooms=bedrooms, bathrooms=bathrooms,
        construction_year=construction_year,
        renovation_year=(renovation_year or None),
        neighborhood=neighborhood, heating=heating, energy=energy, source=source,
        has_parking=has_parking, has_elevator=has_elevator,
        has_storage=has_storage, is_furnished=is_furnished,
    )

    result = assess(asking_price, area, features)
    _render_result(result, asking_price, area)


def _build_feature_dict(*, df: pd.DataFrame, **inputs) -> dict:
    """Build the feature dict the model expects, including one-hot columns.

    The trained model's `feature_names` list is the source of truth; we
    set every column it knows about, defaulting to 0/NaN.
    """
    import joblib
    bundle = joblib.load(MODELS_DIR / "xgboost.joblib")
    feature_names: list[str] = bundle["feature_names"]
    features: dict = {name: 0.0 for name in feature_names}

    # Numerics
    numeric_map = {
        "area_m2": float(inputs["area"]),
        "rooms": float(inputs["rooms"]),
        "floor": float(inputs["floor"]),
        "construction_year": float(inputs["construction_year"]),
        "bedrooms": float(inputs["bedrooms"]),
        "bathrooms": float(inputs["bathrooms"]),
    }
    if inputs.get("renovation_year"):
        numeric_map["renovation_year"] = float(inputs["renovation_year"])
    else:
        numeric_map["renovation_year"] = np.nan

    # Median lat/lon for the chosen neighborhood as a sensible default
    geo = df[df["neighborhood"] == inputs["neighborhood"]].dropna(subset=["lat", "lon"])
    if not geo.empty:
        numeric_map["lat"] = float(geo["lat"].median())
        numeric_map["lon"] = float(geo["lon"].median())
    else:
        numeric_map["lat"] = np.nan
        numeric_map["lon"] = np.nan

    for k, v in numeric_map.items():
        if k in features:
            features[k] = v

    # Booleans
    bool_map = {
        "has_parking": int(inputs["has_parking"]),
        "has_elevator": int(inputs["has_elevator"]),
        "has_storage": int(inputs["has_storage"]),
        "is_furnished": int(inputs["is_furnished"]),
    }
    for k, v in bool_map.items():
        if k in features:
            features[k] = v

    # One-hot categoricals
    for prefix, value in [
        ("neighborhood", inputs["neighborhood"]),
        ("heating_type", inputs["heating"]),
        ("energy_class", inputs["energy"]),
        ("source", inputs["source"]),
    ]:
        col = f"{prefix}_{value}"
        if col in features:
            features[col] = 1.0

    return features


def _render_result(result: dict, asking_price: float, area: float) -> None:
    pred = result["predicted_eur_per_m2"]
    asking = result["asking_eur_per_m2"]
    delta_pct = result["delta_pct"]
    predicted_total = result["predicted_total_eur"]

    c1, c2, c3 = st.columns(3)
    c1.metric("Asking", f"{asking:.1f} €/m²", f"{asking_price:.0f} €")
    c2.metric("Predicted", f"{pred:.1f} €/m²", f"{predicted_total:.0f} €")
    c3.metric(
        "vs model",
        f"{delta_pct:+.1f}%",
        delta_color="inverse",  # over-asking = red, under-asking = green for the renter
    )

    if delta_pct > 10:
        st.warning(f"Asking price is **{delta_pct:.0f}% above** the model's estimate.")
    elif delta_pct < -10:
        st.success(f"Asking price is **{abs(delta_pct):.0f}% below** the model's estimate.")
    else:
        st.info("Within ±10% of the model's estimate — looks fair.")

    # ---- SHAP breakdown -------------------------------------------------
    st.subheader("Why?")
    contribs = result["shap"]["contributions"][:12]
    rows = []
    for name, val, shap_log in contribs:
        # exp(shap) - 1 ≈ the % effect on €/m² from this feature
        pct_effect = (np.exp(shap_log) - 1) * 100
        rows.append({
            "feature": name,
            "input value": val,
            "effect on price/m²": f"{pct_effect:+.1f}%",
            "shap (log)": shap_log,
        })
    shap_df = pd.DataFrame(rows)
    fig = px.bar(
        shap_df.iloc[::-1],
        x="shap (log)", y="feature",
        orientation="h",
        color="shap (log)",
        color_continuous_scale="RdBu_r",
        hover_data=["input value", "effect on price/m²"],
    )
    fig.update_layout(height=500, showlegend=False)
    st.plotly_chart(fig, use_container_width=True)

    metrics = result["shap"]["model_metrics"]
    st.caption(
        f"Model MAE on test set: **{metrics['mae_eur_per_m2']:.2f} €/m²**, "
        f"R² (€/m²): **{metrics['r2_eur_per_m2']:.3f}**. "
        "Treat the prediction as a noisy estimate, not ground truth."
    )


def main() -> None:
    df = cached_dataset()
    if df.empty:
        st.title("Athens Rent Analyzer")
        st.warning(
            "No listings in the database yet. Run "
            "`python -m scripts.run_scraper --source spitogatos --pages 5` "
            "first."
        )
        return

    page = st.sidebar.radio("Page", ["EDA", "Fair-price checker"])
    if page == "EDA":
        page_eda(df)
    else:
        page_fair_price(df)


if __name__ == "__main__":
    main()
