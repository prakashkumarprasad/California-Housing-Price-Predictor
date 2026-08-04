"""
app.py
Streamlit web app for the California Housing Price Predictor.
Run locally with:
    streamlit run app.py

Deploy for free at https://share.streamlit.io by pointing it at this repo.
"""

import os
import sys
import importlib.util

import joblib
import numpy as np
import pandas as pd
import streamlit as st

_pipeline_path = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "src", "pipeline.py"
)
_spec = importlib.util.spec_from_file_location("pipeline", _pipeline_path)
_pipeline_module = importlib.util.module_from_spec(_spec)
sys.modules["pipeline"] = _pipeline_module
_spec.loader.exec_module(_pipeline_module)
FeatureEngineer = _pipeline_module.FeatureEngineer  # noqa: F401

MODEL_FILE = "model/model.pkl"
PIPELINE_FILE = "model/pipeline.pkl"

OCEAN_PROXIMITY_OPTIONS = ["<1H OCEAN", "INLAND", "NEAR OCEAN", "NEAR BAY", "ISLAND"]

st.set_page_config(
    page_title="California Housing Price Predictor",
    page_icon="🏡",
    layout="centered",
)


@st.cache_resource
def load_artifacts():
    model = joblib.load(MODEL_FILE)
    pipeline = joblib.load(PIPELINE_FILE)
    return model, pipeline


def main():
    st.title("🏡 California Housing Price Predictor")
    st.write(
        "Predicts the median house value for a California census block group "
        "using a tuned Random Forest trained on the 1990 census housing dataset."
    )

    try:
        model, pipeline = load_artifacts()
    except FileNotFoundError:
        st.error(
            "Model files not found. Run `python src/train.py` first to "
            "generate `model/model.pkl` and `model/pipeline.pkl`."
        )
        return

    st.subheader("District details")

    col1, col2 = st.columns(2)
    with col1:
        longitude = st.slider("Longitude", -124.5, -114.0, -119.5, 0.1)
        latitude = st.slider("Latitude", 32.5, 42.0, 36.5, 0.1)
        housing_median_age = st.slider("Housing median age (years)", 1, 52, 28)
        total_rooms = st.number_input("Total rooms", min_value=1, value=2500)
    with col2:
        total_bedrooms = st.number_input("Total bedrooms", min_value=1, value=500)
        population = st.number_input("Population", min_value=1, value=1200)
        households = st.number_input("Households", min_value=1, value=450)
        median_income = st.slider(
            "Median income (in tens of thousands, e.g. 5.0 = $50,000)",
            0.5, 15.0, 3.8, 0.1,
        )

    ocean_proximity = st.selectbox("Ocean proximity", OCEAN_PROXIMITY_OPTIONS)

    st.map(pd.DataFrame({"lat": [latitude], "lon": [longitude]}), zoom=5)

    if st.button("Predict median house value", type="primary"):
        input_df = pd.DataFrame([{
            "longitude": longitude,
            "latitude": latitude,
            "housing_median_age": housing_median_age,
            "total_rooms": total_rooms,
            "total_bedrooms": total_bedrooms,
            "population": population,
            "households": households,
            "median_income": median_income,
            "ocean_proximity": ocean_proximity,
        }])

        transformed = pipeline.transform(input_df)
        prediction = model.predict(transformed)[0]

        st.metric("Predicted median house value", f"${prediction:,.0f}")
        st.caption(
            "This model has a test-set RMSE of ~$47,100 — treat this as a "
            "ballpark estimate, not an exact valuation."
        )

    with st.expander("About this model"):
        st.write(
            "- **Algorithm:** Random Forest Regressor, tuned via RandomizedSearchCV\n"
            "- **Training data:** 1990 California census, ~20,600 block groups\n"
            "- **Test RMSE:** ~$47,111\n"
            "- **Engineered features:** rooms-per-household, bedrooms-per-room, "
            "population-per-household\n"
        )


if __name__ == "__main__":
    main()
