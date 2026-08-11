import streamlit as st
import pandas as pd
import joblib


# ---------------------------------------------------------
# PAGE CONFIGURATION
# ---------------------------------------------------------

st.set_page_config(
    page_title="Traffic Congestion Predictor",
    page_icon="🚦",
    layout="wide"
)


# ---------------------------------------------------------
# LOAD FINAL MODEL
# ---------------------------------------------------------

@st.cache_resource
def load_model():
    return joblib.load("final_pipeline.joblib")


model = load_model()


# ---------------------------------------------------------
# PAGE TITLE
# ---------------------------------------------------------

st.title("🚦 Traffic Congestion Predictor")

st.write(
    "Predict traffic congestion level using the final "
    "XGBoost model trained with 25 strict leakage-free features."
)

st.info(
    "Model methodology: XGBoost + 25 strict leakage-free "
    "features + temporal validation."
)


# ---------------------------------------------------------
# USER INPUTS
# ---------------------------------------------------------

st.header("Traffic & Context Information")

col1, col2, col3 = st.columns(3)


with col1:

    route = st.selectbox(
        "Route",
        [
            "Ikeja-Airport Road",
            "Third Mainland Bridge",
            "Mile 2-Apapa"
        ]
    )

    day_of_week = st.selectbox(
        "Day of Week",
        [
            "Monday",
            "Tuesday",
            "Wednesday",
            "Thursday",
            "Friday",
            "Saturday",
            "Sunday"
        ]
    )

    hour = st.slider(
        "Hour of Day",
        min_value=0,
        max_value=23,
        value=8
    )

    is_weekend = st.selectbox(
        "Is Weekend?",
        [0, 1]
    )

    is_public_holiday = st.selectbox(
        "Is Public Holiday?",
        [0, 1]
    )

    is_school_day = st.selectbox(
        "Is School Day?",
        [0, 1]
    )

    lanes = st.number_input(
        "Number of Lanes",
        min_value=1.0,
        value=4.0
    )

    length_km = st.number_input(
        "Route Length (km)",
        min_value=0.1,
        value=10.0
    )


with col2:

    has_toll = st.selectbox(
        "Has Toll?",
        [0, 1]
    )

    rain_intensity = st.number_input(
        "Rain Intensity",
        min_value=0.0,
        value=0.0
    )

    visibility_km = st.number_input(
        "Visibility (km)",
        min_value=0.1,
        value=10.0
    )

    has_accident = st.selectbox(
        "Has Accident?",
        [0, 1]
    )

    has_roadwork = st.selectbox(
        "Has Roadwork?",
        [0, 1]
    )

    has_police_checkpoint = st.selectbox(
        "Police Checkpoint?",
        [0, 1]
    )

    has_event_nearby = st.selectbox(
        "Event Nearby?",
        [0, 1]
    )

    fuel_scarcity = st.selectbox(
        "Fuel Scarcity?",
        [0, 1]
    )


with col3:

    is_market_day_route = st.selectbox(
        "Market Day Route?",
        [0, 1]
    )

    year = st.number_input(
        "Year",
        min_value=2020,
        max_value=2035,
        value=2025
    )

    month = st.number_input(
        "Month",
        min_value=1,
        max_value=12,
        value=9
    )

    day = st.number_input(
        "Day",
        min_value=1,
        max_value=31,
        value=15
    )

    day_of_year = st.number_input(
        "Day of Year",
        min_value=1,
        max_value=366,
        value=250
    )

    week = st.number_input(
        "Week of Year",
        min_value=1,
        max_value=53,
        value=36
    )

    rush_hour = st.selectbox(
        "Rush Hour?",
        [0, 1]
    )


# ---------------------------------------------------------
# CYCLICAL TIME FEATURES
# ---------------------------------------------------------

import numpy as np

hour_sin = np.sin(2 * np.pi * hour / 24)
hour_cos = np.cos(2 * np.pi * hour / 24)


# ---------------------------------------------------------
# PREDICTION
# ---------------------------------------------------------

if st.button("🚦 Predict Traffic Congestion", type="primary"):

    input_data = pd.DataFrame({
        "route": [route],
        "day_of_week": [day_of_week],
        "hour": [hour],
        "is_weekend": [is_weekend],
        "is_public_holiday": [is_public_holiday],
        "is_school_day": [is_school_day],
        "lanes": [lanes],
        "length_km": [length_km],
        "has_toll": [has_toll],
        "rain_intensity": [rain_intensity],
        "visibility_km": [visibility_km],
        "has_accident": [has_accident],
        "has_roadwork": [has_roadwork],
        "has_police_checkpoint": [has_police_checkpoint],
        "has_event_nearby": [has_event_nearby],
        "fuel_scarcity": [fuel_scarcity],
        "is_market_day_route": [is_market_day_route],
        "year": [year],
        "month": [month],
        "day": [day],
        "day_of_year": [day_of_year],
        "week": [week],
        "rush_hour": [rush_hour],
        "hour_sin": [hour_sin],
        "hour_cos": [hour_cos]
    })


    # Make prediction
    prediction = model.predict(input_data)[0]


    # Class mapping
    class_names = {
        0: "High",
        1: "Low",
        2: "Medium"
    }


    predicted_class = class_names.get(
        prediction,
        str(prediction)
    )


    # -----------------------------------------------------
    # DISPLAY RESULT
    # -----------------------------------------------------

    st.subheader("Prediction Result")

    if predicted_class == "High":

        st.error(
            f"🚨 Predicted Congestion Level: **{predicted_class}**"
        )

    elif predicted_class == "Medium":

        st.warning(
            f"⚠️ Predicted Congestion Level: **{predicted_class}**"
        )

    else:

        st.success(
            f"✅ Predicted Congestion Level: **{predicted_class}**"
        )


    # -----------------------------------------------------
    # PROBABILITIES
    # -----------------------------------------------------

    if hasattr(model, "predict_proba"):

        probabilities = model.predict_proba(input_data)[0]

        st.subheader("Prediction Probabilities")

        probability_df = pd.DataFrame({
            "Congestion Level": [
                class_names.get(c, str(c))
                for c in model.classes_
            ],
            "Probability": probabilities
        })

        probability_df["Probability"] = (
            probability_df["Probability"] * 100
        ).round(2)

        st.dataframe(
            probability_df,
            width="stretch",
            hide_index=True
        )


# ---------------------------------------------------------
# MODEL INFORMATION
# ---------------------------------------------------------

st.divider()

st.subheader("Model Information")

col1, col2, col3 = st.columns(3)

with col1:
    st.metric(
        "Model",
        "XGBoost"
    )

with col2:
    st.metric(
        "Features",
        "25"
    )

with col3:
    st.metric(
        "Validation",
        "Temporal"
    )


st.caption(
    "Final model evaluated on a future temporal test set. "
    "Leakage-prone outcome measurements were excluded from "
    "the final feature set."
)