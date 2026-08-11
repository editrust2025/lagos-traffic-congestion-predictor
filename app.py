import streamlit as st
import pandas as pd
import numpy as np
import joblib


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Lagos Traffic Predictor",
    page_icon="🚦",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ============================================================
# CUSTOM STREAMLIT STYLING
# ============================================================

st.markdown(
    """
    <style>

    .stApp {
        background: linear-gradient(
            135deg,
            #07111f 0%,
            #0b1728 50%,
            #101b2d 100%
        );
    }

    [data-testid="stHeader"] {
        background: rgba(0,0,0,0);
    }

    [data-testid="stSidebar"] {
        background: #081321;
    }

    .block-container {
        padding-top: 2rem;
        padding-bottom: 3rem;
    }

    h1, h2, h3 {
        color: #f5f7fa !important;
    }

    .hero-box {
        padding: 2rem;
        border-radius: 20px;
        background: linear-gradient(
            135deg,
            #10233d,
            #0c1728
        );
        border: 1px solid #1d4f73;
        margin-bottom: 1.5rem;
    }

    .hero-label {
        color: #43d9ff;
        font-size: 0.85rem;
        font-weight: 700;
        letter-spacing: 2px;
    }

    .hero-title {
        color: white;
        font-size: 2.5rem;
        font-weight: 800;
        margin-top: 0.3rem;
    }

    .hero-text {
        color: #aab8c8;
        font-size: 1rem;
        margin-top: 0.5rem;
    }

    .metric-card {
        padding: 1.2rem;
        border-radius: 15px;
        background: #0d1b2c;
        border: 1px solid #203a52;
        text-align: center;
    }

    .metric-label {
        color: #8da1b5;
        font-size: 0.8rem;
    }

    .metric-value {
        color: white;
        font-size: 1.25rem;
        font-weight: 700;
        margin-top: 0.25rem;
    }

    .result-high {
        padding: 1.5rem;
        border-radius: 18px;
        background: #35151b;
        border: 1px solid #9f3341;
    }

    .result-medium {
        padding: 1.5rem;
        border-radius: 18px;
        background: #3a2c0b;
        border: 1px solid #b58b21;
    }

    .result-low {
        padding: 1.5rem;
        border-radius: 18px;
        background: #0b3024;
        border: 1px solid #23845d;
    }

    .result-title {
        color: white;
        font-size: 1.7rem;
        font-weight: 800;
    }

    .result-description {
        color: #d0d8e0;
        margin-top: 0.5rem;
    }

    </style>
    """,
    unsafe_allow_html=True
)


# ============================================================
# LOAD MODEL
# ============================================================

@st.cache_resource
def load_model():
    return joblib.load("final_pipeline.joblib")


try:
    model = load_model()
except Exception as e:
    st.error("Unable to load the traffic prediction model.")
    st.exception(e)
    st.stop()


# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:

    st.markdown("## 🚦 Lagos Traffic")
    st.markdown("### AI Predictor")

    st.divider()

    st.markdown("### 🧠 Model")

    st.write("**Algorithm:** XGBoost")
    st.write("**Features:** 25")
    st.write("**Validation:** Temporal")
    st.write("**Status:** 🟢 Online")

    st.divider()

    st.markdown("### About")

    st.caption(
        "This application predicts traffic congestion levels "
        "using a machine-learning model trained on Lagos traffic "
        "patterns and leakage-free temporal features."
    )

    st.divider()

    st.caption("Lagos Traffic Predictor")
    st.caption("AI-powered traffic intelligence")


# ============================================================
# HERO SECTION
# ============================================================

st.markdown(
    """
    <div class="hero-box">
        <div class="hero-label">
            AI TRAFFIC INTELLIGENCE
        </div>
        <div class="hero-title">
            Lagos Traffic Predictor
        </div>
        <div class="hero-text">
            Predict traffic congestion using an XGBoost model
            trained on Lagos traffic patterns, temporal information,
            road characteristics and environmental conditions.
        </div>
    </div>
    """,
    unsafe_allow_html=True
)


# ============================================================
# SYSTEM STATUS CARDS
# ============================================================

c1, c2, c3, c4 = st.columns(4)

with c1:
    st.markdown(
        """
        <div class="metric-card">
            <div class="metric-label">MODEL</div>
            <div class="metric-value">XGBoost</div>
        </div>
        """,
        unsafe_allow_html=True
    )

with c2:
    st.markdown(
        """
        <div class="metric-card">
            <div class="metric-label">FEATURES</div>
            <div class="metric-value">25</div>
        </div>
        """,
        unsafe_allow_html=True
    )

with c3:
    st.markdown(
        """
        <div class="metric-card">
            <div class="metric-label">LOCATION</div>
            <div class="metric-value">Lagos</div>
        </div>
        """,
        unsafe_allow_html=True
    )

with c4:
    st.markdown(
        """
        <div class="metric-card">
            <div class="metric-label">STATUS</div>
            <div class="metric-value">🟢 Online</div>
        </div>
        """,
        unsafe_allow_html=True
    )


st.divider()


# ============================================================
# INPUT SECTION
# ============================================================

st.header("🛰️ Traffic Conditions")

st.caption(
    "Enter the current route, time, road and environmental conditions."
)


# ============================================================
# ROUTE & TIME
# ============================================================

with st.expander("📍 Route & Time Information", expanded=True):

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

    with col2:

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

    with col3:

        hour = st.slider(
            "Hour of Day",
            min_value=0,
            max_value=23,
            value=8
        )

    col1, col2, col3 = st.columns(3)

    with col1:

        is_weekend = st.selectbox(
            "Is Weekend?",
            [0, 1],
            format_func=lambda x: "Yes" if x == 1 else "No"
        )

    with col2:

        is_public_holiday = st.selectbox(
            "Public Holiday?",
            [0, 1],
            format_func=lambda x: "Yes" if x == 1 else "No"
        )

    with col3:

        is_school_day = st.selectbox(
            "School Day?",
            [0, 1],
            format_func=lambda x: "Yes" if x == 1 else "No"
        )


# ============================================================
# ROAD CONDITIONS
# ============================================================

with st.expander("🚧 Road & Traffic Conditions", expanded=True):

    col1, col2, col3 = st.columns(3)

    with col1:

        lanes = st.number_input(
            "Number of Lanes",
            min_value=1.0,
            value=4.0,
            step=1.0
        )

        length_km = st.number_input(
            "Route Length (km)",
            min_value=0.1,
            value=10.0,
            step=0.5
        )

        has_toll = st.selectbox(
            "Has Toll?",
            [0, 1],
            format_func=lambda x: "Yes" if x == 1 else "No"
        )

    with col2:

        has_accident = st.selectbox(
            "Accident?",
            [0, 1],
            format_func=lambda x: "Yes" if x == 1 else "No"
        )

        has_roadwork = st.selectbox(
            "Roadwork?",
            [0, 1],
            format_func=lambda x: "Yes" if x == 1 else "No"
        )

        has_police_checkpoint = st.selectbox(
            "Police Checkpoint?",
            [0, 1],
            format_func=lambda x: "Yes" if x == 1 else "No"
        )

    with col3:

        has_event_nearby = st.selectbox(
            "Event Nearby?",
            [0, 1],
            format_func=lambda x: "Yes" if x == 1 else "No"
        )

        fuel_scarcity = st.selectbox(
            "Fuel Scarcity?",
            [0, 1],
            format_func=lambda x: "Yes" if x == 1 else "No"
        )

        is_market_day_route = st.selectbox(
            "Market Day Route?",
            [0, 1],
            format_func=lambda x: "Yes" if x == 1 else "No"
        )


# ============================================================
# WEATHER
# ============================================================

with st.expander("🌦️ Weather & Visibility", expanded=True):

    col1, col2 = st.columns(2)

    with col1:

        rain_intensity = st.number_input(
            "Rain Intensity",
            min_value=0.0,
            value=0.0,
            step=0.1
        )

    with col2:

        visibility_km = st.number_input(
            "Visibility (km)",
            min_value=0.1,
            value=10.0,
            step=0.1
        )


# ============================================================
# DATE INFORMATION
# ============================================================

with st.expander("📅 Date Information"):

    col1, col2, col3 = st.columns(3)

    with col1:

        year = st.number_input(
            "Year",
            min_value=2020,
            max_value=2035,
            value=2025
        )

    with col2:

        month = st.number_input(
            "Month",
            min_value=1,
            max_value=12,
            value=9
        )

    with col3:

        day = st.number_input(
            "Day",
            min_value=1,
            max_value=31,
            value=15
        )

    col1, col2, col3 = st.columns(3)

    with col1:

        day_of_year = st.number_input(
            "Day of Year",
            min_value=1,
            max_value=366,
            value=250
        )

    with col2:

        week = st.number_input(
            "Week of Year",
            min_value=1,
            max_value=53,
            value=36
        )

    with col3:

        rush_hour = st.selectbox(
            "Rush Hour?",
            [0, 1],
            format_func=lambda x: "Yes" if x == 1 else "No"
        )


# ============================================================
# CYCLICAL TIME FEATURES
# ============================================================

hour_sin = np.sin(2 * np.pi * hour / 24)
hour_cos = np.cos(2 * np.pi * hour / 24)


# ============================================================
# PREDICTION BUTTON
# ============================================================

st.divider()

predict_button = st.button(
    "🚦 Predict Traffic Congestion",
    type="primary",
    width="stretch"
)


# ============================================================
# PREDICTION
# ============================================================

if predict_button:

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

    try:

        prediction = model.predict(input_data)[0]

        probabilities = model.predict_proba(input_data)[0]

        # LabelEncoder ordering from your trained model:
        # 0 = High
        # 1 = Low
        # 2 = Medium

        class_names = {
            0: "High",
            1: "Low",
            2: "Medium"
        }

        predicted_class = class_names.get(
            int(prediction),
            str(prediction)
        )

        probability_map = {
            class_names.get(int(c), str(c)): float(p)
            for c, p in zip(model.classes_, probabilities)
        }

        confidence = float(max(probabilities)) * 100


        # ====================================================
        # RESULT
        # ====================================================

        st.divider()

        st.header("🎯 Prediction Result")


        if predicted_class == "High":

            st.markdown(
                f"""
                <div class="result-high">
                    <div class="result-title">
                        🔴 HIGH CONGESTION
                    </div>
                    <div class="result-description">
                        Significant traffic congestion is predicted
                        for the selected conditions.
                    </div>
                </div>
                """,
                unsafe_allow_html=True
            )

        elif predicted_class == "Medium":

            st.markdown(
                f"""
                <div class="result-medium">
                    <div class="result-title">
                        🟡 MEDIUM CONGESTION
                    </div>
                    <div class="result-description">
                        Moderate traffic congestion is predicted.
                        Allow additional travel time.
                    </div>
                </div>
                """,
                unsafe_allow_html=True
            )

        else:

            st.markdown(
                f"""
                <div class="result-low">
                    <div class="result-title">
                        🟢 LOW CONGESTION
                    </div>
                    <div class="result-description">
                        Relatively light traffic conditions are predicted.
                    </div>
                </div>
                """,
                unsafe_allow_html=True
            )


        # ====================================================
        # CONFIDENCE
        # ====================================================

        st.subheader("🤖 Model Confidence")

        confidence_col1, confidence_col2 = st.columns([2, 1])

        with confidence_col1:

            st.progress(
                float(confidence) / 100
            )

        with confidence_col2:

            st.metric(
                "Confidence",
                f"{confidence:.1f}%"
            )


        # ====================================================
        # PROBABILITIES
        # ====================================================

        st.subheader("📊 Prediction Probabilities")

        probability_df = pd.DataFrame({
            "Congestion Level": [
                "🔴 High",
                "🟢 Low",
                "🟡 Medium"
            ],
            "Probability (%)": [
                probability_map.get("High", 0) * 100,
                probability_map.get("Low", 0) * 100,
                probability_map.get("Medium", 0) * 100
            ]
        })

        probability_df["Probability (%)"] = (
            probability_df["Probability (%)"].round(2)
        )

        st.dataframe(
            probability_df,
            width="stretch",
            hide_index=True
        )


        # ====================================================
        # INTERPRETATION
        # ====================================================

        st.subheader("🧠 Traffic Interpretation")

        factors = []

        if rush_hour == 1:
            factors.append("rush-hour conditions")

        if has_accident == 1:
            factors.append("an accident")

        if has_roadwork == 1:
            factors.append("roadwork")

        if has_event_nearby == 1:
            factors.append("a nearby event")

        if is_market_day_route == 1:
            factors.append("market-day activity")

        if rain_intensity > 0:
            factors.append("rainfall")

        if visibility_km < 5:
            factors.append("reduced visibility")

        if is_weekend == 1:
            factors.append("weekend conditions")

        if factors:

            factor_text = ", ".join(factors)

            st.info(
                "The selected conditions include: "
                + factor_text
                + ". These contextual variables were provided "
                  "to the trained model for prediction."
            )

        else:

            st.info(
                "No major disruption indicators were selected. "
                "The model prediction is based on the complete "
                "set of supplied route, temporal and environmental features."
            )

  
        # ====================================================
        # INPUT SUMMARY
        # ====================================================

        with st.expander("🔎 View Prediction Input"):

            st.dataframe(
                input_data.T.rename(
                    columns={0: "Value"}
                ),
                width="stretch"
            )


    except Exception as e:

        st.error(
            "Prediction failed. Please check the supplied inputs."
        )

        st.exception(e)


# ============================================================
# FOOTER / MODEL INFORMATION
# ============================================================

st.divider()

st.subheader("ℹ️ Model Information")

info1, info2, info3, info4 = st.columns(4)

with info1:
    st.metric("Algorithm", "XGBoost")

with info2:
    st.metric("Features", "25")

with info3:
    st.metric("Task", "Multiclass")

with info4:
    st.metric("Validation", "Temporal")


st.caption(
    "The final deployment pipeline combines preprocessing and "
    "XGBoost classification. Leakage-prone outcome measurements "
    "were excluded from the final feature set."
)
