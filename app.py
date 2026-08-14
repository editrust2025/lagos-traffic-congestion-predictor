import streamlit as st
import pandas as pd
import numpy as np
import joblib
import requests
import pydeck as pdk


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


    .result-kicker {
        color: #9fb2c7;
        font-size: 0.75rem;
        font-weight: 700;
        letter-spacing: 2px;
        margin-bottom: 0.35rem;
    }

    .stButton > button {
        border-radius: 12px;
        min-height: 3rem;
        font-weight: 800;
        font-size: 1rem;
    }

    div[data-testid="stMetric"] {
        background: rgba(13, 27, 44, 0.72);
        border: 1px solid #203a52;
        padding: 0.8rem;
        border-radius: 14px;
    }

    div[data-testid="stExpander"] {
        border-radius: 14px;
    }

    @media (max-width: 768px) {
        .hero-title {
            font-size: 1.9rem;
        }

        .hero-box {
            padding: 1.35rem;
        }
    }

    </style>
    """,
    unsafe_allow_html=True
)


# ============================================================
# LIVE ROUTE STATE
# ============================================================

if "tomtom_route" not in st.session_state:
    st.session_state.tomtom_route = None

if "tomtom_route_meta" not in st.session_state:
    st.session_state.tomtom_route_meta = None

if "tomtom_origin_results" not in st.session_state:
    st.session_state.tomtom_origin_results = []

if "tomtom_destination_results" not in st.session_state:
    st.session_state.tomtom_destination_results = []


# ============================================================
# TOMTOM ROUTING HELPERS
# ============================================================

def search_lagos_locations(query, api_key, limit=5):
    """Search for locations inside the Lagos operating area only."""
    search_query = query.strip()

    if not search_query:
        return []

    url = (
        "https://api.tomtom.com/"
        "search/2/geocode/"
        f"{search_query}.json"
    )

    # Lagos metro bounding box:
    # North: 6.80, South: 6.25
    # West: 2.90, East: 3.85
    #
    # TomTom documents topLeft + btmRight as a hard bounding-box
    # filter for search results.
    response = requests.get(
        url,
        params={
            "key": api_key,
            "countrySet": "NG",
            "limit": max(1, min(int(limit), 10)),
            "topLeft": "6.80,2.90",
            "btmRight": "6.25,3.85",
            "language": "en-GB",
        },
        timeout=15,
    )
    response.raise_for_status()

    data = response.json()
    results = []

    for item in data.get("results", []):
        address = item.get("address", {})
        position = item.get("position", {})

        lat = position.get("lat")
        lon = position.get("lon")

        if lat is None or lon is None:
            continue

        lat = float(lat)
        lon = float(lon)

        # Defensive validation in case the API returns anything
        # outside the requested search area.
        if not (
            6.25 <= lat <= 6.80
            and 2.90 <= lon <= 3.85
        ):
            continue

        country_code = (
            address.get("countryCode", "") or ""
        ).upper()

        freeform = (
            address.get("freeformAddress", "") or ""
        )

        municipality = (
            address.get("municipality", "") or ""
        )

        results.append({
            "lat": lat,
            "lon": lon,
            "address": freeform or search_query,
            "municipality": municipality,
            "country_code": country_code,
            "is_lagos": True,
        })

    # Remove duplicate formatted addresses while preserving order.
    unique_results = []
    seen = set()

    for item in results:
        key = (
            round(item["lat"], 6),
            round(item["lon"], 6),
            item["address"].lower(),
        )

        if key not in seen:
            seen.add(key)
            unique_results.append(item)

    return unique_results


def geocode_lagos_location(query, api_key, selected_index=0):
    """Return one selected location, with useful Lagos fallbacks."""
    queries = [str(query).strip()]

    bare = str(query).strip()
    if bare and "lagos" not in bare.lower():
        queries.append(f"{bare}, Lagos, Nigeria")

    for candidate_query in queries:
        results = search_lagos_locations(
            candidate_query,
            api_key,
            limit=10,
        )
        if results:
            break
    else:
        return None

    selected_index = max(
        0,
        min(int(selected_index), len(results) - 1),
    )

    selected = results[selected_index]

    return {
        "lat": selected["lat"],
        "lon": selected["lon"],
        "address": selected["address"],
    }


def get_tomtom_route(origin, destination, api_key):
    """Calculate a live traffic-aware Lagos route."""

    if isinstance(origin, dict):
        origin_position = origin
    else:
        origin_position = geocode_lagos_location(
            origin,
            api_key,
        )

    if not origin_position:
        raise ValueError(
            f"TomTom could not find the starting location "
            f"'{origin}' inside the Lagos search area."
        )

    if isinstance(destination, dict):
        destination_position = destination
    else:
        destination_position = geocode_lagos_location(
            destination,
            api_key,
        )

    if not destination_position:
        raise ValueError(
            f"TomTom could not find the destination "
            f"'{destination}' inside the Lagos search area."
        )

    # Final geographic safety check.
    for label, position in (
        ("starting location", origin_position),
        ("destination", destination_position),
    ):
        lat = float(position["lat"])
        lon = float(position["lon"])

        if not (
            6.25 <= lat <= 6.80
            and 2.90 <= lon <= 3.85
        ):
            raise ValueError(
                f"The selected {label} is outside the "
                f"Lagos operating area."
            )

    route_url = (
        "https://api.tomtom.com/"
        "routing/1/calculateRoute/"
        f"{origin_position['lat']},"
        f"{origin_position['lon']}:"
        f"{destination_position['lat']},"
        f"{destination_position['lon']}"
        "/json"
    )

    response = requests.get(
        route_url,
        params={
            "key": api_key,
            "traffic": "true",
            "routeType": "fastest",
            "travelMode": "car",
            "routeRepresentation": "polyline",
        },
        timeout=20,
    )

    if not response.ok:
        try:
            error_data = response.json()
            error_message = (
                error_data.get("detailedError", {})
                .get("message")
            )

            if not error_message:
                error_message = str(error_data)

        except ValueError:
            error_message = response.text.strip()

        raise RuntimeError(
            f"TomTom routing error "
            f"(HTTP {response.status_code}): "
            f"{error_message or 'Unknown error'}"
        )

    data = response.json()
    routes = data.get("routes", [])

    if not routes:
        raise ValueError(
            "TomTom returned no route between the "
            "selected Lagos locations."
        )

    route = routes[0]
    summary = route["summary"]

    route_points = []

    for leg in route.get("legs", []):

        for point in leg.get("points", []):

            if (
                "latitude" in point
                and "longitude" in point
            ):
                route_points.append([
                    float(point["longitude"]),
                    float(point["latitude"]),
                ])

    distance_km = (
        float(summary["lengthInMeters"]) / 1000
    )

    travel_seconds = float(
        summary["travelTimeInSeconds"]
    )

    traffic_seconds = float(
        summary.get(
            "trafficDelayInSeconds",
            0,
        )
    )

    normal_seconds = max(
        travel_seconds - traffic_seconds,
        0,
    )

    return {
        "origin": origin_position,
        "destination": destination_position,
        "origin_label": origin_position.get(
            "address",
            "Starting location",
        ),
        "destination_label": destination_position.get(
            "address",
            "Destination",
        ),
        "points": route_points,
        "distance_km": distance_km,
        "travel_minutes": travel_seconds / 60,
        "normal_minutes": normal_seconds / 60,
        "delay_minutes": traffic_seconds / 60,
    }


def display_route_map(route_info):
    points = route_info.get("points", [])

    origin = route_info["origin"]
    destination = route_info["destination"]

    marker_data = pd.DataFrame([
        {
            "name": "Origin",
            "latitude": origin["lat"],
            "longitude": origin["lon"],
        },
        {
            "name": "Destination",
            "latitude": destination["lat"],
            "longitude": destination["lon"],
        },
    ])

    if points:
        path_data = pd.DataFrame([
            {
                "path": points
            }
        ])

        all_lats = [p[1] for p in points]
        all_lons = [p[0] for p in points]

        center_lat = (
            min(all_lats) + max(all_lats)
        ) / 2

        center_lon = (
            min(all_lons) + max(all_lons)
        ) / 2

        view_state = pdk.ViewState(
            latitude=center_lat,
            longitude=center_lon,
            zoom=11.5,
            pitch=0,
        )

        layers = [
            pdk.Layer(
                "PathLayer",
                path_data,
                get_path="path",
                get_width=7,
                width_min_pixels=4,
                pickable=True,
            ),
            pdk.Layer(
                "ScatterplotLayer",
                marker_data,
                get_position="[longitude, latitude]",
                get_radius=120,
                radius_min_pixels=7,
                pickable=True,
            ),
        ]

        deck = pdk.Deck(
            layers=layers,
            initial_view_state=view_state,
            tooltip={
                "text": "{name}"
            },
        )

        st.pydeck_chart(
            deck,
            width="stretch",
            height=500,
        )

    else:
        st.map(
            marker_data[
                ["latitude", "longitude"]
            ],
            latitude="latitude",
            longitude="longitude",
            zoom=11,
            width="stretch",
        )


# ============================================================
# LIVE ROUTE UI
# ============================================================

st.markdown("## 🗺️ Live Lagos Route Intelligence")
st.caption(
    "Use TomTom to calculate a traffic-aware route. "
    "The live traffic layer is displayed separately from "
    "the validated 25-feature XGBoost prediction."
)

route_col1, route_col2 = st.columns(2)

with route_col1:
    origin = st.text_input(
        "📍 Starting location",
        placeholder="e.g. Ikeja, Lagos",
        key="tomtom_origin",
    )

with route_col2:
    destination = st.text_input(
        "🏁 Destination",
        placeholder="e.g. Victoria Island, Lagos",
        key="tomtom_destination",
    )

route_button = st.button(
    "🚦 Get Live Route & Traffic",
    type="secondary",
    width="stretch",
)

if route_button:

    if not origin.strip() or not destination.strip():

        st.warning(
            "Please enter both a starting location "
            "and destination."
        )

    else:

        try:

            API_KEY = st.secrets["TOMTOM_API_KEY"]

            with st.spinner(
                "Calculating traffic-aware route..."
            ):

                route_info = get_tomtom_route(
                    origin.strip(),
                    destination.strip(),
                    API_KEY,
                )

            st.session_state.tomtom_route = route_info
            st.session_state.tomtom_route_meta = {
                "origin": origin.strip(),
                "destination": destination.strip(),
            }

            st.success(
                "✅ Live route information retrieved."
            )

        except requests.exceptions.RequestException as e:

            st.error(
                "TomTom request failed. Please try again."
            )
            st.exception(e)

        except Exception as e:

            st.error(
                "Unable to calculate this route."
            )
            st.exception(e)


if st.session_state.tomtom_route:

    route_info = st.session_state.tomtom_route

    st.markdown("### 🛣️ Live Route")

    st.caption(
        f"{route_info['origin_label']} → "
        f"{route_info['destination_label']}"
    )

    display_route_map(route_info)

    route_info_col1, route_info_col2, route_info_col3, route_info_col4 = st.columns(4)

    with route_info_col1:
        st.metric(
            "Distance",
            f"{route_info['distance_km']:.1f} km",
        )

    with route_info_col2:
        st.metric(
            "Normal Travel Time",
            f"{route_info['normal_minutes']:.0f} min",
        )

    with route_info_col3:
        st.metric(
            "Traffic Travel Time",
            f"{route_info['travel_minutes']:.0f} min",
        )

    with route_info_col4:
        st.metric(
            "Traffic Delay",
            f"+{route_info['delay_minutes']:.0f} min",
        )

    delay = route_info["delay_minutes"]

    if delay >= 20:
        st.error(
            "🔴 **Heavy live traffic** — significant delay "
            "is currently detected on this route."
        )
    elif delay >= 10:
        st.warning(
            "🟡 **Moderate live traffic** — allow additional "
            "travel time."
        )
    elif delay > 0:
        st.info(
            "🟢 **Light live traffic delay** is currently detected."
        )
    else:
        st.success(
            "🟢 **No significant live traffic delay** detected."
        )

    st.caption(
        "TomTom live-route information is provided as a "
        "real-time traffic intelligence layer. It does not "
        "replace or alter the 25-feature XGBoost model."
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
# PRODUCT UI — LAGOS TRAFFIC INTELLIGENCE
# ============================================================

# ---------- Sidebar: secondary / technical information ----------
with st.sidebar:
    st.markdown("## 🚦 Lagos Traffic")
    st.markdown("### Intelligence")

    st.divider()

    st.markdown("### System Status")
    st.success("Model online")
    if st.secrets.get("TOMTOM_API_KEY"):
        st.success("TomTom traffic online")

    st.markdown("### About this app")
    st.caption(
        "Predict traffic congestion using the deployed XGBoost model "
        "trained on Lagos traffic patterns."
    )

    st.divider()

    with st.expander("🤖 Technical details"):
        st.write("**Algorithm:** XGBoost")
        st.write("**Model inputs:** 25")
        st.write("**Validation:** Temporal")
        st.write("**Task:** Multiclass classification")

    st.caption("AI-powered traffic intelligence for Lagos")


# ---------- Hero ----------
st.markdown(
    """
    <div class="hero-box">
        <div class="hero-label">AI TRAFFIC INTELLIGENCE</div>
        <div class="hero-title">Lagos Traffic Intelligence</div>
        <div class="hero-text">
            Predict congestion before you hit the road.
            Get an AI-powered traffic forecast based on route,
            time, road and environmental conditions.
        </div>
    </div>
    """,
    unsafe_allow_html=True
)


# ---------- Navigation / product sections ----------
tab_predict, tab_insights, tab_model = st.tabs(
    ["🚦 Predict", "📊 Insights", "🤖 About the Model"]
)


with tab_predict:

    # ========================================================
    # JOURNEY INPUTS
    # ========================================================
    st.markdown("## Your Journey")
    st.caption(
        "Enter the conditions for the trip you want to predict."
    )

    with st.container(border=True):
        st.markdown("### 📍 Where are you going?")

        route = st.selectbox(
            "Route",
            [
                "Ikeja-Airport Road",
                "Third Mainland Bridge",
                "Mile 2-Apapa"
            ],
            label_visibility="collapsed"
        )

        st.markdown("### 🕐 When are you travelling?")

        date_col, time_col = st.columns(2)

        with date_col:
            selected_date = st.date_input(
                "Travel date",
                value=pd.Timestamp("2025-09-15").date()
            )

        with time_col:
            selected_time = st.time_input(
                "Travel time",
                value=pd.Timestamp("08:00").time()
            )

        # Derive temporal features automatically from date/time.
        year = selected_date.year
        month = selected_date.month
        day = selected_date.day
        day_of_week = selected_date.strftime("%A")
        day_of_year = selected_date.timetuple().tm_yday
        week = selected_date.isocalendar().week
        hour = selected_time.hour

        is_weekend = int(selected_date.weekday() >= 5)

        # Preserve the original app's explicit model inputs while
        # deriving the temporal fields from the user-friendly controls.
        is_public_holiday = st.selectbox(
            "Public Holiday?",
            [0, 1],
            format_func=lambda x: "Yes" if x == 1 else "No"
        )

        is_school_day = st.selectbox(
            "School Day?",
            [0, 1],
            index=1 if is_weekend == 0 else 0,
            format_func=lambda x: "Yes" if x == 1 else "No"
        )

    # ========================================================
    # ROAD CONDITIONS
    # ========================================================
    with st.container(border=True):
        st.markdown("### 🚗 Road conditions")

        road_col1, road_col2, road_col3 = st.columns(3)

        with road_col1:
            lanes = st.number_input(
                "Number of Lanes",
                min_value=1.0,
                value=4.0,
                step=1.0
            )

        with road_col2:
            length_km = st.number_input(
                "Route Length (km)",
                min_value=0.1,
                value=10.0,
                step=0.5
            )

        with road_col3:
            has_toll = st.selectbox(
                "Has Toll?",
                [0, 1],
                format_func=lambda x: "Yes" if x == 1 else "No"
            )

    # ========================================================
    # WEATHER
    # ========================================================
    with st.container(border=True):
        st.markdown("### 🌦️ Weather & visibility")

        weather_col1, weather_col2 = st.columns(2)

        with weather_col1:
            rain_intensity = st.number_input(
                "Rain Intensity",
                min_value=0.0,
                value=0.0,
                step=0.1
            )

        with weather_col2:
            visibility_km = st.number_input(
                "Visibility (km)",
                min_value=0.1,
                value=10.0,
                step=0.1
            )

    # ========================================================
    # DISRUPTIONS / ADVANCED CONDITIONS
    # ========================================================
    with st.expander("⚠️ Traffic disruptions & advanced conditions"):
        disruption_col1, disruption_col2, disruption_col3 = st.columns(3)

        with disruption_col1:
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

        with disruption_col2:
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

        with disruption_col3:
            rush_hour = st.selectbox(
                "Rush Hour?",
                [0, 1],
                index=1 if hour in [7, 8, 9, 16, 17, 18, 19] else 0,
                format_func=lambda x: "Yes" if x == 1 else "No"
            )

            st.info(
                "Rush hour is retained as a model input. "
                "Adjust it if your traffic data uses a different definition."
            )

    # ========================================================
    # CYCLICAL TIME FEATURES
    # ========================================================
    hour_sin = np.sin(2 * np.pi * hour / 24)
    hour_cos = np.cos(2 * np.pi * hour / 24)

    # ========================================================
    # PREDICT
    # ========================================================
    st.markdown("")
    predict_button = st.button(
        "🚦 Predict Traffic",
        type="primary",
        width="stretch"
    )

    if predict_button:

        # ----------------------------------------------------
        # Keep ALL 25 model inputs unchanged
        # ----------------------------------------------------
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
            with st.spinner("Analysing traffic patterns..."):
                prediction = model.predict(input_data)[0]
                probabilities = model.predict_proba(input_data)[0]

            # Preserve the trained model's class ordering.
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

            # =================================================
            # TRIP SUMMARY
            # =================================================
            st.divider()
            st.markdown("## Your Trip")

            summary1, summary2, summary3, summary4 = st.columns(4)

            with summary1:
                st.metric("📍 Route", route)

            with summary2:
                st.metric(
                    "📅 Date",
                    selected_date.strftime("%d %b %Y")
                )

            with summary3:
                st.metric(
                    "🕐 Time",
                    selected_time.strftime("%I:%M %p")
                )

            with summary4:
                st.metric(
                    "🌦 Visibility",
                    f"{visibility_km:.1f} km"
                )

            # =================================================
            # TRAFFIC FORECAST
            # =================================================
            st.markdown("## Traffic Forecast")

            result_class = {
                "High": "result-high",
                "Medium": "result-medium",
                "Low": "result-low"
            }.get(predicted_class, "result-medium")

            result_icon = {
                "High": "🔴",
                "Medium": "🟡",
                "Low": "🟢"
            }.get(predicted_class, "🚦")

            result_heading = {
                "High": "HIGH CONGESTION",
                "Medium": "MODERATE CONGESTION",
                "Low": "LOW CONGESTION"
            }.get(predicted_class, f"{predicted_class.upper()} CONGESTION")

            result_message = {
                "High": "Significant traffic congestion is expected. Consider travelling outside the peak period if possible.",
                "Medium": "Moderate traffic congestion is expected. Allow additional travel time.",
                "Low": "Relatively light traffic conditions are expected."
            }.get(predicted_class, "Traffic conditions have been predicted.")

            st.markdown(
                f"""
                <div class="{result_class}">
                    <div class="result-kicker">AI TRAFFIC FORECAST</div>
                    <div class="result-title">
                        {result_icon} {result_heading}
                    </div>
                    <div class="result-description">
                        {result_message}
                    </div>
                </div>
                """,
                unsafe_allow_html=True
            )

            confidence_col1, confidence_col2 = st.columns([3, 1])

            with confidence_col1:
                st.markdown("### Model confidence")
                st.progress(float(confidence) / 100)

            with confidence_col2:
                st.metric("Confidence", f"{confidence:.1f}%")

            # =================================================
            # RECOMMENDATION
            # =================================================
            if predicted_class == "High":
                st.warning(
                    "⚠️ **Recommendation:** If your journey is flexible, "
                    "consider travelling outside the current peak period."
                )
            elif predicted_class == "Medium":
                st.info(
                    "🕐 **Recommendation:** Allow additional travel time "
                    "for this journey."
                )
            else:
                st.success(
                    "✅ **Recommendation:** Conditions are predicted to be "
                    "relatively light."
                )

            # =================================================
            # WHY THIS PREDICTION?
            # =================================================
            st.markdown("### Why this prediction?")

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
                    "The prediction includes the following contextual "
                    "conditions: " + factor_text + "."
                )
            else:
                st.info(
                    "No major disruption indicators were selected. "
                    "The model prediction is based on the complete "
                    "route, temporal and environmental inputs."
                )

            # =================================================
            # PROBABILITY VISUALISATION
            # =================================================
            st.markdown("### Prediction probabilities")

            probability_display = [
                ("🔴 High", probability_map.get("High", 0)),
                ("🟡 Medium", probability_map.get("Medium", 0)),
                ("🟢 Low", probability_map.get("Low", 0))
            ]

            for label, probability in probability_display:
                col_label, col_bar, col_value = st.columns([1.2, 4, 0.8])

                with col_label:
                    st.write(f"**{label}**")

                with col_bar:
                    st.progress(float(probability))

                with col_value:
                    st.write(f"**{probability * 100:.1f}%**")

            # =================================================
            # RAW INPUTS — ADVANCED
            # =================================================
            with st.expander("🔎 View model input data"):
                st.caption(
                    "These are the 25 input features supplied to the "
                    "deployed XGBoost pipeline."
                )

                st.dataframe(
                    input_data.T.rename(columns={0: "Value"}),
                    width="stretch",
                    hide_index=True
                )

        except Exception as e:
            st.error(
                "Prediction failed. Please check the supplied inputs."
            )
            st.exception(e)


with tab_insights:
    st.markdown("## 📊 Traffic Insights")
    st.caption(
        "This section is reserved for traffic analytics built from "
        "the same modelling dataset."
    )

    insight1, insight2, insight3 = st.columns(3)

    with insight1:
        st.metric("Location", "Lagos")

    with insight2:
        st.metric("Model", "XGBoost")

    with insight3:
        st.metric("Model Inputs", "25")

    st.info(
        "Add historical congestion charts, route comparisons, "
        "hourly traffic trends and feature-importance visualisations "
        "here as your analytics layer develops."
    )


with tab_model:
    st.markdown("## 🤖 About the Model")

    st.markdown(
        """
        ### How the prediction works

        **Travel conditions → Feature engineering → XGBoost → Traffic class**

        The deployed pipeline combines preprocessing and XGBoost
        classification to predict one of three congestion levels:

        - 🔴 **High**
        - 🟡 **Medium**
        - 🟢 **Low**

        ### Model inputs

        The application preserves all **25 model inputs**, including:

        - Route and temporal information
        - Road characteristics
        - Environmental conditions
        - Traffic disruption indicators
        - Cyclical time features

        ### Validation

        The application uses **temporal validation**, consistent with
        the original deployment.

        ### Important note

        A prediction is an estimate from the trained model. It should
        be treated as decision support rather than a guarantee of
        actual road conditions.
        """
    )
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
