"""Streamlit interface for the Food Delivery Time Predictor."""

import pickle

import pandas as pd
import streamlit as st

from project_utils import (
    FEATURE_COLUMNS,
    MODEL_PATH,
    TRAFFIC_LEVELS,
    WEATHER_LEVELS,
)

st.set_page_config(
    page_title="Food Delivery Time Predictor",
    page_icon="🍔",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;700&family=Manrope:wght@600;700;800&display=swap');
    :root { --pine:#124C3B; --pine-dark:#0B352A; --gold:#F5C15D; --paper:#F4F7F3; --ink:#18251F; }
    .stApp { background:var(--paper); color:var(--ink); }
    .block-container { max-width:1120px; padding-top:2rem; padding-bottom:2rem; }
    html, body, [class*="st-"] { font-family:'DM Sans',sans-serif; }
    .hero { background:linear-gradient(115deg,var(--pine-dark),var(--pine)); color:white; padding:2rem 2.2rem; border-radius:22px; margin-bottom:1.4rem; }
    .eyebrow { color:var(--gold); font-size:.78rem; font-weight:700; letter-spacing:.13em; text-transform:uppercase; }
    .hero h1 { color:white; font-family:Manrope,sans-serif; font-size:clamp(1.8rem,4vw,2.7rem); margin:.35rem 0; }
    .hero p { color:#D5E7DF; margin:0; max-width:650px; }
    div[data-testid="stVerticalBlockBorderWrapper"] { background:white; border:1px solid #DDE7E0; border-radius:18px; }
    .result { background:var(--pine-dark); color:white; border-radius:20px; padding:1.8rem; min-height:310px; display:flex; flex-direction:column; justify-content:center; }
    .result-label { color:#B9D4C8; font-size:.95rem; }
    .eta { color:var(--gold); font-family:Manrope,sans-serif; font-weight:800; font-size:clamp(3.2rem,7vw,5rem); line-height:1.1; }
    .eta span { color:white; font-size:1.1rem; font-weight:500; }
    .route { display:flex; height:12px; border-radius:99px; overflow:hidden; background:#285C4B; margin:1.2rem 0 .7rem; }
    .prep { background:#83D2AE; } .travel { background:var(--gold); }
    .legend { color:#D5E7DF; font-size:.84rem; display:flex; flex-wrap:wrap; gap:.6rem 1.1rem; }
    .hint { color:#D5E7DF; margin-top:.8rem; }
    .foot { color:#68766E; text-align:center; font-size:.82rem; margin-top:1.2rem; }
    @media (prefers-reduced-motion:no-preference) { .result { animation:appear .3s ease-out; } @keyframes appear { from {opacity:0; transform:translateY(6px)} to {opacity:1; transform:translateY(0)} } }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"{MODEL_PATH.name} is missing. Run `python 03_train_model.py` first."
        )
    with MODEL_PATH.open("rb") as model_file:
        package = pickle.load(model_file)  # Load only the project's trusted model artifact.
    if not isinstance(package, dict) or not {"model", "features"} <= package.keys():
        raise ValueError("The model file has an invalid format. Retrain the model.")
    if package["features"] != FEATURE_COLUMNS:
        raise ValueError("Model feature order mismatch. Run `python 03_train_model.py`.")
    return package["model"]


st.markdown(
    """
    <section class="hero">
      <div class="eyebrow">Machine learning • Linear Regression</div>
      <h1>Food delivery, estimated smarter.</h1>
      <p>Enter the order and delivery conditions to estimate how long the delivery may take.</p>
    </section>
    """,
    unsafe_allow_html=True,
)

try:
    model = load_model()
except (FileNotFoundError, ValueError, pickle.UnpicklingError) as error:
    st.error(str(error))
    st.info("Install the dependencies, then generate the dataset and train the model.")
    st.stop()

traffic_labels = {
    1: "Low",
    2: "Moderate",
    3: "High",
    4: "Severe",
}
weather_labels = {
    0: "Clear",
    1: "Light adverse",
    2: "Bad",
    3: "Severe",
}

left, right = st.columns([1.05, 0.95], gap="large")
with left:
    with st.container(border=True):
        st.subheader("Delivery details")
        first, second = st.columns(2)
        with first:
            distance_km = st.number_input(
                "Distance (km)", min_value=0.1, max_value=50.0, value=5.0, step=0.5
            )
            traffic_level = st.selectbox(
                "Traffic level", TRAFFIC_LEVELS,
                format_func=lambda value: f"{value} — {traffic_labels[value]}",
            )
        with second:
            preparation_time_min = st.number_input(
                "Preparation time (min)", min_value=1, max_value=120, value=15
            )
            weather_severity = st.selectbox(
                "Weather severity", WEATHER_LEVELS,
                format_func=lambda value: f"{value} — {weather_labels[value]}",
            )
        rider_experience_years = st.number_input(
            "Rider experience (years)", min_value=0, max_value=50, value=3
        )
        predict = st.button(
            "Estimate delivery time", type="primary", use_container_width=True
        )

with right:
    if predict:
        values = {
            "distance_km": distance_km,
            "preparation_time_min": preparation_time_min,
            "traffic_level": traffic_level,
            "weather_severity": weather_severity,
            "rider_experience_years": rider_experience_years,
        }
        input_frame = pd.DataFrame(
            [[values[column] for column in FEATURE_COLUMNS]],
            columns=FEATURE_COLUMNS,
        )
        prediction = max(0.0, float(model.predict(input_frame)[0]))
        preparation_share = (
            min(preparation_time_min / prediction, 1.0) * 100
            if prediction > 0 else 0.0
        )
        remaining_minutes = max(prediction - preparation_time_min, 0.0)
        travel_share = 100.0 - preparation_share

        st.markdown(
            f"""
            <div class="result">
              <div class="result-label">Estimated delivery time</div>
              <div class="eta">{prediction:.0f} <span>minutes</span></div>
              <div class="route">
                <div class="prep" style="width:{preparation_share:.1f}%"></div>
                <div class="travel" style="width:{travel_share:.1f}%"></div>
              </div>
              <div class="legend">
                <span>● Preparation: {min(preparation_time_min, prediction):.0f} min</span>
                <span>● Travel / other: {remaining_minutes:.0f} min</span>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.caption("The breakdown is illustrative; only the total is predicted by the model.")
    else:
        st.markdown(
            """
            <div class="result">
              <div class="result-label">Your estimated arrival</div>
              <div class="eta">-- <span>minutes</span></div>
              <div class="hint">Add the delivery details and select “Estimate delivery time”.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

st.markdown(
    '<div class="foot">Educational project using synthetic data. Estimates are not delivery guarantees.</div>',
    unsafe_allow_html=True,
)
