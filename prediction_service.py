
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

from data_loader import get_observation_window


BASE_DIR = Path(__file__).resolve().parent
BACKEND_DIR = BASE_DIR / "backend"

MODEL_PATH = BACKEND_DIR / "AirSight_Final_M10.joblib"

CONTRACT_PATH = (
    BACKEND_DIR / "AirSight_Final_Inference_Contract.json"
)

if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from airsight_inference import AirSightPredictor


CLASS_NAMES = [
    "Excellent",
    "Good",
    "Lightly Polluted",
    "Moderately Polluted",
    "Heavily Polluted",
    "Severely Polluted",
]


CLASS_COLORS = {
    "Excellent": "#4ADE80",
    "Good": "#A3E635",
    "Lightly Polluted": "#FACC15",
    "Moderately Polluted": "#FB923C",
    "Heavily Polluted": "#EF4444",
    "Severely Polluted": "#C084FC",
}


@st.cache_resource(show_spinner=False)
def load_predictor():

    return AirSightPredictor(
        model_path=MODEL_PATH,
        contract_path=CONTRACT_PATH,
    )


def generate_forecast(df, station, forecast_time):

    forecast_time = pd.Timestamp(forecast_time)

    observations = get_observation_window(
        df,
        station,
        forecast_time,
    )

    if observations["datetime"].gt(forecast_time).any():
        raise ValueError(
            "Future observations detected in model input."
        )

    predictor = load_predictor()

    result = predictor.predict_at_time(
        observations=observations,
        station=station,
        forecast_time=forecast_time,
    )

    expected_target = forecast_time + pd.Timedelta(hours=1)

    actual_target = pd.Timestamp(
        result["forecast_target_time"]
    )

    if actual_target != expected_target:
        raise ValueError("Forecast horizon mismatch.")

    if result["station"] != station:
        raise ValueError("Forecast station mismatch.")

    return result


def concentration_to_category(value):

    if value is None or pd.isna(value):
        return None

    if value <= 35:
        return "Excellent"

    if value <= 75:
        return "Good"

    if value <= 115:
        return "Lightly Polluted"

    if value <= 150:
        return "Moderately Polluted"

    if value <= 250:
        return "Heavily Polluted"

    return "Severely Polluted"
