
import numpy as np
import pandas as pd

from station_config import get_station_coordinates

from live_data_service import (
    fetch_live_data,
    get_latest_window,
    TIMEZONE,
)

from prediction_service import (
    generate_forecast,
    concentration_to_category,
    CLASS_NAMES,
)


# ==================================================
# 1. REQUIRED LIVE INPUT COLUMNS
# ==================================================

REQUIRED_COLUMNS = [
    "station",
    "datetime",
    "PM2.5",
    "PM10",
    "SO2",
    "NO2",
    "CO",
    "O3",
    "TEMP",
    "PRES",
    "DEWP",
    "RAIN",
    "WSPM",
    "wd",
]

NUMERICAL_COLUMNS = REQUIRED_COLUMNS[2:-1]


# ==================================================
# 2. LIVE INPUT VALIDATION
# ==================================================

def validate_live_window(window, station, issuance_time):

    if list(window.columns) != REQUIRED_COLUMNS:
        raise ValueError(
            "Unexpected live input columns."
        )

    if len(window) != 25:
        raise ValueError(
            "Exactly 25 hourly records are required."
        )

    if not window["station"].eq(station).all():
        raise ValueError(
            "Station mismatch in live input."
        )

    if window["datetime"].duplicated().any():
        raise ValueError(
            "Duplicate live timestamps detected."
        )

    expected_hours = pd.date_range(
        issuance_time - pd.Timedelta(hours=24),
        issuance_time,
        freq="h",
    )

    if not pd.DatetimeIndex(
        window["datetime"]
    ).equals(expected_hours):
        raise ValueError(
            "Invalid hourly input continuity."
        )

    for column in NUMERICAL_COLUMNS:

        window[column] = pd.to_numeric(
            window[column],
            errors="raise",
        )

    if np.isinf(
        window[NUMERICAL_COLUMNS].to_numpy(
            dtype=float
        )
    ).any():
        raise ValueError(
            "Infinite numerical values detected."
        )

    if window["datetime"].max() > issuance_time:
        raise ValueError(
            "Future input timestamps detected."
        )

    return window


# ==================================================
# 3. EXPERIMENTAL LIVE FORECAST
# ==================================================

def generate_live_forecast(station):

    # Resolve historical station coordinates.
    latitude, longitude = get_station_coordinates(
        station
    )

    # Retrieve current API estimates.
    live_data = fetch_live_data(
        latitude,
        longitude,
    )

    window, issuance_time = get_latest_window(
        live_data
    )

    # Assign the geographic station proxy.
    window.insert(0, "station", station)

    window = validate_live_window(
        window,
        station,
        issuance_time,
    )

    # Use the existing frozen prediction pipeline.
    result = generate_forecast(
        window,
        station,
        issuance_time,
    )

    # Verify forecast horizon.
    target_time = pd.Timestamp(
        result["forecast_target_time"]
    )

    expected_target = (
        issuance_time + pd.Timedelta(hours=1)
    )

    if target_time != expected_target:
        raise RuntimeError(
            "Unexpected forecast target."
        )

    # Check target freshness AFTER model inference.
    generated_at = pd.Timestamp.now(
        tz=TIMEZONE
    )

    now = generated_at.tz_localize(None)

    if target_time <= now:
        raise RuntimeError(
            "Forecast target elapsed during inference. "
            "Please generate a new forecast."
        )

    # Verify probability output.
    probabilities = result["class_probabilities"]

    if set(probabilities) != set(CLASS_NAMES):
        raise RuntimeError(
            "Unexpected forecast classes."
        )

    probability_values = np.array(
        list(probabilities.values()),
        dtype=float,
    )

    if not np.isfinite(probability_values).all():
        raise RuntimeError(
            "Invalid probability values."
        )

    if (
        (probability_values < 0).any()
        or (probability_values > 1).any()
    ):
        raise RuntimeError(
            "Probabilities outside valid range."
        )

    if not np.isclose(
        probability_values.sum(),
        1.0,
        atol=1e-6,
        rtol=0,
    ):
        raise RuntimeError(
            "Invalid probability distribution."
        )

    # Current API-estimated PM2.5.
    current_pm25 = window.iloc[-1]["PM2.5"]

    current_pm25 = (
        None
        if pd.isna(current_pm25)
        else float(current_pm25)
    )

    # Add live-specific metadata.
    result.update({
        "mode": "Experimental Live Forecast",

        "data_source": "Open-Meteo",

        "data_type": "Model-derived gridded estimates",

        "station_sensor_data": False,

        "live_accuracy_validated": False,

        "station_coordinates": {
            "latitude": latitude,
            "longitude": longitude,
        },

        "generated_at": generated_at.isoformat(),

        "input_timestamp_age_minutes": round(
            (now - issuance_time).total_seconds() / 60,
            2,
        ),

        "minutes_until_target": round(
            (target_time - now).total_seconds() / 60,
            2,
        ),

        "current_pm25_estimate": current_pm25,

        "current_estimated_category":
            concentration_to_category(current_pm25),

        "input_record_count": len(window),

        "missing_input_values": int(
            window.isna().sum().sum()
        ),

        "live_interpretation_warning": (
            "Experimental forecast using model-derived "
            "Open-Meteo estimates, not direct monitoring "
            "station measurements. Historical model "
            "performance does not establish live accuracy."
        ),
    })

    return result, window
