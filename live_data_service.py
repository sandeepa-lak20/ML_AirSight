
import json
import unicodedata

from urllib.parse import urlencode
from urllib.request import urlopen

import numpy as np
import pandas as pd


# ==================================================
# 1. API CONFIGURATION
# ==================================================

AIR_QUALITY_URL = (
    "https://air-quality-api.open-meteo.com/v1/air-quality"
)

WEATHER_URL = (
    "https://api.open-meteo.com/v1/forecast"
)

TIMEZONE = "Asia/Shanghai"


# ==================================================
# 2. VARIABLE MAPPING
# ==================================================

AIR_QUALITY_MAPPING = {
    "pm2_5": "PM2.5",
    "pm10": "PM10",
    "sulphur_dioxide": "SO2",
    "nitrogen_dioxide": "NO2",
    "carbon_monoxide": "CO",
    "ozone": "O3",
}

WEATHER_MAPPING = {
    "temperature_2m": "TEMP",
    "surface_pressure": "PRES",
    "dew_point_2m": "DEWP",
    "rain": "RAIN",
    "wind_speed_10m": "WSPM",
    "wind_direction_10m": "wind_direction",
}


# ==================================================
# 3. EXPECTED API UNITS
# ==================================================

AIR_QUALITY_EXPECTED_UNITS = {
    "pm2_5": "µg/m³",
    "pm10": "µg/m³",
    "sulphur_dioxide": "µg/m³",
    "nitrogen_dioxide": "µg/m³",
    "carbon_monoxide": "µg/m³",
    "ozone": "µg/m³",
}

WEATHER_EXPECTED_UNITS = {
    "temperature_2m": "°C",
    "surface_pressure": "hPa",
    "dew_point_2m": "°C",
    "rain": "mm",
    "wind_speed_10m": "m/s",
    "wind_direction_10m": "°",
}

COMPASS_DIRECTIONS = [
    "N", "NNE", "NE", "ENE",
    "E", "ESE", "SE", "SSE",
    "S", "SSW", "SW", "WSW",
    "W", "WNW", "NW", "NNW",
]


# ==================================================
# 4. WIND DIRECTION CONVERSION
# ==================================================

def degrees_to_compass(value):

    if pd.isna(value):
        return "Unknown"

    value = float(value)

    if not np.isfinite(value) or not 0 <= value <= 360:

        raise ValueError(
            "Invalid wind direction."
        )

    index = int(
        (value + 11.25) // 22.5
    ) % 16

    return COMPASS_DIRECTIONS[index]


# ==================================================
# 5. API REQUEST HELPER
# ==================================================

def fetch_json(url, params):

    request_url = f"{url}?{urlencode(params)}"

    with urlopen(
        request_url,
        timeout=30,
    ) as response:

        payload = json.loads(
            response.read().decode("utf-8")
        )

    if not isinstance(payload, dict):

        raise ValueError(
            "Invalid API response structure."
        )

    if payload.get("error"):

        raise RuntimeError(
            payload.get(
                "reason",
                "API request failed.",
            )
        )

    if not isinstance(
        payload.get("hourly"),
        dict,
    ):

        raise ValueError(
            "API hourly data is unavailable."
        )

    if payload.get("utc_offset_seconds") != 28800:

        raise ValueError(
            "Unexpected API timezone offset."
        )

    return payload


# ==================================================
# 6. API UNIT VALIDATION
# ==================================================

def validate_api_units(
    payload,
    expected_units,
    source_name,
):

    actual_units = payload.get("hourly_units")

    if not isinstance(actual_units, dict):

        raise ValueError(
            f"{source_name}: "
            "API unit metadata is missing."
        )

    for variable, expected_unit in expected_units.items():

        actual_unit = actual_units.get(variable)

        if not isinstance(actual_unit, str):

            raise ValueError(
                f"{source_name}: Missing or invalid "
                f"unit for {variable}."
            )

        # Normalize equivalent Unicode representations.
        #
        # Micro Sign: U+00B5
        # Greek Small Letter Mu: U+03BC
        #
        # Both represent the same micro prefix.
        # This does not convert measurement units.

        normalized_actual = unicodedata.normalize(
            "NFKC",
            actual_unit,
        ).strip()

        normalized_expected = unicodedata.normalize(
            "NFKC",
            expected_unit,
        ).strip()

        if normalized_actual != normalized_expected:

            raise ValueError(
                f"{source_name}: Unit mismatch for "
                f"{variable}. Expected {expected_unit}, "
                f"received {actual_unit}."
            )

    if actual_units.get("time") != "iso8601":

        raise ValueError(
            f"{source_name}: "
            "Unexpected timestamp format."
        )


# ==================================================
# 7. API HOURLY DATA VALIDATION
# ==================================================

def validate_hourly_data(
    payload,
    variable_mapping,
    source_name,
):

    hourly = payload.get("hourly")

    if not isinstance(hourly, dict):

        raise ValueError(
            f"{source_name}: Missing hourly data."
        )

    required_columns = [
        "time",
        *variable_mapping.keys(),
    ]

    missing_columns = [
        column
        for column in required_columns
        if column not in hourly
    ]

    if missing_columns:

        raise ValueError(
            f"{source_name}: Missing variables: "
            f"{missing_columns}"
        )

    # Validate response arrays.

    for column in required_columns:

        if not isinstance(hourly[column], list):

            raise ValueError(
                f"{source_name}: "
                f"Invalid array for {column}."
            )

    expected_length = len(hourly["time"])

    if expected_length == 0:

        raise ValueError(
            f"{source_name}: Empty hourly response."
        )

    for column in required_columns:

        if len(hourly[column]) != expected_length:

            raise ValueError(
                f"{source_name}: Inconsistent array "
                f"length for {column}."
            )

    # Construct DataFrame using required variables.

    df = pd.DataFrame({
        column: hourly[column]
        for column in required_columns
    })

    # Validate timestamps.

    df["time"] = pd.to_datetime(
        df["time"],
        errors="raise",
    )

    if df["time"].isna().any():

        raise ValueError(
            f"{source_name}: Missing timestamps."
        )

    if df["time"].dt.tz is not None:

        raise ValueError(
            f"{source_name}: Expected timezone-naive "
            "Beijing local timestamps."
        )

    if not df["time"].eq(
        df["time"].dt.floor("h")
    ).all():

        raise ValueError(
            f"{source_name}: Non-hourly timestamps."
        )

    if df["time"].duplicated().any():

        raise ValueError(
            f"{source_name}: Duplicate timestamps."
        )

    # Validate numerical measurements.
    # Missing numerical values are preserved as NaN
    # for CatBoost native missing-value handling.

    for column in variable_mapping:

        df[column] = pd.to_numeric(
            df[column],
            errors="raise",
        ).astype(float)

        if np.isinf(
            df[column].to_numpy()
        ).any():

            raise ValueError(
                f"{source_name}: Infinite values "
                f"detected in {column}."
            )

    return df.rename(
        columns=variable_mapping
    )


# ==================================================
# 8. LIVE DATA RETRIEVAL
# ==================================================

def fetch_live_data(latitude, longitude):

    common_params = {
        "latitude": latitude,
        "longitude": longitude,
        "timezone": TIMEZONE,
        "past_days": 2,
        "forecast_days": 1,
    }

    # --------------------------------------------------
    # 8.1 Retrieve air quality estimates
    # --------------------------------------------------

    air_quality = fetch_json(
        AIR_QUALITY_URL,
        {
            **common_params,
            "hourly": ",".join(
                AIR_QUALITY_MAPPING
            ),
        },
    )

    # Validate air quality measurement units.

    validate_api_units(
        air_quality,
        AIR_QUALITY_EXPECTED_UNITS,
        "Air Quality API",
    )

    # Validate air quality data structure.

    aq_df = validate_hourly_data(
        air_quality,
        AIR_QUALITY_MAPPING,
        "Air Quality API",
    )

    # --------------------------------------------------
    # 8.2 Retrieve weather estimates
    # --------------------------------------------------

    weather = fetch_json(
        WEATHER_URL,
        {
            **common_params,
            "hourly": ",".join(
                WEATHER_MAPPING
            ),
            "temperature_unit": "celsius",
            "wind_speed_unit": "ms",
            "precipitation_unit": "mm",
        },
    )

    # Validate weather measurement units.

    validate_api_units(
        weather,
        WEATHER_EXPECTED_UNITS,
        "Weather API",
    )

    # Validate weather data structure.

    weather_df = validate_hourly_data(
        weather,
        WEATHER_MAPPING,
        "Weather API",
    )

    # --------------------------------------------------
    # 8.3 Merge air quality and weather records
    # --------------------------------------------------

    df = aq_df.merge(
        weather_df,
        on="time",
        how="inner",
        validate="one_to_one",
    )

    df = df.rename(
        columns={
            "time": "datetime"
        }
    )

    # --------------------------------------------------
    # 8.4 Convert wind direction
    # --------------------------------------------------

    df["wd"] = df["wind_direction"].apply(
        degrees_to_compass
    )

    df = df.drop(
        columns=["wind_direction"]
    )

    df = df.sort_values(
        "datetime"
    ).reset_index(drop=True)

    # --------------------------------------------------
    # 8.5 Exclude future valid timestamps
    # --------------------------------------------------

    # Use the current Beijing clock-hour estimate.
    # These are model-derived gridded estimates,
    # not completed station sensor observations.

    now = pd.Timestamp.now(
        tz=TIMEZONE
    )

    cutoff = now.floor(
        "h"
    ).tz_localize(None)

    df = df.loc[
        df["datetime"] <= cutoff
    ].copy()

    if df.empty:

        raise ValueError(
            "No eligible API records available."
        )

    return df.reset_index(drop=True)


# ==================================================
# 9. LATEST 25-HOUR INPUT WINDOW
# ==================================================

def get_latest_window(df):

    if df.empty:

        raise ValueError(
            "Live dataset is empty."
        )

    issuance_time = df["datetime"].max()

    # --------------------------------------------------
    # 9.1 Validate current-hour availability
    # --------------------------------------------------

    now = pd.Timestamp.now(
        tz=TIMEZONE
    ).tz_localize(None)

    expected_issuance = now.floor("h")

    if issuance_time != expected_issuance:

        raise ValueError(
            "Current-hour API estimate is unavailable."
        )

    # --------------------------------------------------
    # 9.2 Ensure forecast target is in the future
    # --------------------------------------------------

    target_time = (
        issuance_time
        + pd.Timedelta(hours=1)
    )

    if target_time <= now:

        raise ValueError(
            "Forecast target has already elapsed."
        )

    # --------------------------------------------------
    # 9.3 Select current hour and previous 24 hours
    # --------------------------------------------------

    start_time = (
        issuance_time
        - pd.Timedelta(hours=24)
    )

    window = df.loc[
        (df["datetime"] >= start_time)
        & (df["datetime"] <= issuance_time)
    ].copy()

    window = window.sort_values(
        "datetime"
    ).reset_index(drop=True)

    # --------------------------------------------------
    # 9.4 Verify complete hourly continuity
    # --------------------------------------------------

    expected_hours = pd.date_range(
        start_time,
        issuance_time,
        freq="h",
    )

    if not pd.DatetimeIndex(
        window["datetime"]
    ).equals(expected_hours):

        raise ValueError(
            "Complete 25-hour context is unavailable."
        )

    return window, issuance_time
