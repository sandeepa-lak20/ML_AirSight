
"""AirSight causal hourly feature construction."""

import numpy as np
import pandas as pd


RAW_NUMERICAL_FEATURES = [
    "PM2.5", "PM10", "SO2", "NO2", "CO", "O3",
    "TEMP", "PRES", "DEWP", "RAIN", "WSPM"
]

LAG_HOURS = [1, 3, 6, 24]

ROLLING_WINDOWS = [3, 24]

LAG_FEATURES = [
    f"pm25_lag_{lag}"
    for lag in LAG_HOURS
]

ROLLING_FEATURES = [
    f"pm25_roll_{window}h"
    for window in ROLLING_WINDOWS
]

CYCLICAL_FEATURES = [
    "hour_sin", "hour_cos",
    "month_sin", "month_cos"
]

CATEGORICAL_FEATURES = [
    "station", "wd"
]

TEMPORAL_FEATURES = (
    LAG_FEATURES
    + ROLLING_FEATURES
    + CYCLICAL_FEATURES
)

FEATURE_ORDER = (
    RAW_NUMERICAL_FEATURES
    + TEMPORAL_FEATURES
    + CATEGORICAL_FEATURES
)

RAW_INPUT_COLUMNS = [
    "station",
    "datetime",
    *RAW_NUMERICAL_FEATURES,
    "wd"
]

SUPPORTED_STATIONS = ['Aotizhongxin', 'Changping', 'Dingling', 'Dongsi', 'Guanyuan', 'Gucheng', 'Huairou', 'Nongzhanguan', 'Shunyi', 'Tiantan', 'Wanliu', 'Wanshouxigong']


def validate_hourly_observations(observations):
    """Validate raw observations without numerical imputation."""

    if not isinstance(observations, pd.DataFrame):
        raise TypeError("Observations must be a DataFrame.")

    if observations.empty:
        raise ValueError("No observations supplied.")

    if observations.columns.duplicated().any():
        raise ValueError("Duplicate input column names.")

    missing_columns = (
        set(RAW_INPUT_COLUMNS)
        - set(observations.columns)
    )

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {sorted(missing_columns)}"
        )

    frame = observations[RAW_INPUT_COLUMNS].copy()

    if frame["station"].isna().any():
        raise ValueError("Missing station identifier.")

    frame["station"] = frame["station"].astype(str)

    unsupported = (
        set(frame["station"])
        - set(SUPPORTED_STATIONS)
    )

    if unsupported:
        raise ValueError(
            f"Unsupported stations: {sorted(unsupported)}"
        )

    frame["datetime"] = pd.to_datetime(
        frame["datetime"],
        errors="raise"
    )

    if frame["datetime"].isna().any():
        raise ValueError("Missing timestamp.")

    if frame["datetime"].dt.tz is not None:
        raise ValueError(
            "Use timezone-naive Beijing local timestamps."
        )

    if not frame["datetime"].eq(
        frame["datetime"].dt.floor("h")
    ).all():
        raise ValueError(
            "Timestamps must be aligned to exact hours."
        )

    if frame.duplicated(
        ["station", "datetime"]
    ).any():
        raise ValueError(
            "Duplicate station-hour observations."
        )

    for feature in RAW_NUMERICAL_FEATURES:

        frame[feature] = pd.to_numeric(
            frame[feature],
            errors="raise"
        ).astype(float)

        if np.isinf(
            frame[feature].to_numpy()
        ).any():
            raise ValueError(
                f"Infinite numerical value: {feature}"
            )

    frame["wd"] = (
        frame["wd"]
        .astype(object)
        .where(frame["wd"].notna(), "Unknown")
        .astype(str)
    )

    return (
        frame
        .sort_values(["station", "datetime"])
        .reset_index(drop=True)
    )


def build_temporal_features(observations):
    """Construct causal features for supplied station-hour rows."""

    frame = validate_hourly_observations(observations)

    station_results = []

    for station, group in frame.groupby(
        "station",
        sort=True
    ):

        group = group.set_index("datetime").sort_index()

        observed_times = group.index.copy()

        hourly_index = pd.date_range(
            start=observed_times.min(),
            end=observed_times.max(),
            freq="h",
            name="datetime"
        )

        hourly = group.reindex(hourly_index)

        hourly["station"] = station

        pm25 = hourly["PM2.5"]

        # Exact hourly lags after hourly reindexing.
        for lag in LAG_HOURS:
            hourly[f"pm25_lag_{lag}"] = pm25.shift(lag)

        # Complete trailing windows, including current hour.
        for window in ROLLING_WINDOWS:

            hourly[f"pm25_roll_{window}h"] = (
                pm25.rolling(
                    window=window,
                    min_periods=window
                ).mean()
            )

        hour = hourly.index.hour
        month = hourly.index.month

        hourly["hour_sin"] = np.sin(
            2 * np.pi * hour / 24
        )

        hourly["hour_cos"] = np.cos(
            2 * np.pi * hour / 24
        )

        hourly["month_sin"] = np.sin(
            2 * np.pi * (month - 1) / 12
        )

        hourly["month_cos"] = np.cos(
            2 * np.pi * (month - 1) / 12
        )

        # Inserted missing hours support feature alignment.
        # They are not returned as observed forecast rows.
        result = (
            hourly.loc[observed_times, FEATURE_ORDER]
            .reset_index()
        )

        station_results.append(result)

    result = (
        pd.concat(station_results, ignore_index=True)
        .sort_values(["datetime", "station"])
        .reset_index(drop=True)
    )

    return result[["datetime"] + FEATURE_ORDER]


def build_features_at_time(
    observations,
    station,
    forecast_time
):
    """Construct one forecast row using only information through t."""

    if station not in SUPPORTED_STATIONS:
        raise ValueError("Unsupported forecast station.")

    forecast_time = pd.Timestamp(forecast_time)

    if pd.isna(forecast_time):
        raise ValueError("Invalid forecast timestamp.")

    if forecast_time.tzinfo is not None:
        raise ValueError(
            "Use timezone-naive Beijing local timestamps."
        )

    if forecast_time != forecast_time.floor("h"):
        raise ValueError(
            "Forecast timestamp must be an exact hour."
        )

    frame = validate_hourly_observations(observations)

    history = frame.loc[
        frame["station"].eq(station)
        & frame["datetime"].le(forecast_time)
        & frame["datetime"].ge(
            forecast_time - pd.Timedelta(hours=24)
        )
    ].copy()

    if not history["datetime"].eq(forecast_time).any():
        raise ValueError(
            "Current-hour observation row is required."
        )

    features = build_temporal_features(history)

    selected = features.loc[
        features["datetime"].eq(forecast_time)
    ].copy()

    if len(selected) != 1:
        raise RuntimeError(
            "Expected exactly one forecast feature row."
        )

    warnings = []

    if selected["PM2.5"].isna().any():
        warnings.append("Current PM2.5 measurement is missing.")

    if len(history) < 25:
        warnings.append(
            "Incomplete 25-hour observation context."
        )

    numerical_features = (
        RAW_NUMERICAL_FEATURES
        + TEMPORAL_FEATURES
    )

    missing_features = [
        feature
        for feature in numerical_features
        if selected[feature].isna().any()
    ]

    if missing_features:
        warnings.append(
            "Missing numerical features: "
            + ", ".join(missing_features)
        )

    if selected["wd"].iloc[0] == "Unknown":
        warnings.append("Wind direction is unavailable or unknown.")

    return {
        "features": selected[FEATURE_ORDER].reset_index(drop=True),
        "station": station,
        "forecast_issuance_time": forecast_time,
        "forecast_target_time": (
            forecast_time + pd.Timedelta(hours=1)
        ),
        "input_quality_warnings": warnings
    }
