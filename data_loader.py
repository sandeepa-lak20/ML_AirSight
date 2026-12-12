
from pathlib import Path

import pandas as pd
import streamlit as st


BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "AirSight_Basic_Cleaned.csv"

SUPPORTED_STATIONS = (
    "Aotizhongxin",
    "Changping",
    "Dingling",
    "Dongsi",
    "Guanyuan",
    "Gucheng",
    "Huairou",
    "Nongzhanguan",
    "Shunyi",
    "Tiantan",
    "Wanliu",
    "Wanshouxigong",
)

NUMERICAL_COLUMNS = [
    "PM2.5", "PM10", "SO2", "NO2", "CO", "O3",
    "TEMP", "PRES", "DEWP", "RAIN", "WSPM",
]

RAW_COLUMNS = [
    "station",
    "datetime",
    *NUMERICAL_COLUMNS,
    "wd",
]

EXPECTED_START = pd.Timestamp("2013-03-01 00:00:00")
EXPECTED_END = pd.Timestamp("2017-02-28 23:00:00")


@st.cache_data(show_spinner=False)
def load_historical_data():

    if not DATA_PATH.is_file():
        raise FileNotFoundError(
            f"Historical dataset not found: {DATA_PATH}"
        )

    df = pd.read_csv(DATA_PATH)

    missing_columns = set(RAW_COLUMNS) - set(df.columns)

    if missing_columns:
        raise ValueError(
            f"Missing columns: {sorted(missing_columns)}"
        )

    if df.shape != (420768, 18):
        raise ValueError(
            f"Unexpected dataset shape: {df.shape}"
        )

    df["datetime"] = pd.to_datetime(
        df["datetime"], errors="raise"
    )

    if df["datetime"].isna().any():
        raise ValueError("Missing timestamps detected.")

    if df["datetime"].dt.tz is not None:
        raise ValueError("Expected timezone-naive Beijing timestamps.")

    if df.duplicated(["station", "datetime"]).any():
        raise ValueError("Duplicate station-hour records detected.")

    if df["station"].isna().any():
        raise ValueError("Missing station identifiers.")

    if set(df["station"].unique()) != set(SUPPORTED_STATIONS):
        raise ValueError("Unexpected monitoring stations.")

    for column in NUMERICAL_COLUMNS:
        df[column] = pd.to_numeric(
            df[column], errors="raise"
        )

    df = df.sort_values(
        ["station", "datetime"]
    ).reset_index(drop=True)

    expected_hours = pd.date_range(
        EXPECTED_START,
        EXPECTED_END,
        freq="h",
    )

    for station, group in df.groupby("station"):
        actual_hours = pd.DatetimeIndex(group["datetime"])

        if not actual_hours.equals(expected_hours):
            raise ValueError(
                f"Hourly continuity check failed: {station}"
            )

    return df


def get_station_data(df, station):

    if station not in SUPPORTED_STATIONS:
        raise ValueError(f"Unsupported station: {station}")

    return (
        df.loc[df["station"] == station]
        .sort_values("datetime")
        .copy()
    )


def get_observation_window(df, station, forecast_time):

    forecast_time = pd.Timestamp(forecast_time)

    if pd.isna(forecast_time):
        raise ValueError("Invalid forecast timestamp.")

    if forecast_time.tzinfo is not None:
        raise ValueError("Use Beijing local time without timezone offset.")

    if forecast_time != forecast_time.floor("h"):
        raise ValueError("Forecast time must be an exact hour.")

    station_data = get_station_data(df, station)

    start_time = forecast_time - pd.Timedelta(hours=24)

    observations = station_data.loc[
        (station_data["datetime"] >= start_time)
        & (station_data["datetime"] <= forecast_time),
        RAW_COLUMNS,
    ].copy()

    if observations.empty:
        raise ValueError("No observations available.")

    if not observations["datetime"].eq(forecast_time).any():
        raise ValueError("Forecast issuance observation is missing.")

    return observations.reset_index(drop=True)


def get_actual_next_hour(df, station, forecast_time):

    target_time = (
        pd.Timestamp(forecast_time)
        + pd.Timedelta(hours=1)
    )

    actual = df.loc[
        (df["station"] == station)
        & (df["datetime"] == target_time),
        "PM2.5",
    ]

    if actual.empty or pd.isna(actual.iloc[0]):
        return None

    return float(actual.iloc[0])
