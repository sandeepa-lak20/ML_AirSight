# AirSight — Verified Inference Deployment Package

## Purpose

AirSight forecasts the next-hour PM2.5 concentration
category using a frozen CatBoost classification model.

This is a research prototype for historical replay,
not an official AQI forecasting service.

## Model

- Model ID: M10
- Model family: CatBoost
- Trees: 505
- Input features: 23
- Output classes: 6
- Forecast horizon: 1 hour
- Supported monitoring stations: 12

## Verified runtime

Python: 3.13.18

Install the pinned inference dependencies:

    python -m pip install -r requirements.txt

Run the standalone package smoke test:

    python smoke_test.py

Only the recorded runtime has been verified.
Other Python versions and operating systems require
compatibility testing.

## Application integration

Keep the model, inference contract, and Python modules
in the deployment directory.

Example:

    from pathlib import Path
    import pandas as pd
    from airsight_inference import AirSightPredictor

    base = Path.cwd()

    predictor = AirSightPredictor(
        model_path=base / "AirSight_Final_M10.joblib",
        contract_path=base /
            "AirSight_Final_Inference_Contract.json"
    )

    observations = pd.read_csv(
        base / "sample_observations.csv",
        parse_dates=["datetime"]
    )

    result = predictor.predict_at_time(
        observations=observations,
        station="Aotizhongxin",
        forecast_time="2016-06-15 12:00:00"
    )

    print(result)

## Input requirements

Use hourly observations from a supported monitoring
station, with measurements available at forecast time.

Required columns:

station, datetime, PM2.5, PM10, SO2, NO2, CO, O3, TEMP, PRES, DEWP, RAIN, WSPM, wd

Provide the current-hour observation and, where
available, the preceding 24 hourly observations.

Use timezone-naive Beijing local timestamps.
The application must not pass future observations
as available historical input.

Missing numerical measurements are represented by NaN.
Missing wind direction is represented by Unknown.

The predictor generates input quality warnings for
missing measurements and incomplete history.

## Supported stations

- Aotizhongxin
- Changping
- Dingling
- Dongsi
- Guanyuan
- Gucheng
- Huairou
- Nongzhanguan
- Shunyi
- Tiantan
- Wanliu
- Wanshouxigong

## PM2.5 concentration categories

| Category | Hourly PM2.5 concentration (ug/m3) |
|---|---|
| Excellent | <= 35 |
| Good | > 35 and <= 75 |
| Lightly Polluted | > 75 and <= 115 |
| Moderately Polluted | > 115 and <= 150 |
| Heavily Polluted | > 150 and <= 250 |
| Severely Polluted | > 250 |

These categories adapt concentration breakpoints to
the hourly forecasting task. They do not represent
official AQI calculations.

## Research performance

- Mean development CV Macro F1: 0.796482
- Chronological holdout accuracy: 0.851909
- Chronological holdout Macro F1: 0.815450

The holdout period had previously been evaluated in
preliminary experiments and is not a strictly untouched
independent test dataset.

## Implementation verification

- Historical feature parity: 411,996 observations
- Feature values compared: 9,475,908
- Historical prediction replay: 61,827 observations
- Predicted label mismatches: 0
- Probability values compared: 370,962
- Probability mismatches: 0
- Raw historical forecasts: 120/120 passed
- Specified edge-case tests: 27/27 passed

## Limitations

- Live operational validation has not been performed.
- Model probabilities are uncalibrated.
- Sudden pollution onset detection is limited.
- Missing measurements can reduce predictive reliability.
- Physical measurement ranges and live sensor latency
  have not been comprehensively validated.
- Unsupported monitoring stations must be rejected.
- Historical demonstrations must be labelled as replay.
- This is not an official AQI or public health alert.

## Artifact integrity

Deployment_Manifest.csv contains SHA256 checksums for
the deployment files, excluding the manifest itself.

Only load trusted model artifacts from the verified
deployment package. Joblib files must not be accepted
from untrusted application users.

## Application development

The Streamlit user interface is developed separately.
Reuse AirSightPredictor rather than reimplementing
feature engineering or model prediction logic.
