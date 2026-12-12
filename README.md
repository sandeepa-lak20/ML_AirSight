# AirSight

## Next-Hour PM2.5 Concentration Category Forecasting System

AirSight is a machine learning research prototype designed to forecast next-hour PM2.5 concentration categories for 12 monitoring station locations in Beijing, China.

The application integrates a trained CatBoost classification model with an interactive Streamlit dashboard, supporting historical replay and experimental live forecasting.

## 1. Project Objectives

- Forecast the PM2.5 concentration category one hour ahead.
- Evaluate machine learning performance against a persistence baseline.
- Provide an interactive interface for exploring forecasts.
- Communicate prediction uncertainty and scientific limitations.
- Demonstrate the practical integration of a trained machine learning model into a software application.

## 2. Application Features

### Historical Replay

- Historical air quality and meteorological data from March 2013 to February 2017.
- Selection of monitoring station, date and hour.
- Next-hour PM2.5 concentration category prediction.
- Six-class model probability distribution.
- Historical PM2.5 trend visualization.
- Comparison with the actual next-hour concentration category.
- Input quality warnings.

Historical Replay is a retrospective demonstration. Predictions for dates within the training period should not be interpreted as independent out-of-sample forecasts.

### Experimental Live Forecast

- Air quality and meteorological data retrieval through Open-Meteo APIs.
- Location-based forecasting for 12 supported Beijing stations.
- Automatic construction of temporal input features.
- Manual and automatic hourly forecasting.
- Beijing local time display.
- Forecast countdown and expiration handling.
- API measurement unit validation.
- Missing data and input quality warnings.
- Network failure handling and manual recovery.

Live inputs are model-derived gridded estimates, not direct monitoring station measurements. Live forecasting accuracy has not been independently validated.

Automatic forecasting requires an active Streamlit application session.

## 3. Machine Learning Model

- Model: Primary CatBoost Classifier
- Model identifier: M10
- Forecast horizon: 1 hour
- Input features: 23
- Output classes: 6
- Training iterations: 505
- Final development observations: 350,169
- Evaluation holdout observations: 61,827

The deployment model was selected using chronological cross-validation results before final unified holdout evaluation.

Six machine learning model families were investigated:

- Logistic Regression
- Decision Tree
- Random Forest
- XGBoost
- CatBoost
- LightGBM

A persistence baseline was included for comparative evaluation.

## 4. PM2.5 Concentration Categories

| Category | PM2.5 concentration (µg/m³) |
|---|---|
| Excellent | ≤ 35 |
| Good | > 35 and ≤ 75 |
| Lightly Polluted | > 75 and ≤ 115 |
| Moderately Polluted | > 115 and ≤ 150 |
| Heavily Polluted | > 150 and ≤ 250 |
| Severely Polluted | > 250 |

These thresholds are adapted from Chinese 24-hour PM2.5 concentration breakpoints and applied to hourly concentrations for research purposes.

The predicted categories are not official Air Quality Index (AQI) values.

## 5. Historical Model Performance

| Metric | Primary CatBoost |
|---|---:|
| Mean cross-validation Macro F1 | 79.65% |
| Holdout Accuracy | 85.19% |
| Holdout Macro F1 | 81.55% |
| Holdout Weighted F1 | 85.21% |
| Holdout Balanced Accuracy | 81.77% |
| Severe Pollution Recall | 90.67% |
| High Pollution Event Recall | 93.28% |

The persistence baseline achieved a holdout Macro F1 of 79.83%.

CatBoost improved holdout Macro F1 by approximately 1.71 percentage points compared with persistence.

The chronological holdout period had been previously evaluated during earlier research activities. Therefore, these results should not be described as an untouched independent test evaluation.

Historical performance does not establish prospective live forecasting accuracy.

## 6. Supported Monitoring Station Locations

1. Aotizhongxin
2. Changping
3. Dingling
4. Dongsi
5. Guanyuan
6. Gucheng
7. Huairou
8. Nongzhanguan
9. Shunyi
10. Tiantan
11. Wanliu
12. Wanshouxigong

In Experimental Live Forecast mode, station names identify geographic locations used for gridded API data retrieval rather than verified direct sensor feeds.

## 7. Technology Stack

- Python 3.13
- Streamlit
- CatBoost
- NumPy
- Pandas
- SciPy
- Scikit-learn
- Joblib
- Plotly
- Open-Meteo APIs

The application was developed and tested on Windows using Visual Studio Code and a Python virtual environment.

## 8. Project Structure

```text
AirSight_App/
├── app.py
├── data_loader.py
├── prediction_service.py
├── live_data_service.py
├── live_prediction_service.py
├── station_config.py
├── requirements.txt
├── README.md
├── .streamlit/
│   └── config.toml
├── backend/
│   ├── AirSight_Final_M10.joblib
│   ├── AirSight_Final_Inference_Contract.json
│   ├── AirSight_Final_Inference_Verification.json
│   ├── airsight_features.py
│   ├── airsight_inference.py
│   ├── Deployment_Manifest.csv
│   ├── requirements.txt
│   ├── README.md
│   ├── sample_forecast.json
│   ├── sample_observations.csv
│   └── smoke_test.py
├── data/
│   └── AirSight_Basic_Cleaned.csv
└── tests/
    ├── test_application.py
    ├── test_live_data_service.py
    ├── final_regression_test_results.txt
    ├── final_automated_test_results.txt
    └── final_acceptance_test_results.txt
```

## 9. Installation

### Prerequisites

- Python 3.13
- Internet connection for initial dependency installation.
- Internet connection for Experimental Live Forecast mode.

The application was tested using Python 3.13.9 on Windows.

Open a PowerShell terminal in the application root directory.

### Create a virtual environment

```powershell
py -3.13 -m venv .venv
```

### Install dependencies

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### Verify dependency compatibility

```powershell
.\.venv\Scripts\python.exe -m pip check
```

Expected result:

```text
No broken requirements found.
```

## 10. Running the Application

Execute the following command from the application root directory:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Open the local application URL displayed in the terminal, normally:

http://localhost:8501

Historical Replay can operate without an internet connection after the required dependencies have been installed.

Experimental Live Forecast requires access to Open-Meteo APIs.

## 11. Application Usage

### Historical Replay

1. Select Historical Replay mode.
2. Select a monitoring station.
3. Select a supported historical date and hour.
4. Generate the forecast.
5. Review the predicted category and model probabilities.
6. Examine the historical trend and actual next-hour outcome.

### Experimental Live Forecast

1. Select Experimental Live Forecast mode.
2. Select a supported station location.
3. Fetch data and generate a forecast.
4. Review the forecast target time and predicted category.
5. Examine the input quality warnings and probability distribution.
6. Optionally enable automatic hourly forecasting.

All forecast timestamps use Beijing local time (Asia/Shanghai).

## 12. Application Testing

Final automated testing results:

| Test group | Passed |
|---|---:|
| Historical application regression tests | 14/14 |
| Live data service validation tests | 27/27 |
| Total automated tests | 41/41 |
| Manual acceptance tests | 16/16 |

Automated test execution time: 6.361 seconds.

Process exit code: 0.

Run the complete automated test suite using:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_*.py" -v
```

Run the standalone backend smoke test using:

```powershell
.\.venv\Scripts\python.exe backend\smoke_test.py
```

Testing evidence is available in the tests directory.

Manual acceptance testing covered historical forecasting, live API integration, automatic forecasting, forecast expiration, network failure recovery and scientific warning displays.

## 13. Historical Reference Forecast

The following inputs can be used to verify the historical inference pipeline:

- Station: Aotizhongxin
- Date: 2016-06-15
- Forecast issuance time: 12:00
- Forecast target time: 13:00
- Expected predicted category: Excellent
- Expected maximum model probability: approximately 99.59%

This reference is a reproducibility check, not an independent model accuracy test.

## 14. Data Sources

### Historical Dataset

Beijing Multi-Site Air-Quality Data

UCI Machine Learning Repository:

https://archive.ics.uci.edu/dataset/501/beijing+multi+site+air+quality+data

The original dataset contains 420,768 hourly records from 12 monitoring stations.

The application uses a cleaned historical dataset prepared during the research phase.

### Experimental Live Data

Open-Meteo Air Quality API:

https://open-meteo.com/en/docs/air-quality-api

Open-Meteo Weather API:

https://open-meteo.com/en/docs

Model update information:

https://open-meteo.com/en/docs/model-updates

Live data availability, update frequency and API usage are subject to the provider's services and terms.

## 15. Scientific Limitations

- The application forecasts hourly PM2.5 concentration categories rather than official AQI values.
- Model probabilities are uncalibrated and should not be interpreted as guaranteed confidence levels.
- Sudden pollution onset detection remains limited.
- Historical model evaluation does not establish live forecasting accuracy.
- Live API inputs differ from the historical monitoring station measurements used for training.
- Geographic generalization beyond the 12 supported station locations has not been validated.
- The historical holdout was previously evaluated.
- Live forecasting depends on external API availability.
- Automatic forecasting requires an active application session.
- Functional test success does not establish forecasting accuracy.

AirSight must not be used as a substitute for official air quality information or public health alerts.

## 16. Model Integrity and Security

The backend includes an inference contract and a deployment manifest for model and file integrity verification.

The supplied backend files should not be modified without appropriate revalidation.

Only trusted model artifacts should be loaded. Joblib model files from unknown sources may be unsafe.

## 17. Final Application Status

Machine Learning Research: Complete

Inference Backend: Complete

Application Development: Complete

Automated Testing: 41/41 PASS

Manual Acceptance Testing: 16/16 PASS

Final Functional Verdict: PASS WITH SCIENTIFIC LIMITATIONS

AirSight is intended for academic research and educational demonstration. It has not been validated as a production public health forecasting system.