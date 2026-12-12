
"""AirSight frozen CatBoost next-hour inference pipeline."""

import json
import hashlib
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from catboost import CatBoostClassifier

from airsight_features import (
    FEATURE_ORDER,
    RAW_NUMERICAL_FEATURES,
    TEMPORAL_FEATURES,
    SUPPORTED_STATIONS,
    build_features_at_time
)


EXPECTED_MODEL_SHA256 = "a08023782f40389b98bd2d4547cf16617cc3aa84a8879bc2db95d9a596afab50"

EXPECTED_CONTRACT_SHA256 = "d8243e3b0a88cc799fec4d853ca4a491ccd0ce820d47273c2c9ae26d262f9d7c"

EXPECTED_FEATURE_MODULE_SHA256 = "9dca22dc72cef6d925180baccdbc23f0eaf5381da404102331d61b0c831a5d8d"

MODEL_ID = "M10"

MODEL_NAME = "Primary CatBoost"

CLASS_NAMES = ['Excellent', 'Good', 'Lightly Polluted', 'Moderately Polluted', 'Heavily Polluted', 'Severely Polluted']

CLASS_MAP = {
    label: index
    for index, label in enumerate(CLASS_NAMES)
}

NUMERICAL_FEATURES = (
    RAW_NUMERICAL_FEATURES
    + TEMPORAL_FEATURES
)

PROBABILITY_COLUMNS = [
    f"Probability_{label.replace(' ', '_')}"
    for label in CLASS_NAMES
]

FORECAST_HORIZON_HOURS = 1


def sha256_file(path):
    """Calculate a file SHA256 checksum."""

    digest = hashlib.sha256()

    with open(path, "rb") as file:

        for chunk in iter(
            lambda: file.read(8 * 1024 * 1024),
            b""
        ):

            digest.update(chunk)

    return digest.hexdigest()


def configuration_hash(payload):
    """Reproduce the frozen research JSON fingerprint."""

    encoded = json.dumps(
        payload,
        sort_keys=True,
        ensure_ascii=False,
        allow_nan=False
    ).encode("utf-8")

    return hashlib.sha256(encoded).hexdigest()


class AirSightPredictor:
    """Verified inference wrapper for the frozen M10 model."""

    def __init__(self, model_path, contract_path):

        self.model_path = Path(model_path)

        self.contract_path = Path(contract_path)

        if not self.model_path.is_file():
            raise FileNotFoundError(self.model_path)

        if not self.contract_path.is_file():
            raise FileNotFoundError(self.contract_path)

        if sha256_file(
            self.model_path
        ) != EXPECTED_MODEL_SHA256:

            raise ValueError("Frozen model checksum mismatch.")

        feature_module_path = (
            Path(__file__).resolve().parent
            / "airsight_features.py"
        )

        if sha256_file(
            feature_module_path
        ) != EXPECTED_FEATURE_MODULE_SHA256:

            raise ValueError("Feature module checksum mismatch.")

        with open(
            self.contract_path,
            encoding="utf-8"
        ) as file:

            self.contract = json.load(file)

        if configuration_hash(
            self.contract
        ) != EXPECTED_CONTRACT_SHA256:

            raise ValueError("Inference contract checksum mismatch.")

        if self.contract["Model_ID"] != MODEL_ID:
            raise ValueError("Unexpected model identifier.")

        if self.contract["Feature_Order"] != FEATURE_ORDER:
            raise ValueError("Contract feature order mismatch.")

        if self.contract["Class_Names"] != CLASS_NAMES:
            raise ValueError("Contract class order mismatch.")

        if self.contract["Forecast_Horizon_Hours"] != 1:
            raise ValueError("Unexpected forecast horizon.")

        if self.contract["Supported_Stations"] != SUPPORTED_STATIONS:
            raise ValueError("Supported station contract mismatch.")

        # Load only the trusted, checksum-verified model.
        self.model = joblib.load(self.model_path)

        if not isinstance(self.model, CatBoostClassifier):
            raise TypeError("Unexpected model type.")

        if self.model.tree_count_ != 505:
            raise ValueError("Unexpected model tree count.")

        if list(self.model.feature_names_) != FEATURE_ORDER:
            raise ValueError("Model feature order mismatch.")

        if self.model.get_cat_feature_indices() != [21, 22]:
            raise ValueError("Categorical feature index mismatch.")

        self.native_classes = [
            str(value)
            for value in self.model.classes_
        ]

        if (
            len(self.native_classes) != len(CLASS_NAMES)
            or set(self.native_classes) != set(CLASS_NAMES)
        ):

            raise ValueError("Model output class mismatch.")

        self.canonical_positions = [
            self.native_classes.index(label)
            for label in CLASS_NAMES
        ]

    def validate_engineered_features(self, features):
        """Validate trusted engineered model inputs."""

        if not isinstance(features, pd.DataFrame):
            raise TypeError("Features must be a DataFrame.")

        if features.empty:
            raise ValueError("No prediction rows supplied.")

        if features.columns.tolist() != FEATURE_ORDER:
            raise ValueError(
                "Exact frozen feature order is required."
            )

        frame = features.copy()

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

        for feature in NUMERICAL_FEATURES:

            frame[feature] = pd.to_numeric(
                frame[feature],
                errors="raise"
            ).astype(float)

            if np.isinf(
                frame[feature].to_numpy()
            ).any():

                raise ValueError(
                    f"Infinite numerical input: {feature}"
                )

        cyclical_features = [
            "hour_sin", "hour_cos",
            "month_sin", "month_cos"
        ]

        if frame[cyclical_features].isna().any().any():
            raise ValueError("Missing cyclical time features.")

        frame["wd"] = (
            frame["wd"]
            .astype(object)
            .where(frame["wd"].notna(), "Unknown")
            .astype(str)
        )

        return frame[FEATURE_ORDER]

    def predict_features(self, features):
        """Predict from already constructed trusted features."""

        frame = self.validate_engineered_features(
            features
        )

        labels = np.asarray(
            self.model.predict(frame)
        ).reshape(-1).astype(str)

        native_probabilities = np.asarray(
            self.model.predict_proba(frame),
            dtype=float
        )

        probabilities = native_probabilities[
            :, self.canonical_positions
        ]

        if probabilities.shape != (
            len(frame), len(CLASS_NAMES)
        ):

            raise RuntimeError(
                "Unexpected probability matrix shape."
            )

        if not np.isfinite(probabilities).all():
            raise RuntimeError("Non-finite model probabilities.")

        if (
            (probabilities < 0).any()
            or (probabilities > 1).any()
        ):

            raise RuntimeError(
                "Probabilities outside the valid range."
            )

        if not np.allclose(
            probabilities.sum(axis=1),
            1.0,
            atol=1e-6,
            rtol=0
        ):

            raise RuntimeError(
                "Class probabilities do not sum to one."
            )

        if not set(labels).issubset(CLASS_MAP):
            raise RuntimeError("Unknown predicted class.")

        class_ids = np.array([
            CLASS_MAP[label]
            for label in labels
        ], dtype=int)

        predicted_probabilities = probabilities[
            np.arange(len(frame)),
            class_ids
        ]

        if not np.allclose(
            predicted_probabilities,
            probabilities.max(axis=1),
            atol=1e-8,
            rtol=1e-6
        ):

            raise RuntimeError(
                "Predicted label and probability mismatch."
            )

        result = pd.DataFrame({

            "Predicted_Label": labels,

            "Predicted_Class_ID": class_ids,

            "Max_Predicted_Probability":
                probabilities.max(axis=1)

        }, index=frame.index)

        for index, column in enumerate(
            PROBABILITY_COLUMNS
        ):

            result[column] = probabilities[:, index]

        return result

    def predict_at_time(
        self,
        observations,
        station,
        forecast_time
    ):
        """Generate a causal next-hour category forecast."""

        feature_result = build_features_at_time(
            observations=observations,
            station=station,
            forecast_time=forecast_time
        )

        prediction = self.predict_features(
            feature_result["features"]
        ).iloc[0]

        probabilities = {

            label: float(
                prediction[column]
            )

            for label, column in zip(
                CLASS_NAMES,
                PROBABILITY_COLUMNS
            )
        }

        return {

            "station": station,

            "forecast_issuance_time":
                feature_result[
                    "forecast_issuance_time"
                ].isoformat(),

            "forecast_target_time":
                feature_result[
                    "forecast_target_time"
                ].isoformat(),

            "timezone": "Asia/Shanghai",

            "forecast_horizon_hours": 1,

            "predicted_category":
                str(prediction["Predicted_Label"]),

            "predicted_class_id":
                int(prediction["Predicted_Class_ID"]),

            "class_probabilities": probabilities,

            "max_predicted_probability":
                float(
                    prediction["Max_Predicted_Probability"]
                ),

            "input_quality_warnings":
                feature_result["input_quality_warnings"],

            "model_id": MODEL_ID,

            "model_name": MODEL_NAME,

            "forecast_type":
                "Next-hour PM2.5 concentration category",

            "official_aqi": False,

            "probabilities_calibrated": False,

            "interpretation_warning":
                "Model probabilities are uncalibrated. "
                "Sudden pollution onset detection is limited. "
                "This forecast is not an official AQI or "
                "a public health alert."
        }
