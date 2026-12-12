
"""Verify the portable AirSight inference package."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from airsight_inference import (
    AirSightPredictor,
    sha256_file
)

BASE_DIR = Path(__file__).resolve().parent


def main():

    manifest = pd.read_csv(
        BASE_DIR / "Deployment_Manifest.csv"
    )

    if manifest["Filename"].duplicated().any():
        raise RuntimeError("Duplicate manifest filenames.")

    for row in manifest.itertuples(index=False):

        path = BASE_DIR / row.Filename

        if not path.is_file():
            raise FileNotFoundError(path)

        if path.stat().st_size != row.Size_Bytes:
            raise RuntimeError(
                f"File size mismatch: {row.Filename}"
            )

        if sha256_file(path) != row.SHA256:
            raise RuntimeError(
                f"Checksum mismatch: {row.Filename}"
            )

    print("Deployment manifest integrity: PASS")

    predictor = AirSightPredictor(

        model_path=(
            BASE_DIR / "AirSight_Final_M10.joblib"
        ),

        contract_path=(
            BASE_DIR /
            "AirSight_Final_Inference_Contract.json"
        )
    )

    observations = pd.read_csv(

        BASE_DIR / "sample_observations.csv",

        parse_dates=["datetime"],

        float_precision="round_trip"
    )

    with open(
        BASE_DIR / "sample_forecast.json",
        encoding="utf-8"
    ) as file:

        expected = json.load(file)

    result = predictor.predict_at_time(

        observations=observations,

        station=expected["station"],

        forecast_time=expected["forecast_issuance_time"]
    )

    assert set(result) == set(expected)

    for key in expected:

        if key in (
            "class_probabilities",
            "max_predicted_probability"
        ):
            continue

        assert result[key] == expected[key], (
            f"Forecast field mismatch: {key}"
        )

    assert list(
        result["class_probabilities"]
    ) == list(
        expected["class_probabilities"]
    )

    actual_probabilities = np.array(
        list(result["class_probabilities"].values()),
        dtype=float
    )

    expected_probabilities = np.array(
        list(expected["class_probabilities"].values()),
        dtype=float
    )

    assert np.allclose(

        actual_probabilities,

        expected_probabilities,

        atol=1e-10,

        rtol=1e-10
    )

    assert np.isclose(

        result["max_predicted_probability"],

        expected["max_predicted_probability"],

        atol=1e-10,

        rtol=1e-10
    )

    assert np.isclose(
        actual_probabilities.sum(),
        1.0,
        atol=1e-6,
        rtol=0
    )

    json.dumps(
        result,
        ensure_ascii=False,
        allow_nan=False
    )

    print("Frozen model reload: PASS")
    print("Raw observation inference: PASS")
    print("Expected forecast label parity: PASS")
    print("Expected probability parity: PASS")
    print("Forecast output contract: PASS")

    print(
        "Maximum probability difference:",
        float(
            np.abs(
                actual_probabilities
                - expected_probabilities
            ).max()
        )
    )

    print(
        "Predicted category:",
        result["predicted_category"]
    )

    print(
        "Forecast target:",
        result["forecast_target_time"]
    )

    print("STANDALONE DEPLOYMENT SMOKE TEST: PASSED")


if __name__ == "__main__":
    main()
