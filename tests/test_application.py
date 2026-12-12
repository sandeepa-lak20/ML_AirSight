
import sys
import json
import unittest
from pathlib import Path

import numpy as np
import pandas as pd


BASE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE_DIR))

from data_loader import (
    load_historical_data,
    get_observation_window,
    get_actual_next_hour,
    SUPPORTED_STATIONS,
)

from prediction_service import (
    generate_forecast,
    concentration_to_category,
    CLASS_NAMES,
)


class TestAirSightApplication(unittest.TestCase):

    @classmethod
    def setUpClass(cls):

        cls.df = load_historical_data()
        cls.station = "Aotizhongxin"
        cls.forecast_time = pd.Timestamp(
            "2016-06-15 12:00:00"
        )

        cls.result = generate_forecast(
            cls.df,
            cls.station,
            cls.forecast_time,
        )

    def test_01_dataset_integrity(self):

        self.assertEqual(self.df.shape, (420768, 18))

        self.assertEqual(
            set(self.df["station"].unique()),
            set(SUPPORTED_STATIONS),
        )

        self.assertFalse(
            self.df.duplicated(
                ["station", "datetime"]
            ).any()
        )

    def test_02_reference_forecast(self):

        self.assertEqual(
            self.result["predicted_category"],
            "Excellent",
        )

        self.assertAlmostEqual(
            self.result["max_predicted_probability"],
            0.9959493976999365,
            places=10,
        )

    def test_03_probability_distribution(self):

        probabilities = self.result[
            "class_probabilities"
        ]

        self.assertEqual(
            list(probabilities.keys()),
            CLASS_NAMES,
        )

        values = list(probabilities.values())

        self.assertTrue(
            all(np.isfinite(v) for v in values)
        )

        self.assertTrue(
            all(0 <= v <= 1 for v in values)
        )

        self.assertAlmostEqual(
            sum(values), 1.0, places=6
        )

        self.assertEqual(
            max(probabilities, key=probabilities.get),
            self.result["predicted_category"],
        )

    def test_04_causal_observation_window(self):

        window = get_observation_window(
            self.df,
            self.station,
            self.forecast_time,
        )

        self.assertEqual(window.shape, (25, 14))

        self.assertEqual(
            window["datetime"].max(),
            self.forecast_time,
        )

        self.assertEqual(
            window["datetime"].min(),
            self.forecast_time - pd.Timedelta(hours=24),
        )

        self.assertTrue(
            window["datetime"].le(
                self.forecast_time
            ).all()
        )

    def test_05_future_data_isolation(self):

        modified = self.df.copy()

        future_mask = (
            modified["datetime"] > self.forecast_time
        )

        modified.loc[future_mask, "PM2.5"] = 9999.0

        result = generate_forecast(
            modified,
            self.station,
            self.forecast_time,
        )

        self.assertEqual(
            result["predicted_category"],
            self.result["predicted_category"],
        )

        np.testing.assert_allclose(
            list(result["class_probabilities"].values()),
            list(self.result["class_probabilities"].values()),
            rtol=0,
            atol=1e-12,
        )

    def test_06_station_isolation(self):

        modified = self.df.copy()

        other_station = (
            modified["station"] != self.station
        )

        modified.loc[other_station, "PM2.5"] = 9999.0

        result = generate_forecast(
            modified,
            self.station,
            self.forecast_time,
        )

        np.testing.assert_allclose(
            list(result["class_probabilities"].values()),
            list(self.result["class_probabilities"].values()),
            rtol=0,
            atol=1e-12,
        )

    def test_07_missing_current_pm25(self):

        modified = self.df.copy()

        mask = (
            (modified["station"] == self.station)
            & (
                modified["datetime"]
                == self.forecast_time
            )
        )

        modified.loc[mask, "PM2.5"] = np.nan

        result = generate_forecast(
            modified,
            self.station,
            self.forecast_time,
        )

        self.assertIn(
            result["predicted_category"],
            CLASS_NAMES,
        )

        self.assertTrue(
            any(
                "Current PM2.5" in warning
                for warning in result[
                    "input_quality_warnings"
                ]
            )
        )

    def test_08_invalid_station_rejection(self):

        with self.assertRaises(ValueError):

            generate_forecast(
                self.df,
                "InvalidStation",
                self.forecast_time,
            )

    def test_09_invalid_timestamp_rejection(self):

        with self.assertRaises(ValueError):

            generate_forecast(
                self.df,
                self.station,
                "2016-06-15 12:30:00",
            )

    def test_10_unavailable_date_rejection(self):

        with self.assertRaises(ValueError):

            generate_forecast(
                self.df,
                self.station,
                "2026-12-11 12:00:00",
            )

    def test_11_category_boundaries(self):

        cases = [
            (35, "Excellent"),
            (35.01, "Good"),
            (75, "Good"),
            (75.01, "Lightly Polluted"),
            (115, "Lightly Polluted"),
            (115.01, "Moderately Polluted"),
            (150, "Moderately Polluted"),
            (150.01, "Heavily Polluted"),
            (250, "Heavily Polluted"),
            (250.01, "Severely Polluted"),
            (None, None),
            (np.nan, None),
        ]

        for value, expected in cases:

            with self.subTest(value=value):

                self.assertEqual(
                    concentration_to_category(value),
                    expected,
                )

    def test_12_forecast_output_contract(self):

        self.assertEqual(
            self.result["model_id"], "M10"
        )

        self.assertEqual(
            self.result["forecast_horizon_hours"], 1
        )

        self.assertEqual(
            self.result["timezone"], "Asia/Shanghai"
        )

        self.assertFalse(
            self.result["official_aqi"]
        )

        self.assertFalse(
            self.result["probabilities_calibrated"]
        )

        self.assertEqual(
            pd.Timestamp(
                self.result["forecast_target_time"]
            ),
            self.forecast_time + pd.Timedelta(hours=1),
        )

        json.dumps(self.result, allow_nan=False)

    def test_13_actual_outcome_retrieval(self):

        target_time = (
            self.forecast_time
            + pd.Timedelta(hours=1)
        )

        expected = self.df.loc[
            (self.df["station"] == self.station)
            & (self.df["datetime"] == target_time),
            "PM2.5",
        ].iloc[0]

        actual = get_actual_next_hour(
            self.df,
            self.station,
            self.forecast_time,
        )

        if pd.isna(expected):
            self.assertIsNone(actual)
        else:
            self.assertEqual(actual, float(expected))

    def test_14_all_supported_stations(self):

        for station in SUPPORTED_STATIONS:

            with self.subTest(station=station):

                result = generate_forecast(
                    self.df,
                    station,
                    self.forecast_time,
                )

                self.assertEqual(
                    result["station"], station
                )

                self.assertIn(
                    result["predicted_category"],
                    CLASS_NAMES,
                )

                self.assertEqual(
                    pd.Timestamp(
                        result["forecast_target_time"]
                    ),
                    self.forecast_time
                    + pd.Timedelta(hours=1),
                )


if __name__ == "__main__":

    unittest.main(verbosity=2)
