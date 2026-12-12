
import copy
import unittest

import numpy as np
import pandas as pd

from live_data_service import (
    AIR_QUALITY_MAPPING,
    AIR_QUALITY_EXPECTED_UNITS,
    WEATHER_EXPECTED_UNITS,
    TIMEZONE,
    validate_api_units,
    validate_hourly_data,
    degrees_to_compass,
    get_latest_window,
)


class TestLiveDataService(unittest.TestCase):

    def setUp(self):

        self.payload = {
            "hourly_units": {
                "time": "iso8601",
                **AIR_QUALITY_EXPECTED_UNITS,
            },
            "hourly": {
                "time": [
                    "2026-12-12T09:00",
                    "2026-12-12T10:00",
                    "2026-12-12T11:00",
                ],
                **{
                    variable: [10.0, 20.0, 30.0]
                    for variable in AIR_QUALITY_MAPPING
                },
            },
        }

    def validate_units(self, payload):

        validate_api_units(
            payload,
            AIR_QUALITY_EXPECTED_UNITS,
            "Test API",
        )

    def validate_data(self, payload):

        return validate_hourly_data(
            payload,
            AIR_QUALITY_MAPPING,
            "Test API",
        )

    def make_window(self):

        issuance = pd.Timestamp.now(
            tz=TIMEZONE
        ).tz_localize(None).floor("h")

        return pd.DataFrame({
            "datetime": pd.date_range(
                end=issuance,
                periods=25,
                freq="h",
            ),
            "PM2.5": np.full(25, 50.0),
        })

    # ==============================================
    # UNIT VALIDATION TESTS
    # ==============================================

    def test_01_correct_units(self):

        self.validate_units(self.payload)

    def test_02_unicode_micro_equivalence(self):

        payload = copy.deepcopy(self.payload)

        for variable in AIR_QUALITY_MAPPING:

            payload["hourly_units"][variable] = (
                "\u03bcg/m\u00b3"
            )

        self.validate_units(payload)

    def test_03_incorrect_pollutant_unit(self):

        payload = copy.deepcopy(self.payload)

        payload["hourly_units"]["pm2_5"] = "mg/m³"

        with self.assertRaisesRegex(
            ValueError,
            "Unit mismatch",
        ):

            self.validate_units(payload)

    def test_04_incorrect_wind_speed_unit(self):

        payload = {
            "hourly_units": {
                "time": "iso8601",
                **WEATHER_EXPECTED_UNITS,
            }
        }

        payload["hourly_units"][
            "wind_speed_10m"
        ] = "km/h"

        with self.assertRaisesRegex(
            ValueError,
            "Unit mismatch",
        ):

            validate_api_units(
                payload,
                WEATHER_EXPECTED_UNITS,
                "Weather Test",
            )

    def test_05_missing_unit_metadata(self):

        payload = copy.deepcopy(self.payload)

        del payload["hourly_units"]

        with self.assertRaises(ValueError):

            self.validate_units(payload)

    def test_06_missing_variable_unit(self):

        payload = copy.deepcopy(self.payload)

        del payload["hourly_units"]["pm2_5"]

        with self.assertRaises(ValueError):

            self.validate_units(payload)

    def test_07_invalid_timestamp_unit(self):

        payload = copy.deepcopy(self.payload)

        payload["hourly_units"]["time"] = "unixtime"

        with self.assertRaises(ValueError):

            self.validate_units(payload)

    # ==============================================
    # HOURLY DATA VALIDATION TESTS
    # ==============================================

    def test_08_valid_hourly_data(self):

        df = self.validate_data(self.payload)

        self.assertEqual(df.shape, (3, 7))

        self.assertIn("PM2.5", df.columns)

    def test_09_missing_required_variable(self):

        payload = copy.deepcopy(self.payload)

        del payload["hourly"]["pm2_5"]

        with self.assertRaises(ValueError):

            self.validate_data(payload)

    def test_10_inconsistent_array_length(self):

        payload = copy.deepcopy(self.payload)

        payload["hourly"]["pm2_5"] = [10.0]

        with self.assertRaises(ValueError):

            self.validate_data(payload)

    def test_11_duplicate_timestamps(self):

        payload = copy.deepcopy(self.payload)

        payload["hourly"]["time"][1] = (
            payload["hourly"]["time"][0]
        )

        with self.assertRaisesRegex(
            ValueError,
            "Duplicate timestamps",
        ):

            self.validate_data(payload)

    def test_12_non_hourly_timestamp(self):

        payload = copy.deepcopy(self.payload)

        payload["hourly"]["time"][1] = (
            "2026-12-12T10:30"
        )

        with self.assertRaises(ValueError):

            self.validate_data(payload)

    def test_13_invalid_timestamp(self):

        payload = copy.deepcopy(self.payload)

        payload["hourly"]["time"][1] = "invalid"

        with self.assertRaises(ValueError):

            self.validate_data(payload)

    def test_14_missing_timestamp(self):

        payload = copy.deepcopy(self.payload)

        payload["hourly"]["time"][1] = None

        with self.assertRaises(ValueError):

            self.validate_data(payload)

    def test_15_timezone_aware_timestamp(self):

        payload = copy.deepcopy(self.payload)

        payload["hourly"]["time"] = [
            "2026-12-12T09:00:00+08:00",
            "2026-12-12T10:00:00+08:00",
            "2026-12-12T11:00:00+08:00",
        ]

        with self.assertRaises(ValueError):

            self.validate_data(payload)

    def test_16_invalid_numerical_value(self):

        payload = copy.deepcopy(self.payload)

        payload["hourly"]["pm2_5"][1] = "invalid"

        with self.assertRaises(ValueError):

            self.validate_data(payload)

    def test_17_infinite_numerical_value(self):

        payload = copy.deepcopy(self.payload)

        payload["hourly"]["pm2_5"][1] = float("inf")

        with self.assertRaises(ValueError):

            self.validate_data(payload)

    def test_18_missing_value_preserved(self):

        payload = copy.deepcopy(self.payload)

        payload["hourly"]["pm2_5"][1] = None

        df = self.validate_data(payload)

        self.assertTrue(
            pd.isna(df.loc[1, "PM2.5"])
        )

    # ==============================================
    # WIND DIRECTION TESTS
    # ==============================================

    def test_19_compass_conversion(self):

        cases = {
            0: "N",
            45: "NE",
            90: "E",
            135: "SE",
            180: "S",
            225: "SW",
            270: "W",
            315: "NW",
            360: "N",
        }

        for degrees, expected in cases.items():

            with self.subTest(degrees=degrees):

                self.assertEqual(
                    degrees_to_compass(degrees),
                    expected,
                )

    def test_20_missing_wind_direction(self):

        self.assertEqual(
            degrees_to_compass(np.nan),
            "Unknown",
        )

    def test_21_invalid_wind_direction(self):

        for value in [-1, 361, float("inf")]:

            with self.subTest(value=value):

                with self.assertRaises(ValueError):

                    degrees_to_compass(value)

    # ==============================================
    # INPUT WINDOW TESTS
    # ==============================================

    def test_22_complete_window(self):

        df = self.make_window()

        window, issuance = get_latest_window(df)

        self.assertEqual(len(window), 25)

        self.assertEqual(
            issuance,
            df["datetime"].max(),
        )

    def test_23_incomplete_window(self):

        df = self.make_window()

        df = df.drop(index=10)

        with self.assertRaises(ValueError):

            get_latest_window(df)

    def test_24_stale_input_window(self):

        df = self.make_window()

        df["datetime"] -= pd.Timedelta(hours=1)

        with self.assertRaises(ValueError):

            get_latest_window(df)

    def test_25_future_input_window(self):

        df = self.make_window()

        df["datetime"] += pd.Timedelta(hours=1)

        with self.assertRaises(ValueError):

            get_latest_window(df)

    def test_26_empty_window(self):

        df = pd.DataFrame(
            columns=["datetime", "PM2.5"]
        )

        with self.assertRaises(ValueError):

            get_latest_window(df)

    def test_27_duplicate_window_timestamp(self):

        df = self.make_window()

        df = pd.concat(
            [df, df.iloc[[10]]],
            ignore_index=True,
        )

        with self.assertRaises(ValueError):

            get_latest_window(df)


if __name__ == "__main__":

    unittest.main(verbosity=2)
