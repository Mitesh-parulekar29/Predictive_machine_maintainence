"""Automated tests for API validation, model inference, and feature engineering."""

import json
import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from api.app import app
from src.features import add_domain_features
from src.model_config import assess_machine_risk, load_model_config
from src.validation import InputValidationError, validate_machine_payload


def _valid_normal_payload() -> dict:
    return {
        "Type": "M",
        "Air temperature": 298.1,
        "Process temperature": 308.6,
        "Rotational speed": 1551,
        "Torque": 42.8,
        "Tool wear": 0,
    }


def _valid_failure_payload() -> dict:
    return {
        "Type": "L",
        "Air temperature": 298.9,
        "Process temperature": 309.1,
        "Rotational speed": 2861,
        "Torque": 4.6,
        "Tool wear": 143,
    }


class TestPredictiveMaintenanceAPI(unittest.TestCase):
    """Integration tests against the Flask test client."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.client = app.test_client()

    def test_health_check(self) -> None:
        response = self.client.get("/")
        self.assertEqual(response.status_code, 200)
        body = response.get_json()
        self.assertIn("message", body)

    def test_valid_normal_record(self) -> None:
        response = self.client.post("/predict", json=_valid_normal_payload())
        self.assertEqual(response.status_code, 200)
        body = response.get_json()
        self.assertTrue(body["success"])
        self.assertFalse(body["predicted_failure"])
        self.assertEqual(body["maintenance_risk"], "LOW")
        self.assertIn("failure_probability", body)
        self.assertIn("anomaly_detected", body)
        self.assertIn("recommendation", body)

    def test_valid_representative_failure_records(self) -> None:
        # Power failure (high speed, very low torque)
        resp1 = self.client.post("/predict", json=_valid_failure_payload())
        self.assertEqual(resp1.status_code, 200)
        body1 = resp1.get_json()
        self.assertTrue(body1["success"])
        self.assertTrue(body1["predicted_failure"])
        self.assertIn(body1["maintenance_risk"], ("MEDIUM", "HIGH"))

        # Overstrain + heat dissipation stress
        overstrain = {
            "Type": "L",
            "Air temperature": 302.5,
            "Process temperature": 310.5,
            "Rotational speed": 1300,
            "Torque": 65.0,
            "Tool wear": 220,
        }
        resp2 = self.client.post("/predict", json=overstrain)
        self.assertEqual(resp2.status_code, 200)
        body2 = resp2.get_json()
        self.assertTrue(body2["predicted_failure"])
        self.assertEqual(body2["maintenance_risk"], "HIGH")
        self.assertEqual(body2["recommendation"], "Inspect machine immediately")

    def test_missing_fields_return_400(self) -> None:
        payload = _valid_normal_payload()
        del payload["Torque"]
        del payload["Type"]

        response = self.client.post("/predict", json=payload)
        self.assertEqual(response.status_code, 400)
        body = response.get_json()
        self.assertEqual(body["error"], "Missing required fields")
        self.assertEqual(set(body["fields"]), {"Type", "Torque"})

    def test_non_dict_payload_returns_400(self) -> None:
        for bad_body in ([1, 2, 3], "invalid"):
            response = self.client.post("/predict", json=bad_body)
            self.assertEqual(response.status_code, 400)

        malformed = self.client.post(
            "/predict", data="not-json", content_type="application/json"
        )
        self.assertEqual(malformed.status_code, 400)

    def test_unknown_machine_types_return_400(self) -> None:
        for bad_type in ("X", "unknown", "", "l", "medium", 123, None):
            payload = _valid_normal_payload()
            payload["Type"] = bad_type
            response = self.client.post("/predict", json=payload)
            self.assertEqual(response.status_code, 400, msg=f"Failed for Type={bad_type!r}")

    def test_invalid_numeric_strings_and_special_values_return_400(self) -> None:
        for bad_val in ("abc", "", "   ", "NaN", "inf", "-inf", True, False, None):
            payload = _valid_normal_payload()
            payload["Torque"] = bad_val
            response = self.client.post("/predict", json=payload)
            self.assertEqual(response.status_code, 400, msg=f"Failed for Torque={bad_val!r}")

        # Raw JSON with NaN token
        raw_nan = json.dumps(_valid_normal_payload()).replace("42.8", "NaN")
        resp_nan = self.client.post(
            "/predict", data=raw_nan, content_type="application/json"
        )
        self.assertEqual(resp_nan.status_code, 400)

    def test_negative_numeric_values_return_400(self) -> None:
        for field in (
            "Air temperature",
            "Process temperature",
            "Rotational speed",
            "Torque",
            "Tool wear",
        ):
            payload = _valid_normal_payload()
            payload[field] = -1.0
            response = self.client.post("/predict", json=payload)
            self.assertEqual(response.status_code, 400, msg=f"Negative {field} was accepted")

    def test_zero_and_unrealistic_bounds(self) -> None:
        # Strictly positive fields reject 0
        for field in ("Air temperature", "Process temperature", "Rotational speed", "Torque"):
            payload = _valid_normal_payload()
            payload[field] = 0
            response = self.client.post("/predict", json=payload)
            self.assertEqual(response.status_code, 400, msg=f"Zero {field} was accepted")

        # Tool wear == 0 is valid (brand new tool)
        resp_zero_wear = self.client.post("/predict", json=_valid_normal_payload())
        self.assertEqual(resp_zero_wear.status_code, 200)

        # Unrealistic upper/lower limits return 400
        out_of_range = [
            ("Air temperature", 100.0),
            ("Air temperature", 500.0),
            ("Process temperature", 150.0),
            ("Process temperature", 600.0),
            ("Rotational speed", 25000.0),
            ("Torque", 1000.0),
            ("Tool wear", 5000.0),
        ]
        for field, value in out_of_range:
            payload = _valid_normal_payload()
            payload[field] = value
            response = self.client.post("/predict", json=payload)
            self.assertEqual(
                response.status_code, 400, msg=f"{field}={value} should fail bounds"
            )


class TestPipelineAndRiskLogic(unittest.TestCase):
    """Unit tests for shared validation, feature engineering, and risk logic."""

    def test_domain_features_computation(self) -> None:
        import pandas as pd

        df = pd.DataFrame([_valid_normal_payload()])
        enriched = add_domain_features(df)
        self.assertAlmostEqual(float(enriched.iloc[0]["Temp_diff"]), 10.5, places=5)
        self.assertGreater(float(enriched.iloc[0]["Power"]), 6900.0)
        self.assertEqual(float(enriched.iloc[0]["Wear_torque"]), 0.0)

    def test_model_config_and_secondary_anomaly_behavior(self) -> None:
        config = load_model_config()
        self.assertGreater(config["failure_threshold"], 0.0)
        self.assertGreaterEqual(config["high_risk_threshold"], config["failure_threshold"])

        low_normal = assess_machine_risk(0.02, is_anomaly=False, config=config)
        self.assertEqual(low_normal["maintenance_risk"], "LOW")
        self.assertEqual(low_normal["recommendation"], "Continue normal monitoring")
        self.assertFalse(low_normal["predicted_failure"])

        low_with_anomaly = assess_machine_risk(0.02, is_anomaly=True, config=config)
        self.assertEqual(low_with_anomaly["maintenance_risk"], "LOW")
        self.assertEqual(low_with_anomaly["recommendation"], "Schedule machine inspection")
        self.assertFalse(low_with_anomaly["predicted_failure"])

        medium = assess_machine_risk(config["failure_threshold"], is_anomaly=False, config=config)
        self.assertEqual(medium["maintenance_risk"], "MEDIUM")
        self.assertTrue(medium["predicted_failure"])

        high = assess_machine_risk(config["high_risk_threshold"], is_anomaly=False, config=config)
        self.assertEqual(high["maintenance_risk"], "HIGH")
        self.assertEqual(high["recommendation"], "Inspect machine immediately")

    def test_validation_accepts_numeric_strings(self) -> None:
        payload = _valid_normal_payload()
        payload["Torque"] = "42.8"
        validated = validate_machine_payload(payload)
        self.assertEqual(validated["Torque"], 42.8)

        with self.assertRaises(InputValidationError):
            bad = _valid_normal_payload()
            bad["Type"] = "Z"
            validate_machine_payload(bad)


if __name__ == "__main__":
    unittest.main()
