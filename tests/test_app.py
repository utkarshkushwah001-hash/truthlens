import io
import os
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from backend.app import app
from backend.detector import DetectorUnavailable


def png_bytes():
    stream = io.BytesIO()
    Image.new("RGB", (8, 6), color=(120, 80, 160)).save(stream, format="PNG")
    return stream.getvalue()


class TruthLensApiTests(unittest.TestCase):
    def setUp(self):
        self.detector_mode = patch.dict(os.environ, {"TRUTHLENS_DETECTOR": "off"})
        self.detector_mode.start()
        app.config["TESTING"] = True
        self.client = app.test_client()

    def tearDown(self):
        self.detector_mode.stop()

    def test_health_reports_detector_not_configured(self):
        with patch.dict(os.environ, {"TRUTHLENS_DETECTOR": "off"}):
            response = self.client.get("/health")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.get_json()["detector"], "not_configured")

    def test_readiness_reports_detector_state(self):
        for state, status in (("disabled", 200), ("pending", 503), ("unavailable", 503), ("ready", 200)):
            with self.subTest(state=state), patch("backend.app.detector_state", return_value=state):
                response = self.client.get("/ready")
                self.assertEqual(response.status_code, status)
                self.assertEqual(response.get_json()["detector"], state)

    def test_valid_image_is_inconclusive_without_fake_score(self):
        with patch.dict(os.environ, {"TRUTHLENS_DETECTOR": "off"}):
            response = self.client.post(
                "/analyze",
                data={"image": (io.BytesIO(png_bytes()), "sample.png", "image/png")},
                content_type="multipart/form-data",
            )
        self.assertEqual(response.status_code, 200)
        body = response.get_json()
        self.assertEqual(body["status"], "inconclusive")
        self.assertNotIn("score", body)
        self.assertEqual(body["checks"]["ai_image_detection"], "not_configured")
        self.assertEqual(body["metadata"]["width"], 8)

    def test_configured_detector_returns_estimate_and_score(self):
        with patch.dict(os.environ, {"TRUTHLENS_DETECTOR": "smaug"}), patch(
            "backend.app.score_image", return_value=0.91
        ):
            response = self.client.post(
                "/analyze",
                data={"image": (io.BytesIO(png_bytes()), "sample.png", "image/png")},
                content_type="multipart/form-data",
            )
        self.assertEqual(response.status_code, 200)
        body = response.get_json()
        self.assertEqual(body["status"], "model_estimate")
        self.assertEqual(body["verdict"], "Likely AI-generated")
        self.assertEqual(body["probability_ai"], 0.91)
        self.assertEqual(body["checks"]["ai_image_detection"], "model_estimate")
        self.assertIn("not a proof", body["message"])

    def test_detector_unavailability_is_a_clear_service_error(self):
        with patch.dict(os.environ, {"TRUTHLENS_DETECTOR": "smaug"}), patch(
            "backend.app.score_image", side_effect=DetectorUnavailable("setup required")
        ):
            response = self.client.post(
                "/analyze",
                data={"image": (io.BytesIO(png_bytes()), "sample.png", "image/png")},
                content_type="multipart/form-data",
            )
        self.assertEqual(response.status_code, 503)
        self.assertEqual(response.get_json()["detector"], "unavailable")
        self.assertIn("setup required", response.get_json()["error"])

    def test_valid_upload_is_not_persisted(self):
        uploads = Path(__file__).resolve().parents[1] / "backend" / "uploads"
        before = set(uploads.iterdir()) if uploads.exists() else set()
        response = self.client.post(
            "/analyze",
            data={"image": (io.BytesIO(png_bytes()), "sample.png", "image/png")},
            content_type="multipart/form-data",
        )
        self.assertEqual(response.status_code, 200)
        after = set(uploads.iterdir()) if uploads.exists() else set()
        self.assertEqual(after, before)

    def test_missing_upload_is_rejected(self):
        response = self.client.post("/analyze", data={}, content_type="multipart/form-data")
        self.assertEqual(response.status_code, 400)

    def test_unsupported_extension_is_rejected(self):
        response = self.client.post(
            "/analyze",
            data={"image": (io.BytesIO(b"not an image"), "payload.exe")},
            content_type="multipart/form-data",
        )
        self.assertEqual(response.status_code, 415)

    def test_mime_type_must_match_extension(self):
        response = self.client.post(
            "/analyze",
            data={"image": (io.BytesIO(png_bytes()), "sample.png", "image/jpeg")},
            content_type="multipart/form-data",
        )
        self.assertEqual(response.status_code, 415)

    def test_image_content_must_match_extension(self):
        response = self.client.post(
            "/analyze",
            data={"image": (io.BytesIO(png_bytes()), "sample.jpg", "image/jpeg")},
            content_type="multipart/form-data",
        )
        self.assertEqual(response.status_code, 415)

    def test_empty_upload_is_rejected(self):
        response = self.client.post(
            "/analyze",
            data={"image": (io.BytesIO(b""), "empty.png", "image/png")},
            content_type="multipart/form-data",
        )
        self.assertEqual(response.status_code, 400)

    def test_oversized_upload_is_rejected(self):
        from backend.app import MAX_UPLOAD_BYTES

        response = self.client.post(
            "/analyze",
            data={"image": (io.BytesIO(b"x" * (MAX_UPLOAD_BYTES + 1)), "large.png", "image/png")},
            content_type="multipart/form-data",
        )
        self.assertEqual(response.status_code, 413)

    def test_fake_png_bytes_are_rejected(self):
        response = self.client.post(
            "/analyze",
            data={"image": (io.BytesIO(b"not really a png"), "fake.png")},
            content_type="multipart/form-data",
        )
        self.assertEqual(response.status_code, 400)

    def test_full_size_file_with_multipart_overhead(self):
        from backend.config import MAX_UPLOAD_BYTES
        payload = png_bytes().ljust(MAX_UPLOAD_BYTES, b"\0")
        response = self.client.post("/analyze", data={"image": (io.BytesIO(payload), "full.png")})
        self.assertEqual(response.status_code, 200)
        response.close()

    def test_extreme_aspect_ratio_is_rejected_before_smaug_resizes(self):
        stream = io.BytesIO()
        Image.new("RGB", (5000, 1)).save(stream, "PNG")
        stream.seek(0)
        with patch.dict(os.environ, TRUTHLENS_DETECTOR="smaug"), patch("backend.app.score_image") as score:
            response = self.client.post("/analyze", data={"image": (stream, "strip.png")})
        self.assertEqual(response.status_code, 413)
        score.assert_not_called()

    def test_invalid_threshold_skips_inference(self):
        with patch.dict(os.environ, TRUTHLENS_DETECTOR="smaug", TRUTHLENS_AI_THRESHOLD="nan"), \
                patch("backend.app.score_image") as score:
            response = self.client.post("/analyze", data={"image": (io.BytesIO(png_bytes()), "test.png")})
        self.assertEqual(response.status_code, 503)
        score.assert_not_called()

    def test_user_domain_does_not_override_threshold(self):
        with patch.dict(os.environ, TRUTHLENS_DETECTOR="smaug", TRUTHLENS_AI_THRESHOLD="0.7"), \
                patch("backend.app.score_image", return_value=0.65):
            response = self.client.post("/analyze", data={
                "image": (io.BytesIO(png_bytes()), "test.png"), "domain": "mixed",
            })
        self.assertEqual(response.json["verdict"], "Likely real")
        self.assertEqual(response.json["forensics"]["domain"], "mixed")
        self.assertIsNone(response.json["forensics"]["signals"]["frequency"]["high_frequency_power_fraction"])

    def test_api_method_errors_are_json(self):
        response = self.client.get("/analyze")
        self.assertEqual(response.status_code, 405)
        self.assertIn("error", response.get_json())

    def test_cors_only_allows_configured_local_origins(self):
        trusted = self.client.options(
            "/analyze",
            headers={"Origin": "http://localhost:5500", "Access-Control-Request-Method": "POST"},
        )
        untrusted = self.client.options(
            "/analyze",
            headers={"Origin": "https://untrusted.example", "Access-Control-Request-Method": "POST"},
        )
        self.assertEqual(trusted.headers.get("Access-Control-Allow-Origin"), "http://localhost:5500")
        self.assertIsNone(untrusted.headers.get("Access-Control-Allow-Origin"))


if __name__ == "__main__":
    unittest.main()

