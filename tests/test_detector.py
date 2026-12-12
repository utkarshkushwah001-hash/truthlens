import unittest
from unittest.mock import Mock, patch

from PIL import Image

from backend import detector


class DetectorAdapterTests(unittest.TestCase):
    def tearDown(self):
        detector.reset_model_for_tests()

    def test_detector_is_opt_in(self):
        with patch.dict("os.environ", {"TRUTHLENS_DETECTOR": "off"}):
            self.assertFalse(detector.detector_enabled())
        with patch.dict("os.environ", {"TRUTHLENS_DETECTOR": "smaug"}):
            self.assertTrue(detector.detector_enabled())

    def test_preload_skips_disabled_detector(self):
        with patch.dict("os.environ", {"TRUTHLENS_DETECTOR": "off"}):
            with patch.object(detector, "_load_model") as load:
                detector.preload_detector(Mock())
                load.assert_not_called()
                self.assertEqual(detector.detector_state(), "disabled")

    def test_preload_logs_failure_without_raising(self):
        logger = Mock()
        with patch.dict("os.environ", {"TRUTHLENS_DETECTOR": "smaug"}):
            with patch.object(detector, "_load_model", side_effect=detector.DetectorUnavailable):
                detector.preload_detector(logger)
                logger.exception.assert_called_once()

    def test_returns_finite_probability_from_local_model(self):
        fake_model = lambda _image: 0.73
        with patch.object(detector, "_load_model", return_value=fake_model):
            score = detector.score_image(Image.new("RGB", (3, 3)))
        self.assertEqual(score, 0.73)

    def test_rejects_invalid_model_score(self):
        fake_model = lambda _image: float("nan")
        with patch.object(detector, "_load_model", return_value=fake_model):
            with self.assertRaisesRegex(detector.DetectorUnavailable, "invalid score"):
                detector.score_image(Image.new("RGB", (3, 3)))


if __name__ == "__main__":
    unittest.main()

