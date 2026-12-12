"""Optional local Smaug AI-image detector adapter."""
from __future__ import annotations

import importlib
import importlib.util
import math
import os
import threading
from time import perf_counter
from pathlib import Path
from typing import Any

from PIL import Image

MODEL_ID = "abacusai/Smaug-AI-Image-Detector"
DEFAULT_MODEL_REVISION = "c7c95951e04a87b884a4ad479401b1128c3903bd"
_inference_lock = threading.Lock()
_load_lock = threading.Lock()
_model: Any | None = None
_model_error: Exception | None = None


class DetectorUnavailable(RuntimeError):
    """Raised when the configured model cannot be loaded or run."""


def detector_enabled() -> bool:
    return os.getenv("TRUTHLENS_DETECTOR", "off").strip().lower() == "smaug"


def _friendly_error(error: Exception) -> str:
    if isinstance(error, (ImportError, ModuleNotFoundError)):
        return (
            "The Smaug detector runtime is missing. Install backend/detector-requirements.txt, "
            "set TRUTHLENS_DETECTOR=smaug, and restart the API."
        )
    return (
        "The Smaug detector could not load its model. Install the versions in "
        "backend/detector-requirements.txt, check model download access and disk space, "
        "then restart the API."
    )


def _load_model() -> Any:
    global _model, _model_error
    if _model is not None:
        return _model
    if _model_error is not None:
        raise DetectorUnavailable(_friendly_error(_model_error)) from _model_error

    with _load_lock:
        if _model is not None:
            return _model
        if _model_error is not None:
            raise DetectorUnavailable(_friendly_error(_model_error)) from _model_error
        try:
            from huggingface_hub import snapshot_download

            if importlib.util.find_spec("sentence_transformers") is None:
                raise ModuleNotFoundError("sentence_transformers")

            revision = os.getenv("TRUTHLENS_DETECTOR_REVISION", DEFAULT_MODEL_REVISION)
            model_path = Path(snapshot_download(MODEL_ID, revision=revision))
            spec = importlib.util.spec_from_file_location("smaug_image_detect", model_path / "smaug_image_detect.py")
            if spec is None or spec.loader is None:
                raise ImportError("Missing Smaug adapter")
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            _model = module.SmaugImageDetect.from_pretrained(str(model_path))
            return _model
        except Exception as error:
            _model_error = error
            raise DetectorUnavailable(_friendly_error(error)) from error


def detector_state() -> str:
    """Report cached model state without loading weights."""
    if not detector_enabled():
        return "disabled"
    if _model is not None:
        return "ready"
    if _model_error is not None:
        return "unavailable"
    return "pending"


def preload_detector(logger: Any) -> None:
    """Load the configured model before the server accepts uploads."""
    if not detector_enabled():
        return
    started = perf_counter()
    try:
        _load_model()
    except DetectorUnavailable:
        logger.exception("Smaug initialization failed after %.2f seconds", perf_counter() - started)
    else:
        logger.info("Smaug initialized in %.2f seconds", perf_counter() - started)


def score_image(image: Image.Image) -> float:
    """Return the model's raw AI score for a decoded image."""
    model = _load_model()
    try:
        with _inference_lock:
            score = float(model(image.convert("RGB")))
    except Exception as error:
        raise DetectorUnavailable("The Smaug model failed while scoring this image.") from error
    if not math.isfinite(score) or not 0.0 <= score <= 1.0:
        raise DetectorUnavailable("The Smaug model returned an invalid score.")
    return score


def reset_model_for_tests() -> None:
    """Reset cached state so model loading can be tested without downloaded weights."""
    global _model, _model_error
    with _load_lock:
        _model = None
        _model_error = None
