import json
import os
import re
from difflib import SequenceMatcher
from pathlib import Path
from functools import lru_cache
from threading import Lock
from flask import Blueprint, jsonify, request
from PIL import Image, UnidentifiedImageError
import numpy as np

writing = Blueprint("writing", __name__)
ASSETS = Path(os.environ["TRUTHLENS_TEXT_ASSETS"]).resolve()
MODEL = ASSETS / "text-model"
lock = Lock()

@lru_cache(maxsize=1)
def detector():
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL, local_files_only=True)
    return tokenizer, model.eval()

@lru_cache(maxsize=1)
def reader():
    from rapidocr_onnxruntime import RapidOCR
    return RapidOCR(intra_op_num_threads=2, inter_op_num_threads=2)

@writing.post("/ocr")
def ocr():
    file = request.files.get("image")
    if not file:
        return jsonify(error="Choose a screenshot."), 400
    try:
        with Image.open(file.stream) as image:
            if image.format not in {"PNG","JPEG","WEBP"} or image.width * image.height > 16000000:
                return jsonify(error="Choose a PNG, JPEG or WebP under 16 megapixels."), 400
            pixels = np.asarray(image.convert("RGB"))[:, :, ::-1].copy()
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError):
        return jsonify(error="Could not decode the screenshot."), 400
    with lock:
        lines, _ = reader()(pixels)
    return jsonify(text="\n".join(line[1] for line in lines or []))

@writing.post("/analyze-text")
def analyze_text():
    data = request.get_json(silent=True)
    text = data.get("text") if isinstance(data, dict) else None
    if not isinstance(text, str) or len(text) > 20000 or len(text.split()) < 50:
        return jsonify(error="Enter at least 50 words and at most 20,000 characters."), 400
    comparisons = {}
    for field in ("original", "generated_reference"):
        reference = data.get(field, "")
        if not isinstance(reference, str) or len(reference) > 20000:
            return jsonify(error="Each comparison answer must be at most 20,000 characters."), 400
        if reference.strip():
            comparisons[field] = compare_answers(reference, text)
    with lock:
        tokenizer, model = detector()
        import torch
        ids = tokenizer.encode(text, add_special_tokens=False, verbose=False)
        scores, sizes = [], []
        fake_id = next(i for i, label in model.config.id2label.items() if label.lower() == "fake")
        for i in range(0, len(ids), 510):
            part = ids[i:i+510]
            batch = torch.tensor([[tokenizer.bos_token_id, *part, tokenizer.eos_token_id]])
            with torch.inference_mode():
                logits = model(input_ids=batch).logits
                scores.append(float(logits.softmax(dim=-1)[0, fake_id]))
            sizes.append(len(part))
    score = float(np.average(scores, weights=sizes))
    label = "AI-like" if score >= .8 else "Human-like" if score <= .2 else "Inconclusive"
    from .research_scores import research_scores
    try:
        with lock:
            signals = research_scores(text)
    except (OSError, ValueError, RuntimeError):
        from flask import current_app
        current_app.logger.exception("Research scoring unavailable")
        signals = None
    primary = round(score*100, 1)
    combined = None
    if signals and (Path(__file__).parent / "ensemble.json").is_file():
        params = json.loads((Path(__file__).parent / "ensemble.json").read_text())
        values = {"roberta": primary, **signals}
        vector = np.array([values[key] for key in params["features"]])
        standardized = (vector - params["mean"]) / params["scale"]
        margin = standardized @ params["coefficients"] + params["intercept"]
        combined = {"flagged": bool(margin > params["cutoff"])}
    return jsonify(
        verdict=label, score=primary, research=signals, ensemble=combined,
        comparisons=comparisons, authorship_probability=None,
    )


def compare_answers(reference, submission):
    """Compare literal wording in reading order with bounded input sizes."""
    before = re.findall(r"\S+", reference)
    after = re.findall(r"\S+", submission)
    matcher = SequenceMatcher(None, before[:1500], after[:1500], autojunk=False)
    edits = []
    for action, start, end, revised_start, revised_end in matcher.get_opcodes():
        if action != "equal":
            edits.append({
                "action": action,
                "before": " ".join(before[start:min(end, start + 24)]),
                "after": " ".join(after[revised_start:min(revised_end, revised_start + 24)]),
                "excerpt": end - start > 24 or revised_end - revised_start > 24,
            })
    return {
        "wording_match": round(100 * matcher.ratio(), 1),
        "edits": edits[:8],
        "edit_count": len(edits),
        "limited": max(len(before), len(after)) > 1500,
    }



@writing.get("/detector-demo")
def detector_demo():
    from flask import send_file
    return send_file(MODEL.parent / "detector-demo.json", mimetype="application/json")
