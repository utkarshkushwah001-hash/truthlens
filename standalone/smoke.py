"""Smoke-test a bundled app locally or test its public HTTPS endpoint."""

import argparse
from io import BytesIO
import json
from urllib.request import Request, urlopen

from PIL import Image, ImageDraw, ImageFont

TEXT = (
    "A tank controller uses two float switches to keep the pump from starting and stopping "
    "too often. The lower switch starts the pump when the water level falls. The upper "
    "switch stops it once the tank fills. The gap between the switches gives the pump "
    "a longer run and leaves room for small changes in water level."
)
ORIGINAL = TEXT.replace("a longer run", "a shorter run")
OCR_TEXT = "The pump shuts off at the upper limit."


def screenshot():
    image = Image.new("RGB", (880, 160), "white")
    ImageDraw.Draw(image).text((30, 45), OCR_TEXT, fill="black", font=ImageFont.load_default(size=38))
    output = BytesIO()
    image.save(output, format="PNG")
    return output.getvalue()


def check(fetch):
    assert b"TruthLens" in fetch("/")
    page = fetch("/draft.html")
    script = fetch("/draft.js")
    assert b"Original draft" in page and b"generated-reference" not in page
    assert b"comparison.edits" in script and b"generated-reference" not in script
    print("PASS website and draft comparison UI", flush=True)
    data = json.loads(fetch("/analyze-text", json.dumps({"text": TEXT}).encode(), "application/json"))
    assert isinstance(data["score"], (int, float)), data
    assert data["ensemble"] is not None and data["research"] is not None, data
    print("PASS pasted answer, detector and local ensemble", flush=True)
    comparison = json.loads(fetch("/analyze-text", json.dumps({
        "text": TEXT, "original": ORIGINAL,
    }).encode(), "application/json"))["comparisons"]["original"]
    assert any(edit["before"] == "shorter" and edit["after"] == "longer"
               for edit in comparison["edits"]), comparison
    print("PASS draft comparison: shorter changed to longer", flush=True)

    boundary = "TruthLensAcceptanceTest"
    payload = (
        f"--{boundary}\r\nContent-Disposition: form-data; name=\"image\"; filename=\"sample.png\"\r\n"
        "Content-Type: image/png\r\n\r\n"
    ).encode() + screenshot() + f"\r\n--{boundary}--\r\n".encode()
    extracted = json.loads(fetch("/ocr", payload, f"multipart/form-data; boundary={boundary}"))
    assert OCR_TEXT.rstrip(".").lower() in extracted["text"].lower(), extracted
    print("PASS screenshot OCR", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", help="Public HTTPS URL. Defaults to the in-process app.")
    args = parser.parse_args()
    if args.url:
        if not args.url.startswith("https://"):
            parser.error("Use the public HTTPS endpoint.")

        def fetch(path, data=None, content_type=None):
            headers = {"Content-Type": content_type} if content_type else {}
            with urlopen(Request(args.url.rstrip("/") + path, data=data, headers=headers), timeout=120) as response:
                if not response.geturl().startswith("https://"):
                    raise RuntimeError("Request redirected away from HTTPS.")
                return response.read()
    else:
        from .server import app

        client = app.test_client()

        def fetch(path, data=None, content_type=None):
            response = client.open(path, method="GET" if data is None else "POST",
                                   data=data, content_type=content_type)
            if response.status_code != 200:
                raise RuntimeError(f"{path}: {response.status_code} {response.get_data(as_text=True)}")
            return response.data

    check(fetch)


if __name__ == "__main__":
    main()
