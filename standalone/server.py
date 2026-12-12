"""Serve the standalone site and optional Smaug on one origin."""
import logging
import os
from pathlib import Path

from flask import Response, send_from_directory
from waitress import serve

from backend.app import app
from backend.detector import preload_detector
from .writing import writing

ROOT = Path(__file__).resolve().parent
app.register_blueprint(writing)


@app.get("/js/config.js")
def image_config():
    return Response("window.TRUTHLENS_CONFIG = Object.freeze({apiUrl: '/analyze'});",
                    mimetype="application/javascript")


@app.get("/")
@app.get("/<path:asset>")
def frontend(asset="index.html"):
    directory = ROOT.parent / "frontend" if asset.startswith("css/") else ROOT / "site"
    return send_from_directory(directory, asset)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    preload_detector(app.logger)
    serve(app, host=os.getenv("TRUTHLENS_HOST", "127.0.0.1"),
          port=int(os.getenv("PORT", "8788")), threads=3)
