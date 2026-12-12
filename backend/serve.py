"""Run TruthLens behind Waitress, a Windows-compatible WSGI server."""
from __future__ import annotations

import logging
import os

from waitress import serve

if __package__:
    from .app import app
    from .detector import preload_detector
else:  # Support `python backend/serve.py` from the project root.
    from app import app
    from detector import preload_detector


if __name__ == "__main__":
    host = os.getenv("TRUTHLENS_HOST", "127.0.0.1")
    port = int(os.getenv("PORT", "5000"))
    logging.basicConfig(level=logging.INFO)
    preload_detector(app.logger)
    serve(app, host=host, port=port)

