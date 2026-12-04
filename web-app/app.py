"""Vercel FastAPI entrypoint; run locally with uvicorn app:app."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from backend.application import create_app

app = create_app()
