"""Central configuration: file paths, environment variables and data setup.

Everything that might differ between machines (API key, model, data folder)
is read from environment variables, loaded from a local .env file.
"""

from __future__ import annotations

import json
import os
import shutil
from datetime import date
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

# Original files from the assignment. These are NEVER modified by the app.
STARTER_DATA_DIR = BASE_DIR / "starter_data"

# Working copies the app reads and writes. Can be overridden (tests use a temp dir).
DATA_DIR = Path(os.getenv("GM_DATA_DIR", BASE_DIR / "data"))

KB_FILENAME = "knowledge_base.md"
SLOTS_FILENAME = "slots.json"
BOOKINGS_FILENAME = "bookings.json"
LOCK_FILENAME = ".booking.lock"

DEALERSHIP_PHONE = "080-1234-5678"

# --- LLM settings (any OpenAI-compatible provider: Gemini, Groq, OpenAI...) ---
LLM_API_KEY = os.getenv("LLM_API_KEY", "")
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "")
LLM_MODEL = os.getenv("LLM_MODEL", "")
MAX_TOOL_ROUNDS = int(os.getenv("MAX_TOOL_ROUNDS", "6"))


def today() -> date:
    """Today's date. GM_TODAY (YYYY-MM-DD) overrides it, which keeps tests and demos repeatable."""
    override = os.getenv("GM_TODAY")
    return date.fromisoformat(override) if override else date.today()


def ensure_data_files(data_dir: Path = DATA_DIR, starter_dir: Path = STARTER_DATA_DIR) -> None:
    """Create the working data folder from the starter data if files are missing."""
    data_dir.mkdir(parents=True, exist_ok=True)
    # The knowledge base is read-only, so keep the working copy in sync: if someone edits
    # starter_data/knowledge_base.md (e.g. adds a service), the app picks it up on restart.
    kb_src, kb_dst = starter_dir / KB_FILENAME, data_dir / KB_FILENAME
    if not kb_dst.exists() or kb_src.stat().st_mtime > kb_dst.stat().st_mtime:
        shutil.copyfile(kb_src, kb_dst)
    if not (data_dir / SLOTS_FILENAME).exists():
        shutil.copyfile(starter_dir / SLOTS_FILENAME, data_dir / SLOTS_FILENAME)
    bookings = data_dir / BOOKINGS_FILENAME
    if not bookings.exists():
        bookings.write_text(json.dumps({"bookings": []}, indent=2), encoding="utf-8")


def reset_data(data_dir: Path = DATA_DIR, starter_dir: Path = STARTER_DATA_DIR) -> None:
    """Restore slots from the starter data and delete all bookings (used before demos)."""
    data_dir.mkdir(parents=True, exist_ok=True)
    for name in (KB_FILENAME, SLOTS_FILENAME):
        shutil.copyfile(starter_dir / name, data_dir / name)
    (data_dir / BOOKINGS_FILENAME).write_text(json.dumps({"bookings": []}, indent=2), encoding="utf-8")
