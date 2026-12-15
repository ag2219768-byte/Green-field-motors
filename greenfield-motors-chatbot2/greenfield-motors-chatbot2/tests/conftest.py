"""Shared pytest fixtures.

Every test gets its own temporary copy of the starter data, so tests never touch
data/ or starter_data/, and can't affect each other.
"""

import shutil
import sys
from pathlib import Path

import pytest

PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR))

STARTER = PROJECT_DIR / "starter_data"


@pytest.fixture(autouse=True)
def fixed_today(monkeypatch):
    """Freeze 'today' to the assignment date so results don't change over time."""
    monkeypatch.setenv("GM_TODAY", "2026-12-14")


@pytest.fixture
def data_dir(tmp_path):
    for name in ("knowledge_base.md", "slots.json"):
        shutil.copyfile(STARTER / name, tmp_path / name)
    return tmp_path


@pytest.fixture
def manager(data_dir):
    from booking_manager import BookingManager

    return BookingManager(data_dir)


@pytest.fixture
def valid_booking():
    """A booking that is valid against the starter data."""
    return {
        "customer_name": "Priya Sharma",
        "phone": "98765 43210",
        "car_make_model": "Hyundai Creta",
        "services": ["Oil change"],
        "slot_id": "S01",
    }
