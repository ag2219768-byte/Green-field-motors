"""Tests for knowledge-base parsing and check_availability()."""

import pytest

from knowledge_base import KnowledgeBase


def ids(result):
    return [s["slot_id"] for s in result["available_slots"]]


# ---------------- knowledge base parsing ----------------

def test_kb_services_parsed_from_markdown(manager):
    services = manager.kb.services
    assert services["Oil change"].price_inr == 2500 and services["Oil change"].duration_min == 45
    assert services["General service"].duration_min == 180
    assert services["AC check & refill"].duration_min == 60
    assert len(services) == 6


def test_kb_hours_parsed(manager):
    assert manager.kb.hours_for(0).close_min == 18 * 60   # Monday closes 6 PM
    assert manager.kb.hours_for(5).close_min == 14 * 60   # Saturday closes 2 PM
    assert manager.kb.hours_for(5).open_min == 9 * 60     # Saturday opens 9 AM
    assert manager.kb.hours_for(6) is None                # Sunday closed


def test_kb_alias_and_unknown_service(manager):
    assert manager.kb.resolve_service("tire rotation").name == "Tyre rotation"
    assert manager.kb.resolve_service("  OIL CHANGE ").name == "Oil change"
    assert manager.kb.resolve_service("wheel alignment") is None


def test_kb_parse_fails_loudly_on_broken_file(tmp_path):
    broken = tmp_path / "kb.md"
    broken.write_text("# Nothing useful here", encoding="utf-8")
    with pytest.raises(ValueError):
        KnowledgeBase(broken)


# ---------------- availability ----------------

def test_no_filters_returns_only_open_slots_in_order(manager):
    result = manager.check_availability()
    assert result["ok"]
    assert ids(result) == ["S01", "S03", "S04", "S07", "S08", "S09", "S10", "S12", "S13"]


@pytest.mark.parametrize("taken", ["S02", "S05", "S06", "S11"])
def test_occupied_slots_never_suggested(manager, taken):
    assert taken not in ids(manager.check_availability())


def test_earliest_oil_change(manager):
    result = manager.check_availability(services=["oil change"])
    assert ids(result)[0] == "S01"


def test_thursday_afternoon(manager):
    result = manager.check_availability(day_of_week="Thursday", time_of_day="afternoon")
    assert ids(result) == ["S08", "S09"]


def test_friday_only_one_open_slot(manager):
    assert ids(manager.check_availability(day_of_week="friday")) == ["S10"]


def test_general_service_respects_closing_time(manager):
    result = manager.check_availability(services=["General service"])
    assert ids(result) == ["S01", "S03", "S04", "S08", "S10", "S12"]
    excluded = {s["slot_id"]: s["reason"] for s in result["unavailable_or_unsuitable_slots"]}
    assert "7:00 PM" in excluded["S07"]   # Wed 16:00 + 3h
    assert "6:30 PM" in excluded["S09"]   # Thu 15:30 + 3h
    assert "3:30 PM" in excluded["S13"]   # Sat 12:30 + 3h, Saturday closes 2 PM


def test_ending_exactly_at_closing_is_allowed(manager):
    result = manager.check_availability(date_str="2027-01-11", services=["General service"])
    s03 = next(s for s in result["available_slots"] if s["slot_id"] == "S03")
    assert s03["end_time"] == "18:00"


def test_multiple_services_combined_duration(manager):
    result = manager.check_availability(day_of_week="Saturday", services=["Oil change", "AC check & refill"])
    assert result["total_duration"] == "1 hour 45 min"
    assert ids(result) == ["S12"]  # S13 would end 2:15 PM


def test_all_six_services_fit_only_long_slots(manager):
    everything = ["Oil change", "Tyre rotation", "Brake inspection", "Full car wash", "General service", "AC check & refill"]
    assert ids(manager.check_availability(services=everything)) == ["S01", "S04", "S10"]


def test_duplicate_services_counted_once(manager):
    result = manager.check_availability(services=["oil change", "Oil change"])
    assert result["total_duration"] == "45 min"


@pytest.mark.parametrize("bad_date", ["2027-02-30", "15/01/2027", "next friday", "2027-13-01"])
def test_invalid_dates_rejected(manager, bad_date):
    result = manager.check_availability(date_str=bad_date)
    assert not result["ok"]


def test_past_date_rejected(manager):
    result = manager.check_availability(date_str="2026-12-01")
    assert not result["ok"] and "past" in result["errors"][0]


def test_sunday_rejected(manager):
    result = manager.check_availability(date_str="2027-01-17")
    assert not result["ok"] and "closed" in result["errors"][0]


def test_date_without_slots_explains_range(manager):
    result = manager.check_availability(date_str="2026-12-15")  # 'tomorrow' in the demo
    assert result["ok"] and result["available_slots"] == []
    assert "2027-01-11 to 2027-01-16" in result["notes"][0]


def test_date_and_weekday_conflict(manager):
    result = manager.check_availability(date_str="2027-01-14", day_of_week="Friday")
    assert not result["ok"]


def test_preferred_time_exact_match(manager):
    result = manager.check_availability(day_of_week="Thursday", preferred_time="15:30")
    assert ids(result) == ["S09"]


def test_preferred_time_no_match_lists_alternatives(manager):
    result = manager.check_availability(day_of_week="Thursday", preferred_time="14:00")
    assert ids(result) == ["S08", "S09"]
    assert any("No open slot starts at 2:00 PM" in n for n in result["notes"])


@pytest.mark.parametrize("bad_time", ["2pm", "25:00", "14:60"])
def test_invalid_preferred_time(manager, bad_time):
    assert not manager.check_availability(preferred_time=bad_time)["ok"]


def test_unknown_service_rejected(manager):
    result = manager.check_availability(services=["Wheel alignment"])
    assert not result["ok"] and "080-1234-5678" in result["errors"][0]


def test_invalid_time_of_day(manager):
    assert not manager.check_availability(time_of_day="midnight")["ok"]


def test_edited_starter_kb_reaches_the_app(tmp_path):
    """Live-interview scenario: add a service to the KB and the backend picks it up."""
    import os, shutil, config
    from conftest import STARTER
    from booking_manager import BookingManager
    starter, data = tmp_path / "starter", tmp_path / "data"
    starter.mkdir()
    for name in ("knowledge_base.md", "slots.json"):
        shutil.copyfile(STARTER / name, starter / name)
    config.ensure_data_files(data, starter)
    kb = starter / "knowledge_base.md"
    kb.write_text(kb.read_text(encoding="utf-8").replace(
        "| AC check & refill    | ₹1,800 | 1 hour   |",
        "| AC check & refill    | ₹1,800 | 1 hour   |\n| Wheel alignment      | ₹900   | 45 min   |"), encoding="utf-8")
    os.utime(kb, (kb.stat().st_atime + 5, kb.stat().st_mtime + 5))
    config.ensure_data_files(data, starter)
    assert BookingManager(data).kb.resolve_service("wheel alignment").price_inr == 900
