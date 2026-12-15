"""Tests for validation, book_appointment() and double-booking prevention."""

import json
import multiprocessing
import re
import threading

import pytest
from conftest import PROJECT_DIR, STARTER

from booking_manager import BookingManager, normalize_phone


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


# ---------------- successful booking ----------------

def test_successful_booking_saves_and_marks_slot(manager, data_dir, valid_booking):
    result = manager.book_appointment(**valid_booking)
    assert result["ok"], result
    booking = result["booking"]
    assert re.fullmatch(r"GM-20270111-[0-9A-F]{4}", booking["reference"])
    assert booking["phone"] == "9876543210"
    assert booking["total_price_inr"] == 2500

    saved = read(data_dir / "bookings.json")["bookings"]
    assert len(saved) == 1 and saved[0]["reference"] == booking["reference"]

    slots = {s["id"]: s for s in read(data_dir / "slots.json")["slots"]}
    assert slots["S01"]["available"] is False
    # The slot no longer shows up as available.
    assert "S01" not in [s["slot_id"] for s in manager.check_availability()["available_slots"]]


def test_general_service_booking(manager, valid_booking):
    valid_booking.update(services=["General service"], slot_id="S03")  # 15:00-18:00, ends exactly at close
    result = manager.book_appointment(**valid_booking)
    assert result["ok"], result
    assert result["booking"]["end_time"] == "18:00"


def test_multiple_services_booking(manager, valid_booking):
    valid_booking.update(services=["Oil change", "Tyre rotation", "Full car wash"], slot_id="S13")
    # 45 + 30 + 30 = 1h45 from 12:30 ends at 2:15 PM, after Saturday's 2 PM close, so it must fail.
    result = manager.book_appointment(**valid_booking)
    assert not result["ok"]
    valid_booking.update(services=["Oil change", "Tyre rotation"])  # 1h15 -> ends 13:45
    result = manager.book_appointment(**valid_booking)
    assert result["ok"], result
    assert result["booking"]["total_price_inr"] == 3700
    assert result["booking"]["total_duration"] == "1 hour 15 min"


def test_unique_references(manager, valid_booking):
    refs = set()
    for slot in ["S01", "S03", "S04", "S07"]:
        valid_booking["slot_id"] = slot
        refs.add(manager.book_appointment(**valid_booking)["booking"]["reference"])
    assert len(refs) == 4


# ---------------- unavailable / invalid slots ----------------

@pytest.mark.parametrize("taken", ["S02", "S05", "S06", "S11"])
def test_booking_unavailable_slot_fails(manager, data_dir, valid_booking, taken):
    valid_booking["slot_id"] = taken
    result = manager.book_appointment(**valid_booking)
    assert not result["ok"] and "already booked" in result["errors"][0]
    assert read(data_dir / "bookings.json")["bookings"] == []


def test_nonexistent_slot_fails(manager, valid_booking):
    valid_booking["slot_id"] = "S99"
    assert not manager.book_appointment(**valid_booking)["ok"]


@pytest.mark.parametrize("slot", ["S07", "S09", "S13"])
def test_general_service_after_closing_fails(manager, valid_booking, slot):
    valid_booking.update(services=["General service"], slot_id=slot)
    result = manager.book_appointment(**valid_booking)
    assert not result["ok"] and "closing time" in result["errors"][0]


# ---------------- double booking ----------------

def test_double_booking_sequential(manager, valid_booking):
    assert manager.book_appointment(**valid_booking)["ok"]
    second = manager.book_appointment(**{**valid_booking, "customer_name": "Someone Else"})
    assert not second["ok"]


def test_double_booking_concurrent_threads(data_dir, valid_booking):
    """10 threads, each with its own manager (like separate Streamlit sessions), race for S01."""
    results = []
    barrier = threading.Barrier(10)

    def worker(i):
        m = BookingManager(data_dir)
        barrier.wait()
        results.append(m.book_appointment(**{**valid_booking, "customer_name": f"Customer {chr(65 + i)}"}))

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(10)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert sum(r["ok"] for r in results) == 1
    assert len(read(data_dir / "bookings.json")["bookings"]) == 1


def _process_worker(project_dir, data_dir, booking, name, queue):
    import os, sys
    sys.path.insert(0, project_dir)
    os.environ["GM_TODAY"] = "2026-12-14"
    from booking_manager import BookingManager as BM
    queue.put(BM(data_dir).book_appointment(**{**booking, "customer_name": name})["ok"])


def test_double_booking_concurrent_processes(data_dir, valid_booking):
    """Separate OS processes (like two app instances) racing for the same slot."""
    ctx = multiprocessing.get_context("spawn")
    queue = ctx.Queue()
    procs = [
        ctx.Process(target=_process_worker, args=(str(PROJECT_DIR), str(data_dir), valid_booking, f"Customer {chr(65 + i)}", queue))
        for i in range(4)
    ]
    for p in procs:
        p.start()
    for p in procs:
        p.join(timeout=60)
    outcomes = [queue.get(timeout=5) for _ in procs]
    assert outcomes.count(True) == 1
    assert len(read(data_dir / "bookings.json")["bookings"]) == 1


# ---------------- missing / invalid customer details ----------------

@pytest.mark.parametrize(
    "field, value",
    [
        ("customer_name", ""),
        ("phone", ""),
        ("car_make_model", ""),
        ("services", []),
        ("slot_id", ""),
    ],
)
def test_missing_details_rejected(manager, data_dir, valid_booking, field, value):
    valid_booking[field] = value
    result = manager.book_appointment(**valid_booking)
    assert not result["ok"]
    assert read(data_dir / "bookings.json")["bookings"] == []


def test_all_errors_reported_together(manager):
    result = manager.validate_booking("", "123", "", ["Teleportation"], "S02")
    assert not result.ok and len(result.errors) == 5


@pytest.mark.parametrize(
    "phone",
    ["12345", "98765432100000", "5876543210", "phone: 98765", "98765abcde", "0000000000", "+1 415 555 0101"],
)
def test_invalid_phone_numbers(phone):
    with pytest.raises(ValueError):
        normalize_phone(phone)


@pytest.mark.parametrize(
    "phone, expected",
    [
        ("9876543210", "9876543210"),
        ("+91 98765 43210", "9876543210"),
        ("+91-98765-43210", "9876543210"),
        ("09876543210", "9876543210"),
        ("080-1234-5678", "8012345678"),
    ],
)
def test_valid_phone_numbers(phone, expected):
    assert normalize_phone(phone) == expected


@pytest.mark.parametrize("name", ["R2D2", "x", "<script>", "Robert'); DROP TABLE"])
def test_invalid_names(manager, valid_booking, name):
    valid_booking["customer_name"] = name
    assert not manager.book_appointment(**valid_booking)["ok"]


def test_unknown_service_rejected(manager, valid_booking):
    valid_booking["services"] = ["Oil change", "Engine rebuild"]
    result = manager.book_appointment(**valid_booking)
    assert not result["ok"] and "Engine rebuild" in result["errors"][0]


# ---------------- loaner policy ----------------

def test_loaner_allowed_for_general_service(manager, valid_booking):
    valid_booking.update(services=["General service"], loaner_requested=True)
    result = manager.book_appointment(**valid_booking)
    assert result["ok"] and result["booking"]["loaner_requested"] is True


def test_loaner_rejected_for_short_service(manager, valid_booking):
    valid_booking["loaner_requested"] = True
    assert not manager.book_appointment(**valid_booking)["ok"]


# ---------------- persistence safety ----------------

def test_starter_data_never_modified(manager, valid_booking):
    before = (STARTER / "slots.json").read_bytes()
    manager.book_appointment(**valid_booking)
    assert (STARTER / "slots.json").read_bytes() == before


def test_no_temp_files_left_behind(manager, data_dir, valid_booking):
    manager.book_appointment(**valid_booking)
    assert not list(data_dir.glob("*.tmp"))


def test_booking_survives_crash_between_writes(manager, data_dir, valid_booking):
    """If bookings.json was written but slots.json wasn't, the slot must still count as taken."""
    manager.book_appointment(**valid_booking)
    slots = read(data_dir / "slots.json")
    for s in slots["slots"]:
        if s["id"] == "S01":
            s["available"] = True  # simulate the crash: slot file not updated
    (data_dir / "slots.json").write_text(json.dumps(slots), encoding="utf-8")
    assert "S01" not in [s["slot_id"] for s in manager.check_availability()["available_slots"]]
    assert not manager.book_appointment(**{**valid_booking, "customer_name": "Late Comer"})["ok"]


def test_corrupt_bookings_file_reports_failure(manager, data_dir, valid_booking):
    (data_dir / "bookings.json").write_text("{not json", encoding="utf-8")
    result = manager.book_appointment(**valid_booking)
    assert not result["ok"] and "Nothing was booked" in result["errors"][0]


def test_reset_restores_slots_and_clears_bookings(manager, data_dir, valid_booking):
    manager.book_appointment(**valid_booking)
    manager.reset()
    assert read(data_dir / "bookings.json")["bookings"] == []
    assert "S01" in [s["slot_id"] for s in manager.check_availability()["available_slots"]]
