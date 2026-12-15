"""Booking backend: availability, validation and safe persistence.

This module is the ONLY code that reads or changes slots.json and bookings.json.
The LLM never touches these files. It can only ask for these functions to run
(through tools.py), and every argument is validated here again.

Concurrency model
-----------------
* One file lock (.booking.lock) guards every read and write of the data files.
  It works across threads (Streamlit sessions) and across processes, on Windows and Linux.
* book_appointment() does read -> re-check -> write while holding the lock,
  so two customers racing for the same slot can't both get it.
* Files are written atomically: write a temp file, fsync, then os.replace().
  A crash never leaves half-written JSON.
* A slot counts as taken if slots.json says unavailable OR a booking already uses it.
  This stays correct even if the process died between the two file writes.
"""

from __future__ import annotations

import json
import os
import re
import secrets
import tempfile
import time
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

from filelock import FileLock, Timeout

import config
from knowledge_base import WEEKDAYS, KnowledgeBase, Service

TIME_OF_DAY_RANGES = {  # [start, end) in minutes after midnight. Documented assumption.
    "morning": (0, 12 * 60),
    "afternoon": (12 * 60, 17 * 60),
    "evening": (17 * 60, 24 * 60),
}

NAME_PATTERN = re.compile(r"^[A-Za-z][A-Za-z .'\-]{1,79}$")


# --------------------------------------------------------------------------- #
# Small helpers
# --------------------------------------------------------------------------- #

def _hhmm_to_minutes(value: str) -> int:
    hour, minute = value.split(":")
    return int(hour) * 60 + int(minute)


def _minutes_to_hhmm(value: int) -> str:
    return f"{value // 60:02d}:{value % 60:02d}"


def _pretty_time(value: int) -> str:
    """870 -> '2:30 PM'."""
    hour, minute = divmod(value, 60)
    suffix = "AM" if hour < 12 else "PM"
    return f"{(hour % 12) or 12}:{minute:02d} {suffix}"


def format_duration(minutes: int) -> str:
    hours, mins = divmod(minutes, 60)
    parts = []
    if hours:
        parts.append(f"{hours} hour" + ("s" if hours > 1 else ""))
    if mins:
        parts.append(f"{mins} min")
    return " ".join(parts) or "0 min"


def parse_iso_date(value: str) -> date:
    """Strict YYYY-MM-DD. Raises ValueError for anything else, including 2027-02-30."""
    if not isinstance(value, str) or not re.fullmatch(r"\d{4}-\d{2}-\d{2}", value.strip()):
        raise ValueError(f"'{value}' is not a valid date. Use the format YYYY-MM-DD.")
    try:
        return date.fromisoformat(value.strip())
    except ValueError:
        raise ValueError(f"'{value}' is not a real calendar date.") from None


def normalize_phone(raw: str) -> str:
    """Validate an Indian phone number and return it as 10 digits.

    Accepts: 9876543210, +91 98765 43210, 091-9876543210, 09876543210, 080-1234-5678.
    Rejects letters, too few or too many digits, and 10-digit numbers not starting 6-9
    (unless written with the trunk 0, as landlines are, e.g. 080-...).
    """
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError("Phone number is missing.")
    text = raw.strip()
    if not re.fullmatch(r"[+\d\s\-()]+", text):
        raise ValueError("Phone number can only contain digits, spaces, '+', '-' and brackets.")
    digits = re.sub(r"\D", "", text)
    had_trunk_zero = False
    if len(digits) == 12 and digits.startswith("91"):
        digits = digits[2:]
    elif len(digits) == 13 and digits.startswith("091"):
        digits = digits[3:]
    elif len(digits) == 11 and digits.startswith("0"):
        digits, had_trunk_zero = digits[1:], True
    if len(digits) != 10 or digits.startswith("0"):
        raise ValueError("Please give a valid 10-digit Indian phone number.")
    if not had_trunk_zero and digits[0] not in "6789":
        raise ValueError("Indian mobile numbers start with 6, 7, 8 or 9. Landlines need the STD code with 0 (e.g. 080-...).")
    return digits


def validate_name(raw: str) -> str:
    name = re.sub(r"\s+", " ", (raw or "").strip())
    if not NAME_PATTERN.fullmatch(name):
        raise ValueError("Please give the customer's name using letters only (2-80 characters).")
    return name


def validate_car(raw: str) -> str:
    car = re.sub(r"\s+", " ", (raw or "").strip())
    if len(car) < 2 or len(car) > 60 or not re.search(r"[A-Za-z]", car):
        raise ValueError("Please give the car's make and model (for example 'Honda City').")
    return car


# --------------------------------------------------------------------------- #
# File helpers
# --------------------------------------------------------------------------- #

def _read_json(path: Path) -> dict:
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def _atomic_write_json(path: Path, data: Any) -> None:
    """Write to a temp file in the same folder, then atomically swap it in."""
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(data, handle, indent=2, ensure_ascii=False)
            handle.flush()
            os.fsync(handle.fileno())
        # On Windows, os.replace can briefly fail if antivirus or an editor has the file
        # open, so retry a few times before giving up.
        for attempt in range(5):
            try:
                os.replace(tmp_name, path)
                return
            except PermissionError:
                if attempt == 4:
                    raise
                time.sleep(0.05 * (attempt + 1))
    finally:
        if os.path.exists(tmp_name):
            os.remove(tmp_name)


# --------------------------------------------------------------------------- #
# Result types
# --------------------------------------------------------------------------- #

@dataclass
class ValidationResult:
    ok: bool
    errors: list[str] = field(default_factory=list)
    details: dict[str, Any] = field(default_factory=dict)  # normalized booking, when ok


# --------------------------------------------------------------------------- #
# The manager
# --------------------------------------------------------------------------- #

class BookingManager:
    def __init__(self, data_dir: Path | None = None, lock_timeout: float = 10.0):
        self.data_dir = Path(data_dir or config.DATA_DIR)
        config.ensure_data_files(self.data_dir)
        self.slots_path = self.data_dir / config.SLOTS_FILENAME
        self.bookings_path = self.data_dir / config.BOOKINGS_FILENAME
        self.kb = KnowledgeBase(self.data_dir / config.KB_FILENAME)
        self._lock = FileLock(str(self.data_dir / config.LOCK_FILENAME), timeout=lock_timeout)

    # ---------- reading state ----------

    def _load_state(self) -> tuple[list[dict], list[dict]]:
        """Read slots and bookings. Caller must hold the lock."""
        slots = _read_json(self.slots_path).get("slots", [])
        bookings = _read_json(self.bookings_path).get("bookings", [])
        return slots, bookings

    @staticmethod
    def _taken_slot_ids(slots: list[dict], bookings: list[dict]) -> set[str]:
        taken = {s["id"] for s in slots if not s.get("available", False)}
        taken |= {b["slot_id"] for b in bookings if b.get("status", "confirmed") == "confirmed"}
        return taken

    def get_bookings(self) -> list[dict]:
        with self._lock:
            return self._load_state()[1]

    # ---------- services ----------

    def resolve_services(self, raw_services: list[str] | None) -> tuple[list[Service], list[str]]:
        """Return (services, errors). Unknown services become errors, duplicates are removed."""
        if not raw_services:
            return [], ["Please choose at least one service."]
        if not isinstance(raw_services, list) or not all(isinstance(s, str) for s in raw_services):
            return [], ["Services must be a list of service names."]
        services: list[Service] = []
        errors: list[str] = []
        for raw in raw_services:
            service = self.kb.resolve_service(raw)
            if service is None:
                offered = ", ".join(self.kb.services)
                errors.append(
                    f"'{raw}' is not a service on Greenfield Motors' price list. "
                    f"Offered services: {offered}. For anything else, call {config.DEALERSHIP_PHONE}."
                )
            elif service not in services:
                services.append(service)
        return services, errors

    # ---------- slot timing ----------

    def _slot_window(self, slot: dict, duration_min: int) -> dict:
        """Work out when an appointment in this slot would end and whether it fits opening hours."""
        slot_date = date.fromisoformat(slot["date"])
        weekday = slot_date.weekday()
        hours = self.kb.hours_for(weekday)
        start = _hhmm_to_minutes(slot["time"])
        end = start + duration_min
        if hours is None:
            return {"fits": False, "end": end, "reason": f"the dealership is closed on {WEEKDAYS[weekday]}s"}
        if start < hours.open_min:
            return {"fits": False, "end": end, "reason": f"it starts before opening time ({_pretty_time(hours.open_min)})"}
        # Ending exactly at closing time is allowed. The rule only forbids ending AFTER closing.
        if end > hours.close_min:
            return {
                "fits": False,
                "end": end,
                "reason": (
                    f"it would end at {_pretty_time(end)}, after {WEEKDAYS[weekday]} closing time "
                    f"({_pretty_time(hours.close_min)})"
                ),
            }
        return {"fits": True, "end": end, "reason": ""}

    def _describe_slot(self, slot: dict, duration_min: int | None) -> dict:
        slot_date = date.fromisoformat(slot["date"])
        info = {
            "slot_id": slot["id"],
            "date": slot["date"],
            "day": WEEKDAYS[slot_date.weekday()],  # computed from the date, not trusted from the file
            "start_time": slot["time"],
            "start_time_display": _pretty_time(_hhmm_to_minutes(slot["time"])),
        }
        if duration_min:
            end = _hhmm_to_minutes(slot["time"]) + duration_min
            info["end_time"] = _minutes_to_hhmm(end)
            info["end_time_display"] = _pretty_time(end)
        return info

    # ---------- public: availability ----------

    def check_availability(
        self,
        date_str: str | None = None,
        day_of_week: str | None = None,
        time_of_day: str | None = None,
        preferred_time: str | None = None,
        services: list[str] | None = None,
    ) -> dict:
        """Return the open slots that match the filters and fit the services' total duration.

        All filters are optional. With none, every open slot is returned (earliest first).
        The answer also explains WHY open slots were left out (e.g. would end after closing),
        so the bot can tell the customer honestly instead of guessing.
        """
        errors: list[str] = []
        notes: list[str] = []

        # --- validate filters ---
        target_date: date | None = None
        if date_str:
            try:
                target_date = parse_iso_date(date_str)
            except ValueError as exc:
                errors.append(str(exc))
            else:
                if target_date < config.today():
                    errors.append(f"{target_date.isoformat()} is in the past (today is {config.today().isoformat()}).")
                elif self.kb.hours_for(target_date.weekday()) is None:
                    errors.append(
                        f"{target_date.isoformat()} is a {WEEKDAYS[target_date.weekday()]}, "
                        "and the service department is closed that day."
                    )

        weekday_filter: int | None = None
        if day_of_week:
            name = day_of_week.strip().capitalize()
            if name not in WEEKDAYS:
                errors.append(f"'{day_of_week}' is not a day of the week.")
            else:
                weekday_filter = WEEKDAYS.index(name)
                if self.kb.hours_for(weekday_filter) is None:
                    errors.append(f"The service department is closed on {name}s.")
                if target_date and target_date.weekday() != weekday_filter:
                    errors.append(
                        f"{target_date.isoformat()} is a {WEEKDAYS[target_date.weekday()]}, not a {name}. "
                        "Please check which one the customer meant."
                    )

        time_range = None
        if time_of_day:
            time_range = TIME_OF_DAY_RANGES.get(time_of_day.strip().lower())
            if time_range is None:
                errors.append("time_of_day must be one of: morning, afternoon, evening.")

        preferred_minutes = None
        if preferred_time:
            if not re.fullmatch(r"([01]\d|2[0-3]):[0-5]\d", preferred_time.strip()):
                errors.append(f"'{preferred_time}' is not a valid time. Use 24-hour HH:MM, e.g. 14:00.")
            else:
                preferred_minutes = _hhmm_to_minutes(preferred_time.strip())

        duration = None
        resolved_names: list[str] = []
        if services:
            resolved, service_errors = self.resolve_services(services)
            errors.extend(service_errors)
            if resolved:
                duration = sum(s.duration_min for s in resolved)
                resolved_names = [s.name for s in resolved]

        if errors:
            return {"ok": False, "errors": errors}

        # --- filter slots under the lock (consistent snapshot) ---
        with self._lock:
            slots, bookings = self._load_state()
        taken = self._taken_slot_ids(slots, bookings)
        all_dates = sorted({s["date"] for s in slots})

        def matches_date_filters(slot: dict) -> bool:
            slot_date = date.fromisoformat(slot["date"])
            if slot_date < config.today():
                return False
            if target_date and slot_date != target_date:
                return False
            if weekday_filter is not None and slot_date.weekday() != weekday_filter:
                return False
            if time_range:
                start = _hhmm_to_minutes(slot["time"])
                if not (time_range[0] <= start < time_range[1]):
                    return False
            return True

        candidates = sorted(
            (s for s in slots if matches_date_filters(s)),
            key=lambda s: (s["date"], s["time"]),
        )

        available, excluded = [], []
        for slot in candidates:
            if slot["id"] in taken:
                excluded.append({**self._describe_slot(slot, None), "reason": "already booked"})
                continue
            window = self._slot_window(slot, duration or 0)
            if not window["fits"]:
                excluded.append({**self._describe_slot(slot, duration), "reason": f"too short for these services: {window['reason']}"})
                continue
            available.append(self._describe_slot(slot, duration))

        if preferred_minutes is not None:
            exact = [s for s in available if _hhmm_to_minutes(s["start_time"]) == preferred_minutes]
            if not exact:
                notes.append(
                    f"No open slot starts at {_pretty_time(preferred_minutes)} for these filters. "
                    "The other open slots are listed instead."
                )
            else:
                available = exact

        if target_date and not any(s["date"] == target_date.isoformat() for s in slots):
            notes.append(
                f"There are no appointment slots at all on {target_date.isoformat()}. "
                f"Slots exist only from {all_dates[0]} to {all_dates[-1]}."
            )

        result: dict[str, Any] = {
            "ok": True,
            "available_slots": available,
            "unavailable_or_unsuitable_slots": excluded,
            "slot_dates_in_system": f"{all_dates[0]} to {all_dates[-1]}" if all_dates else "none",
        }
        if resolved_names:
            result["services"] = resolved_names
            result["total_duration"] = format_duration(duration or 0)
        if notes:
            result["notes"] = notes
        if not available:
            result["message"] = "No open slot matches these filters."
        return result

    # ---------- public: validation (used for the summary before confirmation) ----------

    def validate_booking(
        self,
        customer_name: str,
        phone: str,
        car_make_model: str,
        services: list[str],
        slot_id: str,
        loaner_requested: bool = False,
        _state: tuple[list[dict], list[dict]] | None = None,
    ) -> ValidationResult:
        """Check every booking detail against the real data. Nothing is saved."""
        errors: list[str] = []
        details: dict[str, Any] = {}

        for label, func, value in (
            ("customer_name", validate_name, customer_name),
            ("phone", normalize_phone, phone),
            ("car_make_model", validate_car, car_make_model),
        ):
            try:
                details[label] = func(value)
            except (ValueError, TypeError) as exc:
                errors.append(str(exc))

        resolved, service_errors = self.resolve_services(services)
        errors.extend(service_errors)

        if _state is None:
            with self._lock:
                slots, bookings = self._load_state()
        else:
            slots, bookings = _state

        slot = next((s for s in slots if s["id"] == str(slot_id).strip().upper()), None) if slot_id else None
        if slot is None:
            errors.append(f"Slot '{slot_id}' does not exist. Check availability to get a valid slot.")
        elif slot["id"] in self._taken_slot_ids(slots, bookings):
            errors.append(f"Slot {slot['id']} ({slot['date']} {slot['time']}) is already booked.")
        elif date.fromisoformat(slot["date"]) < config.today():
            errors.append(f"Slot {slot['id']} is in the past.")
        elif resolved:
            duration = sum(s.duration_min for s in resolved)
            window = self._slot_window(slot, duration)
            if not window["fits"]:
                errors.append(f"Slot {slot['id']} can't fit {format_duration(duration)} of work: {window['reason']}.")

        # Loaner policy (KB): free loaners only for services longer than 2 hours.
        # Whether several shorter services add up to "longer than 2 hours" isn't stated in the KB,
        # so the backend only accepts a loaner request when one service on its own is > 2 hours.
        if loaner_requested and resolved and not any(s.duration_min > 120 for s in resolved):
            errors.append(
                "Free loaner cars are only for services longer than 2 hours (e.g. General service). "
                f"For other cases please call {config.DEALERSHIP_PHONE}."
            )

        if errors:
            return ValidationResult(ok=False, errors=errors)

        duration = sum(s.duration_min for s in resolved)
        end = _hhmm_to_minutes(slot["time"]) + duration
        slot_info = self._describe_slot(slot, duration)
        details.update(
            {
                "services": [s.name for s in resolved],
                "service_lines": [
                    {"service": s.name, "price_inr": s.price_inr, "duration": format_duration(s.duration_min)}
                    for s in resolved
                ],
                "total_price_inr": sum(s.price_inr for s in resolved),
                "total_duration_min": duration,
                "total_duration": format_duration(duration),
                "slot_id": slot["id"],
                "date": slot["date"],
                "day": slot_info["day"],
                "start_time": slot["time"],
                "end_time": _minutes_to_hhmm(end),
                "time_display": f"{slot_info['start_time_display']} – {_pretty_time(end)}",
                "loaner_requested": bool(loaner_requested),
                "price_note": "Prices include taxes. Parts replaced during inspection are charged separately.",
            }
        )
        return ValidationResult(ok=True, details=details)

    # ---------- public: booking ----------

    def book_appointment(
        self,
        customer_name: str,
        phone: str,
        car_make_model: str,
        services: list[str],
        slot_id: str,
        loaner_requested: bool = False,
    ) -> dict:
        """Validate and save a booking. Safe against double booking.

        Note: this function does NOT check customer confirmation. That gate lives in
        tools.py, which is the only place the chatbot can reach this from.
        """
        try:
            with self._lock:
                # Re-read and re-validate INSIDE the lock. Whatever was checked earlier
                # may be stale because another customer could have booked since.
                state = self._load_state()
                result = self.validate_booking(
                    customer_name, phone, car_make_model, services, slot_id, loaner_requested, _state=state
                )
                if not result.ok:
                    return {"ok": False, "errors": result.errors}

                slots, bookings = state
                details = result.details
                existing_refs = {b["reference"] for b in bookings}
                reference = self._new_reference(details["date"], existing_refs)

                booking = {
                    "reference": reference,
                    "status": "confirmed",
                    "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                    **{k: v for k, v in details.items() if k not in ("service_lines", "price_note")},
                }

                # Save the booking first, then mark the slot taken. If we crash between the two,
                # _taken_slot_ids() still treats the slot as taken because the booking exists.
                _atomic_write_json(self.bookings_path, {"bookings": bookings + [booking]})

                # From here the booking IS saved. A failure to update slots.json must not be
                # reported as "nothing was booked", because that would be a lie.
                try:
                    full_slots_file = _read_json(self.slots_path)
                    for slot in full_slots_file.get("slots", []):
                        if slot["id"] == details["slot_id"]:
                            slot["available"] = False
                    _atomic_write_json(self.slots_path, full_slots_file)
                except (OSError, json.JSONDecodeError):
                    # Slot is still treated as taken because the booking exists (see _taken_slot_ids).
                    return {"ok": True, "booking": booking, "warning": "slots.json could not be updated"}

                return {"ok": True, "booking": booking}
        except Timeout:
            return {"ok": False, "errors": ["The booking system is busy. Please try again in a moment."]}
        except (OSError, json.JSONDecodeError) as exc:
            return {"ok": False, "errors": [f"The booking could not be saved ({type(exc).__name__}). Nothing was booked."]}

    @staticmethod
    def _new_reference(date_iso: str, existing: set[str]) -> str:
        while True:
            reference = f"GM-{date_iso.replace('-', '')}-{secrets.token_hex(2).upper()}"
            if reference not in existing:
                return reference

    # ---------- demo helper ----------

    def reset(self) -> None:
        """Restore starter slots and clear bookings, holding the lock so no booking is half-done."""
        with self._lock:
            config.reset_data(self.data_dir)
        self.kb = KnowledgeBase(self.data_dir / config.KB_FILENAME)
