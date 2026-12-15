"""Loads knowledge_base.md and parses the parts the backend needs to compute with.

The whole markdown file is given to the LLM word for word (it's only ~1.3 KB),
so the LLM answers policy questions from the source text.

The services table and opening hours are also parsed into Python data here,
so prices and durations are never typed into the code a second time.
If knowledge_base.md changes, availability checks change with it.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]


class KnowledgeBaseError(ValueError):
    """Raised when knowledge_base.md can't be parsed. We fail loudly rather than guess."""


@dataclass(frozen=True)
class Service:
    name: str          # canonical name exactly as written in the KB, e.g. "Oil change"
    price_inr: int     # e.g. 2500
    duration_min: int  # e.g. 45


@dataclass(frozen=True)
class OpeningHours:
    open_min: int   # minutes after midnight, e.g. 8:00 AM -> 480
    close_min: int  # e.g. 6:00 PM -> 1080


# A few common customer wordings -> canonical KB service names.
# Only spelling and wording variants of services the KB lists. No new services are added.
SERVICE_ALIASES = {
    "oil change": "Oil change",
    "oil": "Oil change",
    "tyre rotation": "Tyre rotation",
    "tire rotation": "Tyre rotation",
    "brake inspection": "Brake inspection",
    "brake check": "Brake inspection",
    "full car wash": "Full car wash",
    "car wash": "Full car wash",
    "wash": "Full car wash",
    "general service": "General service",
    "ac check & refill": "AC check & refill",
    "ac check and refill": "AC check & refill",
    "ac check": "AC check & refill",
    "ac refill": "AC check & refill",
    "a/c check & refill": "AC check & refill",
}


def _clock_to_minutes(text: str) -> int:
    """'8:00 AM' -> 480, '2:00 PM' -> 840."""
    match = re.fullmatch(r"\s*(\d{1,2}):(\d{2})\s*([AaPp][Mm])\s*", text)
    if not match:
        raise KnowledgeBaseError(f"Can't parse time {text!r}")
    hour, minute, ampm = int(match.group(1)), int(match.group(2)), match.group(3).upper()
    if hour == 12:
        hour = 0
    if ampm == "PM":
        hour += 12
    return hour * 60 + minute


def _duration_to_minutes(text: str) -> int:
    """'45 min' -> 45, '1 hour' -> 60, '3 hours' -> 180."""
    match = re.fullmatch(r"\s*(\d+)\s*(min|mins|minutes|hour|hours|hr|hrs)\s*", text, re.I)
    if not match:
        raise KnowledgeBaseError(f"Can't parse duration {text!r}")
    value, unit = int(match.group(1)), match.group(2).lower()
    return value * 60 if unit.startswith("h") else value


def _price_to_int(text: str) -> int:
    """'₹2,500' -> 2500."""
    digits = re.sub(r"[^\d]", "", text)
    if not digits:
        raise KnowledgeBaseError(f"Can't parse price {text!r}")
    return int(digits)


class KnowledgeBase:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.text = self.path.read_text(encoding="utf-8")
        self.services = self._parse_services()
        self.hours = self._parse_hours()

    # ---------- parsing ----------

    def _section(self, heading: str) -> str:
        """Return the text under '## <heading>' up to the next '## ' heading."""
        match = re.search(rf"^##\s+{re.escape(heading)}\s*$(.*?)(?=^##\s|\Z)", self.text, re.M | re.S)
        if not match:
            raise KnowledgeBaseError(f"Section '## {heading}' not found in knowledge base")
        return match.group(1)

    def _parse_services(self) -> dict[str, Service]:
        services: dict[str, Service] = {}
        for line in self._section("Services & Pricing").splitlines():
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            # Skip non-table lines, the header row and the |---| separator row.
            if len(cells) != 3 or cells[0].lower() == "service" or set(cells[0]) <= {"-", " "}:
                continue
            name, price, duration = cells
            services[name] = Service(name, _price_to_int(price), _duration_to_minutes(duration))
        if not services:
            raise KnowledgeBaseError("No services found in the Services & Pricing table")
        return services

    def _parse_hours(self) -> dict[int, OpeningHours | None]:
        """Map weekday index (0=Monday) to opening hours, or None if closed."""
        hours: dict[int, OpeningHours | None] = {}
        for line in self._section("Hours").splitlines():
            line = line.strip().lstrip("-").strip()
            if ":" not in line:
                continue
            days_part, times_part = line.split(":", 1)
            days_part = days_part.replace("–", "-").replace("—", "-")
            if "-" in days_part:
                start, end = (d.strip() for d in days_part.split("-"))
                day_indexes = range(WEEKDAYS.index(start), WEEKDAYS.index(end) + 1)
            else:
                day_indexes = [WEEKDAYS.index(days_part.strip())]
            if times_part.strip().lower() == "closed":
                value = None
            else:
                open_text, close_text = re.split(r"\s*[–—-]\s*", times_part.strip())
                value = OpeningHours(_clock_to_minutes(open_text), _clock_to_minutes(close_text))
            for index in day_indexes:
                hours[index] = value
        if len(hours) != 7:
            raise KnowledgeBaseError(f"Opening hours cover {len(hours)} days, expected 7")
        return hours

    # ---------- lookups ----------

    def resolve_service(self, raw_name: str) -> Service | None:
        """Map a customer's wording to a KB service, or None if the KB doesn't offer it."""
        key = re.sub(r"\s+", " ", raw_name.strip().lower())
        for name, service in self.services.items():
            if name.lower() == key:
                return service
        alias = SERVICE_ALIASES.get(key)
        return self.services.get(alias) if alias else None

    def hours_for(self, weekday_index: int) -> OpeningHours | None:
        return self.hours[weekday_index]
