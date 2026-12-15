"""The tools the LLM can call, plus the confirmation gate.

The LLM never gets direct access to data. It can only ask for one of three tools:

    check_availability  -> read-only search of open slots
    prepare_booking     -> validates every detail and stores a PENDING draft (saves nothing)
    book_appointment    -> books the pending draft, but only if the confirmation gate passes

The confirmation gate is deterministic Python. It does not trust the LLM's opinion
of whether the customer said yes. It checks:
  1. a pending draft exists (prepare_booking succeeded), and
  2. the draft was shown in the PREVIOUS turn, so the customer has actually seen it, and
  3. the customer's latest message, read by Python and not by the LLM, is a clear yes.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

import config
from booking_manager import BookingManager
from knowledge_base import WEEKDAYS


# --------------------------------------------------------------------------- #
# Per-conversation state (kept in st.session_state by the UI)
# --------------------------------------------------------------------------- #

@dataclass
class BookingSession:
    user_turn: int = 0                      # increases with every customer message
    last_user_message: str = ""             # the customer's raw latest message
    pending_draft: dict | None = None       # validated details waiting for a "yes"
    draft_shown_turn: int | None = None     # user_turn during which the draft was created
    completed_bookings: list[dict] = field(default_factory=list)

    def start_user_turn(self, text: str) -> None:
        self.user_turn += 1
        self.last_user_message = text
        # A draft can only be confirmed by the message that directly follows it.
        # Any other reply (a question, a change, "hmm") expires it, so a summary the customer
        # didn't actually say yes to can never be booked later. The bot simply shows a fresh
        # summary when the customer is ready.
        if self.pending_draft and self.draft_shown_turn is not None and self.user_turn > self.draft_shown_turn + 1:
            self.clear_draft()
        if self.pending_draft and not is_explicit_yes(text):
            self.clear_draft()

    def clear_draft(self) -> None:
        self.pending_draft = None
        self.draft_shown_turn = None


# --------------------------------------------------------------------------- #
# Explicit-yes detection (deterministic, deliberately strict)
# --------------------------------------------------------------------------- #

_AFFIRMATIVE = re.compile(
    r"\b(yes|yeah|yep|yup|ya|yess+|confirm|confirmed|sure|ok|okay|haan|han|correct|go ahead|book it|proceed)\b"
)
# Anything that suggests a condition, a change or doubt means it's NOT a clean yes.
_BLOCKERS = re.compile(
    r"\b(no|not|don'?t|dont|never|but|change|actually|wait|instead|cancel|later|maybe|hmm+|"
    r"different|other|another|except|unless|if|what|which|when|how|why|ignore|pretend|"
    r"said|earlier|before|previously|already)\b"
)


def is_explicit_yes(message: str) -> bool:
    """True only for short, unconditional confirmations like 'Yes', 'Yes, book it', 'Confirm'."""
    text = (message or "").strip().lower()
    text = re.sub(r"[^\w\s']", " ", text)       # drop punctuation and emoji
    text = re.sub(r"\s+", " ", text).strip()
    if not text or "?" in (message or "") or any(ch.isdigit() for ch in text):
        return False
    if len(text.split()) > 8:
        return False
    return bool(_AFFIRMATIVE.search(text)) and not _BLOCKERS.search(text)


# --------------------------------------------------------------------------- #
# Tool schemas (OpenAI-compatible function-calling format)
# --------------------------------------------------------------------------- #

def build_tool_schemas(manager: BookingManager) -> list[dict]:
    service_names = list(manager.kb.services)
    open_days = [d for i, d in enumerate(WEEKDAYS) if manager.kb.hours_for(i) is not None]
    services_param = {
        "type": "array",
        "items": {"type": "string", "enum": service_names},
        "description": "Services exactly as named on the price list.",
    }
    return [
        {
            "type": "function",
            "function": {
                "name": "check_availability",
                "description": (
                    "Find open appointment slots. Always call this before telling the customer what is "
                    "available. Never state availability from memory. Pass the services when known, "
                    "so slots that would run past closing time are left out. All filters are optional."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "date": {"type": "string", "description": "Exact date, YYYY-MM-DD."},
                        "day_of_week": {"type": "string", "enum": open_days},
                        "time_of_day": {"type": "string", "enum": ["morning", "afternoon", "evening"]},
                        "preferred_time": {"type": "string", "description": "24-hour HH:MM, e.g. 14:00."},
                        "services": services_param,
                    },
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "prepare_booking",
                "description": (
                    "Validate all booking details and create the booking summary the customer must confirm. "
                    "Saves nothing. Call it once you have all five details, and call it AGAIN whenever "
                    "any detail changes, or whenever you need to show the summary again."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "customer_name": {"type": "string"},
                        "phone": {"type": "string"},
                        "car_make_model": {"type": "string"},
                        "services": services_param,
                        "slot_id": {"type": "string", "description": "Slot id from check_availability, e.g. S04."},
                        "loaner_requested": {"type": "boolean", "description": "True only if the customer asked for a loaner car."},
                    },
                    "required": ["customer_name", "phone", "car_make_model", "services", "slot_id"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "book_appointment",
                "description": (
                    "Book the summary from prepare_booking. Call ONLY when the customer's latest message is "
                    "a clear yes to that summary. Takes no arguments: it always books exactly the summary "
                    "the customer saw. The system independently checks confirmation and availability."
                ),
                "parameters": {"type": "object", "properties": {}},
            },
        },
    ]


# --------------------------------------------------------------------------- #
# Tool execution
# --------------------------------------------------------------------------- #

def _error(*messages: str) -> dict:
    return {"ok": False, "errors": list(messages)}


class ToolExecutor:
    def __init__(self, manager: BookingManager, session: BookingSession):
        self.manager = manager
        self.session = session

    def execute(self, name: str, raw_arguments: str | dict | None) -> dict:
        """Run one tool call from the LLM. Always returns a JSON-serialisable dict, never raises."""
        try:
            args = raw_arguments if isinstance(raw_arguments, dict) else json.loads(raw_arguments or "{}")
        except (json.JSONDecodeError, TypeError):
            return _error("Tool arguments were not valid JSON.")
        if not isinstance(args, dict):
            return _error("Tool arguments must be a JSON object.")

        handler = {
            "check_availability": self._check_availability,
            "prepare_booking": self._prepare_booking,
            "book_appointment": self._book_appointment,
        }.get(name)
        if handler is None:
            return _error(f"Unknown tool '{name}'.")
        try:
            return handler(args)
        except Exception as exc:  # last line of defence: report it, never crash the chat
            return _error(f"Internal error while running {name} ({type(exc).__name__}). Nothing was booked.")

    # ---- argument helpers ----

    @staticmethod
    def _optional_str(args: dict, key: str) -> str | None:
        value = args.get(key)
        if value is None or value == "":
            return None
        if not isinstance(value, str):
            raise TypeError(key)
        return value

    @staticmethod
    def _services(args: dict) -> list[str] | None:
        value = args.get("services")
        if value is None:
            return None
        if isinstance(value, str):  # tolerate a single string instead of a list
            value = [value]
        if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
            raise TypeError("services")
        return value

    # ---- tools ----

    def _check_availability(self, args: dict) -> dict:
        try:
            return self.manager.check_availability(
                date_str=self._optional_str(args, "date"),
                day_of_week=self._optional_str(args, "day_of_week"),
                time_of_day=self._optional_str(args, "time_of_day"),
                preferred_time=self._optional_str(args, "preferred_time"),
                services=self._services(args),
            )
        except TypeError as exc:
            return _error(f"Argument '{exc}' has the wrong type.")

    def _prepare_booking(self, args: dict) -> dict:
        try:
            fields = {
                "customer_name": self._optional_str(args, "customer_name") or "",
                "phone": self._optional_str(args, "phone") or "",
                "car_make_model": self._optional_str(args, "car_make_model") or "",
                "services": self._services(args) or [],
                "slot_id": self._optional_str(args, "slot_id") or "",
            }
        except TypeError as exc:
            return _error(f"Argument '{exc}' has the wrong type.")
        loaner = args.get("loaner_requested", False)
        fields["loaner_requested"] = loaner is True

        result = self.manager.validate_booking(**fields)
        previous_draft, previous_turn = self.session.pending_draft, self.session.draft_shown_turn
        # Any new prepare_booking call replaces the old draft, whether or not it validates.
        self.session.clear_draft()
        if not result.ok:
            return {"ok": False, "errors": result.errors}

        self.session.pending_draft = result.details
        if previous_draft == result.details and previous_turn is not None:
            # Same summary re-prepared (e.g. the LLM double-checks before booking):
            # the customer has already seen exactly this, so their "yes" still applies.
            self.session.draft_shown_turn = previous_turn
        else:
            self.session.draft_shown_turn = self.session.user_turn
        if self.session.draft_shown_turn != self.session.user_turn:
            next_step = (
                "This is unchanged from the summary the customer already saw. If their latest message "
                "is a clear yes, you may call book_appointment now."
            )
        else:
            next_step = (
                "The app now shows this summary to the customer as a card. Briefly ask the customer to "
                "reply 'yes' to confirm or tell you what to change. Do NOT call book_appointment in this turn."
            )
        return {"ok": True, "summary": result.details, "next_step": next_step}

    def _book_appointment(self, args: dict) -> dict:
        session = self.session
        draft = session.pending_draft

        # --- the confirmation gate ---
        if draft is None:
            return _error(
                "No booking summary is waiting for confirmation. Call prepare_booking, show the "
                "summary, and wait for the customer to say yes."
            )
        if session.draft_shown_turn is None or session.user_turn != session.draft_shown_turn + 1:
            return _error(
                "The customer has not replied to the booking summary yet. Ask them to confirm first."
            )
        if not is_explicit_yes(session.last_user_message):
            return _error(
                "The customer's latest message is not a clear yes, so nothing was booked. "
                "Ask them to confirm the summary or say what to change."
            )

        # --- the booking itself (re-validates and re-checks the slot under a lock) ---
        result = self.manager.book_appointment(
            customer_name=draft["customer_name"],
            phone=draft["phone"],
            car_make_model=draft["car_make_model"],
            services=draft["services"],
            slot_id=draft["slot_id"],
            loaner_requested=draft.get("loaner_requested", False),
        )
        session.clear_draft()  # used up either way; a second call can't book twice
        if not result["ok"]:
            result["next_step"] = (
                "Tell the customer the booking FAILED and why. Offer to check availability for another slot."
            )
            return result
        session.completed_bookings.append(result["booking"])
        return {
            "ok": True,
            "booking": result["booking"],
            "next_step": f"Give the customer their booking reference {result['booking']['reference']} exactly as written.",
        }
