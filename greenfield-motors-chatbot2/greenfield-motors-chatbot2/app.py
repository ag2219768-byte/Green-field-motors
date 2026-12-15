"""Streamlit chat UI for the Greenfield Motors service assistant.

Run with:  streamlit run app.py

The UI only displays things and passes messages to Chatbot.respond(). All booking
logic lives in tools.py / booking_manager.py. The booking summary card and the
reference are drawn from the backend's data, not from the LLM's text, so what the
customer confirms is exactly what gets booked.
"""

from __future__ import annotations

import json

import streamlit as st

import config
from booking_manager import BookingManager, format_duration
from chatbot import Chatbot
from knowledge_base import WEEKDAYS
from tools import BookingSession

st.set_page_config(
    page_title="Greenfield Motors | Service Assistant",
    page_icon="🚗",
    layout="centered",
    initial_sidebar_state="expanded",
)

WELCOME = (
    "Hello! I'm the Greenfield Motors service assistant. 👋\n\n"
    "I can answer questions about our service department (hours, prices, loaner cars, policies) "
    "and book your service appointment. How can I help?"
)
CONFIRM_TEXT = "Yes, confirm"
CANCEL_TEXT = "No, don't book it yet"

SUGGESTIONS = [
    ("Book a service", "I'd like to book a service appointment"),
    ("Saturday hours?", "What are your Saturday opening hours?"),
    ("Oil change price", "How much is an oil change?"),
    ("Thu afternoon slots", "Anything free Thursday afternoon?"),
]

# Injected via st.html so Streamlit does not sanitize or leak the stylesheet.
st.html(
    """
    <style>
      @import url("https://fonts.googleapis.com/css2?family=Outfit:wght@400;500;600;700;800&family=Space+Grotesk:wght@500;600;700&display=swap");

      :root {
        --gm-ink: #101A15;
        --gm-muted: #66756C;
        --gm-forest: #0B3B2C;
        --gm-leaf: #0E7A4F;
        --gm-leaf-2: #19A066;
        --gm-wash: #F7FAF8;
        --gm-line: rgba(16, 26, 21, 0.08);
        --gm-shadow: 0 20px 50px rgba(11, 59, 44, 0.08);
      }

      html, body, .stApp, [data-testid="stAppViewContainer"],
      [data-testid="stMarkdownContainer"], [data-testid="stChatMessage"],
      button, input, textarea {
        font-family: "Outfit", sans-serif !important;
      }

      .stApp {
        background: var(--gm-wash) !important;
        color: var(--gm-ink);
        overflow-x: hidden;
      }

      .stApp::before,
      .stApp::after {
        content: "";
        position: fixed;
        border-radius: 50%;
        filter: blur(70px);
        pointer-events: none;
        z-index: 0;
        animation: gm-float 14s ease-in-out infinite;
      }

      .stApp::before {
        width: 420px;
        height: 420px;
        top: -120px;
        left: -80px;
        background: rgba(14, 122, 79, 0.16);
      }

      .stApp::after {
        width: 360px;
        height: 360px;
        top: 12%;
        right: -100px;
        background: rgba(25, 160, 102, 0.1);
        animation-delay: -4s;
      }

      @keyframes gm-float {
        0%, 100% { transform: translate3d(0, 0, 0) scale(1); }
        50% { transform: translate3d(18px, 24px, 0) scale(1.06); }
      }

      @keyframes gm-rise {
        from { opacity: 0; transform: translateY(10px); }
        to { opacity: 1; transform: translateY(0); }
      }

      @keyframes gm-pulse {
        0%, 100% { transform: scale(1); opacity: 1; }
        50% { transform: scale(1.35); opacity: 0.55; }
      }

      [data-testid="stHeader"] { background: transparent; }
      [data-testid="stToolbar"] { right: 1rem; }

      .block-container {
        position: relative;
        z-index: 1;
        padding-top: 1.1rem !important;
        padding-bottom: 7rem !important;
        max-width: 780px;
      }

      /* ---------- Header ---------- */
      .gm-top {
        animation: gm-rise 0.55s ease both;
        margin: 0 0 1.35rem;
        padding: 1.15rem 1.2rem 1.2rem;
        border-radius: 28px;
        background:
          linear-gradient(180deg, rgba(255,255,255,0.92), rgba(255,255,255,0.72));
        border: 1px solid rgba(255,255,255,0.7);
        box-shadow: var(--gm-shadow);
        backdrop-filter: blur(18px);
        -webkit-backdrop-filter: blur(18px);
      }

      .gm-top-row {
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 1rem;
      }

      .gm-identity {
        display: flex;
        align-items: center;
        gap: 0.85rem;
        min-width: 0;
      }

      .gm-mark {
        width: 48px;
        height: 48px;
        border-radius: 15px;
        display: grid;
        place-items: center;
        font-family: "Space Grotesk", sans-serif;
        font-weight: 700;
        font-size: 0.95rem;
        letter-spacing: 0.02em;
        color: #F4FBF7;
        background:
          radial-gradient(circle at 30% 25%, rgba(255,255,255,0.28), transparent 45%),
          linear-gradient(145deg, #19A066, #0B3B2C);
        box-shadow: 0 10px 24px rgba(14, 122, 79, 0.28);
        flex-shrink: 0;
      }

      .gm-brand {
        font-family: "Space Grotesk", sans-serif;
        font-weight: 700;
        font-size: clamp(1.35rem, 3vw, 1.75rem);
        line-height: 1.05;
        margin: 0;
        letter-spacing: -0.03em;
        color: var(--gm-ink);
      }

      .gm-brand span {
        display: block;
        margin-top: 0.2rem;
        font-family: "Outfit", sans-serif;
        font-size: 0.72rem;
        font-weight: 600;
        letter-spacing: 0.12em;
        text-transform: uppercase;
        color: var(--gm-muted);
      }

      .gm-live {
        display: inline-flex;
        align-items: center;
        gap: 0.45rem;
        padding: 0.45rem 0.75rem;
        border-radius: 999px;
        background: rgba(14, 122, 79, 0.08);
        color: var(--gm-leaf);
        font-size: 0.75rem;
        font-weight: 700;
        letter-spacing: 0.04em;
        text-transform: uppercase;
        white-space: nowrap;
      }

      .gm-live i {
        width: 7px;
        height: 7px;
        border-radius: 50%;
        background: var(--gm-leaf-2);
        box-shadow: 0 0 0 4px rgba(25, 160, 102, 0.18);
        animation: gm-pulse 1.8s ease-in-out infinite;
      }

      .gm-tagline {
        margin: 0.95rem 0 0;
        max-width: 34rem;
        color: var(--gm-muted);
        font-size: 0.98rem;
        line-height: 1.5;
        font-weight: 500;
      }

      /* ---------- Sidebar ---------- */
      section[data-testid="stSidebar"],
      [data-testid="stSidebar"] > div:first-child {
        background:
          linear-gradient(180deg, #0B3B2C 0%, #0F4634 48%, #123F31 100%) !important;
      }

      [data-testid="stSidebar"] {
        border-right: 1px solid rgba(255,255,255,0.05);
      }

      [data-testid="stSidebar"] [data-testid="stSidebarContent"] {
        padding-top: 0.4rem;
      }

      [data-testid="stSidebar"] p,
      [data-testid="stSidebar"] span,
      [data-testid="stSidebar"] label,
      [data-testid="stSidebar"] small,
      [data-testid="stSidebar"] li,
      [data-testid="stSidebar"] .stMarkdown {
        color: rgba(244, 251, 247, 0.9) !important;
      }

      [data-testid="stSidebar"] hr {
        border-color: rgba(255,255,255,0.1) !important;
        margin: 1rem 0 !important;
      }

      [data-testid="stSidebar"] [data-testid="stExpander"] {
        background: rgba(255,255,255,0.05);
        border: 1px solid rgba(255,255,255,0.08);
        border-radius: 16px;
        margin-bottom: 0.45rem;
      }

      [data-testid="stSidebar"] button {
        border-radius: 14px !important;
        border: 1px solid rgba(255,255,255,0.12) !important;
        background: rgba(255,255,255,0.06) !important;
        color: #F4FBF7 !important;
        font-weight: 650 !important;
        transition: background 0.2s ease, transform 0.2s ease !important;
      }

      [data-testid="stSidebar"] button:hover {
        background: rgba(255,255,255,0.14) !important;
        transform: translateY(-1px);
      }

      .gm-side-brand {
        font-family: "Space Grotesk", sans-serif;
        font-weight: 700;
        font-size: 1.2rem;
        letter-spacing: -0.03em;
        margin: 0.15rem 0 0.2rem;
        color: #F7FBF8 !important;
      }

      .gm-side-meta {
        display: inline-flex;
        margin: 0.2rem 0 1rem;
        padding: 0.28rem 0.65rem;
        border-radius: 999px;
        background: rgba(255,255,255,0.08);
        font-size: 0.72rem;
        font-weight: 650;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        color: rgba(244, 251, 247, 0.82) !important;
      }

      .gm-side-phone {
        margin-top: 0.85rem;
        padding: 0.85rem 0.95rem;
        border-radius: 16px;
        background: linear-gradient(135deg, rgba(25,160,102,0.22), rgba(255,255,255,0.05));
        border: 1px solid rgba(255,255,255,0.1);
        font-weight: 650;
        letter-spacing: 0.02em;
        color: #F4FBF7 !important;
      }

      /* ---------- Chat ---------- */
      [data-testid="stChatMessage"] {
        background: rgba(255,255,255,0.78) !important;
        backdrop-filter: blur(12px);
        border: 1px solid var(--gm-line) !important;
        border-radius: 22px !important;
        padding: 0.95rem 1.05rem !important;
        margin-bottom: 0.8rem !important;
        box-shadow: 0 10px 28px rgba(16, 26, 21, 0.04);
        animation: gm-rise 0.35s ease both;
      }

      [data-testid="stChatMessage"] [data-testid="stChatMessageAvatarAssistant"],
      [data-testid="stChatMessage"] [data-testid="stChatMessageAvatarUser"] {
        background: transparent !important;
      }

      /* ---------- Cards ---------- */
      .gm-card {
        margin-top: 0.65rem;
        padding: 1.05rem 1.1rem 1rem;
        border-radius: 20px;
        background: #fff;
        border: 1px solid var(--gm-line);
        box-shadow: 0 14px 34px rgba(16, 26, 21, 0.05);
        position: relative;
        overflow: hidden;
      }

      .gm-card::before {
        content: "";
        position: absolute;
        left: 0;
        top: 0;
        bottom: 0;
        width: 4px;
        background: linear-gradient(180deg, #19A066, #0B3B2C);
      }

      .gm-card-label {
        font-size: 0.7rem;
        font-weight: 750;
        letter-spacing: 0.1em;
        text-transform: uppercase;
        color: var(--gm-leaf);
        margin-bottom: 0.35rem;
      }

      .gm-card-title {
        font-family: "Space Grotesk", sans-serif;
        font-size: 1.08rem;
        font-weight: 700;
        margin: 0 0 0.85rem;
        letter-spacing: -0.02em;
        color: var(--gm-ink);
      }

      .gm-kv {
        display: grid;
        grid-template-columns: 6.8rem 1fr;
        gap: 0.45rem 0.8rem;
        font-size: 0.94rem;
        line-height: 1.45;
      }

      .gm-kv dt { color: var(--gm-muted); font-weight: 550; }
      .gm-kv dd { margin: 0; color: var(--gm-ink); font-weight: 650; }

      .gm-total {
        margin-top: 0.95rem;
        padding: 0.8rem 0.9rem;
        border-radius: 14px;
        background: linear-gradient(135deg, rgba(14,122,79,0.1), rgba(14,122,79,0.04));
        border: 1px solid rgba(14,122,79,0.12);
        font-weight: 750;
        color: var(--gm-forest);
      }

      .gm-note {
        margin-top: 0.55rem;
        color: var(--gm-muted);
        font-size: 0.82rem;
      }

      .gm-ref-wrap {
        margin-top: 0.55rem;
        padding: 1.05rem 1.1rem;
        border-radius: 20px;
        background:
          radial-gradient(circle at 100% 0%, rgba(255,255,255,0.16), transparent 40%),
          linear-gradient(135deg, #0B3B2C, #0E7A4F);
        color: #F7FBF8;
        box-shadow: 0 18px 40px rgba(11, 59, 44, 0.22);
      }

      .gm-ref-label {
        font-size: 0.7rem;
        letter-spacing: 0.1em;
        text-transform: uppercase;
        opacity: 0.75;
        font-weight: 700;
      }

      .gm-ref {
        display: block;
        margin-top: 0.25rem;
        font-family: "Space Grotesk", sans-serif;
        font-size: 1.5rem;
        font-weight: 700;
        letter-spacing: 0.04em;
      }

      .gm-avail-caption {
        margin: 0.4rem 0 0.5rem;
        font-size: 0.8rem;
        font-weight: 650;
        color: var(--gm-muted);
        letter-spacing: 0.03em;
        text-transform: uppercase;
      }

      .gm-suggest-label {
        margin: 0.15rem 0 0.55rem;
        color: var(--gm-muted);
        font-size: 0.82rem;
        font-weight: 600;
      }

      .gm-sr-only {
        position: absolute !important;
        width: 1px !important;
        height: 1px !important;
        padding: 0 !important;
        margin: -1px !important;
        overflow: hidden !important;
        clip: rect(0, 0, 0, 0) !important;
        white-space: nowrap !important;
        border: 0 !important;
      }

      /* ---------- Controls ---------- */
      .stButton > button[kind="primary"],
      .stButton > button[data-testid="baseButton-primary"] {
        background: linear-gradient(180deg, #19A066, #0E7A4F) !important;
        border: none !important;
        color: white !important;
        font-weight: 700 !important;
        border-radius: 14px !important;
        box-shadow: 0 10px 22px rgba(14, 122, 79, 0.28);
      }

      .stButton > button {
        border-radius: 14px !important;
        font-weight: 650 !important;
        transition: transform 0.18s ease, box-shadow 0.18s ease !important;
      }

      .stButton > button:hover {
        transform: translateY(-1px);
      }

      /* Suggestion chips only — leave primary/confirm buttons alone */
      .gm-suggest + div [data-testid="stHorizontalBlock"] .stButton > button {
        border: 1px solid rgba(14, 122, 79, 0.14) !important;
        background: rgba(255,255,255,0.78) !important;
        color: var(--gm-forest) !important;
        box-shadow: 0 8px 20px rgba(16, 26, 21, 0.04);
        font-size: 0.9rem !important;
      }

      .gm-suggest + div [data-testid="stHorizontalBlock"] .stButton > button:hover {
        border-color: rgba(14, 122, 79, 0.28) !important;
        background: #fff !important;
      }

      [data-testid="stChatInput"] {
        border-radius: 22px !important;
        border: 1px solid rgba(16, 26, 21, 0.08) !important;
        background: rgba(255,255,255,0.92) !important;
        box-shadow: 0 16px 40px rgba(16, 26, 21, 0.08);
        backdrop-filter: blur(12px);
      }

      [data-testid="stChatInput"] textarea {
        font-family: "Outfit", sans-serif !important;
      }

      div[data-testid="stDataFrame"] {
        border-radius: 16px;
        overflow: hidden;
        border: 1px solid var(--gm-line);
        box-shadow: 0 8px 22px rgba(16, 26, 21, 0.04);
      }

      .stSuccess, .stError, .stAlert {
        border-radius: 16px !important;
      }

      @media (max-width: 640px) {
        .gm-top-row { align-items: flex-start; flex-direction: column; }
        .gm-kv { grid-template-columns: 1fr; gap: 0.12rem; }
        .gm-kv dt { margin-top: 0.4rem; }
        .gm-brand { font-size: 1.35rem; }
      }
    </style>
    """
)

st.html(
    """
    <div class="gm-top">
      <div class="gm-top-row">
        <div class="gm-identity">
          <div class="gm-mark">GM</div>
          <h1 class="gm-brand">Greenfield Motors<span>Service Assistant</span></h1>
        </div>
        <div class="gm-live"><i></i> Live booking</div>
      </div>
      <p class="gm-tagline">
        Honest answers from dealership policy — and appointments booked only after you confirm.
      </p>
    </div>
    """
)


# --------------------------------------------------------------------------- #
# Shared and per-session objects
# --------------------------------------------------------------------------- #

@st.cache_resource
def get_manager() -> BookingManager:
    """One manager for the whole app. Bookings are protected by a file lock, so sharing is safe."""
    return BookingManager()


def new_conversation() -> None:
    st.session_state.messages = [{"role": "assistant", "text": WELCOME}]
    st.session_state.bot = None
    st.session_state.setup_error = None
    st.session_state.queued_input = None


def get_bot() -> Chatbot | None:
    if st.session_state.bot is None and st.session_state.setup_error is None:
        try:
            st.session_state.bot = Chatbot(get_manager(), BookingSession())
        except Exception as exc:  # e.g. missing API key
            st.session_state.setup_error = str(exc)
    return st.session_state.bot


def opening_hours_text(mgr: BookingManager) -> str:
    """Opening hours from the parsed knowledge base, grouping days with the same hours."""
    def fmt(m: int) -> str:
        return f"{(m // 60) % 12 or 12}:{m % 60:02d} {'AM' if m < 720 else 'PM'}"

    groups: list[tuple[list[str], str]] = []
    for i, day in enumerate(WEEKDAYS):
        h = mgr.kb.hours_for(i)
        label = "Closed" if h is None else f"{fmt(h.open_min)} – {fmt(h.close_min)}"
        if groups and groups[-1][1] == label:
            groups[-1][0].append(day)
        else:
            groups.append(([day], label))
    return "  \n".join(
        f"{days[0]}{'–' + days[-1] if len(days) > 1 else ''}: {label}" for days, label in groups
    )


if "messages" not in st.session_state:
    new_conversation()

manager = get_manager()


# --------------------------------------------------------------------------- #
# Sidebar
# --------------------------------------------------------------------------- #

with st.sidebar:
    st.html('<p class="gm-side-brand">Greenfield Motors</p><div class="gm-side-meta">Service</div>')
    if st.button("New conversation", width="stretch"):
        new_conversation()
        st.rerun()

    with st.expander("Opening hours", expanded=False):
        st.markdown(opening_hours_text(manager))
    with st.expander("Services & prices", expanded=False):
        st.markdown(
            "\n".join(
                f"- **{s.name}**: ₹{s.price_inr:,} · {format_duration(s.duration_min)}"
                for s in manager.kb.services.values()
            )
        )
    st.html(f'<div class="gm-side-phone">{config.DEALERSHIP_PHONE}</div>')

    st.divider()
    with st.expander("Demo tools"):
        show_tools = st.toggle("Show tool calls", value=False)
        if st.button("Reset slots & bookings", width="stretch"):
            manager.reset()
            new_conversation()
            st.success("Starter slots restored, bookings cleared.")
        st.caption(f"Model: `{config.LLM_MODEL or 'not set'}`")
        st.caption(f"Bookings saved: {len(manager.get_bookings())}")


# --------------------------------------------------------------------------- #
# Rendering helpers
# --------------------------------------------------------------------------- #

def nice_date(iso: str) -> str:
    """'2027-01-14' -> '14 Jan 2027'."""
    from datetime import date
    return date.fromisoformat(iso).strftime("%d %b %Y").lstrip("0")


def render_availability(result: dict) -> None:
    slots = result.get("available_slots", [])
    if not slots:
        return
    rows = [
        {
            "Day": s["day"],
            "Date": nice_date(s["date"]),
            "Time": s["start_time_display"] + (f" – {s['end_time_display']}" if s.get("end_time_display") else ""),
            "Slot": s["slot_id"],
        }
        for s in slots
    ]
    label = "Available slots" + (f" for {', '.join(result['services'])}" if result.get("services") else "")
    st.html(f'<p class="gm-avail-caption">{label}</p>')
    st.dataframe(rows, hide_index=True, width="stretch")


def render_draft(draft: dict, index: int, is_live: bool) -> None:
    services = "<br>".join(
        f"{line['service']}: ₹{line['price_inr']:,} ({line['duration']})" for line in draft["service_lines"]
    )
    loaner = (
        "<dt>Loaner</dt><dd>Requested (subject to availability)</dd>"
        if draft.get("loaner_requested")
        else ""
    )
    # Screen-reader / test-only copy (styled card is what customers see).
    service_md = "  \n".join(
        f"{line['service']}: ₹{line['price_inr']:,} ({line['duration']})" for line in draft["service_lines"]
    )
    st.markdown(
        f'<div class="gm-sr-only">**Booking summary**  \n'
        f"**Name:** {draft['customer_name']}  \n"
        f"**Phone:** {draft['phone']}  \n"
        f"**Car:** {draft['car_make_model']}  \n"
        f"**Date & time:** {draft['day']}, {nice_date(draft['date'])} · {draft['time_display']}  \n"
        f"**Services:**  \n{service_md}  \n"
        f"**Total:** ₹{draft['total_price_inr']:,} · {draft['total_duration']}"
        + ("  \n**Loaner car:** requested (subject to availability)" if draft.get("loaner_requested") else "")
        + f"  \n{draft['price_note']}</div>",
        unsafe_allow_html=True,
    )
    st.html(
        f"""
        <div class="gm-card">
          <div class="gm-card-label">Booking summary</div>
          <p class="gm-card-title">Confirm these details</p>
          <dl class="gm-kv">
            <dt>Name</dt><dd>{draft['customer_name']}</dd>
            <dt>Phone</dt><dd>{draft['phone']}</dd>
            <dt>Car</dt><dd>{draft['car_make_model']}</dd>
            <dt>When</dt><dd>{draft['day']}, {nice_date(draft['date'])} · {draft['time_display']}</dd>
            <dt>Services</dt><dd>{services}</dd>
            {loaner}
          </dl>
          <div class="gm-total">Total · ₹{draft['total_price_inr']:,} · {draft['total_duration']}</div>
          <p class="gm-note">{draft['price_note']}</p>
        </div>
        """
    )
    if is_live:
        left, right = st.columns(2)
        if left.button("Confirm booking", key=f"confirm_{index}", type="primary", width="stretch"):
            st.session_state.queued_input = CONFIRM_TEXT
            st.rerun()
        if right.button("Not yet", key=f"cancel_{index}", width="stretch"):
            st.session_state.queued_input = CANCEL_TEXT
            st.rerun()


def render_booking(booking: dict) -> None:
    st.success("Appointment booked")
    st.markdown(
        f'<div class="gm-sr-only">Booking reference: {booking["reference"]}</div>',
        unsafe_allow_html=True,
    )
    st.html(
        f"""
        <div class="gm-ref-wrap">
          <span class="gm-ref-label">Booking reference</span>
          <span class="gm-ref">{booking['reference']}</span>
        </div>
        """
    )
    st.caption(
        f"{booking['day']}, {nice_date(booking['date'])}, {booking['time_display']} · {', '.join(booking['services'])} · "
        f"₹{booking['total_price_inr']:,}. Free cancellation up to 4 hours before the appointment."
    )


def render_message(message: dict, index: int, is_last: bool) -> None:
    avatar = "🙂" if message["role"] == "user" else "🌿"
    with st.chat_message(message["role"], avatar=avatar):
        st.markdown(message["text"])
        if message.get("availability"):
            render_availability(message["availability"])
        if message.get("draft"):
            bot = st.session_state.bot
            # Buttons only while this exact summary is still waiting for an answer.
            live = bool(is_last and bot and bot.session.pending_draft == message["draft"])
            render_draft(message["draft"], index, live)
        if message.get("booking"):
            render_booking(message["booking"])
        if message.get("error"):
            st.error(message["error"])
        if show_tools and message.get("tool_calls"):
            with st.expander(f"Tool calls · {len(message['tool_calls'])}"):
                for call in message["tool_calls"]:
                    st.markdown(f"`{call['name']}` ← `{call['arguments']}`")
                    st.code(json.dumps(call["result"], indent=2, ensure_ascii=False), language="json")


# --------------------------------------------------------------------------- #
# Main chat
# --------------------------------------------------------------------------- #

bot = get_bot()
if st.session_state.setup_error:
    st.error(
        f"**Setup problem:** {st.session_state.setup_error}  \n"
        "Copy `.env.example` to `.env`, add your API key, then restart the app."
    )

for i, msg in enumerate(st.session_state.messages):
    render_message(msg, i, is_last=(i == len(st.session_state.messages) - 1))

# Quick-start chips only on a fresh conversation.
if bot is not None and len(st.session_state.messages) == 1 and not st.session_state.setup_error:
    st.html('<div class="gm-suggest"><p class="gm-suggest-label">Try one of these</p></div>')
    cols = st.columns(2)
    for i, (label, prompt) in enumerate(SUGGESTIONS):
        if cols[i % 2].button(label, key=f"suggest_{i}", width="stretch"):
            st.session_state.queued_input = prompt
            st.rerun()

typed = st.chat_input("Ask a question or book a service…", disabled=bot is None)
user_text = st.session_state.queued_input or typed
st.session_state.queued_input = None

if user_text and bot is not None:
    st.session_state.messages.append({"role": "user", "text": user_text})
    render_message(st.session_state.messages[-1], len(st.session_state.messages) - 1, is_last=False)
    with st.spinner("Thinking…"):
        reply = bot.respond(user_text)
    st.session_state.messages.append(
        {
            "role": "assistant",
            "text": reply.text,
            "availability": reply.availability,
            "draft": reply.draft,
            "booking": reply.booking,
            "error": reply.error,
            "tool_calls": reply.tool_calls,
        }
    )
    st.rerun()
