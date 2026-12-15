"""Headless UI tests with Streamlit's AppTest and the fake LLM from test_chatbot.py."""

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

import config
from chatbot import Chatbot
from conftest import PROJECT_DIR
from test_chatbot import BOOKING_ARGS, FakeClient, text_response, tool_response

APP = str(PROJECT_DIR / "app.py")


@pytest.fixture
def app_env(data_dir, monkeypatch):
    monkeypatch.setattr(config, "DATA_DIR", data_dir)
    monkeypatch.setattr(config, "LLM_MODEL", "fake")
    st.cache_resource.clear()
    fake = FakeClient([])
    monkeypatch.setattr(Chatbot, "_make_client", staticmethod(lambda: fake))
    yield fake
    st.cache_resource.clear()


def all_markdown(at):
    return " ".join(m.value for m in at.markdown)


def test_app_starts_with_welcome(app_env):
    at = AppTest.from_file(APP, default_timeout=30).run()
    assert not at.exception
    assert "Greenfield Motors service assistant" in all_markdown(at)
    assert "Monday–Friday: 8:00 AM – 6:00 PM" in all_markdown(at)
    assert not at.error


def test_missing_api_key_shows_setup_error(data_dir, monkeypatch):
    monkeypatch.setattr(config, "DATA_DIR", data_dir)
    monkeypatch.setattr(config, "LLM_API_KEY", "")
    st.cache_resource.clear()
    at = AppTest.from_file(APP, default_timeout=30).run()
    assert at.error and "Setup problem" in at.error[0].value


def test_question_and_availability_table(app_env):
    app_env.add(
        tool_response(("check_availability", {"day_of_week": "Thursday", "time_of_day": "afternoon"})),
        text_response("Thursday afternoon has 1:00 PM and 3:30 PM."),
    )
    at = AppTest.from_file(APP, default_timeout=30).run()
    at.chat_input[0].set_value("Anything free Thursday afternoon?").run()
    assert not at.exception
    assert "1:00 PM and 3:30 PM" in all_markdown(at)
    table = at.dataframe[0].value
    assert list(table["Slot"]) == ["S08", "S09"]


def test_full_booking_via_confirm_button(app_env, manager):
    app_env.add(tool_response(("prepare_booking", BOOKING_ARGS)), text_response("Reply yes to confirm."))
    at = AppTest.from_file(APP, default_timeout=30).run()
    at.chat_input[0].set_value("Oil change Thursday 1 PM, Arjun Mehta, 9845012345, Maruti Swift").run()
    assert "Booking summary" in all_markdown(at)
    assert "₹2,500" in all_markdown(at)

    confirm = next(b for b in at.button if "Confirm booking" in b.label)
    app_env.add(tool_response(("book_appointment", {})), text_response("All booked!"))
    confirm.click().run()
    assert not at.exception
    assert at.success and "Appointment booked" in at.success[0].value
    assert "GM-20270114-" in all_markdown(at)
    assert len(manager.get_bookings()) == 1
    # The confirm button disappears once the summary is used.
    assert not any("Confirm booking" in b.label for b in at.button)


def test_not_yet_button_does_not_book(app_env, manager):
    app_env.add(tool_response(("prepare_booking", BOOKING_ARGS)), text_response("Reply yes to confirm."))
    at = AppTest.from_file(APP, default_timeout=30).run()
    at.chat_input[0].set_value("Book it: oil change Thu 1 PM, Arjun Mehta, 9845012345, Maruti Swift").run()
    app_env.add(tool_response(("book_appointment", {})), text_response("No problem, what would you like to change?"))
    next(b for b in at.button if "Not yet" in b.label).click().run()
    assert manager.get_bookings() == []
    assert not at.success


def test_new_conversation_clears_chat(app_env):
    app_env.add(text_response("Hi there!"))
    at = AppTest.from_file(APP, default_timeout=30).run()
    at.chat_input[0].set_value("hello").run()
    assert "Hi there!" in all_markdown(at)
    next(b for b in at.sidebar.button if "New conversation" in b.label).click().run()
    assert "Hi there!" not in all_markdown(at)
