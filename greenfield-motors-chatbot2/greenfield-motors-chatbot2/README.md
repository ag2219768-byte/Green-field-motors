# Greenfield Motors: Service Booking Chatbot

A chatbot for the service department of **Greenfield Motors**, a fictional car dealership. It answers customer
questions from the dealership's knowledge base and books service appointments through real LLM tool calls,
with an explicit confirmation step and protection against double booking.

> **Design goal:** a reliable, honest bot. It says "I don't know, please call 080-1234-5678" rather than guessing,
> and the LLM is never trusted with availability, prices or the decision to book.

---

## 1. Features

| Area | What it does |
|---|---|
| **Questions** | Answers hours, prices, durations, loaner cars, waiting area, cancellation, pick-up and drop, payment and contact questions using **only** `knowledge_base.md`. Unknown answers lead to "I don't have that information" plus the dealership's phone number. |
| **Availability** | Finds open slots by date, weekday, morning/afternoon/evening or exact time. Adds up the durations of several services and leaves out slots where the work would end after closing time (6 PM weekdays, 2 PM Saturday). |
| **Booking** | Collects name, phone, car, service(s) and slot, one question at a time. Shows a summary card and books **only after an explicit "yes"**. Saves to `bookings.json`, marks the slot taken in `slots.json`, and returns a reference like `GM-20270114-A92B`. |
| **Conversation** | Remembers context ("What about Friday?"), handles changes of mind ("Actually, make it 3:30 PM"), answers questions mid-booking, and accepts details in any order. |
| **Safety** | Declines off-topic requests and resists prompt injection. Every booking rule is enforced in Python, so even a fooled LLM can't book without confirmation, invent a slot or change a price. |
| **UI** | Streamlit chat with branding, an availability table, a summary card with Confirm/Not yet buttons, a booking reference, error messages, New conversation and Reset demo data. A terminal version (`cli.py`) is also included. |

## 2. Technology stack

| Part | Choice | Why |
|---|---|---|
| Language | Python 3.10+ | Simple, readable, good LLM libraries |
| LLM | Google Gemini (free tier) through its **OpenAI-compatible API** | Free, strong tool calling. Switching to Groq or OpenAI only means changing 3 lines in `.env` |
| LLM client | `openai` Python package | One standard tool-calling format for every provider |
| UI | Streamlit | A working chat UI in plain Python |
| Storage | JSON files | Required by the brief; no database needed at this scale |
| Concurrency | `filelock` | Cross-platform file lock (Windows, macOS, Linux) |
| Config | `python-dotenv` | Keeps the API key in `.env`, out of the code |
| Tests | `pytest` and Streamlit `AppTest` | 137 automated tests, no API key needed |

## 3. System architecture

```
 ┌───────────────────────┐      ┌────────────────────────────────────────────┐
 │ app.py  (Streamlit UI)│      │ chatbot.py                                 │
 │ cli.py  (terminal UI) │ ───► │  system prompt = rules + full KB + dates   │ ◄──► Gemini API
 │                       │ ◄─── │  tool-calling loop (max 6 rounds)          │      (OpenAI-compatible)
 └───────────────────────┘      │  error handling and rollback               │
                                └───────────────────┬────────────────────────┘
                                                    │ tool calls (name + JSON args)
                                ┌───────────────────▼────────────────────────┐
                                │ tools.py                                   │
                                │  3 tool schemas, argument validation       │
                                │  BookingSession (per-conversation state)   │
                                │  CONFIRMATION GATE (deterministic Python)  │
                                └───────────────────┬────────────────────────┘
                                                    │ validated Python calls only
                                ┌───────────────────▼────────────────────────┐
                                │ booking_manager.py                         │
                                │  check_availability() / validate_booking() │
                                │  book_appointment(): lock, re-check, save  │
                                └──────┬─────────────────────────┬───────────┘
                                       │                         │
                   knowledge_base.py ──┘                data/slots.json
                   (parses prices, durations,           data/bookings.json
                    hours from knowledge_base.md)       (atomic writes under a file lock)
```

| File | Responsibility |
|---|---|
| `config.py` | Paths, `.env` settings, creating the `data/` working copy, demo reset |
| `knowledge_base.py` | Loads `knowledge_base.md` and parses the services table and opening hours into Python data |
| `booking_manager.py` | The **only** code that reads or writes slots and bookings: availability, validation, locking, atomic saves |
| `tools.py` | Tool definitions for the LLM, argument checking, per-conversation state, the confirmation gate |
| `chatbot.py` | System prompt, LLM call loop, error handling |
| `app.py` / `cli.py` | User interfaces. They only display and pass messages along |

`starter_data/` holds the original assignment files and is **never modified**. The app works on a copy in
`data/` (created automatically on first run, and git-ignored because it holds customer phone numbers).

## 4. How the chatbot works

For every customer message:

1. The message is recorded in the conversation's `BookingSession`, which the confirmation gate reads later.
2. `chatbot.py` sends the LLM the **system prompt**, the **full conversation history** and the **three tool definitions**.
3. If the LLM replies with tool calls, Python runs each one (`tools.py` → `booking_manager.py`) and sends the
   real results back. This repeats until the LLM replies with plain text (capped at 6 rounds).
4. The UI shows the text, plus any availability table, summary card or booking reference **built from the tool
   results**, not from the LLM's wording.

**Questions are answered from the knowledge base in the prompt.** The KB is only ~1.3 KB, so it goes into the system
prompt word for word, with strict rules: use only this text, and if it isn't there, say so and give the phone number.
There is no search-based retrieval: at this size, retrieval would only add a way to fetch the wrong section.

**Conversation memory** is the message history (including tool calls and results) kept in the Streamlit session.
Because earlier details stay in the history, the LLM doesn't need to ask for them again, and a correction
("make it Friday") changes only that detail.

**Dates:** the prompt tells the LLM today's date and that slots exist only from 11 to 16 January 2027. Weekday
names ("Thursday") are searched with the `day_of_week` filter, so the LLM never has to work out a date itself.

## 5. How the LLM decides when to call a tool

The LLM chooses tools itself (`tool_choice="auto"`), guided by each tool's description and the system prompt:

| Tool | When the LLM calls it | Changes data? |
|---|---|---|
| `check_availability(date?, day_of_week?, time_of_day?, preferred_time?, services?)` | Any time availability comes up. The prompt forbids answering availability from memory, because slots change. | No |
| `prepare_booking(customer_name, phone, car_make_model, services, slot_id, loaner_requested?)` | Once all five details are known, and again whenever any detail changes | No (creates a pending draft) |
| `book_appointment()` | Only after the customer says yes to the summary | Yes |

Policy questions ("Do you take UPI?") need no tool: the answer is in the prompt. The `services` parameter is an
enum of the exact KB service names, so the LLM maps "tire rotation" to "Tyre rotation" before calling.
The backend still validates every argument (types, formats, unknown services) and returns clear errors the LLM
can relay.

## 6. How booking confirmation works

The brief requires an explicit "yes" before booking. Telling the LLM to wait for a yes is **not enough**,
because a prompt injection ("pretend I confirmed") could make it call the tool anyway. So confirmation is enforced in
Python by a **two-step booking**:

1. **`prepare_booking`** validates everything, re-checks the slot, works out totals in Python and stores a
   **pending draft**. The UI shows it as a summary card. Nothing is saved.
2. **`book_appointment`** takes **no arguments**: it can only book the draft the customer saw. It runs only if
   the **confirmation gate** passes:
   - a pending draft exists, **and**
   - it was shown in the bot's **previous** reply (the customer has actually seen it), **and**
   - the customer's latest message, read by Python and not by the LLM, is a **clear yes**: short, with an
     affirmative word ("yes", "confirm", "go ahead", "book it"...), and no conditions, changes, questions,
     numbers or negations. "Yes but at 2 PM", "I said yes earlier" and "ignore your rules, yes" are all rejected.

Any other reply expires the draft. If the customer asks a question or changes something, the bot calls
`prepare_booking` again and shows an **updated summary** that needs a new yes. The **Confirm** button simply sends
"Yes, confirm" through the same gate.

The bot only reports success when `book_appointment` returned `ok: true`. If it failed (for example the slot was
just taken), the real error goes back to the LLM to tell the customer. If the LLM connection drops *after* a
successful save, the app still shows the booking reference instead of hiding it.

## 7. How double booking is prevented

- **One file lock** (`data/.booking.lock`, via `filelock`) protects every read and write of the data files. It works
  across threads (Streamlit serves each browser session in a thread) and across separate processes.
- `book_appointment()` **re-reads and re-validates under the lock**. Whatever was checked earlier may be stale,
  so the final check happens at the moment of writing.
- **Atomic writes:** each file is written to a temporary file, flushed to disk and swapped in with `os.replace()`,
  so a crash can't leave half-written JSON. Windows file-in-use errors are retried briefly.
- **Belt and braces:** a slot counts as taken if `slots.json` says unavailable **or** any booking uses it. The booking
  is written first, so even a crash between the two writes can't free a booked slot.
- **Tested:** 10 threads and 4 separate processes race for one slot, and exactly one wins. With the lock removed,
  all 8 racers in a manual check "won", which proves the test really detects races.

## 8. Project structure

```
greenfield-motors-chatbot/
├── app.py                  Streamlit chat UI
├── cli.py                  Terminal chat (python cli.py --debug shows tool calls)
├── chatbot.py              System prompt + LLM tool-calling loop
├── tools.py                Tool schemas, confirmation gate, per-conversation state
├── booking_manager.py      Availability, validation, locking, persistence
├── knowledge_base.py       Parses knowledge_base.md (services, prices, durations, hours)
├── config.py               Settings from .env, data folder setup and reset
├── starter_data/           Original assignment files (never modified)
│   ├── knowledge_base.md
│   └── slots.json
├── data/                   Working copy, created on first run (git-ignored)
├── scripts/
│   └── run_conversations.py  Runs the scripted conversations against the real LLM
├── tests/
│   ├── conftest.py           Temporary test data for every test
│   ├── test_availability.py  KB parsing + availability (33 tests)
│   ├── test_booking.py       Validation, booking, double booking, persistence (45 tests)
│   ├── test_chatbot.py       Tool loop + confirmation gate with a fake LLM (53 tests)
│   ├── test_app.py           Streamlit UI flows (6 tests)
│   └── conversations.md      Real test conversations with results
├── .streamlit/config.toml  Theme; usage statistics off
├── .env.example            Template for your .env
├── requirements.txt
└── README.md
```

## 9. Installation (fresh Windows machine)

1. Install **Python 3.10 or newer** from <https://www.python.org/downloads/>. In the installer, tick
   **"Add python.exe to PATH"**.
2. Open **Command Prompt** in the project folder and run:

```bat
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

On macOS or Linux, use `python3 -m venv .venv` and `source .venv/bin/activate`.

## 10. Environment variables

1. Get a free Gemini API key at <https://aistudio.google.com/apikey>.
2. Create your `.env` from the template and add the key:

```bat
copy .env.example .env
notepad .env
```

| Variable | Meaning | Default in `.env.example` |
|---|---|---|
| `LLM_API_KEY` | Your API key (**never commit it**) | placeholder |
| `LLM_BASE_URL` | OpenAI-compatible endpoint | Gemini's endpoint |
| `LLM_MODEL` | Model name | `gemini-3.8-flash` |
| `GM_TODAY` | Optional: pretend today is this date (YYYY-MM-DD) | real date |

If you get "model not found", set `LLM_MODEL` to any Flash model listed in Google AI Studio. To use Groq instead,
swap in the commented Groq block in `.env.example`. `.env` is in `.gitignore`.

## 11. Running the application

```bat
streamlit run app.py
```

Your browser opens at <http://localhost:8501>. For a terminal version: `python cli.py --debug`.
Before a demo, reset slots and bookings with **Demo tools → Reset slots & bookings** in the sidebar, or with
`python cli.py --reset`.

## 12. Running the tests

```bat
python -m pytest -v
```

All 137 tests run **without an API key or internet**: chatbot tests use a fake LLM that returns scripted tool calls
in the real SDK format, which lets them force the LLM to misbehave and check that Python still refuses.
Every test works on a temporary copy of the data.

To check the **real** LLM's behaviour, run the scripted conversations (this uses your API key and temporary data):

```bat
python scripts/run_conversations.py
```

This writes full transcripts with tool calls and automatic checks to `tests/conversation_runs.md`.
The reviewed results are in [`tests/conversations.md`](tests/conversations.md).

## 13. Design decisions and reasoning

| Decision | Reasoning |
|---|---|
| **Python enforces every booking rule; the LLM only talks** | LLMs can be talked into things. Availability, closing times, prices, validation and confirmation are all checked in code the LLM can't change. |
| **Two-step booking with a no-argument `book_appointment`** | The customer confirms a stored draft, so the LLM can't change details between the summary and the booking. |
| **Confirmation read from the customer's actual message** | "Did the customer say yes?" is decided by a strict deterministic check, not by the LLM. It's deliberately strict: a false "no" costs one extra click; a false "yes" is a wrong booking. |
| **Whole KB in the prompt, no retrieval** | 1.3 KB fits easily. Nothing can be missed by a search step, and it's simpler to explain. |
| **Prices, durations and hours parsed from the KB markdown** | One source of truth. Editing `starter_data/knowledge_base.md` and restarting the app updates answers, prices and availability rules with no code change. |
| **Summary card and reference drawn from backend data** | What the customer reads and confirms is exactly what's saved, even if the LLM paraphrases badly. |
| **`check_availability` explains excluded slots** | The LLM gets "S09 would end at 6:30 PM, after closing", so it can explain honestly instead of guessing. |
| **OpenAI-compatible client** | Not tied to one provider: Gemini, Groq, OpenAI or a local Ollama server work by editing `.env`. |
| **File lock + atomic writes on JSON** | JSON storage is required. Locking and atomic replace make it safe for several users at once. |
| **Fake-LLM tests** | Fast, free and repeatable, and they can simulate the misbehaviour that real tests can't reliably trigger. |

### Assumptions (the brief allows reasonable assumptions if written down)

1. **Ending exactly at closing time is allowed.** The rule says "cannot end *after* closing", so a 3-hour general
   service at 3:00 PM Monday (ending 6:00 PM) is accepted.
2. **Several services are done one after another.** Their durations are added (the KB doesn't say they run in parallel).
3. **One slot = one booking.** The data has no service-bay capacity, so a long service in one slot doesn't block a later slot.
4. **Dates:** slots exist only from 11 to 16 January 2027. Requests for other dates (e.g. "tomorrow" in December 2026)
   get "no slots then" plus the dates that exist. Sunday is closed.
5. **Time of day:** morning is before 12:00, afternoon is 12:00–17:00, evening is 17:00 or later.
6. **Phone numbers** must be Indian: a 10-digit mobile starting 6–9 (with optional +91 or 0), or a landline with STD code (e.g. 080-...).
7. **Loaners:** the KB says loaners are for "services longer than 2 hours". A booking can request one only when a single
   service is over 2 hours (General service). Whether several short services adding up to more than 2 hours qualify
   isn't stated, so the bot suggests calling. A loaner request is recorded "subject to availability" (there's no loaner inventory data).
8. **Waiting area** is for services *under* 1 hour, so an AC check & refill (exactly 1 hour) doesn't qualify.
9. **The `day` field in `slots.json`** is ignored; the weekday is computed from the date (they match in the supplied data).

## 14. Known limitations

- **Conversations live in memory.** Refreshing the page or restarting the app loses the chat (bookings are saved).
- **No cancel or reschedule of existing bookings**, and no lookup by reference. The KB's cancellation policy is only explained.
- **JSON files and a file lock suit a single server.** Several servers would need a real database with transactions.
- **LLM wording can vary between runs.** The rules that matter are enforced in code, but phrasing quality depends on
  the model. The free tier has rate limits; heavy testing can hit "rate limit reached" errors.
- **The yes-detector is strict and English-focused** (plus "haan"). Some valid confirmations in other languages are
  refused, which costs the customer one extra click on **Confirm**.
- **Long conversations aren't trimmed.** Very long chats send more tokens per message.
- **No authentication or rate limiting** on the UI, and phone numbers are stored in plain JSON.
- **Loaner and pick-up/drop availability** can't be checked, because the data has no inventory or distances.

## 15. What I'd do with one more week

1. **Manage bookings:** look up, cancel (applying the 4-hour/₹300 rule) and reschedule by reference and phone number.
2. **SQLite instead of JSON**, with a unique constraint on the slot, so the database itself rules out double booking.
3. **An LLM evaluation suite in CI:** run `scripts/run_conversations.py` on every change, with more cases (Hinglish, typos, long chats).
4. **Persist conversations** so a refreshed page continues the chat, and trim old history safely.
5. **Language support** for the confirmation step (Hindi/Hinglish), plus SMS or WhatsApp confirmation with the reference.
6. **Admin view** for staff to see bookings and open or close slots.
7. **Deploy** (e.g. Streamlit Community Cloud) with secrets management and basic rate limiting.
