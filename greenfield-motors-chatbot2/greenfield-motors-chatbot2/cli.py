"""Terminal chat with the bot. Handy for quick testing without the web UI.

    python cli.py            chat using data/
    python cli.py --reset    restore starter slots and clear bookings first
    python cli.py --debug    also print every tool call and its result
"""

import argparse
import json
import sys

from booking_manager import BookingManager
from chatbot import Chatbot


def main() -> None:
    # Windows consoles default to a code page that can't print "₹".
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser()
    parser.add_argument("--reset", action="store_true", help="restore starter slots and clear bookings")
    parser.add_argument("--debug", action="store_true", help="print tool calls")
    args = parser.parse_args()

    manager = BookingManager()
    if args.reset:
        manager.reset()
        print("(Data reset to starter slots, bookings cleared.)")
    try:
        bot = Chatbot(manager)
    except RuntimeError as exc:
        sys.exit(f"Setup error: {exc}")

    print("Greenfield Motors assistant. Type 'quit' to exit.\n")
    while True:
        try:
            text = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if text.lower() in {"quit", "exit"}:
            break
        reply = bot.respond(text)
        if args.debug:
            for call in reply.tool_calls:
                print(f"  [tool] {call['name']}({call['arguments']}) -> {json.dumps(call['result'], ensure_ascii=False)[:400]}")
        if reply.draft:
            d = reply.draft
            print(f"  [SUMMARY] {d['customer_name']} | {d['phone']} | {d['car_make_model']} | "
                  f"{', '.join(d['services'])} | {d['day']} {d['date']} {d['time_display']} | "
                  f"₹{d['total_price_inr']:,} | {d['total_duration']}")
        if reply.booking:
            print(f"  [BOOKED] Reference {reply.booking['reference']}")
        if reply.error:
            print(f"  [ERROR] {reply.error}")
        print(f"Bot: {reply.text}\n")


if __name__ == "__main__":
    main()
