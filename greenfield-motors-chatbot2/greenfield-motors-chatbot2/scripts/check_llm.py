"""Diagnose the LLM connection:  python scripts/check_llm.py

Prints your settings (never the key itself), tests a plain HTTPS request to the provider,
then a tiny chat request, and shows the REAL error if anything fails.
"""

import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import config  # noqa: E402

key, base, model = config.LLM_API_KEY, config.LLM_BASE_URL, config.LLM_MODEL
print("=== 1. Settings from .env ===")
print(f"LLM_BASE_URL = {base!r}")
print(f"LLM_MODEL    = {model!r}")
print(f"LLM_API_KEY  = {'MISSING' if not key else f'set, {len(key)} characters'}")
problems = []
if not key or key == "your-api-key-here":
    problems.append("LLM_API_KEY is not filled in.")
if key and (key != key.strip() or '"' in key or "'" in key or " " in key):
    problems.append("LLM_API_KEY contains spaces or quotes. Remove them.")
if not base.startswith("https://"):
    problems.append("LLM_BASE_URL should start with https://")
for p in problems:
    print("  PROBLEM:", p)

print("\n=== 2. Plain HTTPS request to the provider ===")
url = base.rstrip("/") + "/models"
available = []
try:
    req = urllib.request.Request(url, headers={"Authorization": f"Bearer {key}"})
    start = time.time()
    with urllib.request.urlopen(req, timeout=20) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    print(f"OK: HTTP {resp.status} in {time.time() - start:.1f}s")
    available = sorted(m.get("id", "") for m in body.get("data", []))
except urllib.error.HTTPError as exc:
    print(f"Reached the server, but it answered HTTP {exc.code}: {exc.read()[:300]!r}")
    if exc.code in (400, 401, 403):
        print("  -> The API key is probably wrong or was deleted. Create a new one and update .env.")
except Exception as exc:
    print(f"FAILED: {type(exc).__name__}: {exc}")
    print("  -> Your network can't reach the provider. Typical causes: college or office Wi-Fi blocking it,")
    print("     a VPN, antivirus HTTPS scanning, or a firewall. Try a mobile hotspot.")

if available:
    flash = [m.replace("models/", "") for m in available if "flash" in m]
    print("Flash models your key can use:", ", ".join(flash[:15]) or "(none listed)")
    if model and not any(m.endswith(model) for m in available):
        print(f"  PROBLEM: '{model}' is not in your list. Put one of the names above after LLM_MODEL= in .env")

print("\n=== 3. A tiny chat request (no retries, 45s timeout) ===")
start = time.time()
try:
    from openai import OpenAI

    client = OpenAI(api_key=key, base_url=base or None, timeout=45, max_retries=0)
    start = time.time()
    resp = client.chat.completions.create(model=model, messages=[{"role": "user", "content": "Reply with just: OK"}])
    print(f"OK in {time.time() - start:.1f}s. Model replied: {resp.choices[0].message.content!r}")
except Exception as exc:
    print(f"FAILED after {time.time() - start:.1f}s: {type(exc).__name__}: {exc}")
    cause = exc.__cause__ or exc.__context__
    while cause:
        print(f"  caused by {type(cause).__name__}: {cause}")
        cause = cause.__cause__ or cause.__context__
