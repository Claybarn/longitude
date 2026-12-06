"""Minimal TypeSafe System One (Jev) client, stdlib only. The key is read from the typesafe file at the repo
root (or TYPESAFE_API_KEY) and never printed."""
import json, os, random, time, urllib.error, urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
URL = "https://api.typesafe.ai/v1/systemone"
MODEL = os.environ.get("JEV_MODEL", "jev-1.14.0")


def ask(state: str, questions: dict, retries: int = 6, timeout: int = 120) -> dict:
    """Ask questions ({name: {"type": "noul"|"choice", "instructions": ...}}) about one text. Returns the raw response."""
    key = os.environ.get("TYPESAFE_API_KEY") or (ROOT / "typesafe").read_text().strip()
    body = json.dumps({"model": MODEL, "state": state, "questions": questions}).encode()
    for attempt in range(retries):
        req = urllib.request.Request(URL, data=body, method="POST", headers={"Authorization": "Bearer " + key, "Content-Type": "application/json", "User-Agent": "jev-client/1.0"})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r: return json.loads(r.read())
        except urllib.error.HTTPError as e:
            msg = e.read().decode("utf8", "replace")[:500]
            if e.code in (429, 500, 502, 503, 529) and attempt < retries - 1: time.sleep(min(60, 1.5 ** attempt) + random.random()); continue
            raise RuntimeError(f"HTTP {e.code}: {msg}")
        except (urllib.error.URLError, TimeoutError):
            if attempt == retries - 1: raise
            time.sleep(min(60, 1.5 ** attempt) + random.random())
