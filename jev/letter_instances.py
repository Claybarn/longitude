"""Letter-instance check: does a prompt ask for a change to every occurrence of a character that appears many times?

  uv run --with anthropic jev/letter_instances.py [--limit 50] [--min-count 3] [--redo]

Steps, each only run if the one before says yes (Jev cutoff 0.5):
  1. Jev: does the description call for text in the image?
  2. Jev: does it call for certain characters of that text to be modified?
  3. Claude (structured output): the text to be rendered, and each character to be modified, with whether the prompt
     means every occurrence or points out the particular occurrence(s).
  4. Count each "every occurrence" character in the text (ignoring case). Fires if the highest count >= --min-count
     (3 is where the cinnamon-roll logo experiment started to fail).
Covers the first --limit sampled prompts plus the experiment variants. Results: data/letter_instances.json.
"""
import argparse, json, os, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import anthropic, jevclient

ROOT = jevclient.ROOT
sys.path.insert(0, str(ROOT / "review_app")); import imagegen
Q_TEXT = "Does this image description call for text (words or letters) to appear in the image?"
Q_CHARS = "Does this image description call for particular characters (letters) of the text to be modified, styled or replaced differently from the rest of the text?"
MODEL = "claude-opus-5-5"
SYSTEM = ("You will be given a prompt written for a text-to-image model. It asks for text in the image. Decide whether it singles out individual characters to be drawn differently "
          "from the other characters of the same word (for example \"the o's should look like donuts\", \"the A is replaced by a triangle\"). "
          "Report (1) the text those characters belong to, exactly as it should appear in the image, and (2) each singled-out character. "
          "Do NOT list characters when the prompt styles whole words, whole numbers, a whole line or all of the text the same way (a font, colour or effect for the text is not a character modification), "
          "or when it only specifies spelling, capitalisation or accents; in those cases return an empty list. For each listed character, scope is "
          "\"every_occurrence\" if the prompt means all occurrences of that character without pointing them out one by one (for example \"the o's should be donuts\"), or "
          "\"identified\" if the prompt says exactly which occurrence(s) it means (for example \"the first letter of each word\", \"the last s\", \"the o in Rolls\", or a character that the prompt names once and that it treats as a single letter). "
          "If the prompt says how many occurrences there are or lists where each one is, scope is \"identified\" even if it also says \"all\".")
SYSVER = 5  # bump when SYSTEM changes: extractions are redone, Jev answers are kept
SCHEMA = {"type": "object", "additionalProperties": False, "required": ["text", "characters"], "properties": {
    "text": {"type": "string"},
    "characters": {"type": "array", "items": {"type": "object", "additionalProperties": False, "required": ["character", "scope"],
                                               "properties": {"character": {"type": "string"}, "scope": {"type": "string", "enum": ["every_occurrence", "identified"]}}}}}}
ap = argparse.ArgumentParser()
ap.add_argument("--limit", type=int, default=50); ap.add_argument("--min-count", type=int, default=3); ap.add_argument("--redo", action="store_true"); ap.add_argument("--workers", type=int, default=4); ap.add_argument("--quiet", action="store_true")
ap.add_argument("--out", default=str(ROOT / "data/letter_instances.json"))
args = ap.parse_args()
out = Path(args.out); cache = {} if args.redo or not out.exists() else json.loads(out.read_text())
prompts = {p["key"]: p["prompt"] for p in imagegen.load_prompts(ROOT / "data/prompts.csv")[:args.limit]}
prompts |= {e["key"]: e["prompt"] for e in json.loads((ROOT / "data/experiments.json").read_text())}
client = anthropic.Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY") or (ROOT / "anthropic_key").read_text().strip(), max_retries=5)


def one(key):
    text = prompts[key]; row = cache.get(key)
    gate = lambda r: r["p_text"] >= 0.5 and r["p_chars"] >= 0.5
    if row and row.get("prompt") == text and (not gate(row) or row.get("sysver") == SYSVER): return key, row
    if row and row.get("prompt") == text: row = {"prompt": text, "p_text": row["p_text"], "p_chars": row["p_chars"], "fires": False}
    else:
        a = jevclient.ask(text, {"t": {"type": "noul", "instructions": Q_TEXT}, "c": {"type": "noul", "instructions": Q_CHARS}})["answers"]
        row = {"prompt": text, "p_text": a["t"]["noul"], "p_chars": a["c"]["noul"], "fires": False}
    if gate(row):
        row["sysver"] = SYSVER
        res = client.messages.create(model=MODEL, max_tokens=16000, system=SYSTEM, messages=[{"role": "user", "content": text}],
                                     output_config={"effort": "low", "format": {"type": "json_schema", "schema": SCHEMA}})
        if res.stop_reason == "end_turn":
            x = json.loads(next(b.text for b in res.content if b.type == "text"))
            row |= {"text": x["text"], "characters": x["characters"],
                    "counts": {c["character"]: x["text"].lower().count(c["character"].lower()) for c in x["characters"] if c["scope"] == "every_occurrence" and c["character"]}}
        else: row["extract_error"] = res.stop_reason
    return key, row


with ThreadPoolExecutor(args.workers) as ex:
    for i, (k, row) in enumerate(ex.map(one, prompts), 1):
        cache[k] = row
        if i % 100 == 0: out.write_text(json.dumps(cache, indent=1, ensure_ascii=False)); print(f"  {i}/{len(prompts)}", file=sys.stderr)
for row in cache.values(): row["fires"] = max(row.get("counts", {}).values(), default=0) >= args.min_count
out.write_text(json.dumps(cache, indent=1, ensure_ascii=False))
print(f"{'key':8}{'text':>6}{'chars':>7}  fires  extraction")
for k in ([] if args.quiet else prompts):
    r = cache[k]
    if r["p_chars"] >= 0.3 or r["fires"]:
        print(f"{k:8}{r['p_text']:>6.2f}{r['p_chars']:>7.2f}  {'YES' if r['fires'] else ' - ':5}  " + (f"{r['text']!r} " + " ".join(f"{c['character']}:{c['scope'][:5]}" for c in r["characters"]) + f" counts={r['counts']}" if "text" in r else ""))
print("text>=0.5:", sum(r["p_text"] >= 0.5 for k, r in cache.items() if k in prompts), "| both>=0.5:", sum(r["p_text"] >= 0.5 and r["p_chars"] >= 0.5 for r in cache.values()), "| fires:", [k for k in prompts if cache[k]["fires"]])
