"""Classify the labelled image prompts with Claude models at several effort levels, zero-shot from the category
definitions alone, and compare with the labels.

  uv run --with anthropic claude_eval/classify.py [--models claude-haiku-5-5 ...] [--efforts low medium high] [--limit 50] [--report]

Answers are cached in data/claude_predictions.json by model, effort and prompt row number, so rerunning only asks
what is missing. The key is read from ANTHROPIC_API_KEY or the anthropic_key file at the repo root.
"""
import argparse, json, os, sys, threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import anthropic

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "review_app"))
import imagegen

MODELS = ["claude-haiku-5-5", "claude-sonnet-5-5", "claude-opus-5-5", "claude-fable-5-2"]
PRICE = {"claude-haiku-5-5": (0.10, 0.50), "claude-sonnet-5-5": (2, 10), "claude-opus-5-5": (4, 20), "claude-fable-5-2": (8, 40)}  # $ per million tokens in, out
CATS = ["standard", "challenging", "aspirational"]
SYSTEM = """You are assessing prompts written for text-to-image generation models. For each prompt, judge how hard it is for current image generation models to produce an image that fulfils every requirement in the prompt, and assign one category:

- standard: Most models can successfully fulfill the prompt.
- challenging: Models sometimes fail to fulfill the prompt.
- aspirational: Models almost always fail to fulfill the prompt.

An image only counts as fulfilling the prompt if every stated requirement is met. Give the category and a one-sentence reason naming the main difficulty, if any."""
SCHEMA = {"type": "object", "properties": {"category": {"type": "string", "enum": CATS}, "reason": {"type": "string"}}, "required": ["category", "reason"], "additionalProperties": False}

ap = argparse.ArgumentParser()
ap.add_argument("--models", nargs="*", default=MODELS); ap.add_argument("--efforts", nargs="*", default=["low", "medium", "high"])
ap.add_argument("--limit", type=int, default=50, help="first this-many prompts of the sampling order"); ap.add_argument("--workers", type=int, default=8)
ap.add_argument("--report", action="store_true", help="only print the comparison, ask nothing")
ap.add_argument("--out", default=str(ROOT / "data/claude_predictions.json")); ap.add_argument("--reviews", default=str(ROOT / "data/reviews.comparison.json"))
args = ap.parse_args()
out = Path(args.out); cache = json.loads(out.read_text()) if out.exists() else {}
prompts = imagegen.load_prompts(ROOT / "data/prompts.csv")[:args.limit]
lock = threading.Lock()


def one(job):
    model, effort, p = job
    res = client.messages.create(model=model, max_tokens=16000, system=SYSTEM, messages=[{"role": "user", "content": p["prompt"]}],
                                 output_config={"effort": effort, "format": {"type": "json_schema", "schema": SCHEMA}})
    row = {"stop_reason": res.stop_reason, "in": res.usage.input_tokens, "out": res.usage.output_tokens}
    if res.stop_reason == "end_turn": row |= json.loads(next(b.text for b in res.content if b.type == "text"))
    with lock:
        cache[f"{model}|{effort}|{p['key']}"] = row; out.write_text(json.dumps(cache, indent=1))
    return row


if not args.report:
    client = anthropic.Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY") or (ROOT / "anthropic_key").read_text().strip(), max_retries=5)
    jobs = [(m, e, p) for m in args.models for e in args.efforts for p in prompts if f"{m}|{e}|{p['key']}" not in cache]
    print(f"{len(jobs)} calls to make", file=sys.stderr)
    with ThreadPoolExecutor(args.workers) as ex:
        for i, _ in enumerate(ex.map(one, jobs), 1):
            if i % 50 == 0: print(f"  {i}/{len(jobs)}", file=sys.stderr)

import sys; sys.path.insert(0, str(ROOT / "review_app")); import truth
reviews = truth.reviews(args.reviews)
keys = [p["key"] for p in prompts if reviews.get(p["key"], {}).get("category")]
print(f"{'model':20}{'effort':8}{'match':>8}  {'std':>6}{'chal':>6}{'asp':>6}  {'pred S/C/A':>12}{'out tok':>9}{'cost $':>8}")
for m in args.models:
    for e in args.efforts:
        rows = [(reviews[k]["category"], cache.get(f"{m}|{e}|{k}")) for k in keys]
        rows = [(lab, r) for lab, r in rows if r]
        if not rows: continue
        hit = lambda c: f"{sum(1 for lab, r in rows if lab == c and r.get('category') == c)}/{sum(1 for lab, _ in rows if lab == c)}"
        cost = sum(r["in"] * PRICE[m][0] + r["out"] * PRICE[m][1] for _, r in rows) / 1e6
        print(f"{m:20}{e:8}{sum(lab == r.get('category') for lab, r in rows):>5}/{len(rows):<3}{hit('standard'):>7}{hit('challenging'):>6}{hit('aspirational'):>6}  "
              f"{'/'.join(str(sum(1 for _, r in rows if r.get('category') == c)) for c in CATS):>12}{sum(r['out'] for _, r in rows) // len(rows):>9}{cost:>8.2f}"
              + (f"  ({sum(1 for _, r in rows if r['stop_reason'] != 'end_turn')} not answered)" if any(r["stop_reason"] != "end_turn" for _, r in rows) else ""))
