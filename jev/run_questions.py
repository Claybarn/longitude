"""Ask Jev every failure-mode question about each labelled prompt and save the probabilities.

  python jev/run_questions.py [--limit 50] [--out data/jev_answers.json] [--redo]

Covers the first --limit prompts of the review app's sampling order, labelled or not. One request per prompt carries all the questions. Answers are cached in the output file by prompt row number and
question text, so rerunning only asks what is new (new prompts, or questions that were added or reworded).
"""
import argparse, json, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import jevclient
sys.path.insert(0, str(jevclient.ROOT / "review_app"))
import imagegen
from questions import QUESTIONS

ap = argparse.ArgumentParser()
ap.add_argument("--limit", type=int, default=50, help="first this-many prompts of the sampling order"); ap.add_argument("--out", default=str(jevclient.ROOT / "data/jev_answers.json"))
ap.add_argument("--redo", action="store_true", help="ask again even where an answer is cached"); ap.add_argument("--workers", type=int, default=4)
args = ap.parse_args()
qs = {name: text for group in QUESTIONS.values() for name, text in group.items()}
reviews = {r["key"]: r for r in imagegen.load_prompts(jevclient.ROOT / "data/prompts.csv")[:args.limit]}; out = Path(args.out)
cache = json.loads(out.read_text()) if out.exists() and not args.redo else {}


def one(key):
    have = cache.get(key, {})
    need = {n: t for n, t in qs.items() if have.get(n, {}).get("question") != t}
    if not need: return key, have
    res = jevclient.ask(reviews[key]["prompt"], {n: {"type": "noul", "instructions": t} for n, t in need.items()})
    return key, have | {n: {"question": t, "p": res["answers"][n]["noul"], "model": res["model"]} for n, t in need.items()}


with ThreadPoolExecutor(args.workers) as ex:
    for i, (k, row) in enumerate(ex.map(one, reviews), 1):
        cache[k] = row
        if i % 100 == 0: out.write_text(json.dumps(cache, indent=1)); print(f"  {i}/{len(reviews)}", file=sys.stderr)  # keep progress if interrupted
out.write_text(json.dumps(cache, indent=1))
print(f"{len(reviews)} prompts, {len(qs)} questions -> {out}", file=sys.stderr)
