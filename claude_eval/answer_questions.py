"""Have Claude models answer the failure-mode questions (jev/questions.py) about each prompt, then apply the same
logical mapping used with Jev: any aspirational yes -> aspirational, else any challenging yes -> challenging,
else standard.

  uv run --with anthropic claude_eval/answer_questions.py [--models ...] [--efforts low medium high] [--limit 50] [--report] [--misses MODEL EFFORT]

One request per prompt carries all the questions and returns, for each, a yes/no answer and a probability of yes
(structured output). The mapping uses the yes/no answers. Answers are cached in data/claude_answers.json by model,
effort, prompt row number and question wording. Key: ANTHROPIC_API_KEY or the anthropic_key file at the repo root.
"""
import argparse, json, os, sys, threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import anthropic

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "review_app"), str(ROOT / "jev")]
import imagegen
import questions
from questions import QUESTIONS

MODELS = ["claude-haiku-5-5", "claude-sonnet-5-5", "claude-opus-5-5", "claude-fable-5-2"]
PRICE = {"claude-haiku-5-5": (0.10, 0.50), "claude-sonnet-5-5": (2, 10), "claude-opus-5-5": (4, 20), "claude-fable-5-2": (8, 40)}  # $ per million tokens in, out
CATS = ["standard", "challenging", "aspirational"]
QS = {n: t for g in QUESTIONS.values() for n, t in g.items()}
SYSTEM = "You will be given a prompt that was written for a text-to-image generation model, followed by yes/no questions about that prompt. Answer every question about the prompt: give a yes/no answer and your probability (0 to 1) that the answer is yes."
ANSWER = {"type": "object", "properties": {"yes": {"type": "boolean"}, "probability": {"type": "number"}}, "required": ["yes", "probability"], "additionalProperties": False}

ap = argparse.ArgumentParser()
ap.add_argument("--models", nargs="*", default=MODELS); ap.add_argument("--efforts", nargs="*", default=["low", "medium", "high"])
ap.add_argument("--limit", type=int, default=50, help="first this-many prompts of the sampling order"); ap.add_argument("--workers", type=int, default=8)
ap.add_argument("--report", action="store_true", help="only print the comparison, ask nothing"); ap.add_argument("--misses", nargs=2, metavar=("MODEL", "EFFORT"), help="list one configuration's misses")
ap.add_argument("--out", default=str(ROOT / "data/claude_answers.json")); ap.add_argument("--reviews", default=str(ROOT / "data/reviews.comparison.json"))
args = ap.parse_args()
out = Path(args.out); cache = json.loads(out.read_text()) if out.exists() else {}
prompts = imagegen.load_prompts(ROOT / "data/prompts.csv")[:args.limit]
lock = threading.Lock()
done = lambda row: row and all(row["answers"].get(n, {}).get("question") == t for n, t in QS.items())


def one(job):
    model, effort, p = job
    schema = {"type": "object", "properties": {n: ANSWER for n in QS}, "required": list(QS), "additionalProperties": False}
    text = "PROMPT:\n" + p["prompt"] + "\n\nQUESTIONS:\n" + "\n".join(f"{n}: {t}" for n, t in QS.items())
    res = client.messages.create(model=model, max_tokens=16000, system=SYSTEM, messages=[{"role": "user", "content": text}],
                                 output_config={"effort": effort, "format": {"type": "json_schema", "schema": schema}})
    row = {"stop_reason": res.stop_reason, "in": res.usage.input_tokens, "out": res.usage.output_tokens, "answers": {}}
    if res.stop_reason == "end_turn":
        a = json.loads(next(b.text for b in res.content if b.type == "text"))
        row["answers"] = {n: {"question": QS[n], "yes": a[n]["yes"], "p": a[n]["probability"]} for n in QS}
    with lock:
        cache[f"{model}|{effort}|{p['key']}"] = row; out.write_text(json.dumps(cache, indent=1, ensure_ascii=False))


def predict(row): return questions.predict({n: a.get("yes") for n, a in row["answers"].items()})


if not args.report and not args.misses:
    client = anthropic.Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY") or (ROOT / "anthropic_key").read_text().strip(), max_retries=5)
    jobs = [(m, e, p) for m in args.models for e in args.efforts for p in prompts if not done(cache.get(f"{m}|{e}|{p['key']}"))]
    print(f"{len(jobs)} calls to make", file=sys.stderr)
    with ThreadPoolExecutor(args.workers) as ex:
        for i, _ in enumerate(ex.map(one, jobs), 1):
            if i % 50 == 0: print(f"  {i}/{len(jobs)}", file=sys.stderr)

import sys; sys.path.insert(0, str(ROOT / "review_app")); import truth
reviews = truth.reviews(args.reviews)
keys = [p["key"] for p in prompts if reviews.get(p["key"], {}).get("category")]
if args.misses:
    m, e = args.misses
    for k in keys:
        row = cache.get(f"{m}|{e}|{k}")
        if row and predict(row) != reviews[k]["category"]:
            print(k, f"{reviews[k]['category']:13}-> {predict(row):13}", " ".join(f"{n}={'Y' if a['yes'] else 'n'}{a['p']:.2f}" for n, a in row["answers"].items()))
    sys.exit()
print(f"{'model':20}{'effort':8}{'match':>8}  {'std':>6}{'chal':>6}{'asp':>6}  {'pred S/C/A':>12}{'out tok':>9}{'cost $':>8}")
for m in args.models:
    for e in args.efforts:
        rows = [(reviews[k]["category"], cache.get(f"{m}|{e}|{k}")) for k in keys]
        rows = [(lab, r, predict(r)) for lab, r in rows if r]
        if not rows: continue
        hit = lambda c: f"{sum(1 for lab, _, pr in rows if lab == c and pr == c)}/{sum(1 for lab, *_ in rows if lab == c)}"
        cost = sum(r["in"] * PRICE[m][0] + r["out"] * PRICE[m][1] for _, r, _ in rows) / 1e6
        print(f"{m:20}{e:8}{sum(lab == pr for lab, _, pr in rows):>5}/{len(rows):<3}{hit('standard'):>7}{hit('challenging'):>6}{hit('aspirational'):>6}  "
              f"{'/'.join(str(sum(1 for *_, pr in rows if pr == c)) for c in CATS):>12}{sum(r['out'] for _, r, _ in rows) // len(rows):>9}{cost:>8.2f}"
              + (f"  ({sum(1 for _, r, _ in rows if r['stop_reason'] != 'end_turn')} not answered)" if any(r["stop_reason"] != "end_turn" for _, r, _ in rows) else ""))
print("\nyes answers per question (of the labelled prompts):")
print(f"{'model':20}{'effort':8}" + "".join(f"{n[:16]:>18}" for n in QS))
for m in args.models:
    for e in args.efforts:
        rows = [cache.get(f"{m}|{e}|{k}") for k in keys]
        if all(rows): print(f"{m:20}{e:8}" + "".join(f"{sum(bool(r['answers'].get(n, {}).get('yes')) for r in rows):>18}" for n in QS))
