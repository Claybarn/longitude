"""Apply a rule version to every prompt that has answers and tabulate categories and failure modes.

  python jev/tabulate.py [--rule v5] [--out data/predictions/jev_v5.csv]

Writes one row per prompt (row number, predicted category, each signal's probability and yes/no, the failure modes
that fired) and prints the totals.
"""
import argparse, csv, json, sys
from collections import Counter
from pathlib import Path
import questions
from questions import QUESTIONS, RULES, DERIVED

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "review_app")); import imagegen
MODES = {  # failure mode -> (category, the signals that must all be yes)
    "Two limb actions at once": ("challenging", ["c_two_actions"]),
    "Details must be unravelled": ("challenging", ["c_unravel"]),
    "Unnamed sides in a busy scene": ("challenging", ["c_side_unnamed", "c_busy_scene"]),
    "Obscure knowledge needed": ("aspirational", ["a_obscure_knowledge"]),
    "Complicated cordage": ("aspirational", ["a_cordage"]),
    "Unknown technical or foreign term": ("aspirational", ["a_unknown_term"]),
    "Left or right part of a body": ("aspirational", ["a_body_side"]),
    "Every occurrence of a letter (3+)": ("aspirational", ["a_letter_instances"]),
}
ap = argparse.ArgumentParser()
ap.add_argument("--rule", default=questions.CURRENT, choices=list(RULES)); ap.add_argument("--out", help="default: data/predictions/jev_<rule>.csv")
args = ap.parse_args()
args.out = args.out or str(ROOT / f"data/predictions/jev_{args.rule}.csv"); Path(args.out).parent.mkdir(exist_ok=True)
cut = RULES[args.rule]["cutoffs"]
answers = json.loads((ROOT / "data/jev_answers.json").read_text())
for d, (_, path) in DERIVED.items():
    for k, row in json.loads((ROOT / path).read_text()).items(): answers.setdefault(k, {})[d] = {"p": 1.0 if row["fires"] else 0.0}
import sys; sys.path.insert(0, str(ROOT / "review_app")); import truth
reviews = truth.reviews(ROOT / "data/reviews.comparison.json")
prompts = sorted(imagegen.load_prompts(ROOT / "data/prompts.csv"), key=lambda p: p["idx"])
rows, missing = [], 0
for p in prompts:
    a = answers.get(p["key"], {})
    if any(n not in a for n in cut): missing += 1; continue
    yes = {n: a[n]["p"] >= c for n, c in cut.items()}
    fired = [m for m, (_, sig) in MODES.items() if all(s in cut and yes[s] for s in sig)]
    rows.append({"idx": p["idx"], "predicted": questions.predict(yes, args.rule), "label": reviews.get(p["key"], {}).get("category") or "", "n_modes": len(fired), "modes": "; ".join(fired)}
                | {n: a[n]["p"] for n in cut} | {"prompt": p["prompt"]})
with open(args.out, "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
N = len(rows); pct = lambda n: f"{n:>5} {100 * n / N:5.1f}%"
print(f"rule {args.rule}: {N} prompts classified" + (f" ({missing} without answers)" if missing else ""))
cats = Counter(r["predicted"] for r in rows)
for c in ("standard", "challenging", "aspirational"): print(f"  {c:14}{pct(cats[c])}")
print("\nfailure modes (a prompt can have several):")
for m, (cat, sig) in MODES.items():
    n = sum(m in r["modes"].split("; ") for r in rows); only = sum(r["modes"] == m for r in rows)
    print(f"  {m:36}{cat:14}{pct(n)}   only this one: {only}")
print("\nsignals on their own (paired ones shown separately):")
for n in cut: print(f"  {n:22}{pct(sum(r[n] >= cut[n] for r in rows))}")
print("\nnumber of failure modes per prompt:", dict(sorted(Counter(r["n_modes"] for r in rows).items())))
print("challenging prompts by mode:", Counter(r["modes"] for r in rows if r["predicted"] == "challenging").most_common(6))
print(args.out)
