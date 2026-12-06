"""Map Jev's answers to a category with a logical rule and compare with the labels.

  python jev/classify.py [--sample 26-50] [--set c_unravel=0.65 ...] [--drop a_cordage ...] [--keys 0513 ...]

Uses the locked cutoffs in questions.py unless overridden. --sample picks prompts by position in the review app's
sampling order. Prompts without a label yet are listed with their prediction only.

Rule: a question is "yes" when its probability is at or above its threshold. Any aspirational yes -> aspirational;
otherwise any challenging yes -> challenging; otherwise standard.
"""
import argparse, json, sys
from pathlib import Path
import questions
from questions import QUESTIONS, RULES

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "review_app"))
import imagegen
CATS = ["standard", "challenging", "aspirational"]
ap = argparse.ArgumentParser()
ap.add_argument("--reviews", default=str(ROOT / "data/reviews.comparison.json")); ap.add_argument("--answers", default=str(ROOT / "data/jev_answers.json"))
ap.add_argument("--rule", default=questions.CURRENT, choices=list(RULES), help="rule version (see questions.py)"); ap.add_argument("--t", type=float, help="one cutoff for every question, instead of the locked ones"); ap.add_argument("--sample", help="positions in the sampling order, e.g. 26-50"); ap.add_argument("--set", nargs="*", default=[], help="per-question thresholds, name=value")
ap.add_argument("--drop", nargs="*", default=[], help="questions to leave out of the rule"); ap.add_argument("--keys", nargs="*", help="only these prompts")
args = ap.parse_args()
import sys; sys.path.insert(0, str(ROOT / "review_app")); import truth
reviews, answers = truth.reviews(args.reviews), json.loads(Path(args.answers).read_text())
CUT = RULES[args.rule]["cutoffs"]
thr = (dict(CUT) if args.t is None else {n: args.t for n in CUT}) | {k: float(v) for k, v in (s.split("=") for s in args.set)}
names = [n for g in ("challenging", "aspirational") for n in list(QUESTIONS[g]) + [d for d, (cat, _) in questions.DERIVED.items() if cat == g] if n in CUT and n not in args.drop]
for d, (_, path) in questions.DERIVED.items():  # script-computed signals join the answers as 1.0 / 0.0
    if d in names:
        for k, row in json.loads((ROOT / path).read_text()).items(): answers.setdefault(k, {})[d] = {"p": 1.0 if row["fires"] else 0.0}


def predict(p): return questions.predict({n: p[n] >= thr[n] for n in names}, args.rule, names)


rows = []
order = [r["key"] for r in imagegen.load_prompts(ROOT / "data/prompts.csv")]
if args.sample: a, b = map(int, args.sample.split("-")); order = order[a - 1:b]
unlabelled = []
for k in order:
    if k not in answers or any(n not in answers[k] for n in names) or (args.keys and k not in args.keys): continue
    p = {n: answers[k][n]["p"] for n in names}; v = reviews.get(k, {})
    if v.get("category"): rows.append((k, v["category"], predict(p), p, sum(m["correct"] for m in v["correct"].values())))
    else: unlabelled.append((k, "-", predict(p), p, 0))
print("rule", args.rule, "cutoffs:", {n: thr[n] for n in names}, "| must all be yes:", RULES[args.rule]["all_of"])
print(f"{'key':5}{'label':13}{'predicted':13}{'ok':3}{'corr':>5}  " + " ".join(f"{n[2:13]:>11}" for n in names))
for k, lab, pred, p, c in sorted(rows, key=lambda r: (CATS.index(r[1]), -r[4])):
    print(f"{k:5}{lab:13}{pred:13}{'' if lab == pred else 'X':3}{c:>5}  " + " ".join(f"{p[n]:>10.2f}{'*' if p[n] >= thr[n] else ' '}" for n in names))
for k, lab, pred, p, c in unlabelled:
    print(f"{k:5}{'(no label)':13}{pred:13}{'':3}{'':>5}  " + " ".join(f"{p[n]:>10.2f}{'*' if p[n] >= thr[n] else ' '}" for n in names))
if unlabelled: print("predicted, not yet labelled:", {c: sum(1 for r in unlabelled if r[2] == c) for c in CATS})
if not rows: sys.exit()
print("\nrows = your label, columns = predicted")
print(f"{'':13}" + "".join(f"{c:>13}" for c in CATS))
for a in CATS: print(f"{a:13}" + "".join(f"{sum(1 for r in rows if r[1] == a and r[2] == b):>13}" for b in CATS))
print(f"\naccuracy {sum(r[1] == r[2] for r in rows)}/{len(rows)}")
