"""Summary numbers for the write-up: blind and fitted classifier scores, and categories defined by the share of
correct images.

  python3 jev/report.py

Correct-image share = images marked correct / images generated, over the four OpenAI models only (the local model is
left out). Scores are given against the labels and against the categories that the share thresholds define.
"""
import json, sys
from itertools import product
from pathlib import Path
import questions
from questions import RULES, DERIVED

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "review_app")); import imagegen
CATS = ["standard", "challenging", "aspirational"]
load = lambda p: json.loads((ROOT / p).read_text())
answers, marks = load("data/jev_answers.json"), load("data/correct.json")
for d, (_, path) in DERIVED.items():
    for k, row in load(path).items(): answers.setdefault(k, {})[d] = {"p": 1.0 if row["fires"] else 0.0}
order = [r["key"] for r in imagegen.load_prompts(ROOT / "data/prompts.csv")]
import sys; sys.path.insert(0, str(ROOT / "review_app")); import truth
comp, check = truth.reviews(ROOT / "data/reviews.comparison.json"), truth.reviews(ROOT / "data/reviews.modecheck.json")
first, second = [k for k in order[:25] if k in comp], [k for k in order[25:50] if k in comp]
label = {k: v["category"] for k, v in (comp | check).items()}


def share(k):  # correct OpenAI images out of 16
    return sum(f.startswith("gpt-image") for f in marks.get(k, [])) / 16


def pred(k, rule):
    cut = RULES[rule]["cutoffs"]
    return questions.predict({n: answers[k][n]["p"] >= c for n, c in cut.items()}, rule)


def wilson(x, n, z=1.96):
    p = x / n; d = 1 + z * z / n; c = p + z * z / (2 * n); h = z * (p * (1 - p) / n + z * z / (4 * n * n)) ** .5
    return (c - h) / d, (c + h) / d


def score(title, keys, predicted, truth):
    n = len(keys); ok = sum(predicted[k] == truth[k] for k in keys); lo, hi = wilson(ok, n)
    print(f"\n{title}\n  accuracy {ok}/{n} = {ok / n:.0%}   (95% interval {lo:.0%}-{hi:.0%})")
    print(f"  {'truth / predicted':20}" + "".join(f"{c:>14}" for c in CATS) + f"{'recall':>10}")
    for a in CATS:
        row = [sum(truth[k] == a and predicted[k] == b for k in keys) for b in CATS]; t = sum(row)
        print(f"  {a:20}" + "".join(f"{x:>14}" for x in row) + (f"{row[CATS.index(a)] / t:>10.0%}" if t else f"{'-':>10}"))
    col = [sum(predicted[k] == b for k in keys) for b in CATS]
    print(f"  {'precision':20}" + "".join((f"{sum(predicted[k] == b == truth[k] for k in keys) / c:>14.0%}" if c else f"{'-':>14}") for b, c in zip(CATS, col)))
    hard = lambda c: c != "standard"
    tp = sum(hard(predicted[k]) and hard(truth[k]) for k in keys); fp = sum(hard(predicted[k]) and not hard(truth[k]) for k in keys); fn = sum(not hard(predicted[k]) and hard(truth[k]) for k in keys)
    print(f"  harder than Standard, as one class: precision {tp}/{tp + fp}" + (f" = {tp / (tp + fp):.0%}" if tp + fp else "") + f", recall {tp}/{tp + fn}" + (f" = {tp / (tp + fn):.0%}" if tp + fn else ""))


# ---- categories from the share of correct images
both = first + second
print("Share of correct images (of 16, OpenAI models) by label, 50 comparison prompts:")
for c in CATS:
    v = sorted(round(share(k) * 16) for k in both if label[k] == c); print(f"  {c:13} n={len(v):2}  mean {sum(v) / len(v) / 16:.0%}  counts {v}")
best = max(((sum(("aspirational" if share(k) * 16 <= lo else "standard" if share(k) * 16 >= hi else "challenging") == label[k] for k in both), -abs(hi - lo), lo, hi)
            for lo, hi in product(range(0, 16), range(1, 17)) if lo < hi), key=lambda t: t[:2])
ties = sorted((lo, hi) for lo, hi in product(range(0, 16), range(1, 17)) if lo < hi and sum(("aspirational" if share(k) * 16 <= lo else "standard" if share(k) * 16 >= hi else "challenging") == label[k] for k in both) == best[0])
print(f"best thresholds on the 50: agreement {best[0]}/50; (aspirational <= lo, standard >= hi) pairs that tie: {ties}")
LO, HI = ((6, 12) if (6, 12) in ties else ties[-1]) if len(sys.argv) < 3 else (int(sys.argv[1]), int(sys.argv[2]))
bycount = lambda k: "aspirational" if share(k) * 16 <= LO else "standard" if share(k) * 16 >= HI else "challenging"
defined = {k: bycount(k) for k in label}
print(f"using: Aspirational <= {LO}/16 ({LO / 16:.0%}), Standard >= {HI}/16 ({HI / 16:.0%}), Challenging between")
print("prompts where the category picked while labelling differs from the derived one:")
for k in both + list(check):
    if (comp | check)[k]["picked"] != label[k]: print(f"  {k} {'mode check' if k in check else 'comparison'}: picked {(comp | check)[k]['picked']}, {round(share(k) * 16)}/16 -> {label[k]}")
print(f"agreement: comparison {sum(defined[k] == label[k] for k in both)}/50, mode check {sum(defined[k] == label[k] for k in check)}/{len(check)}")
tot = lambda ks: f"{sum(round(share(k) * 16) for k in ks)}/{16 * len(ks)} = {sum(share(k) for k in ks) / len(ks):.1%}"
print(f"overall share of correct images: comparison 50 {tot(both)}; first 25 {tot(first)}; second 25 {tot(second)}; mode check {tot(list(check))}")

# ---- classifier scores
frozen = {k: v if isinstance(v, str) else v["predicted"] for k, v in load("data/jev_predictions_26-50.json")["predictions"].items()}
assert all(frozen[k] == pred(k, "v1") for k in second), "frozen blind predictions differ from rule v1"
for truth_, name in ((label, f"categories derived from correct images (<= {truth.ASP}, >= {truth.STD} of 16)"),):
    print(f"\n================ scored against {name}")
    score("LOCKED (v1), blind: prompts 26-50", second, frozen, truth_)
    score("LOCKED (v1), fitted: prompts 1-25", first, {k: pred(k, "v1") for k in first}, truth_)
    score(f"FINAL ({questions.CURRENT}), fitted: all 50", both, {k: pred(k, questions.CURRENT) for k in both}, truth_)
    score(f"FINAL ({questions.CURRENT}), fitted: prompts 26-50 only", second, {k: pred(k, questions.CURRENT) for k in second}, truth_)
    score(f"FINAL ({questions.CURRENT}), held out: 14 mode-check prompts (all flagged by the rule)", list(check), {k: pred(k, questions.CURRENT) for k in check}, truth_)
print("\nrule versions on the 50 (labels):", {r: sum(pred(k, r) == label[k] for k in both) for r in RULES})
