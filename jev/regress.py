"""Predict the share of correct images (of 16, OpenAI models) from Jev's question probabilities with logistic regression.

  uv run --with scikit-learn --with scipy jev/regress.py

Fit on sampled prompts 1-25, evaluate on 26-50. Each prompt contributes its 16 images as successes and failures
(a binomial fit). Features are standardised on the training prompts; the L2 penalty is picked by leave-one-prompt-out
on the training prompts only. The predicted share is turned into a category with the report's thresholds
(Aspirational <= 6/16, Standard >= 12/16).
"""
import json, sys, warnings
from itertools import combinations
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
import questions

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "review_app")); import imagegen
load = lambda p: json.loads((ROOT / p).read_text())
import sys; sys.path.insert(0, str(ROOT / "review_app")); import truth
answers, marks, comp = load("data/jev_answers.json"), load("data/correct.json"), truth.reviews(ROOT / "data/reviews.comparison.json")
order = [r["key"] for r in imagegen.load_prompts(ROOT / "data/prompts.csv")]
train, test = [k for k in order[:25] if k in comp], [k for k in order[25:50] if k in comp]
V1 = list(questions.RULES["v1"]["cutoffs"])
ALL = [n for n in questions.RULES[questions.CURRENT]["cutoffs"] if n not in questions.DERIVED]
count = lambda k: sum(f.startswith("gpt-image") for f in marks.get(k, []))
cat = lambda c: "aspirational" if c <= 6 else "standard" if c >= 12 else "challenging"
label = {k: comp[k]["category"] for k in train + test}


def design(keys, names, inter):
    X = np.array([[answers[k][n]["p"] for n in names] for k in keys]); cols = list(names)
    if inter:
        pairs = list(combinations(range(len(names)), 2))
        X = np.hstack([X] + [X[:, [i]] * X[:, [j]] for i, j in pairs]); cols += [f"{names[i]} x {names[j]}" for i, j in pairs]
    return X, cols


def fit(X, y, C):
    """Binomial fit: every prompt appears as a success row weighted by its correct images and a failure row by the rest."""
    m = LogisticRegression(C=C, max_iter=5000)
    return m.fit(np.vstack([X, X]), np.r_[np.ones(len(X)), np.zeros(len(X))], sample_weight=np.r_[y, 16 - y])


def run(title, names, inter, Cs=(0.01, 0.03, 0.1, 0.3, 1, 3, 10, 100)):
    Xtr, cols = design(train, names, inter); Xte, _ = design(test, names, inter)
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-9; Xtr, Xte = (Xtr - mu) / sd, (Xte - mu) / sd
    ytr, yte = np.array([count(k) for k in train]), np.array([count(k) for k in test])
    cv = {}
    for C in Cs:  # leave one training prompt out
        err = [abs(fit(np.delete(Xtr, i, 0), np.delete(ytr, i), C).predict_proba(Xtr[[i]])[0, 1] - ytr[i] / 16) for i in range(len(train))]
        cv[C] = np.mean(err)
    C = min(cv, key=cv.get); m = fit(Xtr, ytr, C)
    ptr, pte = m.predict_proba(Xtr)[:, 1], m.predict_proba(Xte)[:, 1]
    acc = lambda keys, p: sum(cat(round(x * 16)) == label[k] for k, x in zip(keys, p))
    print(f"\n{title}  ({len(cols)} terms, penalty C={C}, leave-one-out error on training {cv[C]:.3f})")
    print(f"  train 1-25:  mean abs error {np.abs(ptr - ytr / 16).mean():.3f}   Spearman {spearmanr(ptr, ytr)[0]:+.2f}   category {acc(train, ptr)}/25")
    print(f"  test 26-50:  mean abs error {np.abs(pte - yte / 16).mean():.3f}   Spearman {spearmanr(pte, yte)[0]:+.2f}   category {acc(test, pte)}/25")
    top = sorted(zip(cols, m.coef_[0]), key=lambda t: -abs(t[1]))[:6]
    print("  largest standardised coefficients (negative = fewer correct images):", ", ".join(f"{n} {c:+.2f}" for n, c in top))
    return pte


ytr, yte = np.array([count(k) for k in train]) / 16, np.array([count(k) for k in test]) / 16
print(f"baseline, predict the training mean ({ytr.mean():.2f}) for every prompt: test mean abs error {np.abs(yte - ytr.mean()).mean():.3f}")
for rule in ("v1", questions.CURRENT):  # the rule's category, turned into the training mean share of that category
    cut = questions.RULES[rule]["cutoffs"]; d = dict(answers)
    for n, (_, path) in questions.DERIVED.items():
        for k, row in load(path).items(): d.setdefault(k, {})[n] = {"p": 1.0 if row["fires"] else 0.0}
    pred = {k: questions.predict({n: d[k][n]["p"] >= c for n, c in cut.items()}, rule) for k in train + test}
    mean = {c: np.mean([count(k) / 16 for k in train if pred[k] == c] or [ytr.mean()]) for c in ("standard", "challenging", "aspirational")}
    p = np.array([mean[pred[k]] for k in test])
    print(f"rule {rule} category -> training mean share of that category: test mean abs error {np.abs(p - yte).mean():.3f}   Spearman {spearmanr(p, yte)[0]:+.2f}   category {sum(pred[k] == label[k] for k in test)}/25")
out = {"keys": test, "actual": [count(k) for k in test]}
out["v1_main"] = run("A. The four locked (v1) questions, main effects", V1, False).tolist()
out["all_main"] = run(f"B. All {len(ALL)} questions, main effects", ALL, False).tolist()
out["v1_inter"] = run("C. The four locked questions with pairwise interactions", V1, True).tolist()
out["all_inter"] = run(f"D. All {len(ALL)} questions with pairwise interactions", ALL, True).tolist()
(ROOT / "data/jev_regression.json").write_text(json.dumps(out, indent=1))
print("\ntest prompts: actual correct of 16, then predicted by A, B, C, D")
for i, k in enumerate(test): print(f"  {k} {label[k]:13}{out['actual'][i]:>3}  " + "  ".join(f"{out[m][i] * 16:5.1f}" for m in ("v1_main", "all_main", "v1_inter", "all_inter")))
