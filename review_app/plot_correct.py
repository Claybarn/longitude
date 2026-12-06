"""Manhattan-style plot of the comparison labels: one dot per prompt, grouped by the category it was given,
height = how many of its images were marked correct across all models.

  uv run --with matplotlib review_app/plot_correct.py [--reviews data/reviews.comparison.json] [--out data/correct_by_category.png]
"""
import argparse, json
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
ap = argparse.ArgumentParser()
ap.add_argument("--reviews", default=str(ROOT / "data/reviews.comparison.json")); ap.add_argument("--out", default=str(ROOT / "data/correct_by_category.png"))
args = ap.parse_args()
CATS = [("standard", "Standard", "#2a78d6"), ("challenging", "Challenging", "#eb6834"), ("aspirational", "Aspirational", "#1baf7a")]
INK, MUTED, GRID, SURFACE = "#0b0b0b", "#898781", "#e1e0d9", "#fcfcfb"
import truth
reviews = truth.reviews(args.reviews)
rows = [(k, v["category"], sum(m["correct"] for m in v["correct"].values()), sum(m["total"] for m in v["correct"].values()))
        for k, v in reviews.items() if v.get("category") and v.get("correct")]
top = max(t for *_, t in rows)
fig, ax = plt.subplots(figsize=(10, 5.2), dpi=160, facecolor=SURFACE); ax.set_facecolor(SURFACE)
x, ticks, GAP = 0, [], 2
for cid, name, color in CATS:
    pts = sorted((r for r in rows if r[1] == cid), key=lambda r: -r[2])  # each prompt gets its own x slot
    if not pts: continue
    xs = [x + i for i in range(len(pts))]
    ax.scatter(xs, [p[2] for p in pts], s=70, color=color, edgecolor=SURFACE, linewidth=1.5, zorder=3)
    for xi, p in zip(xs, pts): ax.annotate(p[0], (xi, p[2]), xytext=(0, 8), textcoords="offset points", ha="center", fontsize=6.5, color=MUTED, rotation=90)
    mean = sum(p[2] for p in pts) / len(pts)
    ax.hlines(mean, xs[0] - .4, xs[-1] + .4, color=color, linewidth=2, alpha=.45, zorder=2)
    ticks.append(((xs[0] + xs[-1]) / 2, f"{name}\n{len(pts)} prompts · mean {mean:.1f}"))
    x = xs[-1] + 1 + GAP
    if cid != CATS[-1][0]: ax.axvline(x - GAP / 2 - .5, color=GRID, linewidth=1, zorder=1)
ax.set_xticks([t[0] for t in ticks], [t[1] for t in ticks], color=INK, fontsize=10)
ax.set_xlim(-1, x - GAP); ax.set_ylim(-1, top + 3.5); ax.set_yticks(range(0, top + 1, 4))
ax.set_ylabel(f"Images marked correct (of {top})", color=INK); ax.tick_params(axis="y", colors=MUTED, length=0); ax.tick_params(axis="x", length=0, pad=8)
ax.grid(axis="y", color=GRID, linewidth=.8, zorder=0)
for s in ax.spines.values(): s.set_visible(False)
ax.set_title(f"Correct images per prompt, by labelled category ({len(rows)} prompts)", color=INK, fontsize=12, loc="left", pad=12)
fig.text(.01, .01, "One dot per prompt, labelled with its row number. Bar = category mean.", color=MUTED, fontsize=8)
fig.tight_layout(rect=(0, .03, 1, 1)); fig.savefig(args.out, facecolor=SURFACE)
print(args.out)
