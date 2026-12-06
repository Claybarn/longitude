"""Scatter of the labelled prompts: entities (x) against modifiers (y) from the NLP survey, coloured by the
category each prompt was given in the comparison series.

  uv run --with matplotlib review_app/plot_entities_modifiers.py [--reviews data/reviews.comparison.json] [--metrics nlp/out/fcoref/per_prompt.csv] [--out data/entities_modifiers.png]
"""
import argparse, csv, json
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
ap = argparse.ArgumentParser()
ap.add_argument("--reviews", default=str(ROOT / "data/reviews.comparison.json")); ap.add_argument("--metrics", default=str(ROOT / "nlp/out/fcoref/per_prompt.csv"))
ap.add_argument("--x", default="cat_entities"); ap.add_argument("--y", default="cat_modifiers"); ap.add_argument("--out", default=str(ROOT / "data/entities_modifiers.png"))
args = ap.parse_args()
CATS = [("standard", "Standard", "#2a78d6", "o"), ("challenging", "Challenging", "#eb6834", "s"), ("aspirational", "Aspirational", "#1baf7a", "^")]
INK, MUTED, GRID, SURFACE = "#0b0b0b", "#898781", "#e1e0d9", "#fcfcfb"
with open(args.metrics, newline="") as f: metrics = {int(r["idx"]): r for r in csv.DictReader(f)}
import truth
reviews = truth.reviews(args.reviews)
# the app numbers prompts from 1, the NLP survey from 0
rows = [(k, v["category"], float(metrics[v["idx"] - 1][args.x]), float(metrics[v["idx"] - 1][args.y])) for k, v in reviews.items() if v.get("category")]
fig, ax = plt.subplots(figsize=(8.5, 6.5), dpi=160, facecolor=SURFACE); ax.set_facecolor(SURFACE)
for cid, name, color, marker in CATS:
    pts = [r for r in rows if r[1] == cid]
    ax.scatter([p[2] for p in pts], [p[3] for p in pts], s=85, color=color, marker=marker, edgecolor=SURFACE, linewidth=1.5, zorder=3, label=f"{name} ({len(pts)})")
for k, _, x, y in rows: ax.annotate(k, (x, y), xytext=(6, 5), textcoords="offset points", fontsize=6.5, color=MUTED)
ax.set_xlabel(f"Entities per prompt ({args.x})", color=INK); ax.set_ylabel(f"Modifiers per prompt ({args.y})", color=INK)
ax.set_xlim(0, None); ax.set_ylim(0, None)
ax.tick_params(colors=MUTED, length=0); ax.grid(color=GRID, linewidth=.8, zorder=0)
for s in ax.spines.values(): s.set_visible(False)
ax.legend(frameon=False, loc="upper left", labelcolor=INK)
ax.set_title(f"Entities and modifiers of the {len(rows)} labelled prompts, by category", color=INK, fontsize=12, loc="left", pad=12)
fig.text(.01, .01, "One point per prompt, labelled with its row number. Counts from the fcoref NLP survey.", color=MUTED, fontsize=8)
fig.tight_layout(rect=(0, .03, 1, 1)); fig.savefig(args.out, facecolor=SURFACE)
print(args.out, len(rows))
