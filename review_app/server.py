"""Prompt difficulty review server.

  python review_app/server.py [--prompts data/prompts.csv] [--images data/images] [--reviews data/reviews.json] [--port 8770]

Shows each image-generation prompt with its generated image(s) and records which difficulty category it
belongs to. A switch picks the series: the local GPU model on its own, or every hosted model side by side. Each
series keeps its own labels. Clicking an image marks it correct; the number correct per model is saved as a
difficulty measure (data/correct.json, and alongside each label). Prompts appear in the same seeded random order that generate_all.py uses. Reviews are written to the reviews file after every save, keyed by the prompt's row number.
"""
import argparse, json, threading, time
from pathlib import Path
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel
import imagegen

CATEGORIES = [
    {"id": "standard", "name": "Standard", "description": "Most models can successfully fulfill the prompt."},
    {"id": "challenging", "name": "Challenging", "description": "Models sometimes fail to fulfill the prompt."},
    {"id": "aspirational", "name": "Aspirational", "description": "Models almost always fail to fulfill the prompt."},
]
IDS = {c["id"] for c in CATEGORIES}
ROOT = imagegen.ROOT
ap = argparse.ArgumentParser()
ap.add_argument("--prompts", default=str(ROOT / "data/prompts.csv")); ap.add_argument("--images", default=str(ROOT / "data/images"))
ap.add_argument("--reviews", default=str(ROOT / "data/reviews.json")); ap.add_argument("--port", type=int, default=8770); ap.add_argument("--host", default="127.0.0.1")
ap.add_argument("--seed", type=int, default=imagegen.SAMPLE_SEED, help="sampling order; must match generate_all.py")
args = ap.parse_args()
imagegen.load_env()
HERE = Path(__file__).resolve().parent
QUEUE = imagegen.load_prompts(args.prompts, args.seed)
BYKEY = {q["key"]: q for q in QUEUE}
IMG = Path(args.images)
REV = Path(args.reviews)
lock = threading.Lock()
app = FastAPI()

# A series is a set of images plus the labels given while looking at only those images.
#   local       the GPU box's images (files directly in each prompt's folder); labels in the --reviews file
#   comparison  every model side by side: the local one first, then each hosted model (one subfolder per
#               model, named after it), judged together with one label per prompt; labels in
#               <reviews>.comparison.json
# A new model joins the comparison as soon as generate_all.py creates its subfolder.
# Experiments are edited variants of a prompt (data/experiments.json: key, base prompt key, label, prompt), shown as
# a third series with its own short queue and labels; their images sit in data/images/<key>/<model>/ like any other.
LOCAL, COMPARE, EXP = "local", "comparison", "experiments"
LABELS = {LOCAL: imagegen.LOCAL_LABEL, COMPARE: "Model comparison"}
EXPF = ROOT / "data/experiments.json"
EXPS = json.loads(EXPF.read_text()) if EXPF.exists() else []
VARIANT = {e["key"]: e["label"] for e in EXPS}
for e in EXPS:  # a base that is not a prompt row number marks a prompt written for the experiment
    BYKEY.setdefault(e["key"], {"key": e["key"], "idx": BYKEY[e["base"]]["idx"] if e["base"] in BYKEY else e["key"], "prompt": e["prompt"]})
if EXPS: LABELS[EXP] = "Experiments"
# Mode check: a short list of prompt row numbers (data/mode_check.json) shown like the comparison, with its own labels.
CHECK = "modecheck"
CHECKF = ROOT / "data/mode_check.json"
CHECK_KEYS = [i["key"] for i in json.loads(CHECKF.read_text())["items"]] if CHECKF.exists() else []
if CHECK_KEYS: LABELS[CHECK] = "Mode check"
# Hardened: Standard prompts rewritten to contain a failure mode (jev/harden.py; frozen list in data/hardened_series.json),
# shown under the key "h" + the original row number, with their own labels. The mode is not shown.
HARD = "hardened"
HARDF = ROOT / "data/hardened_series.json"
HARD_ITEMS = json.loads(HARDF.read_text())["items"] if HARDF.exists() else []
for e in HARD_ITEMS: BYKEY[e["key"]] = {"key": e["key"], "idx": BYKEY[e["base"]]["idx"], "prompt": e["prompt"]}
if HARD_ITEMS: LABELS[HARD] = "Hardened"
SERIES = list(LABELS)


def rev_path(series): return REV if series == LOCAL else REV.with_name(f"{REV.stem}.{series}.json")


REVIEWS = {s: json.loads(rev_path(s).read_text()) if rev_path(s).exists() else {} for s in SERIES}


# Images marked correct (clicked in the app). Correctness belongs to the image, so one file covers every
# series: <reviews dir>/correct.json maps a prompt's row number to the image files marked correct.
CORR = REV.with_name("correct.json")
correct = json.loads(CORR.read_text()) if CORR.exists() else {}


def tally(key, series):
    """Per model in this series: how many of the prompt's images are marked correct, out of how many."""
    ok = set(correct.get(key, []))
    return {g["label"]: {"correct": sum(f in ok for f in g["files"]), "total": len(g["files"])} for g in groups(key, series)}


def check(series):
    if series not in REVIEWS: raise HTTPException(404, "unknown series")
    return series


def groups(key, series):
    """The prompt's images in this series as [{"label": model, "files": [...]}], one group per model."""
    d = IMG / key
    if not d.is_dir(): return []
    files = [p.name for p in sorted(d.glob("*.png"), key=lambda p: p.stat().st_mtime)]
    local = [{"label": imagegen.LOCAL_LABEL, "files": files}] if files else []
    if series == LOCAL: return local
    out = local + [{"label": m.name, "files": [f"{m.name}/{p.name}" for p in sorted(m.glob("*.png"))]} for m in sorted(p for p in d.iterdir() if p.is_dir())]
    return [g for g in out if g["files"]]


@app.get("/", response_class=HTMLResponse)
def index(): return (HERE / "index.html").read_text()


@app.get("/api/queue")
def queue(series: str = LOCAL):
    rv = REVIEWS[check(series)]
    return {"categories": CATEGORIES, "series": [{"id": s, "label": LABELS[s], "reviewed": len(REVIEWS[s])} for s in SERIES],
            "items": [{"key": k, "review": rv.get(k)} for k in ([e["key"] for e in EXPS] if series == EXP else CHECK_KEYS if series == CHECK else [e["key"] for e in HARD_ITEMS] if series == HARD else [q["key"] for q in QUEUE])]}


@app.get("/api/item/{key}")
def item(key: str, series: str = LOCAL):
    q = BYKEY.get(key)
    if not q: raise HTTPException(404)
    return q | {"groups": groups(key, check(series)), "correct": correct.get(key, []), "review": REVIEWS[series].get(key), "variant": VARIANT.get(key) if series == EXP else None}


@app.get("/images/{key}/{name:path}")
def image(key: str, name: str):
    if key not in BYKEY: raise HTTPException(404)
    root = (IMG / key).resolve(); p = (root / name).resolve()
    if not p.is_relative_to(root) or p.suffix != ".png" or not p.exists(): raise HTTPException(404)
    return FileResponse(p, media_type="image/png")


@app.post("/api/generate/{key}")
def generate(key: str, n: int = 1):
    q = BYKEY.get(key)
    if not q: raise HTTPException(404)
    try: imagegen.generate(q["prompt"], IMG / key, n=max(1, min(4, n)))
    except RuntimeError as e: raise HTTPException(502, str(e))
    return {"groups": groups(key, LOCAL)}


class Review(BaseModel):
    key: str
    series: str = LOCAL
    category: str | None = None  # None with insufficient=True
    insufficient: bool = False
    notes: str = ""


@app.post("/api/review")
def save(r: Review):
    q = BYKEY.get(r.key)
    if not q: raise HTTPException(404)
    note_only = r.series == EXP and r.category is None and not r.insufficient  # experiments are judged by marks; a note needs no category
    if not r.insufficient and r.category not in IDS and not note_only: raise HTTPException(400, "unknown category")
    reviews, path = REVIEWS[check(r.series)], rev_path(r.series)
    with lock:
        reviews[r.key] = {"idx": q["idx"], "prompt": q["prompt"], "series": r.series, "category": None if r.insufficient else r.category, "insufficient": r.insufficient,
                          "notes": r.notes, "images": {g["label"]: g["files"] for g in groups(r.key, r.series)}, "correct": tally(r.key, r.series), "reviewed_at": time.strftime("%Y-%m-%dT%H:%M:%S")}
        tmp = path.with_suffix(".tmp"); tmp.write_text(json.dumps(reviews, indent=1)); tmp.replace(path)
    return reviews[r.key]


class Mark(BaseModel):
    key: str
    file: str
    correct: bool


@app.post("/api/correct")
def mark(m: Mark):
    if m.key not in BYKEY or m.file not in [f for g in groups(m.key, COMPARE) for f in g["files"]]: raise HTTPException(404)
    with lock:
        ok = set(correct.get(m.key, [])); ok.add(m.file) if m.correct else ok.discard(m.file)
        if ok: correct[m.key] = sorted(ok)
        else: correct.pop(m.key, None)
        tmp = CORR.with_suffix(".tmp"); tmp.write_text(json.dumps(correct, indent=1)); tmp.replace(CORR)
        for s in SERIES:  # keep the per-model counts stored with an existing label in step with the marks
            if m.key in REVIEWS[s]:
                REVIEWS[s][m.key]["correct"] = tally(m.key, s); rev_path(s).write_text(json.dumps(REVIEWS[s], indent=1))
    return {"correct": correct.get(m.key, [])}


@app.delete("/api/review/{key}")
def unsave(key: str, series: str = LOCAL):
    reviews, path = REVIEWS[check(series)], rev_path(series)
    with lock:
        reviews.pop(key, None); path.write_text(json.dumps(reviews, indent=1))
    return {"ok": True}


if __name__ == "__main__":
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")
