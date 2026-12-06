"""Generate images for the prompt variants in data/experiments.json (see server.py), n per model per variant.

  python review_app/generate_experiment.py [--n 4] [--models gpt-image-2.5-flare ...] [--local]
"""
import argparse, json, sys, time
from concurrent.futures import ThreadPoolExecutor
import imagegen

MODELS = ["gpt-image-2.5-flare", "gpt-image-2.5-sunburst", "gpt-image-2.6-flare", "gpt-image-2.6-sunburst"]
ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=4); ap.add_argument("--models", nargs="*", default=MODELS); ap.add_argument("--workers", type=int, default=6)
ap.add_argument("--file", default="data/experiments.json", help="list of {key, prompt}, or an object with such a list under \"items\"")
ap.add_argument("--local", action="store_true", help="also generate on the local GPU box")
args = ap.parse_args()
imagegen.load_env()
IMG = imagegen.ROOT / "data/images"
exps = json.loads((imagegen.ROOT / args.file).read_text())
if isinstance(exps, dict): exps = exps["items"]
jobs = [(e, m, args.n - len(list((IMG / e["key"] / m).glob("*.png")))) for e in exps for m in args.models]
jobs = [j for j in jobs if j[2] > 0]


def one(job):
    e, m, need = job; t = time.time()
    try: imagegen.generate_openai(e["prompt"], IMG / e["key"], n=need, model=m)
    except RuntimeError as err: print(e["key"], m, "FAILED:", err, file=sys.stderr); return False
    print(e["key"], m, f"{time.time() - t:.0f}s", file=sys.stderr); return True


print(f"{len(jobs)} variant/model pairs need images", file=sys.stderr)
with ThreadPoolExecutor(args.workers) as ex: ok = list(ex.map(one, jobs))
if args.local:
    for e in exps:
        need = args.n - len(list((IMG / e["key"]).glob("*.png")))
        if need > 0: imagegen.generate(e["prompt"], IMG / e["key"], n=need); print(e["key"], "local", file=sys.stderr)
if not all(ok): sys.exit(f"{ok.count(False)} failed; rerun to retry them")
