"""Generate images for prompts that have fewer than N, in the seeded random order the review app shows them.
--limit 25 covers the first 25 prompts of that order (a reproducible random sample). Safe to stop and rerun.

  python review_app/generate_all.py [--n 4] [--limit 25] [--seed 0] [--source local|openai] [--model gpt-image-2.6-flare] [--prompts data/prompts.csv] [--images data/images]
"""
import argparse, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import imagegen

ap = argparse.ArgumentParser()
ap.add_argument("--prompts", default=str(imagegen.ROOT / "data/prompts.csv")); ap.add_argument("--images", default=str(imagegen.ROOT / "data/images"))
ap.add_argument("--n", type=int, default=1, help="images wanted per prompt"); ap.add_argument("--limit", type=int, default=0, help="only the first this-many prompts of the sampling order")
ap.add_argument("--seed", type=int, default=imagegen.SAMPLE_SEED, help="sampling order; must match the review app")
ap.add_argument("--source", choices=["local", "openai"], default="local", help="local GPU box, or OpenAI (" + imagegen.OPENAI_MODEL + ")")
ap.add_argument("--model", default=imagegen.OPENAI_MODEL, help="OpenAI image model; its images go in a subfolder of that name")
ap.add_argument("--keys", nargs="*", help="only these prompt row numbers, e.g. 0513"); ap.add_argument("--workers", type=int, default=4, help="parallel requests (OpenAI only; the GPU box takes one at a time)")
args = ap.parse_args()
imagegen.load_env()
rows = [(r["key"], r["prompt"]) for r in imagegen.load_prompts(args.prompts, args.seed)]
if args.limit: rows = rows[:args.limit]
if args.keys: rows = [r for r in rows if r[0] in set(args.keys)]
sub = args.model if args.source == "openai" else ""
todo = [(k, p, args.n - len(list((Path(args.images) / k / sub).glob("*.png")))) for k, p in rows]
todo = [t for t in todo if t[2] > 0]
print(f"{len(todo)} of {len(rows)} sampled prompts need images", file=sys.stderr)
gen = (lambda p, d, n: imagegen.generate_openai(p, d, n=n, model=args.model)) if args.source == "openai" else imagegen.generate
def one(job):
    i, (k, p, need) = job; t = time.time()
    try: gen(p, Path(args.images) / k, n=need)
    except RuntimeError as e: print(f"[{i}/{len(todo)}] {k} FAILED: {e}", file=sys.stderr); return False
    print(f"[{i}/{len(todo)}] {k} {time.time() - t:.1f}s", file=sys.stderr); return True
if args.source == "local":  # one at a time, and stop at the first failure (the box is probably off)
    for job in enumerate(todo, 1):
        if not one(job): sys.exit(1)
else:
    with ThreadPoolExecutor(args.workers) as ex: ok = list(ex.map(one, enumerate(todo, 1)))
    if not all(ok): sys.exit(f"{ok.count(False)} prompts failed; rerun to retry them")
