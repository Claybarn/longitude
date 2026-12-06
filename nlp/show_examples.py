"""Print prompts with their coref clusters for eyeballing.

Usage: .venv/bin/python show_examples.py [fcoref|lingmess] [--n 10] [--seed 0] [--idx 3 17 ...]
"""
import argparse
import json
import random
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("model", nargs="?", default="fcoref")
ap.add_argument("--n", type=int, default=10)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--idx", type=int, nargs="*")
args = ap.parse_args()

rows = [json.loads(l) for l in open(Path(__file__).parent / "out" / args.model / "mentions.jsonl")]
if args.idx:
    pick = [rows[i] for i in args.idx]
else:
    random.seed(args.seed)
    pick = random.sample(rows, args.n)

for d in pick:
    print(f"\n=== #{d['idx']} " + "=" * 60)
    for i, s in enumerate(d["sents"]):
        print(f"  [{i}] {s}")
    print("  subjects:", ", ".join(f"[{s['sent']}] {s['phrase'][:40]!r}" + ("*" if s["cluster"] is not None else "")
                                    for s in d["subjects"]))
    for ci, c in enumerate(d["clusters"]):
        print(f"  C{ci}: " + " | ".join(f"[{m['sent']}]{'S:' if m['is_subj'] else ''}{m['text'][:50]!r}" for m in c))
    if d["unlinked_same_lemma"]:
        print("  same-lemma subjects NOT linked:", d["unlinked_same_lemma"][:4])
