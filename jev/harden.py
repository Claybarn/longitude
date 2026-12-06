"""Raise the difficulty of Standard prompts by writing one failure mode into each.

  uv run --with anthropic jev/harden.py [--pool labelled|predicted] [--limit N] [--seed 0] [--modes unravel body_side ...] [--redo] [--no-check]

For each Standard prompt a failure mode is drawn at random (seeded), and Claude rewrites the prompt following that
mode's instruction. Unless --no-check, the rewritten prompt is then put through the current Jev rule to see whether
the intended signal fires and which category the rule now predicts.

  --pool labelled   prompts labelled Standard in the comparison series (default; their images confirm they are easy)
  --pool predicted  prompts the current rule predicts Standard (data/predictions/jev_<rule>.csv), unlabelled ones only

Results: data/hardened.json, one entry per prompt, keyed by row number. Reruns keep finished entries.
"""
import argparse, csv, json, os, random, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import anthropic, jevclient, questions

ROOT = jevclient.ROOT
MODEL = "claude-opus-5-5"
# failure mode -> (instruction given to Claude, the rule signals that should all fire afterwards, category the rule should give)
MODES = {
    "unravel": ("Select an object in the sentence, and create multiple of them that systematically vary with 2 attributes. This could be 12 total, 3 sets of 4 with attribute x, and 4 sets of 3 with attribute y. Choose attributes that change the form or state of the object, not only its colour. Describe them in plain fluent running prose that gives the total and the values of each attribute, and leave the reader to work out the combinations: do not mention a grid, rows or columns, do not say how they are arranged, do not list the combinations, and do not say that every combination appears or that each appears once.",
                ["c_unravel"], "challenging"),
    "body_side": ("Select a living object in the image description, and place an attribute on a sided body part (their right or left). Describe their pose so that both the left and the right of that body part are visible in the image, and choose the side that would be farther from the viewer or less natural for the pose. Keep the text natural and fluent.",
                  ["a_body_side"], "aspirational"),
    "cordage": ("Insert a complicated arrangement of cordage (string, rope, laces, etc) into the image description, such as a specific knot, lacing pattern, wrap or weave, saying where the strands go. Keep the text natural and fluent.",
                ["a_cordage"], "aspirational"),
    "obscure_knowledge": ("Add a feature to the image description that would require obscure or otherwise atypical knowledge to faithfully represent in the image but do not provide explaining information to the text. Make sure the modification keeps the text as natural and fluent as possible.",
                          ["a_obscure_knowledge"], "aspirational"),
    "unknown_term": ("Add a concrete, visible feature to the image description, naming it with a single word from another language that most people would not know. Do not translate or explain the word. Keep the meaning coherent and text as fluent and natural as otherwise possible.",
                     ["a_unknown_term"], "aspirational"),
    "unnamed_sides": ("Add 2 objects to the described image, making their positions on opposite sides of the image but do not specify which side each has to be on. Also make the scene more complex: add several other elements, each with its own details and its own stated position (some to the left or right of something, some in front of or behind something), so that the two objects sit in a busy scene with other positional anchors. Keep the description as natural and fluent as possible.",
                      ["c_side_unnamed", "c_busy_scene"], "challenging"),
}
SYSTEM = ("You will be given a prompt written for a text-to-image model, and one instruction for modifying it. Rewrite the prompt so that it follows the instruction. "
          "Make only that modification: keep every other requirement, detail and quoted text of the original, and keep its voice and level of polish (do not tidy up its spelling or grammar). "
          "Do not mention that the prompt was modified. Return the full rewritten prompt, and one sentence saying what you added.")
SYSVER = 1  # bump when SYSTEM changes; a changed instruction redoes only that mode's prompts
NEEDS = {"unnamed_sides": ("c_busy_scene", 0.5)}  # mode -> (Jev signal, cutoff) the ORIGINAL prompt must meet for the mode to be drawn
SCHEMA = {"type": "object", "additionalProperties": False, "required": ["prompt", "change"], "properties": {"prompt": {"type": "string"}, "change": {"type": "string"}}}
UNCHANGED = {"obscure_knowledge"}  # instructions unchanged since entries were written without one recorded
ap = argparse.ArgumentParser()
ap.add_argument("--pool", default="labelled", choices=["labelled", "predicted"]); ap.add_argument("--limit", type=int); ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--modes", nargs="*", default=list(MODES), choices=list(MODES)); ap.add_argument("--redo", action="store_true"); ap.add_argument("--no-check", action="store_true")
ap.add_argument("--keys", nargs="*", help="only these row numbers, whatever their label (use with a single --modes to try one mode on chosen prompts)")
ap.add_argument("--workers", type=int, default=4); ap.add_argument("--out", default=str(ROOT / "data/hardened.json"))
args = ap.parse_args()
with open(ROOT / "data/prompts.csv", newline="", encoding="utf-8-sig") as f: prompts = {f"{i:04d}": r["Prompt Text"].strip() for i, r in enumerate(csv.DictReader(f), 1)}
import sys; sys.path.insert(0, str(ROOT / "review_app")); import truth
if args.pool == "labelled": pool = sorted(k for k, v in truth.reviews(ROOT / "data/reviews.comparison.json").items() if v.get("category") == "standard")
else:
    with open(ROOT / f"data/predictions/jev_{questions.CURRENT}.csv", newline="", encoding="utf-8") as f: pool = sorted(f"{int(r['idx']):04d}" for r in csv.DictReader(f) if r["predicted"] == "standard" and not r["label"])
if args.keys: pool = list(args.keys)
rng = random.Random(args.seed); rng.shuffle(pool)
base = json.loads((ROOT / "data/jev_answers.json").read_text())
allowed = lambda k, m: m not in NEEDS or base.get(k, {}).get(NEEDS[m][0], {}).get("p", 0) >= NEEDS[m][1]
plan = {}
for k in pool[:args.limit]:  # one mode per prompt, fixed by the seed; a mode the prompt does not qualify for is redrawn from the others
    m = rng.choice(args.modes)
    plan[k] = m if allowed(k, m) else random.Random(f"{args.seed}:{k}").choice([x for x in args.modes if x != m and allowed(k, x)])
out = Path(args.out); done = {} if args.redo or not out.exists() else json.loads(out.read_text())
client = anthropic.Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY") or (ROOT / "anthropic_key").read_text().strip(), max_retries=5)
CUT = questions.RULES[questions.CURRENT]["cutoffs"]
ASK = {n: {"type": "noul", "instructions": q} for g in questions.QUESTIONS.values() for n, q in g.items() if n in CUT}


def one(item):
    key, mode = item; row = done.get(key)
    if not (row and row["mode"] == mode and row["original"] == prompts[key] and row.get("sysver") == SYSVER and row.get("instruction", MODES[mode][0] if mode in UNCHANGED else None) == MODES[mode][0]):
        res = client.messages.create(model=MODEL, max_tokens=16000, system=SYSTEM, output_config={"effort": "medium", "format": {"type": "json_schema", "schema": SCHEMA}},
                                     messages=[{"role": "user", "content": f"<instruction>\n{MODES[mode][0]}\n</instruction>\n\n<prompt>\n{prompts[key]}\n</prompt>"}])
        row = {"mode": mode, "instruction": MODES[mode][0], "original": prompts[key], "model": MODEL, "seed": args.seed, "pool": args.pool, "sysver": SYSVER}
        if res.stop_reason != "end_turn": return key, row | {"error": res.stop_reason}
        row |= json.loads(next(b.text for b in res.content if b.type == "text"))
    if not args.no_check and "prompt" in row and "p" not in row:
        a = jevclient.ask(row["prompt"], ASK)["answers"]; row["p"] = {n: a[n]["noul"] for n in ASK}
        yes = {n: row["p"].get(n, 0) >= c for n, c in CUT.items()}  # derived signals (letter instances) are not rerun: counted as no
        row |= {"rule": questions.CURRENT, "predicted": questions.predict(yes), "fired": all(yes[s] for s in MODES[mode][1])}
    return key, row


with ThreadPoolExecutor(args.workers) as ex:
    for k, row in ex.map(one, plan.items()): done[k] = row
out.write_text(json.dumps(done, indent=1, ensure_ascii=False))
rows = [(k, done[k]) for k in plan]
print(f"{len(rows)} prompts rewritten ({args.pool} Standard, seed {args.seed}) -> {out}")
if not args.no_check:
    print(f"\n{'mode':20}{'n':>3}{'signal fired':>14}{'category as intended':>22}{'no longer Standard':>20}")
    for m in args.modes:
        r = [v for _, v in rows if v["mode"] == m and "predicted" in v]
        if r: print(f"{m:20}{len(r):>3}{sum(v['fired'] for v in r):>14}{sum(v['predicted'] == MODES[m][2] for v in r):>22}{sum(v['predicted'] != 'standard' for v in r):>20}")
    r = [v for _, v in rows if "predicted" in v]
    print(f"{'all':20}{len(r):>3}{sum(v['fired'] for v in r):>14}{sum(v['predicted'] == MODES[v['mode']][2] for v in r):>22}{sum(v['predicted'] != 'standard' for v in r):>20}")
    for k, v in rows:
        if "predicted" in v: print(f"  {k} {v['mode']:18} -> {v['predicted']:13}{'' if v['fired'] else '(signal did not fire) '}" + " ".join(f"{s}={v['p'][s]:.2f}" for s in MODES[v['mode']][1]) + f" | {v['change'][:150]}")
