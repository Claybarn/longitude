"""Ask Jev one yes/no question about some prompts and print the answer with its probability.

  python jev/ask.py "Is there ambiguity ...?" 954 99 564      (prompt row numbers as the review app shows them)
"""
import csv, json, sys
import jevclient

question, keys = sys.argv[1], [int(k) for k in sys.argv[2:]]
with open(jevclient.ROOT / "data/prompts.csv", newline="", encoding="utf-8-sig") as f:
    prompts = {i: r["Prompt Text"].strip() for i, r in enumerate(csv.DictReader(f), 1)}
for k in keys:
    res = jevclient.ask(prompts[k], {"q": {"type": "noul", "instructions": question}})
    print(f"{k:04d}", json.dumps(res), flush=True)
