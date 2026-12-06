"""Ground-truth category of a labelled prompt, derived from how many of its images were marked correct.

The category comes from the correct-image count over the four OpenAI models (the local model is left out), not from
the category picked while labelling: Aspirational at ASP or fewer of 16, Standard at STD or more, Challenging between.
On the 50 comparison prompts the two agree everywhere; deriving it keeps every series consistent.

  truth.reviews(path)  the reviews file with "category" replaced by the derived one (the picked one kept as "picked")
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ASP, STD, PER = 6, 12, 16  # cuts for a prompt with PER images; scaled if a prompt has a different number


def count(key, marks): return sum(f.startswith("gpt-image") for f in marks.get(key, []))


def category(correct, total=PER):
    c = correct * PER / total if total else 0
    return "aspirational" if c <= ASP else "standard" if c >= STD else "challenging"


def reviews(path, marks=None):
    marks = json.loads((ROOT / "data/correct.json").read_text()) if marks is None else marks
    out = {}
    for k, v in json.loads(Path(path).read_text()).items():
        total = sum(m["total"] for g, m in (v.get("correct") or {}).items() if g.startswith("gpt-image"))
        out[k] = v | ({"picked": v.get("category"), "category": category(count(k, marks), total)} if total and v.get("category") else {})
    return out
