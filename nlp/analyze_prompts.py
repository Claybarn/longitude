"""Dependency + coreference survey of the image-generator prompts.

For every prompt in data/prompts.csv:
  * spaCy (en_core_web_trf) -> sentences, dependency roles, noun chunks
  * fastcoref (FCoref or LingMessCoref) -> coreference clusters

Outputs (in nlp/out/):
  per_prompt.csv   one row per prompt: role counts + coref stats
  mentions.jsonl   one row per prompt: subjects, clusters, sentence indices
  summary.json     dataset-level aggregates
  *.png            distribution plots

Usage:  .venv/bin/python analyze_prompts.py [--model fcoref|lingmess] [--limit N]
"""
import argparse
import json
import logging
import warnings
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd
import spacy

warnings.filterwarnings("ignore")
logging.getLogger("fastcoref").setLevel(logging.WARNING)

HERE = Path(__file__).parent
DATA = HERE.parent / "data" / "prompts.csv"

SUBJ = {"nsubj", "nsubjpass"}
# Roles reported per prompt. spaCy's English models use ClearNLP labels.
ROLES = {
    "subj": {"nsubj", "nsubjpass"},
    "subj_passive": {"nsubjpass"},
    "expl": {"expl"},  # "There should be ..."
    "dobj": {"dobj"},
    "iobj": {"dative"},
    "pobj": {"pobj"},
    "attr": {"attr"},  # "The theme is summer fun"
    "amod": {"amod"},
    "compound": {"compound"},
    "nummod": {"nummod"},
    "poss": {"poss"},
    "acomp": {"acomp"},  # predicate adjective: "the text should be white"
    "advmod": {"advmod"},
    "prep": {"prep"},
    "conj": {"conj"},
    "relcl": {"relcl"},
    "appos": {"appos"},
}
PRONOUN_POS = {"PRON"}
NON_CONTENT = {"i", "me", "my", "mine", "myself", "we", "us", "our", "ours", "ourselves",
               "you", "your", "yours", "yourself"}


def head_info(span):
    """Syntactic head of a mention span."""
    root = span.root
    return root, root.lemma_.lower()


def analyze(doc, clusters_char, idx):
    sents = list(doc.sents)
    sent_of = {}
    for si, s in enumerate(sents):
        for t in s:
            sent_of[t.i] = si

    row = {"idx": idx, "n_chars": len(doc.text), "n_tokens": len(doc), "n_sents": len(sents)}
    dep_counts = Counter(t.dep_ for t in doc)
    for name, labels in ROLES.items():
        row[f"n_{name}"] = sum(dep_counts[l] for l in labels)
    row["n_noun_chunks"] = len(list(doc.noun_chunks))
    row["n_nouns"] = sum(t.pos_ in ("NOUN", "PROPN") for t in doc)
    row["n_adj"] = sum(t.pos_ == "ADJ" for t in doc)
    row["n_verbs"] = sum(t.pos_ == "VERB" for t in doc)
    row["n_ents"] = len(doc.ents)

    # Sentence types: imperative ("Generate an image ...") has no overt subject.
    n_imp = n_nosubj = 0
    for s in sents:
        root = s.root
        has_subj = any(c.dep_ in SUBJ or c.dep_ == "expl" for c in root.children)
        if not has_subj:
            n_nosubj += 1
            if root.tag_ == "VB":
                n_imp += 1
    row["n_sents_no_subj"] = n_nosubj
    row["n_sents_imperative"] = n_imp

    # Subject tokens -> their noun phrase
    subjects = []
    for t in doc:
        if t.dep_ in SUBJ:
            left = min(w.i for w in t.subtree)
            right = max(w.i for w in t.subtree) + 1
            subjects.append({
                "i": t.i, "text": t.text, "lemma": t.lemma_.lower(), "dep": t.dep_,
                "pos": t.pos_, "sent": sent_of[t.i], "phrase": doc[left:right].text,
                "verb": t.head.lemma_,
            })
    row["n_subj_pron"] = sum(s["pos"] in PRONOUN_POS for s in subjects)
    row["n_subj_nominal"] = sum(s["pos"] in ("NOUN", "PROPN") for s in subjects)
    row["n_distinct_subj_lemmas"] = len({s["lemma"] for s in subjects if s["pos"] in ("NOUN", "PROPN")})

    # Coref clusters mapped onto spaCy tokens
    tok2cluster = {}
    clusters = []
    for ci, cl in enumerate(clusters_char):
        ments = []
        for (a, b) in cl:
            span = doc.char_span(a, b, alignment_mode="expand")
            if span is None:
                continue
            root, lemma = head_info(span)
            ments.append({
                "text": span.text, "head": root.text, "head_lemma": lemma, "head_i": root.i,
                "head_pos": root.pos_, "head_dep": root.dep_, "sent": sent_of[root.i],
                "is_subj": root.dep_ in SUBJ,
            })
            tok2cluster[root.i] = ci
        if len(ments) >= 2:
            clusters.append(ments)

    row["n_clusters"] = len(clusters)
    row["n_mentions"] = sum(len(c) for c in clusters)
    cross = [c for c in clusters if len({m["sent"] for m in c}) >= 2]
    row["n_cross_sent_clusters"] = len(cross)
    row["max_cluster_sent_span"] = max(
        (max(m["sent"] for m in c) - min(m["sent"] for m in c) for c in clusters), default=0)
    row["n_clusters_with_subj"] = sum(any(m["is_subj"] for m in c) for c in clusters)
    row["n_cross_sent_clusters_with_subj"] = sum(any(m["is_subj"] for m in c) for c in cross)
    # clusters linking >=2 subject mentions in different sentences ("subject chains")
    row["n_subject_chains"] = sum(
        len({m["sent"] for m in c if m["is_subj"]}) >= 2 for c in clusters)
    # clusters with first-person heads are the prompt author, not image content
    first_person = {"i", "me", "my", "we", "us", "our", "mine", "myself"}
    row["n_clusters_first_person"] = sum(
        all(m["head_lemma"] in first_person or m["head"].lower() in first_person for m in c)
        for c in clusters)

    # Subject resolution
    for s in subjects:
        s["cluster"] = tok2cluster.get(s["i"])

    # ---- Abstract category counts (image content only) -------------------
    # Excluded everywhere: first/second person tokens (the prompt author and
    # the agent being instructed) and relative pronouns (they only repeat
    # their antecedent). Imperatives have no subject token, so the implied
    # "you" never enters the counts.
    def content(t):
        if t.lower_ in NON_CONTENT:
            return False
        if t.tag_ in ("WDT", "WP", "WP$", "WRB"):
            return False
        return True

    def n(labels, pred=lambda t: True):
        return sum(1 for t in doc if t.dep_ in labels and content(t) and pred(t))

    def entity_id(t):
        ci = tok2cluster.get(t.i)
        return ("c", ci) if ci is not None else ("t", t.i)

    c_subj = [t for t in doc if t.dep_ in SUBJ and content(t)]
    row["cat_subjects"] = len(c_subj)
    # coref-collapsed: "A couple ... They ..." counts once
    row["cat_subject_entities"] = len({entity_id(t) for t in c_subj})

    row["cat_obj_direct"] = n({"dobj"})
    row["cat_obj_indirect"] = n({"dative"})
    row["cat_obj_prep"] = n({"pobj"})
    row["cat_objects"] = row["cat_obj_direct"] + row["cat_obj_indirect"] + row["cat_obj_prep"]
    # predicate complements: "The theme is summer fun" / "The text should be white"
    row["cat_complements"] = n({"attr", "acomp", "oprd"})

    is_nom = lambda t: t.head.pos_ in ("NOUN", "PROPN", "PRON")
    row["cat_mod_adjectival"] = n({"amod"}) + n({"acomp"})
    row["cat_mod_noun"] = n({"compound", "nmod"}, is_nom)       # "coffee cup"
    row["cat_mod_numeric"] = n({"nummod"})                       # "three keychains"
    row["cat_mod_possessive"] = n({"poss"})                      # "the girl's head"
    row["cat_mod_prep_phrase"] = n({"prep"}, is_nom)             # "a dog in an airport"
    row["cat_mod_clausal"] = n({"relcl", "acl"})                 # "a dog walking ..."
    row["cat_mod_appositive"] = n({"appos"})
    row["cat_mod_adverbial"] = n({"advmod", "npadvmod"})         # "slightly darker"
    row["cat_modifiers_nominal"] = sum(row[k] for k in (
        "cat_mod_adjectival", "cat_mod_noun", "cat_mod_numeric", "cat_mod_possessive",
        "cat_mod_prep_phrase", "cat_mod_clausal", "cat_mod_appositive"))
    row["cat_modifiers"] = row["cat_modifiers_nominal"] + row["cat_mod_adverbial"]

    # Entities: noun phrases, with coreferent mentions collapsed to one.
    chunk_roots = [c.root for c in doc.noun_chunks if content(c.root)]
    # an unresolved third-person pronoun adds no entity of its own
    chunk_roots = [t for t in chunk_roots if t.pos_ != "PRON" or t.i in tok2cluster]
    row["cat_entity_mentions"] = len(chunk_roots)
    row["cat_entities"] = len({entity_id(t) for t in chunk_roots})
    ents = max(row["cat_entities"], 1)
    row["cat_modifiers_per_entity"] = round(row["cat_modifiers_nominal"] / ents, 2)
    row["n_subj_in_cluster"] = sum(s["cluster"] is not None for s in subjects)
    third_pron = [s for s in subjects if s["pos"] in PRONOUN_POS
                  and s["text"].lower() in {"it", "they", "he", "she", "this", "that", "these", "those"}]
    row["n_subj_3p_pron"] = len(third_pron)
    resolved = 0
    for s in third_pron:
        if s["cluster"] is None:
            continue
        cl = clusters_by_index(clusters_char, doc, s["cluster"])
        if any(m.root.pos_ in ("NOUN", "PROPN") for m in cl):
            resolved += 1
    row["n_subj_3p_pron_resolved"] = resolved

    # Recall proxy: nominal subjects in different sentences sharing a head lemma
    # ("The card ... The card ...") -- are they placed in the same cluster?
    by_lemma = defaultdict(list)
    for s in subjects:
        if s["pos"] in ("NOUN", "PROPN"):
            by_lemma[s["lemma"]].append(s)
    pairs = linked = 0
    unlinked_examples = []
    for lemma, ss in by_lemma.items():
        for a in range(len(ss)):
            for b in range(a + 1, len(ss)):
                if ss[a]["sent"] == ss[b]["sent"]:
                    continue
                pairs += 1
                if ss[a]["cluster"] is not None and ss[a]["cluster"] == ss[b]["cluster"]:
                    linked += 1
                else:
                    unlinked_examples.append((ss[a]["phrase"], ss[b]["phrase"]))
    row["n_same_lemma_subj_pairs"] = pairs
    row["n_same_lemma_subj_pairs_linked"] = linked

    detail = {
        "idx": idx, "text": doc.text,
        "sents": [s.text for s in sents],
        "subjects": subjects,
        "clusters": clusters,
        "unlinked_same_lemma": unlinked_examples,
    }
    return row, detail


def clusters_by_index(clusters_char, doc, ci):
    out = []
    for (a, b) in clusters_char[ci]:
        sp = doc.char_span(a, b, alignment_mode="expand")
        if sp is not None:
            out.append(sp)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["fcoref", "lingmess"], default="fcoref")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--spacy-model", default="en_core_web_trf")
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    out = HERE / "out" / args.model
    out.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(DATA)
    texts = [" ".join(str(t).split()) for t in df["Prompt Text"].dropna()]
    if args.limit:
        texts = texts[: args.limit]
    print(f"{len(texts)} prompts")

    nlp = spacy.load(args.spacy_model, disable=["lemmatizer"] if False else [])
    docs = list(nlp.pipe(texts, batch_size=16))
    print("spaCy done")

    from fastcoref import FCoref, LingMessCoref
    model = (FCoref if args.model == "fcoref" else LingMessCoref)(device=args.device)
    preds = model.predict(texts=texts, max_tokens_in_batch=5000)
    print("coref done")

    rows, details = [], []
    for i, (doc, p) in enumerate(zip(docs, preds)):
        row, detail = analyze(doc, p.get_clusters(as_strings=False), i)
        rows.append(row)
        details.append(detail)

    per = pd.DataFrame(rows)
    per.to_csv(out / "per_prompt.csv", index=False)
    with open(out / "mentions.jsonl", "w") as f:
        for d in details:
            f.write(json.dumps(d) + "\n")

    cat_cols = [c for c in per.columns if c.startswith("cat_")]
    cat = per[cat_cols].describe(percentiles=[.1, .25, .5, .75, .9]).T
    cat["sum"] = per[cat_cols].sum()
    cat["pct_nonzero"] = (per[cat_cols] > 0).mean() * 100
    cat.round(2).to_csv(out / "categories.csv")
    print(cat[["mean", "10%", "50%", "90%", "max", "pct_nonzero"]].round(2).to_string())
    for c in ("cat_subject_entities", "cat_objects", "cat_modifiers", "cat_entities"):
        bins = pd.cut(per[c], [-1, 0, 2, 5, 10, 20, 40, 80, 1000],
                      labels=["0", "1-2", "3-5", "6-10", "11-20", "21-40", "41-80", "81+"])
        print(c, bins.value_counts(sort=False).to_dict())

    count_cols = [c for c in per.columns if c.startswith("n_")]
    desc = per[count_cols].describe(percentiles=[.1, .25, .5, .75, .9]).T
    desc["sum"] = per[count_cols].sum()
    desc["pct_nonzero"] = (per[count_cols] > 0).mean() * 100
    desc.round(2).to_csv(out / "distribution.csv")

    tot = per.sum(numeric_only=True)
    summary = {
        "n_prompts": len(per),
        "total_sents": int(tot.n_sents),
        "pct_sents_imperative": round(100 * tot.n_sents_imperative / tot.n_sents, 1),
        "pct_sents_no_subj": round(100 * tot.n_sents_no_subj / tot.n_sents, 1),
        "total_subjects": int(tot.n_subj),
        "pct_subj_pronoun": round(100 * tot.n_subj_pron / tot.n_subj, 1),
        "pct_subj_in_coref_cluster": round(100 * tot.n_subj_in_cluster / tot.n_subj, 1),
        "pct_prompts_with_cluster": round(100 * (per.n_clusters > 0).mean(), 1),
        "pct_prompts_with_cross_sent_cluster": round(100 * (per.n_cross_sent_clusters > 0).mean(), 1),
        "pct_prompts_with_subject_chain": round(100 * (per.n_subject_chains > 0).mean(), 1),
        "total_clusters": int(tot.n_clusters),
        "total_cross_sent_clusters": int(tot.n_cross_sent_clusters),
        "total_first_person_clusters": int(tot.n_clusters_first_person),
        "subj_3p_pronouns": int(tot.n_subj_3p_pron),
        "subj_3p_pronouns_resolved_to_noun": int(tot.n_subj_3p_pron_resolved),
        "same_lemma_cross_sent_subj_pairs": int(tot.n_same_lemma_subj_pairs),
        "same_lemma_cross_sent_subj_pairs_linked": int(tot.n_same_lemma_subj_pairs_linked),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2))

    # Lexical tallies
    subj_lemmas = Counter(s["lemma"] for d in details for s in d["subjects"])
    cluster_heads = Counter()
    for d in details:
        for c in d["clusters"]:
            noms = [m["head_lemma"] for m in c if m["head_pos"] in ("NOUN", "PROPN")]
            cluster_heads[noms[0] if noms else c[0]["head_lemma"]] += 1
    amods = Counter(t.lemma_.lower() for doc in docs for t in doc if t.dep_ == "amod")
    dobjs = Counter(t.lemma_.lower() for doc in docs for t in doc if t.dep_ == "dobj")
    (out / "top_terms.json").write_text(json.dumps({
        "subjects": subj_lemmas.most_common(40),
        "cluster_heads": cluster_heads.most_common(40),
        "amod": amods.most_common(40),
        "dobj": dobjs.most_common(40),
    }, indent=1))

    pd.set_option("display.width", 200)
    print(json.dumps(summary, indent=2))
    print(desc[["mean", "50%", "90%", "max", "pct_nonzero"]].round(2).to_string())
    print("top subjects:", subj_lemmas.most_common(25))
    print("top cluster heads:", cluster_heads.most_common(25))
    print("top amod:", amods.most_common(25))


if __name__ == "__main__":
    main()
