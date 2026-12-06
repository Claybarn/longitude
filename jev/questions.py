"""Failure-mode questions put to Jev about each image prompt, grouped by the category a "yes" points to."""
QUESTIONS = {
    "challenging": {
        "c_two_actions": "Is there ambiguity in the description of a person’s limb based actions that allows for them to be doing two or more activities (specifically with their limbs)?",
        "c_unravel": "Would most people have to think to unravel the information in this prompt to determine what description belongs to what entity, essentially running a cognitive algorithm?",
        "c_side_unnamed": "Does the prompt say that a subject is on “one side” or on “the other side” without stating which side (left or right) that is?",
        "c_busy_scene": "Does the prompt describe a busy scene, with many distinct subjects or objects that each have their own details or placement?",
    },
    "aspirational": {
        "a_obscure_knowledge": "Would we need specialized or obscure knowledge in order to create the described image that most people would not possess?",
        "a_cordage": "Does the described image involve a complicated description of cordage?",
        "a_unknown_term": "Does the prompt use a technical term or foreign-language word that most people would not know, and that must be understood to create the described image?",
        "a_body_side": "Does this image description refer to a left or right part of a body? Do not consider scene placement directions (image left, to the right of, etc).",
    },
}

# Rule versions, kept so each reported result can be reproduced (python jev/classify.py --rule v1 ...).
# A question is "yes" at or above its cutoff. Any aspirational yes -> aspirational, else any challenging yes ->
# challenging, else standard. Questions listed under "all_of" only count as a yes when every one of them is yes.
#   v1  Locked 2026-12-05 after fitting on sampled prompts 1-25 (22 of 25), BEFORE prompts 26-50 were labelled.
#       Its predictions for 26-50 are frozen in data/jev_predictions_26-50.json: 19 of 25. This is the blind result.
#   v2  Adds a_unknown_term, written after seeing all 50 labels (the "grupettos" prompt, 1006). Not blind.
#   v3  Adds the pair c_side_unnamed + c_busy_scene (both must be yes), from the studio apartment (0934) and the
#       savanna image experiments in data/experiments.json. Not blind.
#   v4  Adds a_body_side, from the macaw (0208) and Claddagh ring (0567) image experiments: the image models pick the
#       wrong wing or hand at about chance. Not blind.
#   v5  Adds a_letter_instances, which is not a single Jev question but the result of jev/letter_instances.py (two Jev
#       questions, a Claude extraction and a letter count): a character the prompt wants changed at every occurrence
#       appears 3 or more times. From the cinnamon-roll logo (1003) image experiments. Not blind.
RULES = {
    "v1": {"cutoffs": {"c_two_actions": 0.5, "c_unravel": 0.5, "a_obscure_knowledge": 0.6, "a_cordage": 0.5}, "all_of": []},
    "v2": {"cutoffs": {"c_two_actions": 0.5, "c_unravel": 0.5, "a_obscure_knowledge": 0.6, "a_cordage": 0.5, "a_unknown_term": 0.75}, "all_of": []},
    "v3": {"cutoffs": {"c_two_actions": 0.5, "c_unravel": 0.5, "a_obscure_knowledge": 0.6, "a_cordage": 0.5, "a_unknown_term": 0.75, "c_side_unnamed": 0.5, "c_busy_scene": 0.5},
           "all_of": [["c_side_unnamed", "c_busy_scene"]]},
    "v4": {"cutoffs": {"c_two_actions": 0.5, "c_unravel": 0.5, "a_obscure_knowledge": 0.6, "a_cordage": 0.5, "a_unknown_term": 0.75, "c_side_unnamed": 0.5, "c_busy_scene": 0.5, "a_body_side": 0.5},
           "all_of": [["c_side_unnamed", "c_busy_scene"]]},
    "v5": {"cutoffs": {"c_two_actions": 0.5, "c_unravel": 0.5, "a_obscure_knowledge": 0.6, "a_cordage": 0.5, "a_unknown_term": 0.75, "c_side_unnamed": 0.5, "c_busy_scene": 0.5, "a_body_side": 0.5, "a_letter_instances": 0.5},
           "all_of": [["c_side_unnamed", "c_busy_scene"]]},
}
CURRENT = "v5"
THRESHOLDS = RULES[CURRENT]["cutoffs"]


# Signals computed by a script instead of asked as one question: name -> (category, results file with a "fires" flag per prompt)
DERIVED = {"a_letter_instances": ("aspirational", "data/letter_instances.json")}


def predict(yes: dict, rule: str = CURRENT, names=None) -> str:
    """Category from {question: bool}. names limits which questions take part (default: all in the rule)."""
    r = RULES[rule]; names = set(r["cutoffs"]) if names is None else set(names)
    paired = {n for g in r["all_of"] for n in g}
    for cat in ("aspirational", "challenging"):
        own = [n for n in list(QUESTIONS[cat]) + [d for d, (c, _) in DERIVED.items() if c == cat] if n in names]
        if any(yes.get(n) for n in own if n not in paired): return cat
        if any(all(yes.get(n) for n in g) for g in r["all_of"] if all(n in own for n in g)): return cat
    return "standard"

# Shelved (answers for the first 25 prompts are still in data/jev_answers.json):
#   c_suppress_assoc       "To create the described image, would we have to suppress common associations (e.g. children and Disney)?"
#                          missed the Coke prompt (0089) it was written for; no clear failure mode yet
#   a_suppress_foreground  "Would we have to suppress showing detail in the foreground of the described image because the layout would not allow for it?"
#                          never fired; the unravel question catches the tower prompt (0945) instead
#   a_implied_actor        "Does an action in the prompt imply the existence of something or someone that is not explicitly stated? For example, saying there is a snapping twig would require the existence of someone or something to do that snapping."
#                          written for the chocolate shop (0375, scored 0.59) but said yes to ten other prompts, seven of them Standard
#   c_two_actions also tried with "Answer no if one activity would involve hands and the other legs." appended:
#                          the three-women prompt (0954) fell from 0.73 to 0.52, level with a Standard prompt
#   c_two_actions earlier wording "...a person’s actions that allows for them to be doing two or more activities with their limbs?":
#                          0954 scored 0.75 but two Standard prompts reached 0.53-0.57 (it counted smiling and laughing as two activities)
