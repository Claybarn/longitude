# Image-prompt difficulty: classifying and hardening

**Start here**

- **Questions given to Jev for the final classifier (v5), with cutoffs and the rule:** [listed below](#final-classifier-v5-questions)
- **The final classifier's predictions for all 1,025 prompts:** [data/predictions/jev_v5.csv](data/predictions/jev_v5.csv)

Classifies 1,025 image-generation prompts as **Standard**, **Challenging** or **Aspirational** by how often image
models fulfil them, and rewrites easy prompts to make them harder.

- **Ground truth** comes from images: 16 per prompt (four OpenAI image models × 4), each marked correct or not.
- **Classifier**: the TypeSafe Jev model answers yes/no questions about the prompt text; a logical rule maps the
  answers to a category.
- **Hardening**: Claude rewrites a Standard prompt to contain one chosen failure mode.

Numbers and method are summarised in [REPORT.md](REPORT.md).

## Final classifier (v5) questions

Jev is asked each question about the prompt text and returns the probability of "yes". A question counts as yes at
or above its cutoff. **Rule:** any Aspirational yes gives Aspirational; otherwise any Challenging yes gives
Challenging; otherwise Standard.

| # | A yes points to | Cutoff | Question given to Jev |
|---|---|---|---|
| 1 | Challenging | 0.5 | Is there ambiguity in the description of a person’s limb based actions that allows for them to be doing two or more activities (specifically with their limbs)? |
| 2 | Challenging | 0.5 | Would most people have to think to unravel the information in this prompt to determine what description belongs to what entity, essentially running a cognitive algorithm? |
| 3a | Challenging, only together with 3b | 0.5 | Does the prompt say that a subject is on “one side” or on “the other side” without stating which side (left or right) that is? |
| 3b | Challenging, only together with 3a | 0.5 | Does the prompt describe a busy scene, with many distinct subjects or objects that each have their own details or placement? |
| 4 | Aspirational | 0.6 | Would we need specialized or obscure knowledge in order to create the described image that most people would not possess? |
| 5 | Aspirational | 0.5 | Does the described image involve a complicated description of cordage? |
| 6 | Aspirational | 0.75 | Does the prompt use a technical term or foreign-language word that most people would not know, and that must be understood to create the described image? |
| 7 | Aspirational | 0.5 | Does this image description refer to a left or right part of a body? Do not consider scene placement directions (image left, to the right of, etc). |

**Letter-instance signal (Aspirational).** A short pipeline; each step runs only if the one before says yes.

| Step | Done by | What it does |
|---|---|---|
| 1 | Jev, cutoff 0.5 | Does this image description call for text (words or letters) to appear in the image? |
| 2 | Jev, cutoff 0.5 | Does this image description call for particular characters (letters) of the text to be modified, styled or replaced differently from the rest of the text? |
| 3 | Claude Opus 5.5 | Extracts the text to be rendered and each singled-out character, marking whether the prompt means every occurrence or specific ones |
| 4 | Script | Counts each "every occurrence" character in the text, ignoring case; the signal fires if the highest count is 3 or more |

Source: [jev/questions.py](jev/questions.py) (all versions, `RULES["v5"]`) and
[jev/letter_instances.py](jev/letter_instances.py).

## Where things are

### Prompts

| What | File |
|---|---|
| The 1,025 source prompts (one per row; row number = prompt id, starting at 1) | [data/prompts.csv](data/prompts.csv) |
| Experiment prompts: edited variants used for root-cause tests (macaw, studio apartment, savanna, logo, rings, tower, "every instance") | [data/experiments.json](data/experiments.json) |
| Hardened prompts: every rewritten prompt that images were generated for, all three rounds, with the failure mode, instruction and what was inserted | [data/hardened_series.json](data/hardened_series.json) |
| Mode-check prompts: the 14 unlabelled prompts picked to test each failure mode | [data/mode_check.json](data/mode_check.json) |

### Classifier predictions, by version

One file per rule version, covering all 1,025 prompts. Columns: prompt id, predicted category, ground-truth category
where one exists, the failure modes that fired, Jev's probability for each question, and the prompt text.

| Version | What it adds | Predictions | Status |
|---|---|---|---|
| v1 | Two limb actions, unravel, obscure knowledge, cordage | [data/predictions/jev_v1.csv](data/predictions/jev_v1.csv) | **Locked** before prompts 26–50 were labelled |
| v2 | + unknown term | [data/predictions/jev_v2.csv](data/predictions/jev_v2.csv) | Fitted |
| v3 | + unnamed sides in a busy scene | [data/predictions/jev_v3.csv](data/predictions/jev_v3.csv) | Fitted |
| v4 | + left or right part of a body | [data/predictions/jev_v4.csv](data/predictions/jev_v4.csv) | Fitted |
| v5 | + every occurrence of a letter | [data/predictions/jev_v5.csv](data/predictions/jev_v5.csv) | Fitted; **final** |

| What | File |
|---|---|
| The frozen blind predictions of v1 for prompts 26–50, saved before they were labelled | [data/jev_predictions_26-50.json](data/jev_predictions_26-50.json) |
| Question wording, cutoffs and rule for every version, plus shelved questions | [jev/questions.py](jev/questions.py) |
| Jev's raw probabilities for every question and prompt | [data/jev_answers.json](data/jev_answers.json) |
| Letter-instance pipeline results (Jev gates, Claude extraction, counts) | [data/letter_instances.json](data/letter_instances.json) |

### Ground truth

| What | File |
|---|---|
| Which images were marked correct, per prompt | [data/correct.json](data/correct.json) |
| The 50 randomly sampled prompts: category, notes, per-model counts | [data/reviews.comparison.json](data/reviews.comparison.json) |
| The 14 mode-check prompts | [data/reviews.modecheck.json](data/reviews.modecheck.json) |
| The hardened prompts | [data/reviews.hardened.json](data/reviews.hardened.json) |
| The experiment variants (notes; judged by image marks) | [data/reviews.experiments.json](data/reviews.experiments.json) |
| How a category is derived from the correct-image count (≤ 6 of 16 Aspirational, ≥ 12 Standard) | [review_app/truth.py](review_app/truth.py) |

The generated images themselves are not in the repository (`data/images/` is ignored).

### Other results

| What | File |
|---|---|
| Hardening rewrites as produced, with the Jev check: round 1 | [data/hardened.json](data/hardened.json) (first draft of the instructions: [data/hardened.v1.json](data/hardened.v1.json)) |
| Hardening rewrites, rounds 2 and 3 | `data/hardened_r2_*.json`, `data/hardened_r3_*.json` |
| Claude models answering the Jev questions | [data/claude_answers.json](data/claude_answers.json) |
| Claude models classifying directly | [data/claude_predictions.json](data/claude_predictions.json) |
| Logistic regression predictions for prompts 26–50 | [data/jev_regression.json](data/jev_regression.json) |
| Trial questions that were tested but not adopted | `data/jev_trial_*.json` |
| Plots | [data/correct_by_category.png](data/correct_by_category.png), [data/entities_modifiers.png](data/entities_modifiers.png) |

## Code

| Folder | Contents |
|---|---|
| [jev/](jev/) | Classifier: questions and rules, Jev client, scoring, tabulation, letter-instance pipeline, regression, hardening |
| [review_app/](review_app/) | Labelling app, image generation, ground-truth derivation, plots |
| [claude_eval/](claude_eval/) | Claude models as an alternative to Jev |
| [imagegen/](imagegen/) | Local image-generation server (not used in reported numbers) |
| [nlp/](nlp/) | Text statistics of the prompts |

## Reproducing

API keys are read from files in the repository root that are not committed: `typesafe` (Jev), `anthropic_key`
(Claude), `openai_key` (image generation).

| What | Command |
|---|---|
| Scores, confusion matrices, category thresholds | `python3 jev/report.py` |
| Score one rule version on part of the sample | `python3 jev/classify.py --rule v1 --sample 26-50` |
| Rebuild a version's prediction file | `python3 jev/tabulate.py --rule v5` |
| Ask Jev every question for every prompt | `python3 jev/run_questions.py --limit 1025` |
| Letter-instance pipeline | `cd jev && uv run --with anthropic letter_instances.py --limit 1025` |
| Rewrite Standard prompts with a failure mode | `cd jev && uv run --with anthropic harden.py` |
| Logistic regression comparison | `uv run --with scikit-learn --with scipy jev/regress.py` |
| Claude comparison tables | `uv run --with anthropic claude_eval/answer_questions.py --report` |
| Labelling app | `uv run --with fastapi --with uvicorn review_app/server.py --port 8770` |
