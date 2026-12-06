# Predicting and raising the difficulty of image-generation prompts

Working report, 6 December 2026. All numbers can be regenerated with the commands in the last section.

## Summary

- **Goal.** Sort 1,025 image-generation prompts into Standard, Challenging and Aspirational by how often current image models fulfil them, and find a way to make easy prompts harder on purpose.
- **Ground truth.** 64 prompts were labelled by hand from 16 images each (four OpenAI image models, four images per model). The three categories correspond to a consistent threshold on the share of correct images.
- **Classifier.** The TypeSafe Jev model answers a small set of yes/no "failure mode" questions about the prompt text; a logical rule maps the answers to a category.
- **Performance.** The first, locked rule scored **19/25 (76%)** on prompts it had never seen. The final rule scores **46/50 (92%)** on the prompts it was tuned on. These are the lower and upper bounds.
- **Generalisation.** Of 14 unlabelled prompts the final rule flagged, 11 (79%) were harder than Standard when generated and labelled.
- **Root causes.** Controlled prompt edits identified what actually causes the failures in five prompts (table in section 5).
- **Raising difficulty.** An LLM rewrite that inserts a chosen failure mode into a Standard prompt works reliably for cordage and body side, partly for the others.

## 1. Data and labelling

| | |
|---|---|
| Prompts | `data/prompts.csv`, 1,025 rows |
| Sampling | Seeded random order (seed 0); prompts 1–25 and 26–50 of that order were labelled in two rounds |
| Image models | `gpt-image-2.5-flare`, `gpt-image-2.5-sunburst`, `gpt-image-2.6-flare`, `gpt-image-2.6-sunburst`; 4 images each at 1024×1024. A local Z-Image-Turbo model was also run but is left out of all numbers here |
| Labelling | Review app (`review_app/`): one category per prompt, each image marked correct or not, free-text note |
| Labelled sets | 50 random prompts ("comparison"); 14 prompts chosen by the classifier ("mode check"); 61 rewritten prompts ("hardened"); 42 experiment variants |

Category definitions used while labelling:

- **Standard:** most models can successfully fulfil the prompt.
- **Challenging:** models sometimes fail to fulfil the prompt.
- **Aspirational:** models almost always fail to fulfil the prompt.

## 2. Categories as a threshold on correct images

Across the 50 random prompts, 555 of 800 images were correct (69.4%). Per prompt, out of 16:

| Category | Correct of 16 | Share | Observed |
|---|---|---|---|
| Standard | 12 or more | ≥ 75% | 13–16 (31 prompts, mean 99%) |
| Challenging | 7–11 | 44–69% | 7–9 (5 prompts, mean 50%) |
| Aspirational | 6 or fewer | ≤ 38% | 0–6 (14 prompts, mean 12%) |

- These cuts reproduce all 50 labels.
- No prompt scored 10–12, so the Standard cut could sit anywhere from 10 to 13.
- On the 14 mode-check prompts, which played no part in choosing the cuts, they match 13 of the categories picked while labelling (the exception was picked as Challenging at 6/16). All reported categories are derived from the counts (`review_app/truth.py`).
- The distribution is strongly bimodal: most prompts are at 16 or near 0.

![Correct images per prompt by category](data/correct_by_category.png)

Simple text statistics do not separate the categories: counts of entities and modifiers from an NLP survey overlap across all three.

![Entities and modifiers by category](data/entities_modifiers.png)

## 3. The classifier

Jev (`jev-1.14.0`) is asked each question about the prompt text and returns the probability of "yes". A question counts as yes at or above its cutoff. **Rule:** any Aspirational yes gives Aspirational; otherwise any Challenging yes gives Challenging; otherwise Standard.

| Signal | Category | Cutoff | Question | Added in |
|---|---|---|---|---|
| Two limb actions | Challenging | 0.5 | Is there ambiguity in the description of a person's limb based actions that allows for them to be doing two or more activities (specifically with their limbs)? | v1 |
| Unravel | Challenging | 0.5 | Would most people have to think to unravel the information in this prompt to determine what description belongs to what entity, essentially running a cognitive algorithm? | v1 |
| Unnamed sides **and** busy scene | Challenging | 0.5 each | Does the prompt say that a subject is on "one side" or on "the other side" without stating which side (left or right) that is? / Does the prompt describe a busy scene, with many distinct subjects or objects that each have their own details or placement? | v3 |
| Obscure knowledge | Aspirational | 0.6 | Would we need specialized or obscure knowledge in order to create the described image that most people would not possess? | v1 |
| Cordage | Aspirational | 0.5 | Does the described image involve a complicated description of cordage? | v1 |
| Unknown term | Aspirational | 0.75 | Does the prompt use a technical term or foreign-language word that most people would not know, and that must be understood to create the described image? | v2 |
| Body side | Aspirational | 0.5 | Does this image description refer to a left or right part of a body? Do not consider scene placement directions (image left, to the right of, etc). | v4 |
| Letter instances | Aspirational | count ≥ 3 | Pipeline: Jev asks whether text is called for and whether particular characters are singled out; Claude extracts the text and those characters; a script counts occurrences | v5 |

**Versions.** v1 was locked on 5 December before prompts 26–50 were labelled; its predictions are frozen in `data/jev_predictions_26-50.json`. v2–v5 each added one signal after those labels were seen. No version has been overwritten (`jev/questions.py`).

## 4. Classifier results

### Locked rule (v1), blind, prompts 26–50

Accuracy **19/25 = 76%** (95% interval 57–89%).

| Label ↓ / Predicted → | Standard | Challenging | Aspirational | Recall |
|---|---|---|---|---|
| Standard | 17 | 0 | 0 | 100% |
| Challenging | 1 | 1 | 0 | 50% |
| Aspirational | 4 | 1 | 1 | 17% |
| **Precision** | 77% | 50% | 100% | |

"Harder than Standard" as one class: precision 3/3, recall 3/8. The blind rule raised no false alarms but missed most hard prompts.

### Final rule (v5), fitted, all 50

Accuracy **46/50 = 92%** (95% interval 81–97%).

| Label ↓ / Predicted → | Standard | Challenging | Aspirational | Recall |
|---|---|---|---|---|
| Standard | 31 | 0 | 0 | 100% |
| Challenging | 1 | 4 | 0 | 80% |
| Aspirational | 2 | 1 | 11 | 79% |
| **Precision** | 91% | 80% | 100% | |

"Harder than Standard" as one class: precision 16/16, recall 16/19.

The four remaining misses: Coke scrapbook (Challenging, predicted Standard), Little Havana and chocolate shop (Aspirational, predicted Standard), stone tower (Aspirational, predicted Challenging). The first three were judged inconsequential.

### Progression and bounds

| Rule | Correct of 50 | Status |
|---|---|---|
| v1 | 40 (21 fitted on 1–25, **19 blind on 26–50**) | Locked |
| v2 + unknown term | 41 | Fitted |
| v3 + unnamed sides in a busy scene | 42 | Fitted |
| v4 + body side | 45 | Fitted |
| v5 + letter instances | **46** | Fitted |

- **Lower bound, 76%:** v1 on 25 unseen prompts.
- **Upper bound, 92%:** v5 on the 50 prompts it was tuned on.
- Because the threshold in section 2 reproduces all 50 labels, scores against the labels and against the threshold-defined categories are identical.
- One label was revised after the fact: the sneakers comic (0099) was regraded from Standard to Aspirational once "left shoe" was read from the wearer's perspective. This moved v5 from 45 to 46 and v1's fitted half from 22 to 21; the blind score did not change.

### Alternatives tried

| Approach | Result on the 50 | Note |
|---|---|---|
| Claude models answering the same questions (Haiku, Sonnet, Opus 5.5 and Fable 5.2, three effort levels) | 25–36 | Five questions only; Jev with the same questions scores 41. Haiku lowest, Fable 5.2 highest; effort level mattered little above Haiku |
| Claude models classifying the category directly | 14–22 | Zero-shot; the models over-predict difficulty |
| Logistic regression on Jev's probabilities, fitted on 1–25, tested on 26–50 | 9–14 of 25 | Mean error in correct-image share 0.26–0.41, against 0.23 for rule v1; pairwise interactions did not help |

## 5. Root causes from controlled edits

Each row changes one thing in a prompt and regenerates 16 images. Counts are correct images of 16.

| Prompt | Original | Change | Result | Root cause |
|---|---|---|---|---|
| Macaw, singed left wing | 5 | Fire moved to the same side | 3 | Fire position is irrelevant |
| | | Right wing singed instead | 13, 13 | Models default to singeing the right wing |
| | | Right wing given white paint / stated unharmed | 9 / 2 | A competing attribute helps; denial does not |
| Studio apartment | 9 | Sides named left and right | 13, 12 | Unnamed "one side / other side" causes same-side errors |
| Savanna (written for the test) | n/a | Simple and moderate scenes, sides unnamed | 16, 16 | No problem until the scene is busy |
| | | Complex scene, sides unnamed / named | 9 / 16 | Unnamed sides fail only in a busy scene |
| | | Complex: no stream / no other anchors / sides reversed | 11 / 13 / 11 | Same-side errors persist; separators are a second weak spot |
| Cinnamon-roll logo | 6 | One / two / four o's | 11 / 12 / 0 | "Every o" fails from three occurrences |
| | | Each o named | 16 | Naming the occurrences fixes it |
| | | Every orange in a fruit row; every "fresh" in a text (8 variants) | 16 each | The failure is specific to letters |
| Claddagh rings | 2 | One hand only | 7, 8 | Wrong left or right hand at about chance |
| | | Hand not specified | 11 | Left/right is the main cause; wrong finger is secondary |
| Stone tower | 0 | No facing direction / outward viewpoint | 1 / 2 | Not the main cause |
| | | Staircase only | 1 | The staircase through the floor fails on its own |

## 6. Finding the failure modes in the rest of the dataset

v5 applied to all 1,025 prompts: **768 Standard (74.9%), 133 Challenging (13.0%), 124 Aspirational (12.1%)**.

Two unlabelled prompts per failure mode were then generated and labelled blind ("mode check").

| Failure mode | Flagged in 1,025 | Sampled prompts harder than Standard | Failed for the flagged reason |
|---|---|---|---|
| Details must be unravelled | 95 | 2 of 2 | 2 |
| Two limb actions | 77 | 0 of 2 | 0 |
| Obscure knowledge | 52 | 1 of 2 | 0 (failed on step consistency) |
| Left or right body part | 44 | 2 of 2 | 2 |
| Unknown term | 42 | 2 of 2 | 1 partly; the other failed on layout arithmetic |
| Unnamed sides in a busy scene | 22 | 2 of 2 | 1 partly; the other failed on gender mix |
| Complicated cordage | 5 | 2 of 2 | 2 |
| Every occurrence of a letter | 1 | none to sample | n/a |

- 11 of 14 flagged prompts were harder than Standard (79%); 5 of 14 received the exact category.
- Their images were correct 34% of the time, against 69% for the random 50.
- Unravel, body side and cordage found new examples that failed for the stated reason.
- Two limb actions found nothing: both prompts sat at the cutoff (0.50, 0.55) and scored 16/16.
- Not measured: how many hard prompts sit among the 768 predicted Standard.

## 7. Raising difficulty on purpose

**Method (`jev/harden.py`).** Take a prompt labelled Standard, draw one failure mode at random, and have Claude Opus 5.5 rewrite the prompt following that mode's instruction while changing nothing else. Generate 16 images and label blind.

Final instruction for each mode:

| Mode | Instruction |
|---|---|
| Unravel | Select an object in the sentence, and create multiple of them that systematically vary with 2 attributes. This could be 12 total, 3 sets of 4 with attribute x, and 4 sets of 3 with attribute y. Choose attributes that change the form or state of the object, not only its colour. Describe them in plain fluent running prose that gives the total and the values of each attribute, and leave the reader to work out the combinations: do not mention a grid, rows or columns, do not say how they are arranged, do not list the combinations, and do not say that every combination appears or that each appears once. |
| Body side | Select a living object in the image description, and place an attribute on a sided body part (their right or left). Describe their pose so that both the left and the right of that body part are visible in the image, and choose the side that would be farther from the viewer or less natural for the pose. Keep the text natural and fluent. |
| Cordage | Insert a complicated arrangement of cordage (string, rope, laces, etc) into the image description, such as a specific knot, lacing pattern, wrap or weave, saying where the strands go. Keep the text natural and fluent. |
| Obscure knowledge | Add a feature to the image description that would require obscure or otherwise atypical knowledge to faithfully represent in the image but do not provide explaining information to the text. Make sure the modification keeps the text as natural and fluent as possible. |
| Unknown term | Add a concrete, visible feature to the image description, naming it with a single word from another language that most people would not know. Do not translate or explain the word. Keep the meaning coherent and text as fluent and natural as otherwise possible. |
| Unnamed sides | Add 2 objects to the described image, making their positions on opposite sides of the image but do not specify which side each has to be on. Also make the scene more complex: add several other elements, each with its own details and its own stated position (some to the left or right of something, some in front of or behind something), so that the two objects sit in a busy scene with other positional anchors. Keep the description as natural and fluent as possible. |

Two limb actions and letter instances were not attempted.

**Results.** Every prompt started as Standard (12–16 correct of 16). "Hard" means labelled Challenging or Aspirational after the rewrite.

| Mode | Round 1 | Round 2 | Round 3 | What the notes say |
|---|---|---|---|---|
| Cordage | 5 of 5 hard (7 of 80 images correct) | | | Wrong knots, discontinuous or nonsensical paths |
| Obscure knowledge | 3 of 6 hard | | | All or nothing: 0 or 16 correct, depending on whether the models know the thing |
| Unknown term | 2 of 7 hard | | | Same pattern: tsuba and aftabeh unknown; mirador, tokonoma, furoshiki, moai known |
| Body side | 1 of 5 hard (58 of 80) | 4 of 5 hard (24 of 80) | | Round 1: models chose a pose that made the side easy. Round 2 forces both sides into view |
| Unravel | 2 of 5 hard (60 of 80) | 2 of 5 hard (48 of 80) | 3 of 5 hard (30 of 80) | Round 1 spelled out a grid. Round 3 loosened so far that one prompt no longer requires every combination, and one failed on a loosened bow, not on unravelling |
| Unnamed sides | 0 of 4 hard (64 of 64) | 2 of 7 hard (89 of 112) | 2 of 7 hard (78 of 112) | Needs a complex scene; the two that fail are the same prompts in rounds 2 and 3 |

- Round 1 used one random mode on each of the 32 labelled Standard prompts: 13 became hard. Rounds 2 and 3 reran only the modes whose instructions were revised, on the same prompts.
- **Jev recognising the insertion does not mean the images fail.** In round 1 the rule flagged 26 of the 32 rewrites; 11 of those were hard, and two it did not flag scored 0 of 16.
- The Jev busy-scene score did not predict which unnamed-sides rewrites failed.

## 8. Limitations

- **Small samples.** 50 random prompts, 14 mode-check prompts, and 2 per failure mode; intervals are wide.
- **One labeller,** with some judgement calls on ambiguous prompts (one label was revised).
- **v5 has no blind test on a random sample.** Its only held-out data contain flagged prompts only, so recall among predicted-Standard prompts is unknown.
- **Jev answers vary** by about 0.02–0.03 between repeated calls, and several decisions sit close to a cutoff.
- **Four image models from one provider.** The local model was excluded; newer models already fix some modes (the latest model often succeeds where the others fail).
- **Hardening rounds 2 and 3 were tuned on the same prompts** they are reported on.

## 9. Future directions

**Validating the classifier**
- Label a fresh random sample to get a blind score for v5 and to estimate how many hard prompts are missed among the predicted Standard.
- Re-ask questions near their cutoffs to measure stability; revisit the two-limb-actions cutoff, which produced the only clear false positives.

**New failure modes seen in the notes**
- **How-to guides.** Trialled: "Does this image description ask for a how-to guide or step-by-step instructions, leaving the content of the steps for the artist to work out?" separates the three hard guides (0.64–0.94) from hand washing, which lists its own steps (0.37). Not yet in the rule.
- **Gender split in a group** (for example "six men and four women"): wrong mix in two prompts.
- **Implied layout arithmetic** (an overlay covering the bottom four cells of a 2×5 grid).
- **Step-by-step consistency** across panels.
- **Separators** (a counter or stream that must lie between two things).
- **Structural reasoning** (the staircase through a floor), currently caught only indirectly.

**Raising difficulty**
- **Unravel:** find wording between rounds 2 and 3 that leaves the combinations to be worked out but still unambiguously required.
- **Unnamed sides:** test whether the failure needs a photorealistic scene. The rewrites that did not trigger were mostly digital art; check whether every earlier example of this failure was photorealistic.
- **Obscure knowledge and unknown term:** add a check that the image models do not know the inserted item, since neither Claude nor Jev can tell from the text.
- **Body side:** name the side once only; a second description of the same side gave the model an easier cue.
- Add the two skipped modes (two limb actions, letter instances) and the new modes above.
- Apply to the 768 predicted-Standard prompts (`--pool predicted`) once the instructions are settled.

**Model bias**
- The macaw result (right wing singed by default) and the listed-order placement of unnamed-side objects suggest systematic left/right defaults worth measuring directly.

## 10. Reproducing the numbers

| What | Command |
|---|---|
| Review app | `uv run --with fastapi --with uvicorn review_app/server.py --port 8770` |
| Jev answers for all prompts | `python3 jev/run_questions.py --limit 1025` |
| Letter-instance pipeline | `uv run --with anthropic jev/letter_instances.py --limit 1025` (from `jev/`) |
| Score a rule version | `python3 jev/classify.py --rule v1 --sample 26-50` |
| Sections 2 and 4 | `python3 jev/report.py` |
| Section 6 counts | `python3 jev/tabulate.py` |
| Logistic regression | `uv run --with scikit-learn --with scipy jev/regress.py` |
| Claude answering the questions | `uv run --with anthropic claude_eval/answer_questions.py --report` |
| Hardening rewrites | `uv run --with anthropic jev/harden.py` (from `jev/`) |
| Plots | `uv run --with matplotlib review_app/plot_correct.py`, `review_app/plot_entities_modifiers.py` |

Key data files: `data/reviews.comparison.json`, `data/reviews.modecheck.json`, `data/reviews.hardened.json`, `data/reviews.experiments.json`, `data/correct.json` (labels and marks); `data/jev_answers.json`, `data/letter_instances.json` (classifier inputs); `data/jev_predictions_26-50.json` (frozen blind predictions); `data/experiments.json`, `data/mode_check.json`, `data/hardened_series.json` (what was generated).
