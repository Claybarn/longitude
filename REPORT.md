# Quantifying, Classifying, and Inducing Image Generation Prompt Difficulty

Clayton Barnes, PhD

## Intro

Generative image models have developed rapidly in recent years. Yet, any user would note the models sometimes fail to fulfill their request. Here, we develop a method to quantify and classify difficulty, identify common failure modes, and develop a method to increase the difficulty of a given prompt.

## Prompt difficulty

The provided data set of ~1k prompts was sampled in a random order to avoid potential latent structure. The first 25 prompts of this random order were delivered to the Z-Image-Turbo model running on a local GPU. The model failed to produce satisfactory results for almost all prompts (data not shown). An attempt to produce the images with gpt-image-2.6-sunburst proved much more fruitful. This discrepancy revealed that models of different capabilities could be used to quantify the difficulty of a given prompt. For consistency, we chose to use 4 models from the same company (OpenAI) of varying abilities: gpt-image-2.6-sunburst, gpt-image-2.6-flare, gpt-image-2.5-sunburst, and gpt-image-2.5-flare. To reduce sensitivity to model stochasticity, we generate 4 images for each prompt from the 4 models, for a total of 16. The images were then marked as correct if they satisfied the prompt request. Correctness was judged by the presence of the requested features, subjects, and specified locations. For example, the first 4 sampled prompts showed errors such as incorrect text, placing a person in the wrong location, generating erroneous human anatomy (particularly limbs), or failing to match the requested color and ordering of elements in the scene. We found that thresholds of greater than or equal to 12, 7 to 11 (inclusive), and less than or equal to 6 mapped to our impression of “standard”, “challenging”, and “aspirational” respectively. Note the quality of each image was judged conservatively, and in practice some users likely would have been satisfied with some of the produced images marked incorrect (e.g. chocolate not shown “being broken”, just showed the cracked open chocolate with no other errors).

## Automated classification

Manually labelling data and generating images is expensive and time consuming. Thus, automated efforts of classifying image generation prompts are desired. However, building a classifier for prose text, a small dataset, and ideally interpretable is a non-trivial task. We accomplish this task by leveraging a commercially available LLM based classifier and layering interpretable logical gates on the outputs to satisfy the constraints and desired model criteria. Specifically, we employ the model “Jev” by TypeSafe, which outputs a single token and associated probabilities for each class. We started with 6 yes or no questions that map to a particular difficulty level. To aggregate the outputs into one classification, we apply a logical “OR” operator within each difficulty level. If more than one “yes” is present on two difficulty levels, the more difficult one is taken as the classification.

| Classification Condition / Question | Difficulty Level |
|---|---|
| Is there ambiguity in the description of a person’s actions that allows for them to be doing two or more activities? | **Challenging** |
| Would most people have to think to unravel the information in this prompt to determine what description belongs to what entity, essentially running a cognitive algorithm? | **Challenging** |
| To create the described image, would we have to suppress common associations (e.g. children and Disney)? | **Challenging** |
| Would we need specialized or obscure knowledge in order to create the described image that most people would not possess? | **Aspirational** |
| Does the described image involve a complicated description of cordage? | **Aspirational** |
| Would we have to suppress showing detail in the foreground of the described image because the layout would not allow for it? | **Aspirational** |

We analyzed the performance of this model and initial questions, and then iterated based on the found error modes. Some questions were dropped, as they were based on a single example, which did not allow for a meaningful characterization of the failure mode. Other questions were refined or left “as is” if deemed adequate:

| Question | Difficulty Level |
|---|---|
| Is there ambiguity in the description of a person’s limb based actions that allows for them to be doing two or more activities (specifically with their limbs)? | **Challenging** |
| Would most people have to think to unravel the information in this prompt to determine what description belongs to what entity, essentially running a cognitive algorithm? | **Challenging** |
| Would we need specialized or obscure knowledge in order to create the described image that most people would not possess?\* | **Aspirational** |
| Does the described image involve a complicated description of cordage? | **Aspirational** |

\*Note that in the refined question set, the “specialized and obscure knowledge” question used a probability threshold of 0.6 instead of the standard 0.5 to optimize performance.

When applied to the labelled set of 25, we achieve an accuracy of 84% (95% confidence interval: 65-94%). See below for the full confusion matrix:

| Actual ↓ / Predicted → | Standard | Challenging | Aspirational | Recall |
|---|---|---|---|---|
| **Standard** | **14** | 0 | 0 | **100%** |
| **Challenging** | 1 | **2** | 0 | **67%** |
| **Aspirational** | 2 | 1 | **5** | **62%** |
| **Precision** | **82%** | **67%** | **100%** |  |

As the questions were developed against this set of 25 labels, this performance is likely an upper bound. For statistical rigor, we labelled another set of 25 (blind to our predictions) and tested the performance of our classifier. We achieve an accuracy of 76% (95% confidence interval: 57-89%). See below for the full confusion matrix:

| Actual ↓ / Predicted → | Standard | Challenging | Aspirational | Recall |
|---|---|---|---|---|
| **Standard** | **17** | 0 | 0 | **100%** |
| **Challenging** | 1 | **1** | 0 | **50%** |
| **Aspirational** | 4 | 1 | **1** | **17%** |
| **Precision** | **77%** | **50%** | **100%** |  |

## Root Cause Analysis

Doubling the dataset provided new data to bolster our catalog of suspected error modes. For some of the more impactful failures, we carried out a series of prompt manipulation experiments followed by grading the image generation performance through our protocol listed above. Experiments that resulted in a change to the rules or impacted future development are summarized below. Other experiments (spiral staircase, side bias, separators, and competing attributes vs denial) are not listed for brevity, but are available from the author upon request.

| Failure Mode | Results |
|---|---|
| Left or right part of body | Models pick the wrong hand or wing at about chance. Rings went from 2 to 11 of 16 when the hand was left unspecified; the macaw went from 5 to 13 when the other wing was named. |
| Unnamed sides in busy scene | “One side… the other side” puts both subjects on the same side, but only in a complex scene: 16 of 16 in simple and moderate scenes, 9 in a complex one. Naming the sides fixes it (9 to 16). |
| Modifying every occurrence of a letter in text | Styling “every o” fails from three occurrences (6 of 16) and collapses at four (0). Naming each occurrence gives 16. Objects and whole words were 16 of 16 in all eight tests, so it is specific to letters. |

These experiments allowed us to expand our set of questions used in our classifier and informed future work on prompt hardening.

## Final classifier

Based on the results of the root cause analysis, the classifier was expanded to include more questions. To capture the failure mode of modifying every occurrence of a particular letter in text, a sequential workflow of Jev, Claude Opus 5.5, and a python script was employed. As it was found to only capture one case in the whole ~1k prompt dataset, its description has been omitted for brevity, but is available upon request. The questions used in the final classifier can be found below:

| Question | Difficulty Level |
|---|---|
| Is there ambiguity in the description of a person’s limb based actions that allows for them to be doing two or more activities (specifically with their limbs)? | **Challenging** |
| Would most people have to think to unravel the information in this prompt to determine what description belongs to what entity, essentially running a cognitive algorithm? | **Challenging** |
| Does the prompt say that a subject is on “one side” or on “the other side” without stating which side (left or right) that is?<sup>&</sup> | **Challenging** |
| Does the prompt describe a busy scene, with many distinct subjects or objects that each have their own details or placement?<sup>&</sup> | **Challenging** |
| Would we need specialized or obscure knowledge in order to create the described image that most people would not possess?<sup>1</sup> | **Aspirational** |
| Does the described image involve a complicated description of cordage? | **Aspirational** |
| Does the prompt use a technical term or foreign-language word that most people would not know, and that must be understood to create the described image?<sup>2</sup> | **Aspirational** |
| Does this image description refer to a left or right part of a body? Do not consider scene placement directions (image left, to the right of, etc). | **Aspirational** |

<sup>&</sup> The truth values of these questions are combined with a logical “AND” operator before being compared with the “OR” operator used to get class level determination.

<sup>1</sup> The truth value of this question is determined by thresholding the probability by 0.6.

<sup>2</sup> The truth value of this question is determined by thresholding the probability by 0.75.

When applying this classifier on the set of 50 labelled prompts, we achieve a performance of 92% (95% confidence interval: 81-97%). The confusion matrix can be found below:

| Actual ↓ / Predicted → | Standard | Challenging | Aspirational | Recall |
|---|---|---|---|---|
| **Standard** | **31** | 0 | 0 | **100%** |
| **Challenging** | 1 | **4** | 0 | **80%** |
| **Aspirational** | 2 | 1 | **11** | **79%** |
| **Precision** | **91%** | **80%** | **100%** |  |

There is a long tail of error modes. To assess the precision of our new classifier on a heldout set, we applied our predictions to the full ~1k set of prompts, and sampled 2 prompts from each failure mode the questions were designed to catch for image generation and manual evaluation. Over this set, we find a precision of 36% for exact categories, and 79% for predicting if the prompt is more difficult than a standard prompt.

## Prompt hardening

To synthetically generate data, it is necessary to know how to increase the difficulty of a given prompt. We demonstrate a method in the context of our metric of difficulty and library of error modes. The protocol is as follows:

- Select a prompt deemed “standard” difficulty
- Draw a failure mode at random (unravel, body side, cordage, obscure knowledge, unknown term, and unnamed sides).
- Give the image generation prompt along with a prompt tailored to each error mode to Claude Opus 5.5, instructing it to introduce the error mode with minimal disturbances.

We validated the protocol by generating images for the modified prompts and manually grading them. The results are as follows:

| Error Mode | Prompts | Became hard |
|---|---|---|
| Cordage | 5 | 5 (100%) |
| Body side | 5 | 4 (80%) |
| Unravel | 5 | 3 (60%) |
| Obscure knowledge | 6 | 3 (50%) |
| Unknown term | 7 | 2 (29%) |
| Unnamed sides | 7 | 2 (29%) |
| **All modes** | **35** | **19 (54%)** |

Interestingly, some error modes proved more potent than others, with imposing complicated cordage on the image prompt having a 100% success rate while specifying an ambiguous side or unknown term only had a success rate of 29%.

## Conclusion

Here we have shown a method for quantifying, classifying, and inducing image generation prompt difficulty. Our classifier has a lower bound of 76% and an upper bound of 92% for accuracy. The bounds are determined by performance on a held out set before model modifications and the performance of the final model on the set it was tuned on, respectively. The prompt hardening protocol works well for some error modes and less for others, potentially benefitting from a deeper root cause analysis of the error modes. Overall, the analysis revealed there is a long tail of error modes, and 50 samples is likely small to adequately sample all of them. Nevertheless, we achieved good performance with an interpretable classifier built from prose addressing questions followed by an interpretable layer of logical mapping.

