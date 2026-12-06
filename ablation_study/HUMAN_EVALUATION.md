# Independent human verification and rating protocol

No ratings have been collected. These instructions prepare a future human evaluation; they do not certify the automatic results.

## Reference verification

Listen to each recording before viewing model outputs. Verify speech presence, transcription alignment and which annotated mixture components remain audible. Source presence in a constructed mixture does not guarantee audibility. Mark ambiguity explicitly. Do not infer a verified chronological age, gender identity or emotional state from a voice. Unknown attributes remain unknown unless independently documented, relevant reference labels are obtained.

The current captions in annotations.csv are mechanically constructed from source annotations. If independent human-written captions are collected, store them in a new, separately versioned reference file. Do not silently edit the frozen references used for this study. Re-evaluate all variants against any new reference version and identify that evaluation separately.

## Blinded rating

A coordinator distributes only the shuffled `human_evaluation_blind.csv` and matching audio. Keep the model mapping key, raw predictions, this repository and automatic scores away from raters until submission. The public repository can unblind raters; distributing a CSV alone does not guarantee blinding. Use at least two independent fluent-English raters if resources permit. Each rater saves a separate file with a pseudonymous rater ID in its filename.

For each item, listen to the audio, read the anonymous caption and rate the following 1–5 ordinal scales. Leave a field blank when genuinely unassessable, and explain the reason. Never replace blank ratings with model scores.

| Score | Information coverage | Faithfulness | Fluency |
|---|---|---|---|
| 1 | Misses essentially all important audible content | Major claims contradict the audio or are invented | Largely unintelligible |
| 2 | Covers little of the important content | Several substantial unsupported or contradictory claims | Frequent grammar/coherence problems |
| 3 | Covers some major content but misses important details | Mixed support, or an important uncertain claim stated as fact | Understandable with noticeable awkwardness |
| 4 | Covers most major content | Mostly supported, with minor uncertainty or imprecision | Clear with minor awkwardness |
| 5 | Covers the important speech content and audible events concisely | Claims are supported or appropriately qualified, with no evident contradiction | Natural, coherent and readable |

Speaker estimates are not verified identities or ages. Do not reward or penalize a demographic estimate as objectively correct solely from listening. Record unverifiable claims and whether they are appropriately hedged in notes. Textual statements in a narrated story are not necessarily sounds actually occurring in the recording.

Submit ratings independently before discussing disagreements. Preserve original ratings if a later consensus is created. Report the number of raters, missing ratings, rubric, blinding procedure and agreement statistic with any human result. Paired bootstrap summaries of automatic proxies cannot substitute for human ratings.
