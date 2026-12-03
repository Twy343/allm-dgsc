# Midterm SC case study

**Finding:** SC candidate content can affect subsequent choices and coordinate
related positions. Errors may recover or persist, depending on scope, canvas
agreement and stopping. This is a causal single-case study, not evidence that
SC independently performs all reasoning.

## Setup

MBPP277 filters dictionary entries with value >= n. Original batch4, focus2,
seed100008; canvas0 only. Positions are zero-based, completed steps one-based.
Edit after step t; inspect t+1 onward. Accepted positions can reopen.

| Operator | Matched observation | Interpretation |
| --- | --- | --- |
| Logit swap | After step4, one value/v swap repairs; swaps at 46/50/57 yield a valid v rename, stop 6, tests 3/3. | Candidate identity matters even with row entropy preserved in exact arithmetic. |
| Distribution mix | After step2, three value-to-v SC edits also shift unedited key sites toward k. After step4, alpha=.70/.75 stops with noise; .80 recovers; 1.0 renames correctly. | Cross-position influence and nonmonotonic interaction with confidence/stopping. |
| SC zero | After step2, target-only zero stops6, whole-canvas zero8, retaining only the target9; all tests 3/3, baseline stop 5. | A global one-step pulse delays this case more than local removal; not persistent SC disablement. |
| Canvas edit | Three names changed to n repair alone; joint SC/canvas changes retain n>=n, stop 5, tests 0/3. | Joint errors cannot be attributed to SC alone. |

Alpha mixes distributions; it is not benchmark branch-amplitude beta.
Zeroing SC embeddings is not making logits uniform.

## Representative trajectories

**Propagation:** unedited key sites44/48 have next-step P(k) approximately
.0474 to .9626 and .3208 to .9941 after three value-to-v SC edits.
The final k/v program passes3/3; this is equivalent renaming, not changed arithmetic.

![Propagation](figures/rename_propagation.png)

**Recovery versus retention:** joint operator edits after step4 accept > at
step5, restore >= at6 and stop 7, tests 3/3. The step5 argmax is still >=;
actual draws and acceptance differ. Joint <= stops5, tests 0/3; == stops5, tests 1/3.
SC-only and canvas-only <= controls repair.

![Operator recovery](figures/operator_recovery.png)

**Re-noising at stop:** alpha=.75 reopens two sites at step5 while native
adaptive stopping fires; recorded float32 mean entropy is about .004869.
The returned canvas contains noise, tests 0/3. Alpha=.80 continues and repairs.
A comment-edit control permits additional denoising, but changes model input too;
it is not a clean stop-only ablation.

![Mixture strength](figures/late_rename_dose.png)

## Evidence and limits

- 166 unique sequences: 162 completed perturbations, one baseline and three
  partial pulse prefixes. Completed channels: SC-only 90, canvas-only 21, joint 51.
- 544 MBPP exports passed native-prefix, sampling/acceptance and edit-continuity
  checks; 18 exact intervention repeats plus one native comparison passed.
- One prompt and one seed. Configurations and deterministic repeats are not
  independent samples. No population success rate is claimed.
- All function scores test the extracted function against three public assertions;
  they are not full-response MBPP benchmark scores.

## Files and verification

[Selected evidence](selected_evidence.csv) indexes 31 branches.
[Readable conditions](tables/case277_interventions.csv),
[complete records](tables/filter_conditions.csv) and
[operations](tables/case277_operations.csv) retain controls and null results.

`evidence/` contains exact branch.json and steps.csv copies plus explicitly
filtered token CSVs for positions14,35,42..60,63. Original filenames in branch.json
refer to the source exports; curated files use uniform names.
`provenance/` records checkpoint/environment/source identities, validation and
exact executed source in execution-source.tar.gz. The raw 264 MiB archive remains
local; its SHA is in provenance/archive.json. Saved candidates are top16, not
full-vocabulary histories. Raw generated text and provenance are preserved.

```bash
python scripts/archive_interim_results.py --verify
```

Rebuild from local raw exports with the same script without --verify.
See [operator definitions](../../docs/INTERVENTION_TAXONOMY.md).
