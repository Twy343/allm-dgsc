# SC intervention taxonomy

Four primitive operators define the study. Position, timing, scope, strength
and channel are design factors, not additional methods.

| ID | Operator | Definition | Preserved properties |
| --- | --- | --- | --- |
| O1 | Candidate-logit swap | Exchange two shaped logits in selected SC rows. | Row entropy and probability multiset in exact arithmetic; unedited logits. |
| O2 | Distribution edit | Set p_new=(1-alpha)*p+alpha*q; alpha=1 replaces the distribution. | Row normalization; canvas controlled independently. |
| O3 | SC ablation | Zero selected SC embedding rows directly. | Canvas, RNG and unedited SC rows. |
| O4 | Canvas substitution | Replace input tokens before the next forward pass. | RNG and step; SC specified separately. |

O2 templates apply the same operator across a region. O3 is not uniform logits.
Joint SC/canvas edits combine operators. Shaped logits already include temperature;
do not apply temperature twice. Numerical invariants are subject to dtype rounding.

## Semantic regions

For the original MBPP277 batch/seed, positions are zero-based:

| Region | Positions | Use |
| --- | --- | --- |
| Comparison | 58 | >= versus alternative operators |
| Value references | 46,50,57 | Return value, binding and predicate |
| Key references | 44,48 | Edited names or unedited propagation targets |
| Threshold | 14,59 | Parameter and predicate RHS |
| Docstring / comment | 35 / 63 | Non-code controls |
| Return expression | 42..60 | Continuous 19-row template |
| Whole canvas / complement | 0..255 / all except 58 | Ablation scope |

GSM480 also has digit/template interventions around its arithmetic expression;
GSM331 has local/global ablations. Re-align semantic spans after layout changes.

## Design and readout

Record SC-only/canvas-only/joint, content relation, support positions, completed
step, actual acceptance state, magnitude and pulse duration. An edit after step t
first affects t+1. Accepted positions can reopen; they are not permanently locked.
Read model probabilities, categorical draws, accepted masks and final outputs
separately. Outcomes include coordination, repair, persistent errors and re-noising;
an outcome is not an operator type.

Top-k/threshold bottlenecks and post-MLP beta scaling are separate baseline
settings. Probability-mixture alpha is not branch-amplitude beta. Moving the
site of a vocabulary edit is not probability-mass relocation along positions.
The study does not establish natural activation patching or context revision.

## Evidence and indexing

[Machine-readable tables](../results/intervention_taxonomy/README.md) classify
166 sequences: 162 completed perturbations, one baseline and three partial
prefixes. Operator coverage overlaps. One prompt/seed and exact replays do not
support population rates. See [observations and controls](../results/interim_sc_case_study/README.md).

The organization separates operators from phenomena, informed by
[How Transparent is DiffusionGemma?](https://arxiv.org/html/2606.20560v1),
Sections 3.1, 3.2, 5 and 7.2; the four-operator taxonomy is ours.

```bash
python scripts/classify_sc_interventions.py --source results/interim_sc_case_study/tables/filter_conditions.csv --output results/intervention_taxonomy
```
