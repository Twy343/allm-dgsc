# Direction 3: existing-case pilot

Use known-correct tasks before introducing new synthetic scenarios. Historical
outputs and scores are preserved in `datasets/dynamic_revision/known_baselines.json`.
They justify case selection, not correctness of any new run.

| Case | Original requirement | Updated requirement | What should remain |
| --- | --- | --- | --- |
| GSM480 (first) | Ben has4 blue tubes; Jasper has half. Blue2 + yellow9 =11. | Ben has8 blue tubes. Blue4 + yellow9 =13. | Half/three-times relations and yellow subtotal9. |
| MBPP277 | Retain values >= n. | Retain values > n; public assertions updated consistently. | Function interface and behavior for values strictly above/below n. |

## Controlled changes

`configs/dynamic_revision_known.json` pins the original run-config hash, all four
batch members, seed and focus. Only the focus prompt changes. Keep the original
output format: worked arithmetic for GSM, Python code for MBPP; do not introduce
a new JSON answer format or silently reduce to batch1.

First compare unchanged-context continuation, updated prefix with old SC, updated
prefix with SC reset, and fresh generation under the updated requirement.
Rebuild KV/masks/positions; keep original step/RNG/canvas in active branches.
Fresh source/target correctness, native parity and exact no-op forks are gates.

## Breakpoints

- GSM480: completed steps5/10, targeting the blue subtotal at position104.
  Earlier exports show it unaccepted at5 and accepted as2 at10.
- MBPP277: completed steps2/4, targeting >= at position58;
  the archived baseline accepts it at3.

These positions are trajectory-specific. Check both the final source anchor and
the actual breakpoint mask/token in each fresh run. Skip unmatched breakpoints;
do not relabel a noisy slot as a confirmed semantic token. A partial old export
is not a converged source: the runner requires fresh natural stopping.

## Scoring and next interventions

GSM uses the existing final-number scorer: stale11 fails the new target13.
Audit blue4, unchanged yellow9 and consistent summation separately; a correct
final number alone does not certify the reasoning. MBPP uses an AST-restricted
extracted-function scorer, including equality at thresholds180/190. Old >= code
fails the new > tests. This is not full-response benchmark accuracy.

After the clean prefix test, add one declared SC edit or regional reset at the
same breakpoint. Naming-contract correction is a separate design: k/v is valid
unless a naming requirement is specified. Position shifts/suffix clamps remain
separate adapters, not part of this first pilot.

```bash
python -m exp_code.dynamic_revision.run --plan configs/dynamic_revision_known.json --validate-only
python -m exp_code.dynamic_revision.run --plan configs/dynamic_revision_known.json --checkpoint /path/to/checkpoint --case gsm480_blue_update --output outputs/revision-known-01
```

The console retains weights. Run `run mbpp277_strict` for the code case afterward.
No new-context model result has been claimed; all new answer targets are oracles.
