# Experiment 3: Revision Under Changing Context

Status (2026-12-03): see the current [experiment guide](EXPERIMENT_GUIDE.md).
The new development path in run.py/context.py covers fresh prefix prefill,
active/reopen transitions and semantic-field scoring. Checkpoint validation
and all Direction 3 model results remain pending. Suffix clamping is planned.
The older runner.py below is a historical prototype, not the validated backend.

Converge a canvas under initial context `x_0`, change the premise or external state
to `x_1`, and reopen the completed canvas for denoising under the updated context.
Prompt/KV recomputation is allowed. Define SC reuse or reset explicitly during
implementation and record that choice.

Prefer cases where the final conclusion stays the same but local reasoning must
change. Track whether SC reorganizes before or alongside visible edits.

## Controls

- Unmodified continuation under the original context.
- Matched irrelevant context changes when appropriate.
- Full regeneration under the updated context.

## Measurements

- Required-edit recall and unnecessary-edit rate.
- Preservation of unaffected content.
- Final logical correctness.
- Denoising steps to reconvergence.
- Timing of SC changes relative to visible edits.

Case location: `datasets/dynamic_revision/`.
Shared prerequisites: `docs/PROPOSAL_PLAN.md`.

Implementation: `runner.py` and `metrics.py`. The runner accepts a cache already
recomputed for `x_1`; context construction belongs in the future model CLI.
