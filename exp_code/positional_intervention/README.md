# Direction 2: positional coupling

Test whether moving one candidate's SC probability mass from position i to j
causes neighboring predictions to follow, compensate or restore the original
layout (proposal Section 4.2). Whole-expression relocation is an extension;
manual relocation alone does not demonstrate coordinated model behavior.

## Code and status

| Component | Role / status |
| --- | --- |
| `../common/canvas_debugger.py` | Native while-loop, saved states and step traces; checkpoint-validated in Direction 1. |
| `../semantic_intervention/debug_console.py` | Resident model; load/save/restore/inspect/step/export and content edits. |
| `intervention.py` | Probability-transfer prototype; not integrated into this branch's console. |
| `metrics.py` | Probability centroid helper. |

The teammate's implementation is in [PR #1](https://github.com/Yanzhen-CN/allm-dgsc/pull/1),
not yet merged. His [pilot report](https://github.com/Twy343/allm-dgsc/blob/main/docs/DIRECTION2_RESULTS.md)
records five validated single-token configurations, one skip and no persistent
positional following. Raw evidence is distributed separately; no whole-equation
result is claimed here. Do not overwrite that work with the older prototype.

## Transfer definition

For candidate v, let p_i=P[i,v] and p_j=P[j,v]:

```text
delta = fraction * min(p_i, 1-p_j)
p_i_new = p_i - delta
p_j_new = p_j + delta
```

Rescale other candidates proportionally within each row. Re-encode only the
two edited SC rows; preserve canvas, RNG, step and prefix KV. Measure the actual
stored dose after rounding. Keep forbidden candidates masked and make zero-dose
edits exactly inert. Avoid cancellation in high-confidence tail calculations.
`swap` exchanges vocabulary identities within a row; it is not a positional move.

## Paired design

Start with one case, offsets -1/+1 and fractions .5/1. Restore the same complete
breakpoint for every branch. Compare baseline, no-op, SC-only, canvas-only,
joint, reverse and repeated edits as appropriate; read the next 1/3/5 steps.
For an expression extension, compare anchor-only and whole-span edits.
Hard anchoring requires a clamp/release hook and separate forced-token logging.

Record exact candidate probabilities over a fixed local window, local mass,
centroid, actual accepted/renoised tokens, recovery and stopping. Save
before_edit, after_edit and next_model_prediction separately. A missing top16
candidate is not probability zero. Match repeated identities by semantic span;
layout changes and low remaining mass can make a centroid misleading.

Before scientific runs, require normalization/mass conservation, unchanged rows,
actual-checkpoint no-op identity, repeated-fork identity and intervention isolation.
Keep the native while-loop backend; the old independently JITed fixed-step runner
has previously diverged from native generation.

## Start the shared debugger

In the configured allm environment, on an existing GPU allocation:

```bash
python -m exp_code.semantic_intervention.debug_console --run-config configs/debugger_run.json --checkpoint /path/to/diffusiongemma-26B-A4B-it --verify --idle-seconds 0 --output outputs/position-session-01
```

This starts the shared console, not the unmerged positional extension.
The compact config preserves original batches: GSM480 seed0/focus3;
MBPP277 seed100008/focus2. Do not reorder members. Weights remain external.
Keep one loaded model across branches; use new export names. GPU snapshots
expire with the process and cannot be restored from compact CSVs.

Deliver code/gates, paired CSVs, a positional probability heatmap, a centroid
trajectory and a few representative branches, including null/repair cases.
See [debugger commands](../../docs/SC_DEBUGGER.md),
[SC mechanics](../../docs/SC_MECHANISM.md) and
[Direction 1 evidence](../../results/interim_sc_case_study/README.md).
