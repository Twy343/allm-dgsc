# Direction 3: controlled context updates

Plan: `configs/dynamic_revision_suite.json`. Run coverage first, then mechanism
probes, in one model process. Historical correct outputs select cases; they are
not evidence that a context update succeeds.

| Source | Context change | Old / new answer |
| --- | --- | --- |
| GSM480 | Blue tubes 4 to 8 | 11 / 13 |
| GSM136 | Unicorn population 27 to 54 | 6 / 12 |
| GSM813 | Marshmallows 35 to 49 | 7 / 14 |
| GSM29 | Shoe price 33 to 40 | 104 / 125 |
| MBPP277 | Inclusive to strict comparison | `>=` / `>` |
| MBPP19 | Duplicate detection to uniqueness | Opposite Boolean contract |

Original batch membership, order and seed are retained. Both original and
updated fresh runs must stop naturally and pass their respective oracle before
paired branches run. Missing answers, failed gates and unavailable breakpoints
are recorded rather than silently replaced.

## Two axes

**Cases:** six distinct prompts, two predefined active-generation breakpoints,
three controls: unchanged context, updated prefix with SC retained, updated
prefix with SC reset. Additional cases use fixed-clock breakpoints; only GSM480
and MBPP277 have explicit token/acceptance anchors.

**Interventions:** deepen GSM480 and MBPP277 at their late breakpoint. Four
primitive families: zero SC, swap two candidate logits, mix SC toward a declared
candidate, change the canvas token. Matched controls distinguish old/new prefix,
SC reset, SC-only, canvas-only and joint edits. Scope (target, nearby five-token
window, distant control), mixture dose and one/two pulses are parameters, not
additional method families. An exact repeat checks determinism.

Two additional conditions switch from updated context back to original after
two active iterations, with SC retained or reset. A missed switch after natural
stopping is explicitly marked undelivered.

The plan requests **90 branch configurations**, conditional on eligibility;
these are not 90 independent samples. Suffix information regions and position
shifts are outside this execution block.

## Execution and evidence

The active first-round config is `configs/dynamic_revision_context_block.json`:
one allocation of at most two hours, one weight load; reserve three minutes for saving.
Checkpoint gates run before interventions. Results are saved after each branch,
with raw step/token CSV, context identity, actual intervention delivery,
requirement scores, stopping status and source/checkpoint identities. Timing
includes diagnostics and is not a throughput comparison.

The resident console supports `status`, `run CASE_ID`, `run pending`, `reload`
and `quit`. Ordinary errors retain weights and block automatic progression;
idle reload records new source identities and invalidates snapshots. Reuse of
completed branches requires matching identities and artifact hashes. Slurm
expiry still ends the allocation; unfinished requests remain in `queue_state.json`.
