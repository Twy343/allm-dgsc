# Direction 3 first: revise during generation

Active plan: `configs/dynamic_revision_first.json`. The larger suite is retained
for later; its SC content-perturbation sweep is not in the active queue.

1. **Math:** while solving GSM480, change Ben's blue paint from 4 to 8.
   Jasper's blue subtotal must change from 2 to 4 and final answer from 11 to 13;
   the yellow subtotal remains 9.
2. **Code:** while generating MBPP277, change the filter requirement from
   `>= n` to `> n`. Equality-boundary probes distinguish the two contracts.

For each case, verify fresh original and updated-context baselines. Restore
the same early/late breakpoint before comparing unchanged context, updated
prefix with SC reused, and updated prefix with SC reset. Prefix updates rebuild
KV/masks/positions while preserving canvas, RNG and native schedule.

Then test changing the context back after two active iterations, with SC reused
or reset. Missed updates after stopping are marked undelivered. This first block
has 16 conditional branch requests on two prompts, not 16 independent samples.

Readouts: actual context delivery, step-by-step answer/constraint changes,
recovery or stale-answer persistence, final correctness and stopping. Inspect
the next 1/3/5 steps when available. No conclusions from CPU tests alone.

Suffix information regions and SC-induced-error/prefix-correction sequences
remain follow-up experiments after the basic context-update result is established.
