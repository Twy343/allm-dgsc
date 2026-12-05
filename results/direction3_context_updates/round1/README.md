# Direction 3: in-progress context revision

Two focal prompts, one fixed seed/batch per prompt; **12 completed branch
configurations**, not 12 independent samples. H100 PCIe 80GB; canvas0 only.
Original and updated fresh baselines pass native-output and restored-state/trace
gates. [Results CSV](branches.csv) contains delivery, parseability and stopping.

## Math: change blue paint from 4 to 8

The required arithmetic changes from `4/2=2; 2+9=11` to `8/2=4; 4+9=13`.
The yellow subtotal remains 9. No-op controls retain answer 11. All four prefix
updates produce 13, with the corresponding arithmetic manually checked.

| Update after step | SC at update | Final answer | First stable correct answer step | Native focal stop |
| --- | --- | --- | --- | --- |
| 5 | Retained | 13 | 9 | 23 |
| 5 | Reset once | 13 | 13 | 25 |
| 10 | Retained | 13 | 16 | 32 |
| 10 | Reset once | 13 | 17 | 23 |

At position 101, the old result 2 is accepted at step 10. After the prefix update,
both SC policies reopen it at step 13. The retained-SC branch accepts 4 at step 16;
the reset branch at step 17. Acceptance is therefore not a permanent commitment.

![Entropy during updates](figures/math_entropy.png)

![Accepted result reopened and corrected](figures/math_reopening.png)

SC reset affects the switch boundary only; normal SC resumes afterward. These
conditions show that retaining old SC does not prevent this case from adapting.
They do not establish that SC performs reasoning. Adaptive stopping can lag
semantic correction and include irrelevant trailing text; stop counts are not
reasoning-speed measurements or full-response quality scores.

## Code: change inclusive filtering to strict filtering

For MBPP277, change the contract from `>= n` to `> n`. At steps2 and4, both
SC-retain and SC-reset updates pass the three equality-sensitive extracted-function
tests for the new contract and fail the old contract. Both unchanged-context
controls retain the old behavior. This is a function-level case study, not an
MBPP benchmark score or complete-response test.

## Evidence

`branches/` preserves final text, step CSV, semantic-step CSV, full-canvas NPZ
and gzip-compressed token CSV for every branch. Decompress `*_tokens.csv.gz`
to recover the original CSV filename referenced by `branch.json`. Traces contain
canvas IDs, selection/reopening masks, entropy and shaped top16 predictions;
full-vocabulary logits at every step are not archived.

`provenance/` retains initial sessions, idle-reload source hashes, checkpoint
identity, hardware and journals. `execution_source/` contains exact matching
committed source bytes; [source identities](execution_sources.json) identify
their revisions. Upstream and other source hashes remain in the session records.

The first worker hit the 32GB host-memory limit; four completed branches survived.
The replacement regenerated the same full source state/trace hash and verified
old artifact hashes before completing the missing conditions. An operator terminal
interrupt later ended that replacement; no completed result was discarded.
Failed/ineligible attempts remain in [attempt records](attempts.json), outside
the completed-branch table. No population success rate is reported.

Continuous `11 -> 13 -> 11` revision is a separate prospective follow-up,
registered after this first repair was observed; it is not established here.
