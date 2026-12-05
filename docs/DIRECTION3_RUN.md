# Direction 3: live context revision

Updated December5, 2026, 00:22 EST. Job14243614 is RUNNING on ins048,
one H100 PCIe80GB. Actual generation and validated results exist. The allocation
expires at00:35:28 EST; an extension was denied. It has not been cancelled,
replaced or voluntarily released. Deep context/SC controls continue automatically.

## Verified results

- [First update cases](../results/direction3_context_updates/round1/README.md):
  12 completed configurations on two prompts, fixed batch4/seed per prompt.
  GSM480 updates at steps5/10 produce13 with SC retained or reset once;
  unchanged-context controls retain11. Full arithmetic and yellow subtotal9
  were checked. At physical position101, accepted2 at step10 is re-noised at13
  and accepted as4 at16 (SC retained) or17 (reset once).
- MBPP277 changes the filter contract from inclusive to strict. Updates at2/4,
  with SC retained/reset once, pass three new equality-sensitive function tests;
  unchanged controls retain old behavior. This is not a benchmark score.
- [Continuous revision](../results/direction3_context_updates/reversal/README.md):
  four completed registered branches on GSM480. An observed11 at9–10 becomes13
  at16 after the first prefix update. At17, a correctness-gated second update
  reverts the original facts; retained SC returns11 at23 and reset-once at22.
  Both final arithmetic chains are correct. Identical-context rebind fires at17
  and exactly matches the no-rebind control's full state/trace hash.

These are two studied prompts, not16 independent samples. Some final outputs
contain stray header/trailing tokens. Final-answer/function checks do not imply
complete-response quality. Entropy is measured over all256 raw canvas positions.
No claim that SC itself reasons or that unchanged effects establish hidden-feature
dominance is supported. The evidence supports a concrete example of repeated
context-driven revision without restarting the generation.

## Execution and recovery

Started December4,22:35:28 EST. Driver550.54.14,50,501,973,564 logical parameter
bytes; original batch memberships, RNG state and native time are preserved.
Checkpoint manifest identity is recorded in each session; the launcher did not
re-hash all checkpoint payloads. Execution checkout HEAD3142a99 has recorded
source overlays; source hashes and archived matching source bytes identify the
actual implementation, rather than that HEAD alone.

The original parity gate was corrected to compare native EOS-masked outputs;
raw token traces were retained. Both original and updated fresh baselines pass
native-output parity and restored-state/trace gates. Inactive KV is parked on
host; captured logits stay on host until needed. Dead callback cycles were fixed.
The first worker later hit the32GB host-memory limit, leaving four completed
branches intact. Recovery1 verified those hashes and regenerated the exact source
state/trace before completing12 total branches. A terminal interrupt mistakenly
ended that process; GPU allocation remained active. Recovery2 verified all12
prior branches, passed16 actual tiny-model integration tests in26.085s, then
completed the continuous-revision case. Cooperative pause is now file-triggered
at case boundaries; terminal Ctrl-C must not be used for resident plan changes.

- tmux `allm-revision-one` on submission host2402-login-001.
- Checkout `/insomnia001/depts/edu/users/yc4953/projects/allm-dgsc-revision-suite-20261203`.
- Current output `outputs/revision-recovery-14243614-2` in that checkout.
- Current log `/insomnia001/depts/edu/users/yc4953/logs/allm-revision-recovery-14243614-2.log`.
- Older epochs: `outputs/revision-suite-14243614` and
  `outputs/revision-recovery-14243614-1`. Valid results are reused, never replaced.
- Local raw copies: `outputs/direction3-h100-14243614/server/`.

The original position104 did not match the H100 baseline; its ineligible attempt
is archived. Position101 was selected from the native trace before perturbation
outcomes. Continuous-update timing was registered after observing the initial
repair, before running the reversal outcomes.

## Remaining execution

Active plan `configs/dynamic_revision_reversal.json` contains67 conditional
requests on six prompts, not67 completed or independent samples. After the16
verified configurations above, the worker prioritizes27 paired SC/canvas/context
controls on GSM480, then additional existing math/code prompts. Budget checks
persist pending requests before the deadline. MBPP content-edit conditions await
current-token alignment and are not counted as executed. Suffix information-region
updates and SC-induced-error followed by an explicit correction remain follow-ups.
No duplicate GPU request or recurring monitor was created; SLLM is untouched.
