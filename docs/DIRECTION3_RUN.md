# Direction 3: live context revision

Updated December5, 2026. Job14243614 ended by Slurm TIMEOUT at
00:35:48 after2:00:20. It was not voluntarily released; extension was denied.
All32 completed branch records on two prompts are downloaded and archived.
There were35 pending requests in the earlier67-request plan at the deadline.

Follow-up srun14262421 was submitted on login001 with an explicit
`afterany:14243614` dependency: only one active GPU allocation at a time.
It is pending at this snapshot, not generating. The original job ID, submission
time and queued request are retained; no duplicate allocation was submitted. It requests one PRO6000/H100,
three hours (updated in place at00:44 EST). The pending worker is extended to
`configs/dynamic_revision_environment.json`: six math-cycle configurations followed
by two simple delivery-agent branches. Old completed cases are not rerun.
Tmux `allm-revision-cycles`; log `allm-revision-cycles-14262421.log` in the same
server log directory. A passed CPU gate is checked against deployed source/dependency identities;
weights load and full-checkpoint native gates still precede actual experiments.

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

## Continuous environmental updates (registered, no semantic result yet)

The new sequence changes the paint fact `4 ->8 ->4 ->8`, with target answers
`11 ->13 ->11 ->13`. Primary fixed-clock events occur after steps5,12,19.
Six branches: hold updated context; rebind identical new context twice; alternating
facts with SC retained/reset once at each subsequent event; and two auxiliary
correctness-gated versions. The primary schedule does not wait for a correct
answer. All branches respect native adaptive stopping; unreceived updates and
transient inconsistencies are outcomes, not silently repaired by restarting.
Two actual JAX CPU tiny-model checks passed in31.093s: two switches preserve
time/cache continuity, and two identical-context rebinds exactly match the
uninterrupted state/trace. These are mechanism checks, not semantic results.

## Earlier block remainder

Active plan `configs/dynamic_revision_reversal.json` contains67 conditional
requests on six prompts, not67 completed or independent samples. Of the27 paired SC/canvas/context
controls on GSM480,16 completed before the budget guard stopped new branches;
see [partial block](../results/direction3_context_updates/sc_controls/README.md).
Its ten original-context local SC/canvas interventions all retain final11. The11
updated-context content-edit conditions were not reached; their effects remain
unknown. Additional existing math/code prompts remain pending. MBPP content-edit conditions await
current-token alignment and are not counted as executed. Suffix information-region
updates and SC-induced-error followed by an explicit correction remain follow-ups.
No duplicate GPU request or recurring monitor was created; SLLM is untouched.

## Simple agent illustration (pending)

See [agent design](DIRECTION3_AGENT.md). One delivery task, one step2 update,
two matched branches: unchanged state versus A->G closed, with SC retained.
The same ongoing plan should reroute S->A->G to S->B->G. The sandbox executes
emitted move/deliver actions on copied state and checks legal delivery with the
original package and goal. No live external tools or agent-specific SC/timing
grid is added. The new oracle and adapter pass40 local checks; server CPU gate
14262566 passed29 checks in75.090s (job elapsed1:53) on ins014. Deployed
source/dependency identities match that gate exactly; the queued job was released
after staging. The earlier gate14262542 is retained as a separate record. This is not a model-level agent success claim.

## Launcher control-flow verification

`tests/check_revision_launcher.sh` runs the actual deployed launcher with a
mocked GPU query/worker only. All three probes pass: normal worker return,
worker exit137, and source-gate failure. Real source/dependency identities and
worker CLI arguments are checked; an interactive dummy recovery shell is retained,
and the failed gate never starts a worker. No checkpoint or live GPU allocation
is used or exited by this probe. Record: `results/direction3_validation/launcher_gate.json`.
Full-checkpoint loading, native replay and new-case semantics remain GPU gates.
