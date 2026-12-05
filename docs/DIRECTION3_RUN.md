# Direction 3: checkpoint execution

Updated December 4, 2026, 22:39 EST. **Allocation acquired on ins048; weights
loaded, first source prefix prefill/compilation in progress. No Direction 3
outcome yet.** See [suite design](DIRECTION3_SUITE.md).

## Recovery and alignment update (23:19 EST)

The H100 allocation and the original Python model process remain live. Fixed
an output-parity check that compared raw canvas with native EOS-masked output;
all four native outputs matched exactly after correct masking. Original-context
state/trace replay then passed. Recovered from OOM without reloading weights,
including clearing failed JAX ordered-effect tokens at the idle recovery boundary.

Inactive prefix KV is now parked on CPU; captured breakpoint logits remain on
CPU until editing needs them. Twelve actual tiny-model integration checks pass
([record](../results/direction3_validation/cpu_memory_gate.json)). Active code was
updated only at the resident idle boundary; reload records contain source hashes.

The old GSM480 coordinate104 did not match this H100 baseline. That attempt is
retained as `no_eligible_breakpoint`. New plan `configs/dynamic_revision_h100.json`
uses position101, the result2 in `4 / 2 = 2`, selected from original baseline
trace before intervention outcomes: unaccepted at step5, accepted2 at step10.
The baseline trace SHA is in the plan. Original/updated fresh answers are11/13.

The active plan contains63 conditional requests on six prompts. The27 MBPP
content-edit conditions await current-baseline alignment; they were not silently
run at an assumed position. Math/code context updates and math context reversion
are prioritized. No causal revision outcome is claimed at this recorded stage.

A request to extend this running allocation to four hours was denied by Slurm
permissions. The actual deadline remains December5, 00:35:28 EST; saving is
reserved before expiry. No replacement GPU job was submitted.

- Job: `14243614`, one H100 PCIe 80GB on `ins048`, started22:35:28 EST.
  Allocation expires December5, 00:35:28 EST. Driver550.54.14; checkpoint
  parameter logical size50,501,973,564 bytes; post-restore GPU use50,601,216,256 bytes.
  Execution checkout remains pinned at `3142a99606dc1091cb1da9c65fe438bf313ed9ad`.
- The single-GPU request was not replaced. Two48GB-card validation is deferred:
  the original H100 allocation became available before replacement was needed.
- Before releasing the request, both PRO 6000 nodes were drained and all six
  H100 GPUs allocated. Queue estimates can change; they are not start promises.
- Suite checkout: `/insomnia001/depts/edu/users/yc4953/projects/allm-dgsc-revision-suite-20261203`.
  Other projects and the older ALLM working tree are untouched.
- The initial inventory plan was replaced before allocation. The first case is
  now GSM480 with its original batch4/seed0: Ben's blue tubes4 to8, Jasper's
  blue subtotal2 to4, yellow subtotal stays9, final11 to13.
- Active plan: `configs/dynamic_revision_context_block.json`: six context-update
  cases, early/late reuse/reset controls, then paired SC/canvas interventions
  under old/new prefixes and context reversion on math/code.
  Ninety conditional branch requests, not independent samples. These test
  Direction 3 context/SC interaction; Direction 1/2 benchmarks are not rerun.
  GSM480 and MBPP277 run first. One process loads weights once and progresses
  automatically through eligible cases. Budget or failed gates save a pending
  manifest and retain the console; completion within one allocation is not assured.
  Suffix infilling and induced-error/correction sequences remain follow-ups.
- Thirty-eight local protocol/oracle/suite checks pass. Server CPU job
  `14250187` completed with exit0 on ins080: eleven real tiny-model integration
  tests passed, including context reversion, repeated pulses and rollback.
  [Validation record](../results/direction3_validation/cpu_suite_gate.json).
  Full-checkpoint gates remain pending at the recorded prefill stage.

After validation and release, the existing srun launches the visible worker
automatically. Weights stay resident across the suite and follow-up commands;
ordinary case failures retain them.
No duplicate allocation, weight download or recurring monitor was started.

```bash
tmux attach -t allm-revision-one
```

Attach on `2402-login-001`, the submission host. The gateway can route a new SSH
connection to another login node, whose tmux socket will not show this session.

Once allocated, log: `/insomnia001/depts/edu/users/yc4953/logs/allm-revision-14243614.log`.
The pending job's original working directory forwards to the case-refined checkout.
Output: `outputs/revision-suite-14243614` inside that checkout.
Until allocation, use the tmux pane and `squeue -j 14243614`.

Execution ownership: the assistant continues Direction 3 independently of
Direction 2. Establish the GSM480 result first, then MBPP277, rule-based SC
combinations, repeated context updates and finally a validated suffix adapter.
Keep one GPU/model across follow-up probes, preserve null/failure outcomes and
request user action only for authentication, quota or other external blockers.
