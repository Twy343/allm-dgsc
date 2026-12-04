# Direction 3: checkpoint execution

Updated December 4, 2026. **Expanded suite passed CPU validation; GPU execution
is pending. No checkpoint generation yet.** See [suite design](DIRECTION3_SUITE.md).

- Job: `14243614`, one GPU, maximum two-hour block, `short,burst`, allowed
  `burst_interactive` QoS; PRO 6000 or H100 only.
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
  Full-checkpoint gates remain pending.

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
