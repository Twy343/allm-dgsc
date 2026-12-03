# Direction 3: first checkpoint run

Updated December 3, 2026. **Pending; no model generation yet.**

- Job: `14243614`, one GPU, 30 minutes, `short,burst`, allowed
  `burst_interactive` QoS; PRO 6000 or H100 only.
- Both PRO 6000 nodes are drained; all six H100 GPUs are allocated.
  At the recorded check, Slurm estimated December 5, 05:05 EST. This is a
  mutable scheduling estimate, not a promised start time.
- Case-refined checkout: `/insomnia001/depts/edu/users/yc4953/projects/allm-dgsc-revision-known-20261203`.
  Other projects and the older ALLM working tree are untouched.
- The initial inventory plan was replaced before allocation. The first case is
  now GSM480 with its original batch4/seed0: Ben's blue tubes4 to8, Jasper's
  blue subtotal2 to4, yellow subtotal stays9, final11 to13.
- Plan: `configs/dynamic_revision_known.json`. Compare fresh target, unchanged
  context, prefix/SC reuse and prefix/SC reset; active steps5/10 with explicit
  anchor/acceptance eligibility. MBPP277 strict filtering is the next case.
- Twenty protocol/oracle checks and three real tiny-model CPU integration tests
  pass in the server environment. The latter exercise actual upstream prefix
  prefill, changed KV/positions, state-preserving context switches and exact
  same-context replay. Full-checkpoint gates remain pending.

The queued srun launches the visible worker automatically. Weights stay resident
for follow-up commands after the first case; ordinary case failures retain them.
No duplicate allocation, weight download or recurring monitor was started.

```bash
tmux attach -t allm-revision-one
```

Attach on `2402-login-001`, the submission host. The gateway can route a new SSH
connection to another login node, whose tmux socket will not show this session.

Once allocated, log: `/insomnia001/depts/edu/users/yc4953/logs/allm-revision-14243614.log`.
The pending job's original working directory forwards to the case-refined checkout.
Output: `outputs/revision-known-14243614` inside that checkout.
Until allocation, use the tmux pane and `squeue -j 14243614`.

Execution ownership: the assistant continues Direction 3 independently of
Direction 2. Establish the GSM480 result first, then MBPP277, rule-based SC
combinations, repeated context updates and finally a validated suffix adapter.
Keep one GPU/model across follow-up probes, preserve null/failure outcomes and
request user action only for authentication, quota or other external blockers.
