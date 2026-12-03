# Direction 3: first checkpoint run

Updated December 3, 2026, 17:28 EST. **Pending; no model generation yet.**

- Job: `14243614`, one GPU, 30 minutes, `short,burst`, allowed
  `burst_interactive` QoS; PRO 6000 or H100 only.
- Both PRO 6000 nodes are drained; all six H100 GPUs are allocated.
  At the recorded check, Slurm estimated December 5, 05:05 EST. This is a
  mutable scheduling estimate, not a promised start time.
- Isolated checkout: `/insomnia001/depts/edu/users/yc4953/projects/allm-dgsc-revision-20261203`.
  Other projects and the older ALLM working tree are untouched.
- Plan: `configs/dynamic_revision_first.json`, inventory only, one update:
  available20/quote100 to available16/quote80; shop name unchanged.
- Compare fresh target, unchanged context, prefix/SC reuse and prefix/SC reset;
  active updates after steps2/4 plus an explicit reopened episode.
- Twelve protocol tests pass in the server environment. Model gates remain pending.

The queued srun launches the visible worker automatically. Weights stay resident
for follow-up commands after the first case; ordinary case failures retain them.
No duplicate allocation, weight download or recurring monitor was started.

```bash
tmux attach -t allm-revision-one
```

Attach on `2402-login-001`, the submission host. The gateway can route a new SSH
connection to another login node, whose tmux socket will not show this session.

Once allocated, log: `/insomnia001/depts/edu/users/yc4953/logs/allm-revision-14243614.log`.
Output: `outputs/revision-inventory-14243614` inside the isolated checkout.
Until allocation, use the tmux pane and `squeue -j 14243614`.
