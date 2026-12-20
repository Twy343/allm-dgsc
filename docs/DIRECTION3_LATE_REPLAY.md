# Late delivery repair on a fresh worker

**Job 14541052 was pending on priority at the December 20 check.** It requests one H100, 16 CPUs and 72 GiB for 1h45. No new model outcomes are available at submission. The job runs P7 first, then P8 and P9 in a single resident process. [Frozen design](../configs/direction3_late_replay.json) · [Worker](../scripts/direction3_late_replay.py) · [Audit](../scripts/direction3_replay_review.py)

## What happened on December 14

The [December 5 experiment](../results/direction3_context_updates/agent_noise_repair/README.md) found that restoring initial noise at the two obsolete waypoint tokens and clearing focal self-conditioning (SC) once enabled a valid detour. Each intervention alone left the plan blocked. This was one delivery problem.

Job 14278521 hit the storage quota during validation. Job 14404326 passed its storage and model checks and wrote 17 validated conditions before the final completeness audit exited with code 1. We verified all 102 referenced files. The two late groups were ineligible, leaving nine conditions unmeasured.

- All 17 final answers and correctness labels agreed with the earlier worker. None of the 17 full state and trace hashes agreed. The six math conditions stopped at 27, compared with 23, 33 or 37 previously. The 11 delivery conditions had the same stop steps as before. Early reset still enabled the detour. Late reset and explicit notice still failed.
- For the open-road source, both workers had the same prompt tokens, prefix KV hash, all ten exported focal trace arrays and accepted A tokens at positions 23 and 40. The initial noise IDs were 152913 and 22277. The **terminal full-batch** digest changed from `e8a22482…` to `27a47083…`. The original eligibility check compares this digest before checking the two sites. It correctly excluded both groups.
- For the fresh closed-road baseline, the prompt tokens agreed and the KV hashes differed. The first sample differed at four focal positions, with one different acceptance decision. The final decoded plan agreed. The archived focal arrays cannot distinguish changes in non-focal members from changes to unexported model state. The initiating cause remains unresolved. Identical answers alone cannot establish exact replay.

[Per-condition comparison and array counts](../results/direction3_validation/replay_comparison_14404326.json) · [Original eligibility logic](../exp_code/dynamic_revision/known_cases.py)

## Prospective test

The [registered 26-condition plan](../configs/dynamic_revision_agent_verify.json) stays unchanged. The new experiment runs only the nine late conditions per eligible world. No CSV or saved model output is restored as GPU state.

| Package | Preferred open route | Closure | New optimal route |
|---|---|---|---|
| P7, original | S → A → G | A → G | S → B → G |
| P8, reversed costs | S → B → G | B → G | S → A → G |
| P9, three routes | S → C → G | C → G | S → D → G |

P8 tests whether the result depends on detouring toward B. P9 adds a more expensive third feasible path via E. Within a world only the edge's open flag changes. The first three batch members, focus index 3, seed 300000, step 3, native sampler and stopping remain fixed. The two new prompts are a small transfer check within the same task family.

1. Before any intervention, generate the open-road source twice from fresh prefills. Each must pass native output parity and exact restored state and trace replay. Require matching terminal and step-3 signatures and prefix KV across the prefills. Log per-member state hashes. Mismatch stops collection.
2. Require an active optimal step-3 plan with exactly two accepted single-token mentions of the old intermediate node. P7 must additionally match the original visible plan, positions, old IDs and initial noise. Verify that a fresh closed-world generation succeeds. Record ineligible worlds without moving the breakpoint or adding replacements.
3. On P7, run the original source eligibility check unchanged. Test the live step-3 signature against all nine archived journal keys. Check source and updated KV and terminal signatures against each earlier worker. **If the historical identity fails, the prespecified within-worker experiment is separate evidence.** Its source is locked to the first unedited prefill. It cannot complete the historical job retroactively.
4. Compare open and closed contexts, unchanged and locally re-noised canvas, and retained and reset SC. Noise is the original random input from the two old waypoint positions. SC reset clears the focal feedback once. The requested route is never inserted. The ninth branch repeats the closed joint intervention exactly.
5. Score the emitted actions in the [delivery sandbox](../exp_code/dynamic_revision/agent_world.py). A joint-only repair requires successful minimum-cost delivery after the joint edit, failure of both single edits and the unedited closed control, and valid deliveries in all four open controls. Require exact state and trace equality for the repeat. Report all eight outcomes even if this pattern fails. Recovery of historical final states is a separate comparison. The nine branches are correlated.

## Execution and evidence

The launch uses the registered source at `5467d3631ff4ab6ad4b90d37e27f0b60ff13054e`, with all 238 model and experiment Python hashes verified. The model loader, sampler and branch logic are unchanged. Preflight checks the declared checkpoint manifest, tokenizer digest, dependencies, one free H100 and the CPU callback backend. It does not rehash the full checkpoint payload. The worker seeds a private node-local directory with 362 data-only XLA per-fusion tuning records from the original project and compiles its own executables. Cache reuse and its effect on reproducibility remain unverified.

The CPU checks passed 74 existing tests and 10 launcher and replay tests. An archived-output fixture checked scoring, hash failures and the distinction between a new source and the historical one. Storage probes tested durable and local writes. A launcher smoke test checked the CPU rejection and exit-code propagation. The execution bundle records the [launcher](../scripts/direction3_followup.sbatch), source and tuning digests, prompts and submission receipt. The tests establish implementation behavior only.

~~~bash
study=/insomnia001/home/wt2358/projects/direction3-late-replay-20261220-Xe0V0gjd
squeue --start -j 14541052 -o '%i %T %S %R'
sacct -X -j 14541052 -o JobID,State,ExitCode,Elapsed,Start,End,NodeList
# After allocation
tail -n 25 "$study"/slurm-14541052.{out,err}
cat "$study"/{status,progress}.json
~~~

Each world writes its own journal, native gates, independent source fingerprints, branch data and validation records. Completed worlds also have `arms.csv` and `report.json`. The first report includes historical identity checks. The launcher records a nonzero exit on invalid parity or incomplete required branches. Inspect eligibility even when Slurm reports completion.

To verify a completed world on CPU without rewriting any evidence, run the following from the frozen source directory.

~~~bash
cd "$study/source"
py=/insomnia001/depts/edu/users/wt2358/envs/allm-direction2/bin/python
export PYTHONPATH="$PWD:$PWD/dg:$PWD/tests" JAX_PLATFORMS=cpu
"$py" -B -m unittest test_direction3_late_replay test_direction3_followup_batch
"$py" -B - "$study" <<'PY'
import sys
from pathlib import Path
from scripts.direction3_replay_review import audit, read
root = Path(sys.argv[1])
for name, status in read(root / 'progress.json').items():
    if status['status'] == 'validated':
        result = audit(root / name)
        if result != read(root / name / 'report.json'):
            raise ValueError('Report changed for ' + name)
        print(name, result['result'], result['references'])
    else:
        print(name, status)
PY
~~~

## Rebuild the submitted inputs on CPU

Run from a full checkout with access to the Insomnia checkpoint and the original project's per-fusion records. The [preparation script](../scripts/freeze_direction3_replay.py) checks the 497 source and evidence files, 362 tuning records, launcher and tokenizer against the submitted fingerprints. It creates a fresh directory for the inputs and leaves the queued job alone. Keep the helper outside the pinned source tree.

~~~bash
set -euo pipefail
repo=$(git rev-parse --show-toplevel)
cd "$repo"
py=/insomnia001/depts/edu/users/wt2358/envs/allm-direction2/bin/python
ckpt=/insomnia001/depts/edu/users/yc4953/models/diffusiongemma-26B-A4B-it
tuning=/insomnia001/depts/edu/users/yc4953/hf_cache/jax_revision/xla_gpu_per_fusion_autotune_cache_dir
copy=$(mktemp -d "$HOME/direction3-replay-check-XXXXXXXX")
mkdir "$copy/source"
git archive 5467d3631ff4ab6ad4b90d37e27f0b60ff13054e configs datasets dg exp_code scripts tests \
  results/direction3_context_updates/agent_noise_repair | tar -xf - -C "$copy/source"
cp configs/direction3_late_replay.json "$copy/source/configs/"
cp scripts/direction3_{followup,late_replay,replay_review}.py "$copy/source/scripts/"
cp tests/test_direction3_{followup_batch,late_replay}.py "$copy/source/tests/"
cp scripts/direction3_followup.sbatch "$copy/"
cd "$copy/source"
export PYTHONPATH="$PWD:$PWD/dg:$PWD/tests" JAX_PLATFORMS=cpu PYTHONNOUSERSITE=1
"$py" -B "$repo/scripts/freeze_direction3_replay.py" --checkpoint "$ckpt" --tuning "$tuning"
sha256sum "$copy/lock.json"
~~~

The lock for job 14541052 has SHA-256 `a2ad9d1f64f9b97ed32e603b9e31ff83ce98e4799a82c8b4e826b50763b9131b`. It includes the original tuning path and Python build. The launcher takes the study directory, Python executable, checkpoint directory and `--late-replay` in that order. Omitting the flag selects the earlier 26-condition study.
