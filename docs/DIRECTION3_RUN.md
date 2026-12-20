# Direction 3: execution and findings

H100 job **14262421** reached its three-hour Slurm limit at 22:03 EST on December 5, 2026. Its two workers had already completed the registered follow-up. The first worker saved 17 conditions and its recovery worker saved nine. All 26 journal entries passed validation and all 156 referenced artifacts matched their recorded SHA-256 digests. The conditions reuse two focal prompts and seeds. [Archived evidence](../results/direction3_context_updates/README.md) · [Final registered plan](../configs/dynamic_revision_agent_verify.json)

The December 14 retry **14404326** validated 17 of 26 conditions. The remaining nine failed the full-source eligibility check before editing. Job **14541052** was queued on December 20 for a separate late-repair study with two additional worlds. [Diagnosis, design and monitoring](DIRECTION3_LATE_REPLAY.md) · [Original pre-submission checks](../results/direction3_validation/followup_preflight_14278521.json)

## Findings from job 14262421

- Fixed-time math updates after5/12/19 produce observed13->11->13. Retained
  SC stabilizes those answers at9/17/28; boundary resets at9/18/25. The initial
  old11 is not yet visible before5. Same-context rebind and gated counterparts
  match their controls exactly. Final arithmetic and unchanged yellow9 checked.
- A simple delivery task changes ONLY A->G's open flag. Early state replacement
  retains an obsolete A plan; one SC reset enables B. Late state replacement,
  late SC reset alone, and an explicit notice all fail after a valid plan exists.
- At that SAME late source, two-site initial noise PLUS one global focal SC
  reset produces B and valid delivery. Each alone fails. Open-road controls
  recover A, and an exact joint repeat matches full state/trace. All eight
  factorial cells run in the same recovery worker, preserving native time,
  RNG and stopping; no correct B token is inserted.

[Evidence index](../results/direction3_context_updates/README.md) and
[exact prompt pairs](DIRECTION3_PROMPT_EXAMPLES.md). Agent actions execute in
sandbox state copies after generation. This is a controlled application
illustration and a limitation of bare updates, not broad reliability or a live
agent benchmark. SC reset clears all focal feedback once; only canvas noise
is localized to positions23/40.

## Record counts and recovery

Initial worker: eight core branches plus nine exploratory controls =17.
An idle plan requested the new noise operator before its loaded validator
supported it. The uncaught command exception ended Python; GPU remained in
its allocation shell. Recovery reloaded weights once and verified all17
completed artifact sets. The console now catches ordinary command errors and
retains its model object. CPU14271983 passed32 mechanism/oracle checks;
the console guard has a separate passing regression test.

Recovery worker: five selective-noise branches (including exact repeat), then
four same-worker no-noise controls =9. Source state/trace, old/new prefix KV,
checkpoint identity and hardware match; native output/replay gates pass again.
The native original agent plan is valid at3, stops4; successful joint repair
is valid at4 and stops5. Failed and delayed continuations remain recorded.

## Original data and the replication

The original and recovery journals are in `outputs/revision-cycles-14262421/` and `outputs/revision-noise-recovery-14262421/` under the original revision-suite checkout. Job 14243614 ended at its two-hour limit with 32 archived branch records. Its broader unfinished inventory is outside the scope of the December 6 replication.

Job **14278521** loaded the checkpoint on an H100 and reached GSM480 denoising step 36. Writes to the JAX cache and Slurm stdout on the shared `edu` fileset returned `EDQUOT`. The process exited during validation with zero of 26 conditions complete. The failed attempt and its logs remain in `outputs/direction3-followup-20261206-112229-cHWD/`.

Recovery job **14404326** wrote durable evidence under `/insomnia001/home/wt2358/projects/direction3-quota-retry-20261214-NLyS` and used private node-local compilation storage. Storage and native parity checks passed. The completeness audit exited with code 1 because both late groups recorded `noise_replay_source_identity_mismatch`. All 17 measured final answers agreed with the reference and all six math stop steps changed. The [comparison](../results/direction3_validation/replay_comparison_14404326.json) and [late follow-up](DIRECTION3_LATE_REPLAY.md) separate those measurements from the nine unobserved conditions.

### Reproduce the earlier 26-condition worker

Job 14278521 uses a snapshot of commit `5467d3631ff4ab6ad4b90d37e27f0b60ff13054e`. All 238 experiment and model Python source hashes match the original recovery process. The reference and replication environments report JAX/jaxlib 0.11.2, Flax 0.12.10 and NumPy 2.5.4. The original ran Python 3.12.15 and the replication uses 3.12.16. The preflight checks the declared checkpoint manifest and its internal digest. It records the scope of that identity check separately from payload verification. The original three-hour application timer is the only plan value the batch wrapper replaces. [Reference process identity](../results/direction3_context_updates/agent_noise_repair/provenance/session.json)

From this review branch, prepare a fresh directory with the published source before running the worker. Job 14541052 has its own frozen inputs and does not require another submission. The final command below is for a future independent run after checking both collaborators' queues for an equivalent job.

```bash
set -e -o pipefail
repo=$(git rev-parse --show-toplevel)
cd "$repo"
pin=5467d3631ff4ab6ad4b90d37e27f0b60ff13054e
py=/insomnia001/depts/edu/users/wt2358/envs/allm-direction2/bin/python
checkpoint=/insomnia001/depts/edu/users/yc4953/models/diffusiongemma-26B-A4B-it
study=$(mktemp -d "/insomnia001/home/wt2358/projects/direction3-followup-XXXXXXXX")
mkdir "$study/source"
git archive "$pin" configs datasets dg exp_code scripts tests \
  results/direction3_context_updates/agent_noise_repair/provenance/session.json | tar -xf - -C "$study/source"
cp scripts/direction3_followup.py scripts/direction3_followup.sbatch "$study/"
cd "$study/source"
export PYTHONPATH="$PWD:$PWD/dg:$PWD/tests" JAX_PLATFORMS=cpu PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
"$py" -B "$study/direction3_followup.py" check --study "$study" --checkpoint "$checkpoint"
"$py" -B -m unittest -v test_dynamic_revision_protocol test_dynamic_revision_integration \
  test_known_revision_cases test_revision_suite test_resident_command_failure
squeue -h -u wt2358,yc4953 -o '%i %u %j %T'
sbatch --parsable --chdir="$study/source" --output="$study/slurm-%j.out" --error="$study/slurm-%j.err" \
  "$study/direction3_followup.sbatch" "$study" "$py" "$checkpoint"
```
