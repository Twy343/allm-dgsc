#!/bin/bash
# Recover inside the retained allocation; never submit another GPU job.
set -uo pipefail
export SLURM_CONF=/etc/slurm/slurm.conf
repo_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
allm_root=/insomnia001/depts/edu/users/yc4953
export CONDA_PREFIX="$allm_root/envs/allm"
export PATH="$CONDA_PREFIX/bin:$PATH"
export PYTHONNOUSERSITE=1
export PYTHONPATH="$repo_dir/dg:$repo_dir"
export MALLOC_ARENA_MAX=2
cd "$repo_dir" || exit 1
exec > >(tee --output-error=warn -a "$allm_root/logs/allm-revision-recovery-${SLURM_JOB_ID}-1.log") 2>&1
echo 'RECOVERY_ALLOCATION_REUSED; old worker died; weights must be restored once.'
JAX_PLATFORMS=cpu python -m unittest discover -s tests -p test_dynamic_revision_integration.py -v || {
  echo 'RECOVERY_CPU_GATE_FAILED; GPU allocation remains in the parent shell.'
  exit 1
}
python -u -m exp_code.dynamic_revision.run \
  --plan configs/dynamic_revision_h100.json --model-shards 1 \
  --checkpoint "$allm_root/models/diffusiongemma-26B-A4B-it" \
  --resume-from "outputs/revision-suite-${SLURM_JOB_ID}" \
  --output "outputs/revision-recovery-${SLURM_JOB_ID}-1"
worker_exit=$?
echo "RECOVERY_WORKER_EXIT=$worker_exit; parent allocation shell retained."
exit "$worker_exit"
