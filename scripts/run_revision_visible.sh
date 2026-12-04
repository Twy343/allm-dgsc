#!/bin/bash
# Run inside one existing allocation; retain it after worker failure.
set -uo pipefail
export SLURM_CONF=/etc/slurm/slurm.conf
repo_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
allm_root=/insomnia001/depts/edu/users/yc4953
export CONDA_PREFIX="$allm_root/envs/allm"
export PATH="$CONDA_PREFIX/bin:$PATH"
export PYTHONNOUSERSITE=1
export PYTHONPATH="$repo_dir/dg:$repo_dir"
export TOKENIZERS_PARALLELISM=false
export JAX_PLATFORMS=cuda,cpu
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_MEM_FRACTION=.95
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export JAX_COMPILATION_CACHE_DIR="$allm_root/hf_cache/jax_revision"
export LD_LIBRARY_PATH="$(find "$CONDA_PREFIX/lib/python3.12/site-packages/nvidia" -type d -name lib -printf '%p:' 2>/dev/null)${LD_LIBRARY_PATH:-}"
cd "$repo_dir" || exit 1
log="$allm_root/logs/allm-revision-${SLURM_JOB_ID}.log"
exec > >(tee --output-error=warn -a "$log") 2>&1
printf 'ALLOCATION_READY job=%s host=%s repo=%s\n' "$SLURM_JOB_ID" "$(hostname)" "$repo_dir"
nvidia-smi
echo 'CPU_TINY_CONTEXT_GATE_START; this is not checkpoint generation.'
JAX_PLATFORMS=cpu python -m unittest discover -s tests -p test_dynamic_revision_integration.py -v || {
  echo 'CPU_TINY_CONTEXT_GATE_FAILED; allocation retained for diagnosis.'
  exec /bin/bash --noprofile --norc -i
}
python -m exp_code.dynamic_revision.run --plan configs/dynamic_revision_context_block.json --validate-only || {
  echo 'CONFIG_VALIDATION_FAILED; allocation retained for diagnosis.'
  exec /bin/bash --noprofile --norc -i
}
if python -u -m exp_code.dynamic_revision.run \
    --plan configs/dynamic_revision_context_block.json \
    --model-shards "${ALLM_MODEL_SHARDS:-1}" \
    --checkpoint "$allm_root/models/diffusiongemma-26B-A4B-it" \
    --output "outputs/revision-suite-${SLURM_JOB_ID}"; then
  echo 'Explicit resident-console exit; allocation will end.'
else
  worker_exit=$?
  echo "WORKER_ERROR exit=$worker_exit; allocation retained in recovery shell."
  echo 'Python weights may be lost; diagnose before exiting this allocation.'
  exec /bin/bash --noprofile --norc -i
fi
