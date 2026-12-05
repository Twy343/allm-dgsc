#!/bin/bash
# A new allocation starts only after the current allocation ends naturally.
set -uo pipefail
export SLURM_CONF=/etc/slurm/slurm.conf
allm_root=/insomnia001/depts/edu/users/yc4953
repo_dir="$allm_root/projects/allm-dgsc-revision-suite-20261203"
export CONDA_PREFIX="$allm_root/envs/allm"
export PATH="$CONDA_PREFIX/bin:$PATH"
export PYTHONPATH="$repo_dir/dg:$repo_dir"
export PYTHONNOUSERSITE=1 TOKENIZERS_PARALLELISM=false
export JAX_PLATFORMS=cuda,cpu XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_MEM_FRACTION=.95 MALLOC_ARENA_MAX=2
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export JAX_COMPILATION_CACHE_DIR="$allm_root/hf_cache/jax_revision"
export LD_LIBRARY_PATH="$(find "$CONDA_PREFIX/lib/python3.12/site-packages/nvidia" -type d -name lib -printf '%p:' 2>/dev/null)${LD_LIBRARY_PATH:-}"
cd "$repo_dir" || exit 1
exec > >(tee --output-error=warn -a "$allm_root/logs/allm-revision-cycles-${SLURM_JOB_ID}.log") 2>&1
printf 'CYCLES_ALLOCATION_READY job=%s host=%s; not generation yet.\n' "$SLURM_JOB_ID" "$(hostname)"
nvidia-smi
if JAX_PLATFORMS=cpu python -m unittest discover -s tests -p test_dynamic_revision_integration.py -v; then
  python -u -m exp_code.dynamic_revision.run \
    --plan configs/dynamic_revision_cycles_first.json --model-shards 1 \
    --checkpoint "$allm_root/models/diffusiongemma-26B-A4B-it" \
    --output "outputs/revision-cycles-${SLURM_JOB_ID}"
  worker_exit=$?
  echo "CYCLES_WORKER_EXIT=$worker_exit; retaining allocation shell."
else
  echo 'CYCLES_CPU_GATE_FAILED; checkpoint experiments blocked; allocation retained.'
fi
exec /bin/bash --noprofile --norc -i
