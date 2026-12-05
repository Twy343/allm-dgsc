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
echo 'Checking the passed CPU gate source identities; no repeated CPU test suite on the GPU allocation.'
if python - <<'PY'
import hashlib,importlib.metadata,json
from pathlib import Path
gate=json.loads(Path('results/direction3_validation/cpu_agent_gate.json').read_text())
assert gate['status']=='passed' and gate['job_state']=='COMPLETED' and gate['exit_code']=='0:0'
for name,expected in gate['source_files_sha256'].items():
    assert hashlib.sha256(Path(name).read_bytes()).hexdigest()==expected,name
for name,expected in gate['dependencies'].items():
    assert importlib.metadata.version(name)==expected,name
print('CPU_GATE_SOURCE_IDENTITIES_VERIFIED',gate['slurm_job_id'],gate['tests'])
PY
then
  python -u -m exp_code.dynamic_revision.run \
    --plan configs/dynamic_revision_environment.json --model-shards 1 \
    --checkpoint "$allm_root/models/diffusiongemma-26B-A4B-it" \
    --output "outputs/revision-cycles-${SLURM_JOB_ID}"
  worker_exit=$?
  echo "CYCLES_WORKER_EXIT=$worker_exit; retaining allocation shell."
else
  echo 'CYCLES_CPU_GATE_FAILED; checkpoint experiments blocked; allocation retained.'
fi
exec /bin/bash --noprofile --norc -i
