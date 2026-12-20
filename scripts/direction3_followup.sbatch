#!/bin/bash
#SBATCH --job-name=d3-followup-repeat
#SBATCH --account=edu
#SBATCH --partition=burst
#SBATCH --qos=burst
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=72G
#SBATCH --time=14-00:00:00
#SBATCH --dependency=singleton
#SBATCH --no-requeue
set -euo pipefail

study=$(realpath "${1:?provide the fresh study directory}")
python=${2:?provide the absolute Python executable}
checkpoint=${3:?provide the checkpoint directory}
cd "$study/source"
export PYTHONPATH="$PWD:$PWD/dg"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false
export JAX_PLATFORMS=cuda,cpu XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=.95
export MALLOC_ARENA_MAX=2 OMP_NUM_THREADS=4
flags=(--checkpoint "$checkpoint" --study "$study")
stage=storage
scratch=
record() {
  printf '{"job_id":"%s","stage":"%s","exit_code":%s,"utc":"%s"}\n' \
    "$SLURM_JOB_ID" "$stage" "$1" "$(date -u +%FT%TZ)" > "$study/status.json.tmp"
  mv "$study/status.json.tmp" "$study/status.json"
}
finish() {
  code=$?
  trap - EXIT
  if [[ -n "$scratch" ]]; then rm -rf -- "$scratch"; fi
  record "$code"
  exit "$code"
}
trap finish EXIT
record null
for base in "${SLURM_TMPDIR:-}" /var/tmp /tmp; do
  [[ -d "$base" && -w "$base" ]] || continue
  case "$(findmnt -n -T "$base" -o FSTYPE)" in
    xfs|ext4|ext3|tmpfs) ;;
    *) continue ;;
  esac
  if scratch=$(mktemp -d "$base/direction3-${SLURM_JOB_ID}-XXXXXXXX"); then break; fi
done
[[ -n "$scratch" ]] || { echo "No writable node-local scratch" >&2; exit 1; }
export TMPDIR="$scratch/tmp" JAX_COMPILATION_CACHE_DIR="$scratch/jax"
export XDG_CACHE_HOME="$scratch/cache" CUDA_CACHE_PATH="$scratch/cuda" MPLCONFIGDIR="$scratch/mpl"
mkdir -p "$TMPDIR" "$JAX_COMPILATION_CACHE_DIR" "$XDG_CACHE_HOME" "$CUDA_CACHE_PATH" "$MPLCONFIGDIR"
"$python" -B - "$study" "$scratch" <<'PY'
import json, os, shutil, subprocess, sys, tempfile
from pathlib import Path

study, scratch = map(Path, sys.argv[1:])
evidence = {}
for role, folder, mib in [('durable', study, 256), ('scratch', scratch, 64)]:
    fs = shutil.disk_usage(folder)
    if role == 'scratch' and fs.free < 1024**3:
        raise OSError(f'Less than 1 GiB free for compilation cache in {folder}')
    with tempfile.TemporaryDirectory(dir=folder, prefix='.direction3-write-test-') as probe:
        path = Path(probe) / 'test'
        block = os.urandom(1024**2)
        with path.open('xb') as out:
            for _ in range(mib):
                out.write(block)
            out.flush()
            os.fsync(out.fileno())
        saved = path.rename(path.with_suffix('.saved'))
        with saved.open('rb') as src:
            src.seek(-len(block), 2)
            if saved.stat().st_size != mib * len(block) or src.read() != block:
                raise OSError(f'Incomplete write in {folder}')
    evidence[role] = dict(path=str(folder), free_bytes_before=fs.free, write_fsync_read_mib=mib,
                          fstype=subprocess.check_output(['findmnt', '-nT', str(folder), '-o', 'FSTYPE'], text=True).strip())
evidence.update(job=os.environ['SLURM_JOB_ID'], jax_cache=os.environ['JAX_COMPILATION_CACHE_DIR'])
temp = study / 'storage.json.tmp'
with temp.open('w') as out:
    json.dump(evidence, out, indent=2)
    out.write('\n')
    out.flush()
    os.fsync(out.fileno())
temp.replace(study / 'storage.json')
print(json.dumps(evidence), flush=True)
PY
if [[ "${4:-}" == --late-replay ]]; then
  stage=late-replay
  record null
  "$python" -B -u -m scripts.direction3_late_replay "${flags[@]}"
  stage=complete
  exit 0
fi
[[ $# == 3 ]] || { echo "Unknown study mode" >&2; exit 2; }
stage=preflight
record null
"$python" -B -u "$study/direction3_followup.py" prepare "${flags[@]}"
stage=collection
record null
"$python" -B -u -m exp_code.dynamic_revision.run --batch --model-shards 1 \
  --plan "$study/effective-plan.json" --checkpoint "$checkpoint" --output "$study/run"
stage=audit
record null
"$python" -B -u "$study/direction3_followup.py" audit "${flags[@]}"
stage=complete
