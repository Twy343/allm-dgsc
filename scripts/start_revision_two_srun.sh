#!/bin/bash
# One host, two 48GB GPUs, one model process; never add a duplicate request.
set -euo pipefail
export SLURM_CONF=/etc/slurm/slurm.conf
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
queued_jobs=$(squeue -h -u "$USER" -n allm-revision-one,allm-revision-two)
if [[ -n "$queued_jobs" ]]; then
  echo 'An ALLM revision allocation already exists; reuse or explicitly replace it.'
  exit 1
fi
export ALLM_MODEL_SHARDS=2
echo 'Waiting for two 48GB GPUs on one node. Allocation is not generation.'
exec srun -A edu -p short,burst --qos=burst_interactive \
  --nodes=1 --ntasks=1 --gres=gpu:2 --constraint='A6000|l40|l40s' \
  -c 4 --mem=32G -t 02:00:00 --job-name=allm-revision-two \
  --pty /bin/bash scripts/run_revision_visible.sh
