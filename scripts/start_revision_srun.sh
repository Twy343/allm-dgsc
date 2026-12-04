#!/bin/bash
set -euo pipefail
export SLURM_CONF=/etc/slurm/slurm.conf
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
queued_jobs=$(squeue -h -u "$USER" -n allm-revision-one)
if [[ -n "$queued_jobs" ]]; then
  echo 'An allm-revision-one allocation is already pending/running; reuse it.'
  exit 1
fi
echo 'Waiting for one PRO 6000 or H100. Allocation is not generation.'
exec srun -A edu -p short,burst --qos=burst_interactive --gres=gpu:1 --constraint='R6000|h100' \
  -c 4 --mem=32G -t 01:00:00 --job-name=allm-revision-one \
  --pty /bin/bash scripts/run_revision_visible.sh
