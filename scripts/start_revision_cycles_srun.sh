#!/bin/bash
set -euo pipefail
export SLURM_CONF=/etc/slurm/slurm.conf
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
prior_job=${1:?Pass the current allocation job ID}
[[ "$prior_job" =~ ^[0-9]+$ ]] || exit 1
if [[ -n "$(squeue -h -u "$USER" -n allm-revision-cycles)" ]]; then
  echo 'A cycles allocation already exists; reuse it.'
  exit 1
fi
echo "Waiting for allocation $prior_job to end naturally, then one PRO6000/H100. No concurrent GPU allocation."
exec srun -A edu -p short,burst --qos=burst_interactive --gres=gpu:1 \
  --constraint='R6000|h100' --dependency="afterany:$prior_job" \
  -c 4 --mem=32G -t 01:30:00 --job-name=allm-revision-cycles \
  --pty /bin/bash scripts/run_revision_cycles_visible.sh
