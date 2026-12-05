#!/bin/bash
# Exercise the real launcher without a GPU/model. Only the worker command is mocked.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
probe_dir="$PWD/outputs/launcher-probe"
mkdir -p "$probe_dir"
export ALLM_PROBE_DIR="$probe_dir"
python() {
  if [[ "$1" == '-' ]]; then
    if [[ "$ALLM_PROBE_MODE" == gate_failure ]]; then
      cat >/dev/null
      echo 'PROBE_EXPECTED_GATE_FAILURE'
      return 1
    fi
    command python "$@"
    return
  fi
  [[ "$1" == -u && "$2" == -m && "$3" == exp_code.dynamic_revision.run ]] || return 91
  [[ "$4" == --plan && "$5" == configs/dynamic_revision_environment.json ]] || return 92
  [[ "$6" == --model-shards && "$7" == 1 ]] || return 93
  [[ "$8" == --checkpoint && "$9" == /insomnia001/depts/edu/users/yc4953/models/diffusiongemma-26B-A4B-it ]] || return 94
  [[ "${10}" == --output && "${11}" == "outputs/revision-cycles-launcher-probe-$ALLM_PROBE_MODE" ]] || return 95
  printf '%s\n' "$@" > "$ALLM_PROBE_DIR/$ALLM_PROBE_MODE.arguments"
  echo 'MOCK_WORKER_ONLY: no checkpoint loaded, no generation performed.'
  if [[ "$ALLM_PROBE_MODE" == worker_failure ]]; then return 137; fi
}
nvidia-smi() { echo 'MOCK_GPU_QUERY: launcher control-flow probe only.'; }
export -f python nvidia-smi
for mode in success worker_failure gate_failure; do
  export ALLM_PROBE_MODE="$mode"
  # The launcher's retained interactive shell consumes this exit command.
  # It is a dummy session, never the user's allocated session.
  printf 'exit\n' | SLURM_JOB_ID="launcher-probe-$mode" \
    bash scripts/run_revision_cycles_visible.sh > "$probe_dir/$mode.console" 2>&1
done
command python - <<'PY'
from pathlib import Path
import hashlib,json
root=Path('outputs/launcher-probe')
for mode,marker in [('success','CYCLES_WORKER_EXIT=0; retaining allocation shell.'),
                    ('worker_failure','CYCLES_WORKER_EXIT=137; retaining allocation shell.'),
                    ('gate_failure','CYCLES_CPU_GATE_FAILED')]:
    text=(root/(mode+'.console')).read_text()
    assert marker in text,(mode,text)
    assert '\nexit' in text,(mode,'retained shell did not consume the exit command')
    if mode=='gate_failure':
        assert not (root/(mode+'.arguments')).exists(),'Worker ran after a failed gate'
    else:
        assert 'CPU_GATE_SOURCE_IDENTITIES_VERIFIED' in text,mode
        assert (root/(mode+'.arguments')).exists(),mode
record=dict(status='passed',cases=['success','worker_failure_exit137','gate_failure_blocks_worker'],
    actual_checkpoint_executed=False,worker_mocked=True,
    launcher_sha256=hashlib.sha256(Path('scripts/run_revision_cycles_visible.sh').read_bytes()).hexdigest(),
    evidence='Actual deployed launcher; real source/dependency identity check in success/worker-failure cases; correct CLI arguments checked; dummy interactive shell retained in all cases. No live allocation was exited.')
(root/'result.json').write_text(json.dumps(record,indent=2)+'\n')
print(json.dumps(record,indent=2))
PY
