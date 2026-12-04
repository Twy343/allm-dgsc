# Direction 3: context updates and controlled correction

**Status:** development code; 12 CPU protocol tests pass. No real-checkpoint
Direction 3 gate or model result yet. Suffix clamping and positional adapters
remain unimplemented here.

## Design

The queued suite reuses six known-correct GSM8K/MBPP cases and original batches.
See [suite design](../../docs/DIRECTION3_SUITE.md) and
`configs/dynamic_revision_suite.json`. Inventory/itinerary/billing remain
optional development probes.

Test whether new external information updates an existing answer, and whether
old SC helps revision or preserves stale content. Optional inventory, itinerary
and billing snapshots provide exact field oracles without future-state leakage.
These short JSON tasks are development checks, not the first model experiment.

| Mode | State transition |
| --- | --- |
| Active | Refill prefix KV/masks/positions after step t; preserve canvas, RNG, step, schedule and done. First effect: t+1. |
| Reopen | Require natural convergence; start a labelled step0 episode with target-context RNG and old canvas. |

Compare fresh generation, unchanged-context continuation/reopening, new prefix
with old SC, and new prefix with SC reset. Reuse/reset share the same source and
new KV. Initial active updates occur at steps 2/4; early stops are recorded as
missed triggers. Reopening resets the noise schedule and may disrupt old text.
The optional JSON runner pairs adjacent snapshots from fresh previous-context
answers. The known-case suite additionally supports a predeclared context
reversion during an active branch; it never clears a native stop to force delivery.

## Code

| File | Responsibility |
| --- | --- |
| `protocol.py` | Snapshot oracles, answer parsing, field scoring and state transitions. |
| `context.py` | Full prefix prefill, context-bound forks and trace exports. |
| `rules.py` | Accepted-token triggers and transactional SC recipes. |
| `run.py` | One weight load, native/replay gates, paired cases and resident retry console. |
| `known_cases.py` | Original batch4 task updates, anchor eligibility and task-specific scoring. |
| `../../configs/dynamic_revision.json` | Three editable snapshot cases. |
| `../../configs/dynamic_correction_recipe.json` | MBPP277 correction design; hooks only, not an automated model run. |

Each context must pass native fresh-canvas parity and exact restored-state/trace
replay. An unchanged-context active fork must also reproduce its source exactly.
Source answers must naturally stop and pass their field oracle. Record skipped
sources and unfired triggers; do not silently replace them. Ordinary case errors
retain the model and create a new attempt on retry.

## Rule-based combinations

Declare the event, latest allowed step, edited region, strength and duration
before running. Trigger on actual accepted tokens, not argmax alone. An event
at native stop requires a separate reopen condition. Compare correction/no
correction with/without an SC edit; add position edits only through a validated
adapter. A pulse and repeated forcing are separate conditions.

MBPP277's key/value to k/v rename is equivalent code under the original task.
Adding a naming contract afterward tests a new requirement. To test an existing
violation, include the contract before the SC edit and establish a new baseline.
Always retain the no-correction branch to distinguish natural recovery.

A future fixed suffix region draws on
[interactive radiology infilling](https://arxiv.org/abs/2607.01436).
It needs pre-forward clamping, explicit forced-token traces and a declared
stopping policy. Forced content must not count as model acceptance or answer
correctness. A one-off canvas write is not fixed conditioning.

## Run

```bash
python -m exp_code.dynamic_revision.run --validate-only
python -m unittest discover -s tests -p test_dynamic_revision_protocol.py -v
```

On an existing GPU allocation in the allm environment:

```bash
python -m exp_code.dynamic_revision.run --plan configs/dynamic_revision_known.json --checkpoint /path/to/diffusiongemma-26B-A4B-it --case gsm480_blue_update --output outputs/revision-known-01
```

Default execution retains weights afterward: `status`, `run CASE_ID`, `quit`.
`--batch` explicitly exits after the planned cases. The script never requests a
GPU; Slurm expiry still applies. Checkpoint verification currently covers manifest
self-consistency, not rehashing every weight payload.

Exports include source/prompt/KV identities, gates, step/token/entropy/mask CSVs,
field scores and failures. Active traces label their pre-update prefix. Compare
active and reopened steps separately; instrumented timings are not throughput.
Field correctness does not certify a complete reasoning trace. Prefix length
changes can shift canvas positions; record offsets and add matched controls.
