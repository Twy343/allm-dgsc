"""Build the December 20 replay lock from a fresh pinned checkout, without submitting a job."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil

from exp_code.dynamic_revision.agent_world import prompt
from scripts.direction3_followup import inputs, read, require, save, sha
from scripts.direction3_late_replay import worlds
from scripts.direction3_replay_review import DESIGN


# Independent of checkout location. Both maps are taken from job 14541052's input lock.
SOURCE = 'e767298b563822328d647a6c7a4d333ca9bbd15fd296294abdda88d91d688e84'
TUNING = '5c844b320e76ab6927f2453ba0c2e9f2418e667db0aff4033d550a665c8fc1d1'
LAUNCHER = 'e9d89e8bf95edef68bbad714c6492747f8b82d5489be9f0039980a635cb188bc'
TOKENIZER = '9f318ac4dc02f8580e3f65ff0b37286e7c3d1e5d664737bb2c8ca812b5453162'


def fingerprint(checksums):
    return hashlib.sha256(json.dumps(checksums, sort_keys=True).encode()).hexdigest()


def freeze(checkpoint, tuning):
    study = Path.cwd().parent
    require(Path.cwd().name == 'source' and not (study / 'lock.json').exists()
            and not (study / 'frozen-prompts.json').exists() and not (study / 'tuning').exists(),
            'Run in a fresh study/source directory')
    source = {str(p): sha(p) for p in sorted(Path('.').rglob('*'))
              if p.is_file() and '__pycache__' not in p.parts}
    require(fingerprint(source) == SOURCE, 'Source tree differs from the submitted worker')
    plan, identities = inputs(checkpoint)
    tokenizer = sha(checkpoint / 'tokenizer.model')
    require(tokenizer == TOKENIZER, 'Tokenizer changed')
    launcher = sha(study / 'direction3_followup.sbatch')
    require(launcher == LAUNCHER, 'Launcher changed')
    design = read(DESIGN)
    pairs = {old['package']: [prompt(old), prompt(new)] for old, new in worlds(plan, design)}

    # Never import executable cache entries. Pin the complete set of per-fusion records.
    entries = {}
    for path in sorted(tuning.glob('*/*.pb')):
        relative = path.relative_to(tuning).as_posix()
        require(re.fullmatch(r'[a-f0-9]{16}/[a-f0-9]{32}\.pb', relative) and path.is_file()
                and not path.is_symlink() and path.stat().st_size < 1024, 'Unexpected tuning file')
        entries[relative] = sha(path)
    require(fingerprint(entries) == TUNING, 'Tuning data differ from the submitted worker')
    for relative, checksum in entries.items():
        target = study / 'tuning' / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(tuning / relative, target)
        require(sha(target) == checksum, 'Tuning data changed during copy')
    save(study / 'frozen-prompts.json', pairs)
    save(study / 'lock.json', dict(source=source, tuning=entries, tuning_origin=str(tuning),
        scope='Non-executable per-fusion tuning records only. Fresh local JAX executables.',
        design=design, identities=identities, tokenizer_sha256=tokenizer, launcher_sha256=launcher,
        prompts_sha256=sha(study / 'frozen-prompts.json')))
    print('Locked', len(source), 'files and', len(entries), 'tuning records', sha(study / 'lock.json'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--tuning', type=Path, required=True)
    args = parser.parse_args()
    freeze(args.checkpoint, args.tuning)
