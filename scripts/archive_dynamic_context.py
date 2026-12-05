"""Archive selected completed cases after verifying their original artifact hashes."""
import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path
import shutil

from scripts.review_dynamic_revision import review


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=True)+'\n', encoding='utf-8')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--case', action='append', required=True)
    args=parser.parse_args()
    rows, summary=review(args.run)
    rows=[r for r in rows if r['scenario'] in args.case]
    if not rows:
        raise ValueError('No verified completed records for requested cases')
    dest=args.output
    if dest.exists():
        raise ValueError('Use a new archive directory')
    dest.mkdir(parents=True)
    journal=json.loads((args.run/'completed_conditions.json').read_text(encoding='utf-8'))
    selected={k:v for k,v in journal.items() if any(v['record']['branch']==r['branch'] for r in rows)}
    source_mapping={}
    for row in rows:
        source=args.run/row['branch']
        target=dest/'branches'/row['condition']
        if target.exists():
            raise ValueError('Condition names must be unique in this archive')
        target.mkdir(parents=True)
        for p in sorted(source.iterdir()):
            if not p.is_file():
                continue
            q=target/p.name
            if p.name.endswith('_tokens.csv'):
                q=q.with_suffix(q.suffix+'.gz')
                q.write_bytes(gzip.compress(p.read_bytes(), mtime=0))
                assert gzip.decompress(q.read_bytes())==p.read_bytes()
            else:
                shutil.copyfile(p, q)
            source_mapping[str(q.relative_to(dest)).replace('\\','/')]=dict(
                source=str(p.relative_to(args.run)).replace('\\','/'),
                original_sha256=hashlib.sha256(p.read_bytes()).hexdigest())
        metadata=json.loads((source/'branch.json').read_text(encoding='utf-8'))
        row['archive_dir']=str(target.relative_to(dest)).replace('\\','/')
        row['final_answer']=metadata['semantic_score']['answer']
    for p in sorted(args.run.iterdir()):
        if p.is_file() and p.suffix=='.json':
            q=dest/'provenance'/p.name;q.parent.mkdir(exist_ok=True)
            shutil.copyfile(p,q)
    for case in args.case:
        for p in args.run.glob(case+'-attempt-*'):
            for name in ('case.json','summary.json','failure.json'):
                if (p/name).exists():
                    q=dest/'attempts'/p.name/name;q.parent.mkdir(parents=True,exist_ok=True)
                    shutil.copyfile(p/name,q)
    write_json(dest/'selected_journal.json',selected)
    write_json(dest/'source_mapping.json',source_mapping)
    write_json(dest/'review_scope.json',dict(selected_cases=args.case,
        completed_branches=len(rows),distinct_prompts=len({r['source_case'] for r in rows}),
        entire_run_review=summary,source_run=args.run.name,
        evidence='All journal artifact hashes and branch validation were checked before export.'))
    with (dest/'branches.csv').open('w',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    write_json(dest/'manifest.json',{'sha256':{str(p.relative_to(dest)).replace('\\','/'):
        hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(dest.rglob('*')) if p.is_file()}})
    print(json.dumps({'branches':len(rows),'archive':str(dest)}))


if __name__=='__main__':
    main()
