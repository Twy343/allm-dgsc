"""Summarize validated resident-run branches, including null outcomes and delivery.

Run on CPU: python -m scripts.review_dynamic_revision RUN_DIR --output REPORT_DIR
"""
import argparse
import csv
import json
import hashlib
from pathlib import Path


def truth(value):
    return str(value).lower()=='true'


def review(root):
    root=Path(root)
    session=json.loads((root/'session.json').read_text(encoding='utf-8'))
    active=root/'active_plan.json'
    plan=json.loads(active.read_text(encoding='utf-8')) if active.exists() else session['plan']
    versions={}
    plans=[session['plan'],plan]
    plans.extend(json.loads(p.read_text(encoding='utf-8'))['plan'] for p in sorted(root.glob('plan-update-*.json')))
    for previous in plans:
        for case in previous['cases']:
            versions.setdefault(case['id'],{})[json.dumps(case,sort_keys=True)]=case
    journal_path=root/'completed_conditions.json'
    entries=json.loads(journal_path.read_text(encoding='utf-8')) if journal_path.exists() else {}
    rows=[]
    for entry in entries.values():
        record=entry['record']
        branch=(root/record['branch']).resolve()
        if not branch.is_relative_to(root.resolve()):
            raise ValueError('Branch outside run directory')
        if not entry.get('artifacts'):
            raise ValueError('Journal lacks artifact identities')
        for relative,expected in entry['artifacts'].items():
            artifact=(root/relative).resolve()
            if not artifact.is_relative_to(root.resolve()):
                raise ValueError('Artifact outside run directory')
            with artifact.open('rb') as stream:
                if hashlib.file_digest(stream,'sha256').hexdigest()!=expected:
                    raise ValueError('Artifact hash mismatch: '+relative)
        validation=json.loads((branch/'validation.json').read_text(encoding='utf-8'))
        if not validation.get('complete') or validation['status']!='passed':
            raise ValueError('Journal references an unvalidated branch')
        scenario=Path(record['branch']).parts[0].rsplit('-attempt-',1)[0]
        case_path=branch.parent/'case.json'
        if case_path.exists():
            case=json.loads(case_path.read_text(encoding='utf-8'))
        elif len(versions.get(scenario,{}))==1:
            case=next(iter(versions[scenario].values()))
        else:
            raise ValueError('Historical case definition is ambiguous; need immutable per-attempt metadata')
        condition=next(c for c in case['conditions'] if c['id']==record['condition'])
        with (branch/'semantic_steps.csv').open(encoding='utf-8-sig',newline='') as stream:
            semantic={int(r['completed_step']):r for r in csv.DictReader(stream)}
        metadata=json.loads((branch/'branch.json').read_text(encoding='utf-8'))
        with (branch/metadata['steps_csv']).open(encoding='utf-8-sig',newline='') as stream:
            steps={int(r['step_number']):r for r in csv.DictReader(stream)}
        delivery=record['delivery']
        pulses_complete=delivery['requested_pulses']==delivery['applied_pulses']
        row=dict(scenario=scenario,source_case=case['source_case'],seed=case['seed'],
            breakpoint=record['step'],condition=record['condition'],
            initial_context=condition['context'],final_context=delivery['final_context'],
            sc_policy=condition['sc'],edit_kind=condition.get('edit',{}).get('kind','none'),
            requested_pulses=delivery['requested_pulses'],applied_pulses=delivery['applied_pulses'],
            requested_context_switches=delivery['requested_context_switches'],
            applied_context_switches=len(delivery['applied_context_switches']),
            delivery_complete=pulses_complete and delivery['context_schedule_complete'],
            old_correct=record['old_requirement_score']['correct'],
            old_parseable=record['old_requirement_score'].get('parseable'),
            new_correct=record['new_requirement_score']['correct'],
            new_parseable=record['new_requirement_score'].get('parseable'),
            active_correct=record['active_requirement_score']['correct'],
            active_parseable=record['active_requirement_score'].get('parseable'),
            stop_reason=metadata['stop_reason'],focus_total_steps=record['focus_total_steps'],
            branch=record['branch'])
        for offset in (1,3,5):
            absolute=record['step']+offset
            outcome=semantic.get(absolute)
            event=steps.get(absolute)
            row[f'plus_{offset}_observed']=outcome is not None
            row[f'plus_{offset}_context']=outcome['context_label'] if outcome else None
            row[f'plus_{offset}_active_correct']=truth(outcome['correct']) if outcome else None
            row[f'plus_{offset}_parseable']=truth(outcome.get('parseable')) if outcome else None
            row[f'plus_{offset}_answer']=outcome.get('answer_json') if outcome else None
            row[f'plus_{offset}_entropy']=float(event['mean_entropy']) if event else None
            row[f'plus_{offset}_reopened']=int(event['reopened_count']) if event else None
        rows.append(row)
    rows.sort(key=lambda r:(r['scenario'],r['breakpoint'],r['condition'],r['branch']))
    queue_path=root/'queue_state.json'
    queue=json.loads(queue_path.read_text(encoding='utf-8')) if queue_path.exists() else {}
    summary=dict(validated_branch_records=len(rows),distinct_source_prompts=len({r['source_case'] for r in rows}),
        undelivered_branch_records=sum(not r['delivery_complete'] for r in rows),
        case_outcomes=queue.get('outcomes',{}),
        pending_requests=sum(len(v) for v in queue.get('pending',{}).values()),
        attempts=[dict(folder=p.name,
            status=json.loads((p/'summary.json').read_text(encoding='utf-8')).get('status') if (p/'summary.json').exists()
                   else 'recorded_failure' if (p/'failure.json').exists() else 'no_summary',
            summary_file=str((p/'summary.json').relative_to(root)) if (p/'summary.json').exists() else None)
            for p in sorted(root.glob('*-attempt-*')) if p.is_dir()],
        limitation='Configurations/retries are not independent samples. Step correctness follows the active context. Entropy/reopening cover the raw whole canvas. Final-number/function scoring does not establish full-reasoning correctness. Inspect skipped/failed attempts separately; no success rate is computed.')
    return rows,summary


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run',type=Path)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    rows,summary=review(args.run)
    args.output.mkdir(parents=True,exist_ok=True)
    (args.output/'summary.json').write_text(json.dumps(summary,indent=2)+'\n',encoding='utf-8')
    if rows:
        with (args.output/'branches.csv').open('w',encoding='utf-8-sig',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    print(json.dumps(summary,indent=2))


if __name__=='__main__':main()
