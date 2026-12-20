"""Read-only checks for the two prior H100 workers and the late delivery experiments."""
import csv
from pathlib import Path

import numpy as np

from exp_code.dynamic_revision.agent_world import evaluate
from exp_code.dynamic_revision.protocol import digest
from scripts.direction3_followup import read, require, save
from scripts.review_dynamic_revision import review


DESIGN = Path('configs/direction3_late_replay.json')
ARCHIVE = Path('results/direction3_context_updates/agent_noise_repair')
NOISE = 'agent_delivery_selective_noise'
CONTROL = 'agent_delivery_same_worker_controls'
ATTEMPT = NOISE + '-attempt-01'


def identities(folder):
    result = {}
    for label in ('original', 'updated'):
        gate = read(folder / f'{label}_gate.json')
        require(gate['status'] == 'passed' and gate['native_canvas_equal']
                and gate['restored_state_and_trace_equal'], 'Missing native parity')
        result[label + '_state'] = gate['state_trace_sha256']
        result[label + '_kv'] = read(folder / f'{label}_context.json')['prefix_kv_sha256']
    return result


def compare_prior(retry):
    """Use the archived raw hashes, not the scheduler exit code, to verify usable evidence."""
    root = retry / 'run'
    rows, summary = review(root)
    require(len(rows) == 17 and not summary['undelivered_branch_records'], 'Unexpected retry records')
    def key(entry):
        r = entry['record']
        return Path(r['branch']).parts[0].split('-attempt-')[0], r['step'], r['condition']

    original = {key(e): e for folder in ('environment_initial', 'agent_boundaries')
                for e in read(ARCHIVE.parent / folder / 'selected_journal.json').values()}
    current = {key(e): e for e in read(root / 'completed_conditions.json').values()}
    require(len(original) == len(current) == 17 and current.keys() == original.keys(), 'Different conditions')
    comparisons = []
    for k, e in current.items():
        before, after = original[k]['record'], e['record']
        status = read(root / after['branch'] / 'validation.json')
        require(status['state_sha256'] == e['state_sha256'], 'Invalid retry state hash')
        comparisons.append(dict(case=k[0], step=k[1], condition=k[2],
            answer_equal=before['active_requirement_score']['answer'] == after['active_requirement_score']['answer'],
            correctness_equal=before['active_requirement_score']['correct'] == after['active_requirement_score']['correct'],
            state_equal=original[k]['state_sha256'] == e['state_sha256'],
            stops=[before['focus_total_steps'], after['focus_total_steps']]))
    for cid in (NOISE, CONTROL):
        reason = read(root / (cid + '-attempt-01') / 'eligibility-3.json')
        require(reason == dict(eligible=False, reason='noise_replay_source_identity_mismatch'), 'Different exclusion')
    refs = read(DESIGN)['reference_jobs']
    a, b = ARCHIVE / 'attempts' / ATTEMPT, root / ATTEMPT
    require(identities(a) == refs['14262421'] and identities(b) == refs['14404326'], 'Reference drift')
    differences = {}
    for tag, name in [('original', 'original'), ('updated', 'fresh_target')]:
        old, new = [read(d / f'{tag}_context.json') for d in [a, b]]
        for field in ('seed', 'prompts', 'rendered_prompts', 'prompt_token_sha256', 'canvas_start_positions'):
            require(old[field] == new[field], 'Changed input ' + field)
        files = [d / name / 'agent-delivery-P7.npz' for d in (ARCHIVE / 'baselines', b)]
        with np.load(files[0]) as x, np.load(files[1]) as y:
            require(x.files == y.files and all(x[k].shape == y[k].shape for k in x.files), 'Trace dimensions changed')
            differences[name] = {k: [int(np.count_nonzero(i != j)) for i, j in zip(x[k], y[k])] for k in x.files}
            if tag == 'original':
                sites = [dict(position=i, noise_token_id=int(y['before'][0,i]), old_token_id=int(y['after'][2,i]),
                              accepted=bool(y['accepted'][2,i])) for i in (23, 40)]
    return dict(comparisons=comparisons, validated_retry_files=sum(len(e['artifacts']) for e in current.values()),
                references=refs, unequal_focal_elements_per_step=differences, retry_sites=sites,
                scope='The saved NPZ contains only the focus. It cannot reconstruct full state or isolate a compiler cause.')


def journal_key(run_id, case, condition, snapshot, kv):
    return digest(dict(run=run_id, scenario=digest(case), step=3, condition=condition,
                       source_snapshot=snapshot, prefix_KV=kv))


def historical_snapshot(snapshot):
    """Test a live step-3 candidate against the original journal without reconstructing tensors."""
    folder = ARCHIVE / 'provenance'
    run_id = digest(read(folder / 'session.json'))
    plan = read(folder / 'active_plan.json')
    entries = read(folder / 'completed_conditions.json')
    ref = read(DESIGN)['reference_jobs']['14262421']
    keys = []
    for case in plan['cases'][-2:]:
        for cond in case['conditions']:
            kv = ref['original_kv' if cond['context'] == 'old' else 'updated_kv']
            keys.append(journal_key(run_id, case, cond, snapshot, kv))
    return len(keys) == 9 and set(keys) == set(entries)


def outcome(arms):
    """Keep the repeat out of the eight-cell comparison."""
    joint = arms['closed_noise_reset']['valid']
    singles = {k: arms[k]['valid'] for k in ('closed_noise_reuse', 'closed_keep_canvas_reset')}
    open_ok = all(arms[k]['valid'] for k in
                  ('open_keep_canvas_reuse','open_keep_canvas_reset','open_noise_reuse','open_noise_reset'))
    base = arms['closed_keep_canvas_reuse']['valid']
    return dict(joint_valid=joint, singles=singles, unedited_closed_valid=base,
                all_open_preserved=open_ok, joint_only_repair=joint and not base and not any(singles.values()) and open_ok)


def audit(root):
    """Recompute the nine outcomes from saved text, world, hashes and full-source journal keys."""
    rows, summary = review(root)
    session = read(root / 'session.json')
    p = session['plan']
    pre = read(root / 'calibration.json')
    replay = read(root / 'reprefill.json')
    require(pre == replay, 'Independent source reconstruction changed')
    cases = {c['id']: c for c in p['cases']}
    expected = {a['id']: (c, a) for c in cases.values() for a in c['conditions']}
    journal = read(root / 'completed_conditions.json')
    require(len(rows) == len(journal) == len(expected) == 9
            and {r['condition'] for r in rows} == set(expected), 'Missing or duplicate arm')
    require(all(r['delivery_complete'] and r['breakpoint'] == 3 for r in rows), 'Incomplete delivery')
    require(set(summary['case_outcomes'].values()) == {'completed'}, 'Incomplete case')
    arms, sources = {}, set()
    for name, (case, cond) in expected.items():
        case_dir = root / (case['id'] + '-attempt-01')
        require(read(case_dir / 'eligibility-3.json')['eligible'], 'Ineligible branch')
        ids = identities(case_dir)
        sources.add(tuple(sorted(ids.items())))
        require(ids['original_state'] == pre['terminal'] and ids['original_kv'] == pre['kv'], 'Source changed')
        kv = ids['original_kv' if cond['context'] == 'old' else 'updated_kv']
        key = journal_key(digest(session), case, cond, pre['snapshot'], kv)
        entry = journal[key]
        record = entry['record']
        path = root / record['branch']
        require(path.parent == case_dir and record['step'] == 3 and record['condition'] == name,
                'Mislabeled condition')
        validation = read(path / 'validation.json')
        require(validation['state_sha256'] == entry['state_sha256'], 'State digest mismatch')
        data = read(path / 'branch.json')
        update = data['edits'][0]
        require(update['context_label'] == cond['context'] and update['target_prefix_kv_sha256'] == kv
                and update['source_canvas_sha256'] == pre['canvas'] and update['sc_policy'] == cond['sc'],
                'Different fork')
        noise = [e['sites'] for e in data['edits'] if e['kind'] == 'restore_initial_noise']
        require(noise == ([pre['sites']] if cond.get('edit') else []), 'Wrong noise dose')
        world = case[cond['context'] + '_target']['world']
        score = evaluate(data['decoded_canvas'], world)
        require(score == record['active_requirement_score']['details']
                and data['stop_reason'] in ('adaptive', 'cap'), 'Oracle or stop mismatch')
        arms[name] = dict(valid=score['correct'], route=score['answer'], reason=score['status'],
                          cost=score.get('executed_cost'), stop=record['focus_total_steps'],
                          stop_reason=data['stop_reason'], signature=entry['state_sha256'])
    require(len(sources) == 1, 'Prefix or target changed between the two case groups')
    require(arms['closed_noise_reset_repeat'] == arms['closed_noise_reset'], 'Joint repeat drift')
    require(arms['open_keep_canvas_reuse']['signature'] == pre['terminal'], 'Unchanged fork drift')
    refs = read(DESIGN)['reference_jobs']
    pair = dict(sources.pop())
    checks = {}
    if session['world'] == 'P7':
        checks = {job: {key: pair[key] == val for key, val in ref.items()} for job, ref in refs.items()}
        checks['original_step3_journal'] = historical_snapshot(pre['snapshot'])
        checks['exact_archival_inputs'] = all(checks['14262421'].values()) and checks['original_step3_journal']
        prior = read(ARCHIVE / 'provenance/completed_conditions.json')
        checks['original_final_state_matches'] = {
            e['record']['condition']: arms[e['record']['condition']]['signature'] == e['state_sha256']
            for e in prior.values()}
    return dict(world=session['world'], status='validated', conditions=9, arms=arms, result=outcome(arms),
                references=checks, context_identities=pair, validated_files=sum(len(e['artifacts']) for e in journal.values()))


def write_report(root):
    report = audit(root)
    save(root / 'report.json', report)
    with (root / 'arms.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['arm', *next(iter(report['arms'].values()))], lineterminator='\n')
        writer.writeheader()
        for name, row in report['arms'].items():
            writer.writerow(dict(arm=name, **row))
    return report
