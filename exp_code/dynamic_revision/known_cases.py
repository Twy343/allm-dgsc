"""Reuse verified GSM480/MBPP277 tasks without changing baseline format."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
import time
import traceback

from exp_code.common.debug_config import resolve_batch
from exp_code.baselines.scoring import score_gsm8k


def validate_plan(plan):
    if plan['protocol'] != 'existing-context-updates-v1':
        raise ValueError('Unknown existing-case protocol')
    if (plan['canvas_length'], plan['max_denoising_steps'], plan['cache_length'],
            plan['max_new_tokens']) != (256, 48, 4096, 1024):
        raise ValueError('Preserve original sampler dimensions')
    config_bytes = Path(plan['source_run_config']).read_bytes()
    if hashlib.sha256(config_bytes).hexdigest() != plan['source_run_config_sha256']:
        raise ValueError('Original prompt/batch configuration changed')
    config = json.loads(config_bytes)
    ids = [case['id'] for case in plan['cases']]
    if not ids or len(ids) != len(set(ids)) or any(not re.fullmatch(r'[A-Za-z0-9_-]+', i) for i in ids):
        raise ValueError('Case IDs must be nonempty and unique')
    for case in plan['cases']:
        batch, focus, seed = resolve_batch(config, case['source_case'])
        if ([row['id'] for row in batch], focus, seed) != (case['expected_batch'], case['focus'], case['seed']):
            raise ValueError('Original batch/seed/focus changed')
        if case['updated_prompt'] == batch[focus]['prompt']:
            raise ValueError('Updated context must differ')
        if not 0 < len(case['update_steps']) <= 2 or case['update_steps'] != sorted(set(case['update_steps'])):
            raise ValueError('Use one or two ascending breakpoints')
        if any(type(t) is not int or not 1 <= t < 48 for t in case['update_steps']):
            raise ValueError('Breakpoint outside original schedule')
        if case['old_target']['kind'] != case['new_target']['kind']:
            raise ValueError('Scoring kind changed within case')
        for target in (case['old_target'], case['new_target']):
            if target['kind'] == 'gsm_final':
                if type(target['value']) is not int:
                    raise ValueError('Numeric target required')
            elif target['kind'] == 'filter_function':
                if target['predicate'] not in ('ge', 'gt'):
                    raise ValueError('Unknown filter predicate')
            else:
                raise ValueError('Unknown scoring kind')
    return plan


def case_prompts(plan, case):
    config = json.loads(Path(plan['source_run_config']).read_text(encoding='utf-8'))
    batch, _, _ = resolve_batch(config, case['source_case'])
    original = [row['prompt'] for row in batch]
    updated = list(original)
    updated[case['focus']] = case['updated_prompt']
    return original, updated


def score(text, target, previous_target=None):
    if target['kind'] == 'gsm_final':
        result = score_gsm8k(text, '#### '+str(target['value']))
        answer, parseable = result['prediction'], result['status'] == 'ok'
        correct, details = result['passed'], result
    else:
        from scripts.review_filter_operator import function_tests
        result = function_tests(text, predicate=target['predicate'])
        status = result['function_only_status']
        parseable = status == 'tested' or status.startswith('runtime_failure:')
        correct = parseable and result['tests_passed'] == result['tests_total']
        answer, details = None, result
    return dict(correct=bool(correct), parseable=parseable, answer=answer,
                required_field_accuracy=None, unaffected_field_accuracy=None,
                details=details, note='Final-number or extracted-function score; reasoning and preservation require separate audit.')


def plan_summary(plan):
    validate_plan(plan)
    return dict(status='config_validated_only', model_executed=False,
        protocol=plan['protocol'], cases=[{key: case[key] for key in (
            'id','source_case','seed','focus','update_steps','old_target','new_target')}
            for case in plan['cases']],
        scope='Original batch4; active updates only. Historical baselines do not substitute for fresh gates.')


def breakpoint_check(case, source, snapshot):
    focus = case['focus']
    state, events = source.snapshots[snapshot][:2]
    anchor = case['final_anchor']
    pos = anchor['position']
    if bool(state.done[focus]):
        return dict(eligible=False, reason='focus_already_stopped')
    if int(source.state.canvas[focus, pos]) != anchor['token_id']:
        return dict(eligible=False, reason='final_anchor_moved; re-alignment needs a new design')
    rule = case['breakpoint_rules'][str(state.step)]
    accepted = bool(events[-1]['accepted'][focus, pos])
    token = int(state.canvas[focus, pos])
    eligible = accepted == rule['accepted'] and ('token_id' not in rule or token == rule['token_id'])
    return dict(eligible=eligible, reason='matched' if eligible else 'acceptance_rule_not_met',
                position=pos, actual_token_id=token, accepted=accepted)


from .run import ResearchSession, native_gate, engine_signature, write_json


class KnownCaseSession(ResearchSession):
    """Same resident console, original batches and task-specific scoring."""

    def run_case(self, case_id):
        from .context import prepare_context, fork_context, export_branch

        if case_id not in self.cases:
            raise ValueError('Unknown case')
        case = self.cases[case_id]
        count = self.attempts.get(case_id, 0) + 1
        self.attempts[case_id] = count
        folder = self.output / f'{case_id}-attempt-{count:02d}'
        folder.mkdir(exist_ok=False)
        records = []
        focus, seed = case['focus'], case['seed']
        def export(engine, label, target):
            return export_branch(engine, folder/label, case_id=case['source_case'],
                seed=seed, tokenizer=self.chat.tokenizer, target=target,
                previous_target=case['old_target'], focus=focus, scorer=score)
        try:
            original_prompts, updated_prompts = case_prompts(self.plan, case)
            print('KNOWN_BASELINE_PREFILL', case_id, 'original batch/seed', seed, flush=True)
            original = prepare_context(self.chat, original_prompts, seed)
            self.last_engine = original.engine
            original.engine.recorder.progress_label = case_id+':original'
            write_json(folder/'original_context.json', original.metadata)
            write_json(folder/'original_gate.json', native_gate(self.chat, original, case['update_steps']))
            old = export(original.engine, 'original', case['old_target'])
            if not bool(original.engine.state.done[focus]) or not old['semantic_score']['correct']:
                write_json(folder/'summary.json', dict(status='source_ineligible',
                    reason='Fresh original focus must naturally stop and score correctly', source=old))
                return True
            print('UPDATED_PREFIX_PREFILL', case_id, flush=True)
            updated = prepare_context(self.chat, updated_prompts, seed)
            self.last_engine = updated.engine
            updated.engine.recorder.progress_label = case_id+':fresh-target'
            write_json(folder/'updated_context.json', updated.metadata)
            write_json(folder/'updated_gate.json', native_gate(self.chat, updated, []))
            fresh = export(updated.engine, 'fresh_target', case['new_target'])
            if not bool(updated.engine.state.done[focus]) or not fresh['semantic_score']['correct']:
                write_json(folder/'summary.json', dict(status='fresh_target_ineligible',
                    reason='Do not attribute revision failure to stale SC when the fresh target fails', fresh=fresh))
                return True
            for step in case['update_steps']:
                snapshot = 't'+str(step)
                if snapshot not in original.engine.snapshots or bool(original.engine.snapshots[snapshot][0].done[focus]):
                    records.append(dict(step=step, status='focus_stopped_before_update'))
                    continue
                eligibility = breakpoint_check(case, original.engine, snapshot)
                write_json(folder/f'eligibility-{step}.json', eligibility)
                if not eligibility['eligible']:
                    records.append(dict(step=step, status='breakpoint_ineligible', details=eligibility))
                    continue
                for name, context, policy in [('unchanged_context', original, 'reuse'),
                    ('prefix_reuse', updated, 'reuse'), ('prefix_reset', updated, 'reset')]:
                    label = f'after-{step}-{name}'
                    engine = fork_context(original.engine, context, mode='active',
                                          policy=policy, snapshot=snapshot, focus=focus)
                    self.last_engine = engine
                    engine.recorder.progress_label = label
                    started = time.perf_counter()
                    engine.run()
                    seconds = time.perf_counter()-started
                    result = export(engine, label, case['new_target'])
                    if name == 'unchanged_context':
                        equal = engine_signature(engine) == engine_signature(original.engine)
                        write_json(folder/label/'fork_gate.json', dict(full_state_and_trace_equal=equal))
                        if not equal:
                            raise ValueError('Unchanged-context fork drifted; invalidate attempt')
                    events = [e for e in engine.recorder.events if e['active'][focus]]
                    focus_steps = events[-1]['step']+1
                    records.append(dict(step=step, condition=name, status='complete',
                        focus_total_steps=focus_steps, focus_continuation_steps=focus_steps-step,
                        batch_total_steps=engine.state.step, instrumented_seconds=seconds,
                        new_requirement_score=result['semantic_score'],
                        old_requirement_score=score(result['decoded_canvas'], case['old_target'])))
                    write_json(folder/'progress.json', records)
                    print('KNOWN_REVISION_COMPLETE', label, result['semantic_score']['correct'], flush=True)
            write_json(folder/'summary.json', dict(status='completed', case=case_id, records=records,
                scope='Active canvas0, original batch4. Final number/function tests do not certify reasoning preservation.'))
        except (Exception, KeyboardInterrupt):
            write_json(folder/'failure.json', dict(status='failed', traceback=traceback.format_exc(),
                                                  model_retained=True, completed=records))
            print(traceback.format_exc(), flush=True)
            print('CASE_FAILED_MODEL_RETAINED', case_id, flush=True)
            return False
        return True
