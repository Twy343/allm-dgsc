"""Use the pinned native Direction 3 worker for P7 and two prospectively specified worlds."""
import argparse
import copy
import gc
import os
from pathlib import Path
import shutil
import traceback
from types import SimpleNamespace

import numpy as np

from exp_code.dynamic_revision.agent_world import evaluate, prompt, validate_world
from exp_code.dynamic_revision.budget import RuntimeBudget
from exp_code.dynamic_revision.context import array_hash, prepare_context
from exp_code.dynamic_revision.known_cases import (
    KnownCaseSession, breakpoint_check, case_prompts, validate_plan,
)
from exp_code.dynamic_revision.run import canvas_stop_view, engine_signature, native_gate
from scripts.direction3_followup import allocation, gpu, inputs, read, require, save, sha
from scripts.direction3_replay_review import ARCHIVE, CONTROL, DESIGN, NOISE, historical_snapshot, write_report


class Ineligible(Exception):
    """An observed baseline did not meet the prospective eligibility criteria."""


def worlds(plan, design):
    base = plan['cases'][-2:]
    require([c['id'] for c in base] == [NOISE, CONTROL] and sum(len(c['conditions']) for c in base) == 9,
            'Unexpected reference conditions')
    old, new = [base[0][t + '_target']['world'] for t in ('old', 'new')]
    require(old['package'] == design['primary'] == 'P7' and base[0]['updated_prompt'] == prompt(new),
            'Expected original P7 delivery task')
    yield old, new
    for spec in design['transfer']:
        old = copy.deepcopy(spec)
        close = old.pop('close')
        new = copy.deepcopy(old)
        matches = [e for e in new['edges'] if e[:2] == close and e[3]]
        require(len(matches) == 1, 'Close exactly one open edge')
        matches[0][3] = False
        validate_world(old)
        validate_world(new)
        yield old, new


def make_plan(parent, folder, old, new, calibration=None):
    """Replace only the focal prompt for transfer. Preserve both original condition lists."""
    plan = copy.deepcopy(parent)
    plan['cases'] = plan['cases'][-2:]
    plan['execution_order'] = [NOISE, CONTROL]
    plan['scope'] = 'One world, two verified source prefills, eight factorial cells and one repeat'
    plan['deferred_profiles'] = []
    package = old['package']
    if package != 'P7':
        config = read(Path(parent['source_run_config']))
        member = config['plans']['agent']['cases'][3]
        require(member['id'] == 'agent:delivery-P7', 'Wrong focal batch')
        member.update(id='agent:delivery-' + package, prompt=prompt(old))
        path = folder / 'batch.json'
        if not path.exists():
            save(path, config)
        require(read(path) == config, 'Transfer batch changed')
        plan.update(source_run_config=str(path.resolve()), source_run_config_sha256=sha(path))
        for case in plan['cases']:
            case.update(source_case=member['id'], updated_prompt=prompt(new),
                        old_target=dict(kind='delivery_agent', world=old),
                        new_target=dict(kind='delivery_agent', world=new),
                        selection_basis='Frozen transfer world ' + package)
            case['expected_batch'][3] = member['id']
    if calibration is not None:
        for case in plan['cases']:
            # Leave the archival plan untouched. The local comparison has its own source record.
            replay = case['noise_replay']
            if package != 'P7' or calibration['terminal'] != replay['source_state_trace_sha256']:
                replay.update(source_state_trace_sha256=calibration['terminal'], sites=calibration['sites'],
                              selection='Registered step-3 rule on the independent unedited calibration prefill')
                case['selection_basis'] = 'Separate paired experiment with an independently reconstructed source'
        validate_plan(plan)
    return plan


def select_sites(text, tokens, accepted, noise, world, decode, registration=None):
    checked = evaluate(text, world)
    if not checked['correct'] or len(checked['executed_route']) != 3:
        raise Ineligible('Step 3 lacks an executable optimal two-move old plan')
    via = checked['executed_route'][1]
    positions = [i for i, token in enumerate(tokens) if decode([int(token)]) == via]
    if len(positions) != 2:
        raise Ineligible('Expected exactly two single-token mentions of the old waypoint')
    if not all(bool(accepted[i]) and int(tokens[i]) != int(noise[i]) for i in positions):
        raise Ineligible('Both old waypoint tokens must be accepted and editable')
    sites = [dict(position=i, old_token_id=int(tokens[i]), noise_token_id=int(noise[i])) for i in positions]
    if registration is not None and sites != registration:
        raise Ineligible('P7 token positions, old IDs or initial noise differ from registration')
    return sites


def describe(context, gate, tokenizer, case):
    """Only baseline information is used. Store hashes, never the GPU snapshot."""
    import jax
    engine = context.engine
    focus = case['focus']
    world = case['old_target']['world']
    end = canvas_stop_view(engine.state.canvas, engine.sampler.end_tokens)[focus]
    if not bool(engine.state.done[focus]) or not evaluate(tokenizer.decode(end), world)['correct']:
        raise Ineligible('Source did not stop with a valid optimal delivery')
    if 't3' not in engine.snapshots:
        raise Ineligible('No active step-3 snapshot')
    state, events = engine.snapshots['t3'][:2]
    if state.step != 3 or len(events) != 3 or bool(state.done[focus]):
        raise Ineligible('Focus stopped before the step-3 intervention')
    raw = np.asarray(state.canvas)[focus]
    stops = np.flatnonzero(np.isin(raw, tuple(engine.sampler.end_tokens)))
    visible = raw[:int(stops[0]) if stops.size else len(raw)]
    text = tokenizer.decode(canvas_stop_view(state.canvas, engine.sampler.end_tokens)[focus])
    reference = None
    if world['package'] == 'P7':
        reference = case['noise_replay']['sites']
        with np.load(ARCHIVE / 'baselines/original/agent-delivery-P7.npz') as archive:
            old = canvas_stop_view(archive['after'][2:3], engine.sampler.end_tokens)[0]
            if not np.array_equal(canvas_stop_view(raw[None, :], engine.sampler.end_tokens)[0], old):
                raise Ineligible('Visible P7 source differs from the archive at step 3')
    sites = select_sites(text, visible, events[-1]['accepted'][focus], events[0]['before'][focus],
                         world, tokenizer.decode, reference)
    saved = SimpleNamespace(state=state, recorder=SimpleNamespace(events=events))
    parts = {}
    for label, current in [('step3', state), ('end', engine.state)]:
        parts[label] = {k: [array_hash(x) for x in np.asarray(getattr(current, k))]
                        for k in ('canvas', 'sc_embeddings', 'sc_logits')}
        parts[label].update(rng=array_hash(jax.random.key_data(current.rng)), done=array_hash(current.done))
    return dict(terminal=gate['state_trace_sha256'], snapshot=engine_signature(saved),
                kv=context.metadata['prefix_kv_sha256'], canvas=array_hash(state.canvas),
                prompts=context.metadata['prompt_token_sha256'], sites=sites, step3_text=text,
                components=parts)


def compare_sources(first, second):
    require(first == second, 'Independent source prefills disagree. No intervention is permitted.')


def calibrate(chat, plan, folder, budget):
    case = plan['cases'][0]
    prompts, _ = case_prompts(plan, case)
    require(prompts[3] == prompt(case['old_target']['world']), 'Source prompt and execution world disagree')
    budget.check('source_gate', 600)
    context = prepare_context(chat, prompts, case['seed'])
    context.engine.recorder.progress_label = folder.name + ':calibration'
    gate = native_gate(chat, context, [3], budget)
    save(folder / 'calibration_gate.json', gate)
    save(folder / 'calibration_context.json', context.metadata)
    return describe(context, gate, chat.tokenizer, case)


def run_world(chat, parent, old, new, folder, budget, preflight):
    package = old['package']
    print('BASELINE_CALIBRATION', package, flush=True)
    initial = make_plan(parent, folder, old, new)
    first = calibrate(chat, initial, folder, budget)
    save(folder / 'calibration.json', first)
    gc.collect()
    plan = make_plan(parent, folder, old, new, first)
    save(folder / 'session.json', dict(world=package, plan=plan, preflight=preflight,
        design_sha256=sha(DESIGN), source_lock='Independent native-gated unedited prefill before intervention'))
    session = KnownCaseSession(chat, plan, folder, budget=budget)
    case = plan['cases'][0]
    original, gate = session._original(case, case_prompts(plan, case)[0])
    save(folder / 'reprefill_gate.json', gate)
    try:
        second = describe(original, gate, chat.tokenizer, case)
    except Ineligible as error:
        raise ValueError('Reconstructed source lost eligibility') from error
    save(folder / 'reprefill.json', second)
    compare_sources(first, second)
    if package == 'P7':
        strict = breakpoint_check(parent['cases'][-2], original.engine, 't3')
        save(folder / 'historical_gate.json', dict(registered_check=strict,
             step3_journal_match=historical_snapshot(second['snapshot']),
             original_terminal=parent['cases'][-2]['noise_replay']['source_state_trace_sha256'],
             live_terminal=second['terminal']))
        print('P7_REGISTERED_CHECK', strict, flush=True)
    require(breakpoint_check(case, original.engine, 't3')['eligible'], 'Locked local source rejected')
    for cid in plan['execution_order']:
        ok = session.run_case(cid)
        require(ok and not session.blocked and not session.deferred, 'Worker failed or deferred at ' + cid)
        status = session.case_outcomes[cid]
        if cid == NOISE and status == 'fresh_target_ineligible':
            raise Ineligible('Native closed-road answer was invalid or did not stop')
        require(status == 'completed', 'Unexpected case outcome ' + status)
    return write_report(folder)


def prepare_tuning(study):
    """Copy only the declared per-fusion tuning data. Compile executables locally."""
    root = study / 'tuning'
    checks = read(study / 'lock.json')['tuning']
    dst = Path(os.environ['JAX_COMPILATION_CACHE_DIR']) / 'xla_gpu_per_fusion_autotune_cache_dir'
    for relative, checksum in checks.items():
        path = root / relative
        require(path.is_relative_to(root) and '..' not in path.parts and path.suffix == '.pb'
                and sha(path) == checksum, 'Changed tuning entry')
        out = dst / relative
        out.parent.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(path, out)
    return len(checks)


def run(study, checkpoint):
    lock = read(study / 'lock.json')
    for name, expected in lock['source'].items():
        require(sha(Path(name)) == expected, 'Input changed since submission: ' + name)
    count = prepare_tuning(study)
    parent, preflight = inputs(checkpoint)
    preflight.update(allocation=allocation(parent), device=gpu(), tuning_files=count,
                     lock_sha256=sha(study / 'lock.json'), tokenizer_sha256=sha(checkpoint / 'tokenizer.model'))
    require(preflight['tokenizer_sha256'] == lock['tokenizer_sha256'], 'Tokenizer changed')
    save(study / 'preflight.json', preflight)
    print('PREFLIGHT', preflight, flush=True)
    budget = RuntimeBudget.from_settings(parent['runtime_budget'])
    budget.check('load', 900)
    from exp_code.baselines.model_loading import load_model
    from exp_code.common.sc_sampler import SCSampler
    print('SINGLE_WEIGHT_LOAD_START', flush=True)
    model, params, tokenizer, sharding = load_model(checkpoint, 1)
    chat = SCSampler(model=model, params=params, tokenizer=tokenizer, cache_length=parent['cache_length'],
                     max_out_length=parent['max_new_tokens'], canvas_length=256, max_denoising_steps=48,
                     context_sharding=sharding)
    progress = {}
    jobs = list(worlds(parent, read(DESIGN)))
    for old, _ in jobs:
        progress[old['package']] = dict(status='pending')
    save(study / 'progress.json', progress)
    for old, new in jobs:
        name = old['package']
        folder = study / name
        folder.mkdir(exist_ok=False)
        progress[name] = dict(status='running')
        save(study / 'progress.json', progress)
        try:
            record = run_world(chat, parent, old, new, folder, budget, preflight)
            progress[name] = {k: record[k] for k in ('status', 'conditions', 'result', 'references')}
        except Ineligible as error:
            progress[name] = dict(status='ineligible', reason=str(error), conditions=0)
        except Exception:
            progress[name] = dict(status='failed', error=traceback.format_exc())
            raise
        finally:
            save(study / 'progress.json', progress)
            print('WORLD_STATUS', name, progress[name], flush=True)
        gc.collect()
    print('FINISHED', progress, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study', required=True, type=Path)
    parser.add_argument('--checkpoint', required=True, type=Path)
    args = parser.parse_args()
    run(args.study, args.checkpoint)
