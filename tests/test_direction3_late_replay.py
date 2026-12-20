import copy
import json
from pathlib import Path
import shutil
import tempfile
import unittest

from exp_code.dynamic_revision.agent_world import evaluate
from exp_code.dynamic_revision.known_cases import case_prompts
from exp_code.dynamic_revision.protocol import digest
from scripts.direction3_followup import PLAN, read, save, sha
from scripts.direction3_late_replay import Ineligible, compare_sources, make_plan, select_sites, worlds
from scripts.direction3_replay_review import ARCHIVE, DESIGN, audit, journal_key, outcome


class LateReplayTests(unittest.TestCase):
    def setUp(self):
        self.parent = read(PLAN)
        self.worlds = list(worlds(self.parent, read(DESIGN)))
        self.replay = self.parent['cases'][-2]['noise_replay']
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def test_frozen_plan_and_both_transfers(self):
        prompts = case_prompts(self.parent, self.parent['cases'][-2])[0]
        self.assertEqual([x['package'] for x, _ in self.worlds], ['P7', 'P8', 'P9'])
        for (old, new), (first, second) in zip(self.worlds, [('A','B'), ('B','A'), ('C','D')], strict=True):
            base = self.root / old['package']
            base.mkdir()
            self.assertEqual(sum(a != b for a,b in zip(old['edges'], new['edges'])), 1)
            cal = dict(terminal=self.replay['source_state_trace_sha256'], sites=self.replay['sites'])
            plan = make_plan(self.parent, base, old, new, cal)
            if old['package'] == 'P7':
                self.assertEqual(plan['cases'], self.parent['cases'][-2:])
            for c in plan['cases']:
                a,b = case_prompts(plan, c)
                self.assertEqual((a[:3], b[:3]), (prompts[:3], prompts[:3]))
                self.assertEqual((c['seed'], c['focus'], c['update_steps']), (300000,3,[3]))
            for world, via in [(old, first), (new, second)]:
                text = json.dumps(dict(package=world['package'], route=['S',via,'G'],
                    actions=[['move',via],['move','G'],['deliver',world['package']]]))
                self.assertTrue(evaluate(text, world)['correct'])
                self.assertFalse(evaluate(text, new if world is old else old)['correct'])

    def test_frozen_source_is_not_replaced_by_local_match(self):
        first = dict(terminal='a'*64, snapshot='b'*64, kv='c'*64, sites=self.replay['sites'])
        for key in first:
            with self.assertRaises(ValueError):
                compare_sources(first, {**first, key: None})
        plan = make_plan(self.parent, self.root, *self.worlds[0], first)
        self.assertEqual(plan['cases'][0]['noise_replay']['source_state_trace_sha256'], 'a'*64)
        self.assertEqual(self.parent, read(PLAN))
        self.assertEqual(self.parent['cases'][-2]['noise_replay']['source_state_trace_sha256'],
                         read(DESIGN)['reference_jobs']['14262421']['original_state'])

    def test_reject_moved_unaccepted_ambiguous_and_invalid_sources(self):
        old, _ = self.worlds[0]
        text = read(ARCHIVE / 'baselines/original/branch.json')['decoded_canvas']
        def check(ids, accepted, text=text, registration=None):
            return select_sites(text, ids, accepted, [31,32,33], old,
                                lambda t: 'A' if t == [5] else 'Z', registration)
        sites = check([5,2,5], [True]*3)
        self.assertEqual([s['noise_token_id'] for s in sites], [31,33])
        for call in [lambda: check([5,2,5], [False,True,True]),
                     lambda: check([5,5,5], [True]*3),
                     lambda: check([5,2,5], [True]*3, '{}'),
                     lambda: check([5,5,2], [True]*3, registration=sites)]:
            with self.assertRaises(Ineligible):
                call()

    def test_control_failure_or_single_edit_success_blocks_joint_only_claim(self):
        arms = {c['id']: dict(valid=c['context']=='old' or c['id']=='closed_noise_reset')
                for case in self.parent['cases'][-2:] for c in case['conditions']}
        self.assertTrue(outcome(arms)['joint_only_repair'])
        for key in ('closed_noise_reuse','closed_keep_canvas_reset','closed_keep_canvas_reuse',
                    'open_noise_reset','closed_noise_reset'):
            changed = copy.deepcopy(arms)
            changed[key]['valid'] = not changed[key]['valid']
            self.assertFalse(outcome(changed)['joint_only_repair'])

    def test_review_original_outputs_in_disposable_fixture(self):
        # Re-index real archived outputs with a synthetic test identity, never as live evidence.
        original = read(ARCHIVE / 'provenance/completed_conditions.json')
        src = read(ARCHIVE / 'branches/open_keep_canvas_reuse/branch.json')['edits'][0]
        fixture = dict(snapshot='f'*64, kv=src['target_prefix_kv_sha256'], canvas=src['source_canvas_sha256'],
                       sites=self.replay['sites'], terminal=self.replay['source_state_trace_sha256'])
        plan = make_plan(self.parent, self.root, *self.worlds[0], fixture)
        session = dict(world='P7', plan=plan)
        save(self.root/'session.json', session)
        for name in ('calibration','reprefill'):
            save(self.root/(name+'.json'), fixture)
        queue = dict(outcomes={c['id']:'completed' for c in plan['cases']})
        save(self.root/'queue_state.json', queue)
        journal = {}
        for c in plan['cases']:
            attempt = c['id'] + '-attempt-01'
            shutil.copytree(ARCHIVE/'attempts'/attempt, self.root/attempt)
            for cond in c['conditions']:
                arm = cond['id']
                e = next(x for x in original.values() if x['record']['condition']==arm)
                branch = self.root / e['record']['branch']
                shutil.copytree(ARCHIVE/'branches'/arm, branch)
                e['artifacts'] = {str(f.relative_to(self.root)):sha(f) for f in branch.iterdir()}
                kv = read(branch/'branch.json')['edits'][0]['target_prefix_kv_sha256']
                journal[journal_key(digest(session), c, cond, fixture['snapshot'], kv)] = e
        save(self.root/'completed_conditions.json', journal)
        result = audit(self.root)
        self.assertTrue(result['result']['joint_only_repair'])
        self.assertFalse(result['references']['exact_archival_inputs'])
        self.assertEqual(result['conditions'],9)
        entry = next(iter(journal.values()))
        entry['state_sha256'] = '4'*64
        save(self.root/'completed_conditions.json', journal)
        with self.assertRaisesRegex(ValueError, 'State digest mismatch'):
            audit(self.root)
        (branch/'validation.json').write_text('{}')
        with self.assertRaisesRegex(ValueError, 'Artifact hash mismatch'):
            audit(self.root)
