import copy
import json
from pathlib import Path
import unittest
from types import SimpleNamespace
import numpy as np

from exp_code.dynamic_revision.known_cases import breakpoint_check, case_prompts, score, validate_plan


class KnownRevisionCasesTests(unittest.TestCase):
    def setUp(self):
        self.plan = json.loads(Path('configs/dynamic_revision_known.json').read_text())

    def test_original_batch_members_seed_and_prompts_are_preserved(self):
        validate_plan(self.plan)
        for case in self.plan['cases']:
            old, new = case_prompts(self.plan, case)
            self.assertEqual(len(old), 4)
            self.assertEqual([i for i in range(4) if old[i] != new[i]], [case['focus']])

    def test_math_update_changes_only_one_given_fact(self):
        case = self.plan['cases'][0]
        old, new = case_prompts(self.plan, case)
        self.assertEqual(new[3], old[3].replace('Ben has 4 tubes', 'Ben has 8 tubes'))
        oracle = case['oracle']
        self.assertEqual(oracle['old_blue']+oracle['old_yellow'], 11)
        self.assertEqual(oracle['new_blue']+oracle['new_yellow'], 13)
        self.assertEqual(oracle['old_yellow'], oracle['new_yellow'])
        self.assertTrue(score('#### 11', case['old_target'])['correct'])
        self.assertFalse(score('#### 11', case['new_target'])['correct'])
        self.assertTrue(score('#### 13', case['new_target'])['correct'])
        self.assertFalse(score('4 + 9 = 13', case['new_target'])['parseable'])

    def test_code_oracles_distinguish_inclusive_and_strict_boundary(self):
        case = self.plan['cases'][1]
        ge = 'def dict_filter(d,n):\n    return {k:v for k,v in d.items() if v>=n}'
        gt = ge.replace('>=','>')
        self.assertTrue(score(ge, case['old_target'])['correct'])
        self.assertFalse(score(ge, case['new_target'])['correct'])
        self.assertTrue(score(gt, case['new_target'])['correct'])
        self.assertFalse(score(gt, case['old_target'])['correct'])
        self.assertFalse(score('not code', case['new_target'])['parseable'])

    def test_updated_public_tests_are_consistent_with_new_requirement(self):
        case = self.plan['cases'][1]
        self.assertIn('strictly greater than n.', case['updated_prompt'])
        for probe, statement in zip(case['boundary_probes'], case['updated_public_tests']):
            expected = {k:v for k,v in probe['input'].items() if v>probe['threshold']}
            self.assertEqual(expected, probe['updated'])
            self.assertIn(statement, case['updated_prompt'])
        self.assertEqual(case['boundary_probes'][-1]['updated'], {})

    def test_historical_baselines_are_real_passing_records_not_new_results(self):
        data = json.loads(Path('datasets/dynamic_revision/known_baselines.json').read_text())
        self.assertEqual(len(data['records']), 2)
        for record, case in zip(sorted(data['records'], key=lambda r:r['case_id']), self.plan['cases']):
            self.assertTrue(record['score']['passed'])
            self.assertTrue(score(record['text'], case['old_target'])['correct'])

    def test_foreign_batch_identity_and_seed_are_rejected(self):
        plan = copy.deepcopy(self.plan)
        plan['cases'][0]['seed'] = 1
        with self.assertRaises(ValueError):
            validate_plan(plan)

    def test_late_trigger_requires_actual_acceptance_not_only_a_token(self):
        case = self.plan['cases'][0]
        canvas = np.zeros((4,256), dtype=int)
        canvas[3,104] = 236778
        accepted = np.zeros((4,256), dtype=bool)
        state = SimpleNamespace(step=10, done=np.zeros(4,bool), canvas=canvas)
        source = SimpleNamespace(state=state, snapshots={'t10':(state,[{'accepted':accepted}])})
        self.assertFalse(breakpoint_check(case, source, 't10')['eligible'])
        accepted[3,104] = True
        self.assertTrue(breakpoint_check(case, source, 't10')['eligible'])
        state.done[3] = True
        self.assertFalse(breakpoint_check(case, source, 't10')['eligible'])

    def test_shifted_semantic_anchor_is_not_silently_reused(self):
        case = self.plan['cases'][1]
        canvas = np.zeros((4,256), dtype=int)
        state = SimpleNamespace(step=4, done=np.zeros(4,bool), canvas=canvas)
        source = SimpleNamespace(state=state, snapshots={'t4':(state,[{'accepted':np.ones((4,256),bool)}])})
        self.assertIn('final_anchor_moved', breakpoint_check(case, source, 't4')['reason'])


if __name__ == '__main__':
    unittest.main()
