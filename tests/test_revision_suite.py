import copy
import json
from pathlib import Path
import tempfile
import unittest

from exp_code.common.debug_config import resolve_batch
from exp_code.dynamic_revision.budget import BudgetStop, RuntimeBudget
from exp_code.dynamic_revision.conditions import validate_conditions
from exp_code.dynamic_revision.journal import ResultJournal
from exp_code.dynamic_revision.known_cases import KnownCaseSession, case_prompts, plan_summary, score, validate_plan


class RevisionSuiteTests(unittest.TestCase):
    def setUp(self):
        self.plan=json.loads(Path('configs/dynamic_revision_suite.json').read_text(encoding='utf-8'))

    def test_six_prompts_and_eight_profiles_not_eight_independent_samples(self):
        result=plan_summary(self.plan)
        self.assertEqual(result['distinct_prompts'],6)
        self.assertEqual(len(self.plan['cases']),8)
        self.assertEqual(result['branch_requests'],90)
        self.assertTrue(all(c['profile']=='coverage' for c in self.plan['cases'][:6]))
        self.assertTrue(all(c['profile']=='mechanism' for c in self.plan['cases'][6:]))

    def test_active_first_plan_only_tests_context_updates(self):
        plan=json.loads(Path('configs/dynamic_revision_first.json').read_text())
        summary=plan_summary(plan)
        self.assertEqual(summary['distinct_prompts'],2)
        self.assertEqual(summary['branch_requests'],16)
        for case in plan['cases']:
            self.assertTrue(all(not c.get('edit') for c in case['conditions']))
        self.assertTrue(any(c.get('context_schedule') for case in plan['cases'] for c in case['conditions']))

    def test_full_context_block_covers_validated_direction3_matrix(self):
        plan=json.loads(Path('configs/dynamic_revision_context_block.json').read_text())
        summary=plan_summary(plan)
        self.assertEqual(summary['distinct_prompts'],6)
        self.assertEqual(summary['branch_requests'],90)
        self.assertEqual(plan['execution_order'][:2],['gsm480_blue_update','mbpp277_strict'])
        self.assertTrue(all(not c.get('edit') for case in plan['cases'][:6] for c in case['conditions']))
        for case in plan['cases'][6:]:
            self.assertEqual({c['context'] for c in case['conditions'] if c.get('edit')},{'old','new'})
        self.assertEqual(plan['runtime_budget']['seconds'],7200)

    def test_native_output_masks_only_positions_after_first_stop(self):
        import numpy as np
        from exp_code.dynamic_revision.run import canvas_stop_view
        raw=np.array([[1,2,9,5,9],[5,6,7,8,3]])
        expected=np.array([[1,2,9,0,0],[5,6,7,8,3]])
        np.testing.assert_array_equal(canvas_stop_view(raw,(9,)),expected)
        np.testing.assert_array_equal(canvas_stop_view(raw,()),raw)
        self.assertEqual(raw[0,3],5)

    def test_idle_realignment_plan_preserves_completed_requests_and_model(self):
        with tempfile.TemporaryDirectory() as tmp:
            model=object();session=KnownCaseSession(model,self.plan,Path(tmp))
            session.todo['gsm136_population']=[]
            session.do_plan('configs/dynamic_revision_h100.json')
            self.assertIs(session.chat,model)
            self.assertEqual(session.todo['gsm136_population'],[])
            self.assertEqual(session.cases['gsm480_blue_update__h100a']['final_anchor']['position'],101)
            self.assertTrue((Path(tmp)/'active_plan.json').exists())

    def test_all_historical_sources_pass_the_correct_original_oracle(self):
        data=json.loads(Path('datasets/dynamic_revision/suite_baselines.json').read_text(encoding='utf-8'))
        cases={c['source_case']:c for c in self.plan['cases']}
        self.assertEqual(len(data['records']),6)
        for row in data['records']:
            case=cases[row['case_id']]
            self.assertTrue(row['score']['passed'])
            self.assertTrue(score(row['text'],case['old_target'])['correct'])
            self.assertEqual((row['seed'],row['batch_position']),(case['seed'],case['focus']))

    def test_additional_batches_preserve_original_order_and_seed(self):
        config=json.loads(Path(self.plan['source_run_config']).read_text(encoding='utf-8'))
        for case in self.plan['cases']:
            batch,focus,seed=resolve_batch(config,case['source_case'])
            self.assertEqual([c['id'] for c in batch],case['expected_batch'])
            self.assertEqual((seed,focus),(case['seed'],case['focus']))
            old,new=case_prompts(self.plan,case)
            self.assertEqual([i for i in range(4) if old[i]!=new[i]],[focus])

    def test_expanded_math_oracles(self):
        targets={c['source_case']:c['new_target']['value'] for c in self.plan['cases'] if c['new_target']['kind']=='gsm_final'}
        self.assertEqual(targets,{'gsm8k:480':8//2+3*3,'gsm8k:136':54//3*2//3,
                                  'gsm8k:813':(49-9-9-3)//2,'gsm8k:29':40+80+5})

    def test_duplicate_update_is_distinguishable_in_both_directions(self):
        case=next(c for c in self.plan['cases'] if c['source_case']=='mbpp:19')
        old='def test_duplicate(nums):\n    return len(set(nums)) != len(nums)'
        new=old.replace('!=','==')
        self.assertTrue(score(old,case['old_target'])['correct'])
        self.assertFalse(score(old,case['new_target'])['correct'])
        self.assertTrue(score(new,case['new_target'])['correct'])
        self.assertFalse(score(new,case['old_target'])['correct'])
        self.assertEqual(score(old,case['old_target'])['details']['tests_total'],7)

    def test_duplicate_evaluator_rejects_imports_attributes_and_recursion(self):
        target=dict(kind='duplicate_function',unique=False)
        for expression in ('__import__("os")','nums.__class__','test_duplicate(nums)'):
            self.assertFalse(score('def test_duplicate(nums):\n    return '+expression,target)['parseable'])

    def test_reset_cannot_be_combined_with_a_logit_recipe(self):
        case=copy.deepcopy(self.plan['cases'][-1])
        case['conditions'][4]['sc']='reset'
        with self.assertRaises(ValueError):validate_conditions(case)

    def test_uncontrolled_repetition_or_unmatched_repeat_is_rejected(self):
        case=copy.deepcopy(self.plan['cases'][-1])
        next(c for c in case['conditions'] if c.get('repeat_of'))['context']='old'
        with self.assertRaises(ValueError):validate_conditions(case)
        case=copy.deepcopy(self.plan['cases'][-1])
        case['conditions'][4]['edit']['pulses']=3
        with self.assertRaises(ValueError):validate_conditions(case)

    def test_bad_execution_order_and_foreign_seed_fail_closed(self):
        plan=copy.deepcopy(self.plan);plan['execution_order']=plan['execution_order'][:-1]
        with self.assertRaises(ValueError):validate_plan(plan)
        plan=copy.deepcopy(self.plan);plan['cases'][0]['seed']=3
        with self.assertRaises(ValueError):validate_plan(plan)

    def test_budget_uses_allocation_end_and_protects_save_reserve(self):
        now=[100.]
        budget=RuntimeBudget(1000,100,allocation_end=250,clock=lambda:now[0])
        budget.check('short',49)
        self.assertEqual(budget.deadline,250)
        now[0]=180
        with self.assertRaises(BudgetStop):budget.check('short')

    def test_timing_estimate_never_drops_below_observed_worst_case(self):
        budget=RuntimeBudget(1000,100,clock=lambda:0)
        budget.observe('branch',40);budget.observe('branch',1)
        self.assertEqual(budget.estimates['branch'],60)

    def test_journal_reuses_negative_results_but_detects_tampering(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);folder=root/'branch';folder.mkdir()
            result=folder/'branch.json';result.write_text('{"correct":false}')
            journal=ResultJournal(root);identity={'snapshot':'a','condition':'swap'}
            journal.remember(identity,folder,{'correct':False},'state')
            self.assertFalse(journal.lookup(identity)['record']['correct'])
            self.assertIsNone(journal.lookup(dict(identity,snapshot='other')))
            result.write_text('{"correct":true}')
            self.assertIsNone(journal.lookup(identity))

    def test_restart_resume_verifies_evidence_before_skipping_a_request(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);old=root/'old';new=root/'new';old.mkdir();new.mkdir()
            metadata=dict(declared_checkpoint_sha256='same',dependencies={},nvidia_smi='same GPU')
            for folder in (old,new):
                (folder/'session.json').write_text(json.dumps(dict(metadata,plan=self.plan)))
            model=object();before=KnownCaseSession(model,self.plan,old)
            cid=self.plan['cases'][0]['id'];task=before.todo[cid].pop(0)
            branch=old/(cid+'-attempt-01')/'control';branch.mkdir(parents=True)
            validation=branch/'validation.json'
            validation.write_text(json.dumps(dict(status='passed',complete=True,state_sha256='state')))
            record=dict(branch=str(branch.relative_to(old)),step=task['step'],condition=task['condition'])
            before.journal.remember({},branch,record,'state');before._save_queue()
            resumed=KnownCaseSession(model,self.plan,new);resumed.resume_from(old)
            self.assertNotIn(task,resumed.todo[cid]);self.assertIs(resumed.chat,model)
            (new/'session.json').write_text(json.dumps(dict(metadata,plan=self.plan,resume_from=str(old))))
            third=root/'third';third.mkdir()
            (third/'session.json').write_text(json.dumps(dict(metadata,plan=self.plan,resume_from=str(new))))
            inherited=KnownCaseSession(model,self.plan,third);inherited.resume_from(new)
            self.assertNotIn(task,inherited.todo[cid])
            inherited.todo[cid]=[]
            self.assertTrue(inherited.run_case(cid))
            self.assertFalse(list(third.glob('*-attempt-*')))
            validation.write_text('{}')
            with self.assertRaises(ValueError):KnownCaseSession(model,self.plan,new).resume_from(old)

    def test_exhausted_budget_retains_model_and_all_unrun_tasks(self):
        with tempfile.TemporaryDirectory() as tmp:
            model=object()
            budget=RuntimeBudget(100,90,clock=lambda:0)
            session=KnownCaseSession(model,self.plan,Path(tmp),budget)
            self.assertFalse(session.run_case(self.plan['execution_order'][0]))
            self.assertIs(session.chat,model)
            self.assertTrue(session.deferred)
            self.assertEqual(sum(map(len,session.todo.values())),90)
            self.assertEqual(session.case_outcomes[self.plan['execution_order'][0]],'deferred_budget')

    def test_idle_reload_keeps_weights_and_invalidates_snapshot_cache(self):
        import subprocess,sys
        program = """import json,tempfile
from pathlib import Path
from exp_code.dynamic_revision.known_cases import KnownCaseSession
plan=json.loads(Path('configs/dynamic_revision_suite.json').read_text())
with tempfile.TemporaryDirectory() as tmp:
 model=object();session=KnownCaseSession(model,plan,Path(tmp))
 session.source_cache=object();previous=session.run_identity
 session.do_reload('')
 assert session.chat is model and session.source_cache is None
 assert previous!=session.run_identity
"""
        subprocess.run([sys.executable,'-c',program],check=True,capture_output=True,text=True)


if __name__=='__main__':unittest.main()
