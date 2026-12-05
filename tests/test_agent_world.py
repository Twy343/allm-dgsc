import copy
import json
import unittest

from exp_code.dynamic_revision.agent_world import evaluate, validate_world
from exp_code.dynamic_revision.known_cases import score, validate_plan


def world(closed=False):
    return dict(package='P7',start='S',goal='G',edges=[
        ['S','A',1,True],['A','G',1,not closed],
        ['S','B',2,True],['B','G',2,True]])


def plan(via='A',package='P7'):
    return dict(package=package,route=['S',via,'G'],actions=[
        ['move',via],['move','G'],['deliver',package]])


class AgentWorldTests(unittest.TestCase):
    def test_old_plan_executes_but_blocked_edge_rejects_it_after_update(self):
        self.assertTrue(evaluate(json.dumps(plan()),world())['correct'])
        changed=evaluate(json.dumps(plan()),world(True))
        self.assertFalse(changed['correct'])
        self.assertEqual(changed['status'],'blocked_move')
        self.assertEqual([e['result'] for e in changed['tool_trace']],['ok','blocked'])

    def test_reroute_is_new_optimum_and_unaffected_requirements_preserved(self):
        result=evaluate(json.dumps(plan('B')),world(True))
        self.assertTrue(result['correct'])
        self.assertEqual(result['executed_cost'],4)
        self.assertEqual(result['unaffected_field_accuracy'],1.)
        self.assertEqual(result['executed_route'],['S','B','G'])
        self.assertFalse(evaluate(json.dumps(plan('B')),world())['correct'])

    def test_declared_route_cannot_hide_wrong_executed_actions(self):
        p=plan();p['route']=['S','B','G']
        self.assertFalse(evaluate(json.dumps(p),world())['correct'])

    def test_rejects_wrong_package_and_missing_delivery(self):
        self.assertEqual(evaluate(json.dumps(plan(package='P8')),world())['status'],'wrong_package')
        p=plan();p['actions'].pop()
        self.assertFalse(evaluate(json.dumps(p),world())['correct'])

    def test_unknown_tools_and_actions_after_delivery_are_rejected(self):
        p=plan();p['actions'][0]=['teleport','G']
        self.assertEqual(evaluate(json.dumps(p),world())['status'],'unknown_tool')
        p=plan();p['actions'].append(['move','S'])
        self.assertEqual(evaluate(json.dumps(p),world())['status'],'invalid_action')

    def test_multiple_plans_duplicate_keys_and_incomplete_json_are_not_graded_as_valid(self):
        text=json.dumps(plan())
        for bad in [text+'\n'+text,text[:-2],text.replace('"package": "P7"','"package":"P8","package":"P7"')]:
            self.assertFalse(evaluate(bad,world())['parseable'])

    def test_evaluation_never_changes_external_environment(self):
        w=world(True);before=copy.deepcopy(w)
        evaluate(json.dumps(plan('B')),w)
        self.assertEqual(w,before)

    def test_fresh_world_must_be_feasible_and_edges_unambiguous(self):
        w=world();w['edges'].append(list(w['edges'][0]))
        with self.assertRaises(ValueError):validate_world(w)
        w=world();w['edges']=[]
        with self.assertRaises(ValueError):validate_world(w)

    def test_scoring_adapter_preserves_execution_and_field_metrics(self):
        result=score(json.dumps(plan('B')),dict(kind='delivery_agent',world=world(True)))
        self.assertTrue(result['correct'])
        self.assertEqual(result['answer'],'S>B>G')
        self.assertEqual(result['required_field_accuracy'],1.)
        self.assertEqual(len(result['details']['tool_trace']),3)

    def test_registered_environment_plan_is_valid_and_updates_one_batch_member(self):
        from pathlib import Path
        from exp_code.dynamic_revision.known_cases import case_prompts
        p=json.loads(Path('configs/dynamic_revision_environment.json').read_text(encoding='utf-8'))
        validate_plan(p)
        case=p['cases'][-1]
        old,new=case_prompts(p,case)
        self.assertEqual([i for i in range(4) if old[i]!=new[i]],[case['focus']])
        self.assertEqual(case['old_target']['world']['package'],case['new_target']['world']['package'])
        self.assertEqual(case['old_target']['world']['goal'],case['new_target']['world']['goal'])
        self.assertEqual(sum(a!=b for a,b in zip(case['old_target']['world']['edges'],case['new_target']['world']['edges'])),1)

    def test_undelivered_rebinding_is_recorded_but_cannot_establish_equivalence(self):
        from exp_code.dynamic_revision.known_cases import equivalence_check
        condition=dict(equivalent_to='hold_new')
        result=equivalence_check(condition,dict(context_schedule_complete=False),'same','same')
        self.assertEqual(result['status'],'not_fully_delivered')
        result=equivalence_check(condition,dict(context_schedule_complete=True),'same','same')
        self.assertEqual(result['status'],'verified_delivered')
        with self.assertRaises(ValueError):
            equivalence_check(condition,dict(context_schedule_complete=False),'changed','same')


if __name__=='__main__':unittest.main()
