import csv
import json
import hashlib
from pathlib import Path
import tempfile
import unittest

from scripts.review_dynamic_revision import review


class RevisionReviewTests(unittest.TestCase):
    def build(self,root):
        def dump(path,data):path.write_text(json.dumps(data),encoding='utf-8')
        condition=dict(id='update_back',context='new',sc='reuse')
        case=dict(id='case',source_case='gsm8k:480',seed=0,conditions=[condition])
        dump(root/'session.json',dict(plan=dict(cases=[case])))
        folder=root/'case-attempt-01'/'branch';folder.mkdir(parents=True)
        dump(folder/'validation.json',dict(status='passed',complete=True))
        dump(folder/'branch.json',dict(stop_reason='adaptive',steps_csv='steps.csv'))
        with (folder/'semantic_steps.csv').open('w',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=['completed_step','correct','context_label'])
            writer.writeheader();writer.writerow(dict(completed_step=3,correct=False,context_label='new'))
        with (folder/'steps.csv').open('w',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=['step_number','mean_entropy','reopened_count'])
            writer.writeheader();writer.writerow(dict(step_number=3,mean_entropy=.1,reopened_count=2))
        record=dict(branch='case-attempt-01/branch',step=2,condition='update_back',focus_total_steps=3,
            delivery=dict(requested_pulses=0,applied_pulses=0,final_context='new',
                requested_context_switches=1,applied_context_switches=[],context_schedule_complete=False),
            old_requirement_score=dict(correct=True),new_requirement_score=dict(correct=False),
            active_requirement_score=dict(correct=False))
        artifacts={str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest() for p in folder.iterdir()}
        dump(root/'completed_conditions.json',dict(key=dict(record=record,artifacts=artifacts)))
        return folder

    def test_negative_and_unfired_update_are_retained_without_imputing_later_steps(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);self.build(root)
            rows,summary=review(root)
            self.assertEqual(summary['undelivered_branch_records'],1)
            self.assertFalse(rows[0]['new_correct'])
            self.assertFalse(rows[0]['plus_1_active_correct'])
            self.assertIsNone(rows[0]['plus_3_active_correct'])
            self.assertFalse(rows[0]['plus_3_observed'])

    def test_partial_validation_cannot_be_summarized_as_complete(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);folder=self.build(root)
            (folder/'validation.json').write_text(json.dumps(dict(status='partial_budget',complete=False)))
            with self.assertRaises(ValueError):review(root)


if __name__=='__main__':unittest.main()
