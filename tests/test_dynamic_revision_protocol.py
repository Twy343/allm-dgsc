import dataclasses
import json
from pathlib import Path
import unittest
from unittest import mock
import types

import numpy as np

from exp_code.dynamic_revision.protocol import (
    active_context_state, expected, expression_value, parse_answer, prompt,
    reopen_state, score, trigger_matches, validate_plan)
from exp_code.dynamic_revision.rules import apply_sc_recipe


@dataclasses.dataclass(frozen=True)
class State:
    step: int
    canvas: object
    sc_embeddings: object
    rng: object
    done: object
    sc_logits: object = None


def state(step=3, stopped=False):
    return State(step, np.ones((2, 3), dtype=int), np.ones((2, 3, 4)),
                 object(), np.array([stopped, True]), object())


class RevisionProtocolTests(unittest.TestCase):
    def setUp(self):
        root = Path(__file__).resolve().parents[1]
        self.plan = validate_plan(json.loads((root/'configs/dynamic_revision.json').read_text()))

    def test_oracles_track_changed_intermediates_and_same_final(self):
        inventory, itinerary, billing = self.plan['cases']
        self.assertEqual([expected(inventory, s)['quote'] for s in inventory['snapshots']], [100, 80, 100])
        travel = [expected(itinerary, s) for s in itinerary['snapshots']]
        self.assertEqual([a['on_time'] for a in travel], [True, False, True])
        self.assertEqual(travel[0]['destination_minute'], travel[2]['destination_minute'])
        self.assertNotEqual(travel[0]['departure_minute'], travel[2]['departure_minute'])
        bills = [expected(billing, s) for s in billing['snapshots']]
        self.assertEqual([a['total'] for a in bills], [40, 52, 40])
        self.assertNotEqual(bills[0]['subtotal'], bills[2]['subtotal'])

    def test_prompt_contains_only_current_state_not_oracle_or_future(self):
        case = self.plan['cases'][0]
        text = prompt(case, case['snapshots'][0])
        self.assertNotIn('"quote": 100', text)
        self.assertNotIn('"reserved": 11', text)
        self.assertIn('"reserved": 7', text)

    def test_formula_never_executes_calls_or_attributes(self):
        for text in ['__import__("os")', 'value.items()', 'x.__class__']:
            with self.assertRaises(ValueError):
                expression_value(text, {'x': 1})

    def test_ambiguous_duplicate_and_nonfinite_json_are_not_correct(self):
        for text in ['{"a":1}{"a":1}', '{"a":0,"a":1}', '{"a":NaN}']:
            self.assertIsNone(parse_answer(text, ['a']))
        self.assertFalse(score('{"a":true}', {'a': 1})['correct'])

    def test_semantic_scores_required_and_preserved_fields(self):
        result = score('{"available":16,"shop":"North"}',
                       {'available':16, 'shop':'North'}, {'available':20, 'shop':'North'})
        self.assertTrue(result['correct'])
        self.assertEqual(result['required_fields'], ['available'])
        self.assertEqual(result['unaffected_field_accuracy'], 1)
        self.assertIsNone(score('broken', {'a':1}, {'a':0})['required_field_accuracy'])

    def test_active_update_preserves_canvas_rng_time_and_nonfocus_sc(self):
        original = state()
        changed = active_context_state(original, 'reset', np, focus=0)
        self.assertIs(changed.canvas, original.canvas)
        self.assertIs(changed.rng, original.rng)
        self.assertIs(changed.done, original.done)
        self.assertEqual(changed.step, original.step)
        self.assertTrue(np.all(changed.sc_embeddings[0] == 0))
        np.testing.assert_array_equal(changed.sc_embeddings[1], original.sc_embeddings[1])
        self.assertTrue(np.all(original.sc_embeddings == 1))
        self.assertIsNone(changed.sc_logits)

    def test_active_update_cannot_silently_reopen(self):
        with self.assertRaises(ValueError):
            active_context_state(state(stopped=True), 'reuse', np)

    def test_reopen_is_explicit_new_episode_with_new_rng(self):
        previous = state(stopped=True)
        initial = dataclasses.replace(state(step=0), done=np.zeros(2, dtype=bool))
        reopened = reopen_state(previous, initial, 'reuse', np)
        self.assertEqual(reopened.step, 0)
        self.assertIs(reopened.rng, initial.rng)
        self.assertIs(reopened.canvas, previous.canvas)
        self.assertIs(reopened.sc_embeddings, previous.sc_embeddings)
        self.assertFalse(reopened.done.any())
        with self.assertRaises(ValueError):
            reopen_state(state(stopped=False), initial, 'reuse', np)

    def test_trigger_requires_actual_acceptance_and_declared_window(self):
        rule = dict(min_step=3, max_step=8, accepted_tokens=[dict(position=1, token_id=5)])
        def match(step=4, accepted=True, active=True):
            return trigger_matches(rule, step=step, canvas=[0,5], accepted=[True,accepted], focus_active=active)
        self.assertTrue(match())
        self.assertFalse(match(accepted=False))
        self.assertFalse(match(active=False))
        self.assertFalse(match(step=9))

    def test_partial_sc_recipe_rolls_back_state_and_log(self):
        class Engine:
            def __init__(self):
                self.state, self.edits = state(), []
            def zero_sc(self, position, batch):
                if position == 2:
                    raise ValueError('Second row invalid')
                self.state = dataclasses.replace(self.state, sc_embeddings=np.zeros((2,3,4)))
                self.edits.append(dict(position=position))
        engine = Engine()
        original = engine.state
        with self.assertRaises(ValueError):
            apply_sc_recipe(engine, dict(kind='zero_region', rows=[dict(position=1),dict(position=2)]))
        self.assertIs(engine.state, original)
        self.assertEqual(engine.edits, [])

    def test_context_fork_keeps_new_cache_and_source_rng(self):
        from exp_code.dynamic_revision import context
        original = state()
        source = types.SimpleNamespace(snapshots={'t3': (original,)}, state=state(step=7))
        new_cache = object()
        class FakeEngine:
            def __init__(self):
                self.state = dataclasses.replace(state(step=0), done=np.zeros(2, bool))
                self.cache, self.snapshots, self.edits = new_cache, {}, []
                self.sampler = types.SimpleNamespace(max_denoising_steps=48)
            def restore(self, name):
                self.state = self.snapshots[name][0]
        dest = types.SimpleNamespace(metadata={'prefix_kv_sha256':'new-prefix', 'canvas_start_positions':[40,40]})
        with mock.patch.dict('sys.modules', {'jax':types.ModuleType('jax'), 'jax.numpy':np}), \
             mock.patch.object(context, 'new_engine', side_effect=lambda _:FakeEngine()):
            fork = context.fork_context(source, dest, mode='active', policy='reuse', snapshot='t3')
        self.assertIs(fork.cache, new_cache)
        self.assertIs(fork.state.rng, original.rng)
        self.assertIs(fork.state.canvas, original.canvas)
        self.assertEqual(fork.state.step, 3)
        self.assertEqual(source.state.step, 7)
        self.assertEqual(fork.edits[0]['first_affected_step'], 4)

    def test_foreign_stop_or_missing_breakpoint_fails_before_branch(self):
        from exp_code.dynamic_revision import context
        dest = types.SimpleNamespace()
        fake = types.SimpleNamespace(snapshots={}, state=state(step=0))
        with mock.patch.dict('sys.modules', {'jax':types.ModuleType('jax'), 'jax.numpy':np}), \
             mock.patch.object(context, 'new_engine', return_value=fake):
            with self.assertRaises(ValueError):
                context.fork_context(types.SimpleNamespace(snapshots={}), dest,
                                     mode='active', policy='reuse', snapshot='missing')


if __name__ == '__main__':
    unittest.main()
