"""Real tiny JAX model + actual upstream prefix prefill, without a checkpoint.

Tokenization is a fixed test adapter. This verifies state/cache APIs, not model
capability or the full-checkpoint gate. Run in the configured allm environment.
"""
import unittest
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
from gemma import gm
from gemma.diffusion import _models, _sampler
from gemma.gm.nn.gemma4 import _config, _modules
from gemma.gm.utils import _types

from exp_code.dynamic_revision.context import array_hash, fork_context, prepare_context


class TinyChat:
    """Production prefill/model with deterministic tiny-vocabulary input IDs."""
    def __init__(self, model, params, config):
        self.model, self.params, self.config = model, params, config
        self.tokenizer = gm.testing.DummyTokenizer()
        self.cache_length, self.max_out_length, self.pad_length = 16, 3, None
        self.sampling = None

    def _get_inputs(self, **kwargs):
        ids = [1,7,8,9] if 'updated' in kwargs['prompt'][0] else [1,5,6]
        return _types.Input(text=jnp.array([ids], dtype=jnp.int32), images=None,
                            config=self.config.input_config)

    def _initialize_sampler_loop(self, sampling):
        return _sampler.DiffusionSampler(model=self.model, end_tokens=(), forbidden_tokens=(),
            sampling=None, cache_length=16, special_tokens=None, canvas_length=3,
            max_denoising_steps=4, text_vocab_size=32)


class RevisionIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cfg = _config.TransformerConfig(num_embed=32, embed_dim=8, num_heads=2,
            num_kv_heads=1, head_dim=4, hidden_dim=16,
            attention_types=[_modules.AttentionType.GLOBAL], kv_cache_sharing_config=None,
            use_post_attn_norm=True, use_post_ffw_norm=True, final_logit_softcap=None,
            global_rope_proportion=1.)
        model = _models.DiffusionGemma_26B_A4B(config=cfg)
        params = model.init(jax.random.PRNGKey(7), tokens=jnp.ones((1,3),jnp.int32),
            sc_embeddings=jnp.zeros((1,3,8)), method=model.call_with_self_conditioning)['params']
        cls.chat = TinyChat(model, params, cfg)

    def test_real_input_and_prefill_recompute_cache_and_positions(self):
        old = prepare_context(self.chat, ['original'], 11)
        new = prepare_context(self.chat, ['updated'], 11)
        self.assertEqual(old.metadata['prompt_token_sha256'], array_hash(jnp.array([[1,5,6]],jnp.int32)))
        self.assertNotEqual(old.metadata['prefix_kv_sha256'], new.metadata['prefix_kv_sha256'])
        self.assertEqual(old.metadata['canvas_start_positions'], [3])
        self.assertEqual(new.metadata['canvas_start_positions'], [4])

    def test_active_fork_uses_new_kv_without_resetting_rng_time_or_canvas(self):
        source = prepare_context(self.chat, ['original'], 11)
        target = prepare_context(self.chat, ['updated'], 11)
        engine = source.engine
        engine.until(1)
        engine.save('t1')
        before = engine.state
        fork = fork_context(engine, target, mode='active', policy='reuse', snapshot='t1')
        self.assertIs(fork.cache, target.engine.cache)
        self.assertEqual(fork.state.step, 1)
        np.testing.assert_array_equal(fork.state.canvas, before.canvas)
        np.testing.assert_array_equal(jax.random.key_data(fork.state.rng),jax.random.key_data(before.rng))
        np.testing.assert_array_equal(fork.positions, target.engine.positions)
        fork.step()
        self.assertEqual(fork.recorder.events[-1]['position_offsets'].tolist(), [4])
        self.assertEqual(fork.state.step, 2)
        self.assertIs(engine.state, before)

    def test_same_context_fork_replays_actual_sampling_exactly(self):
        context = prepare_context(self.chat, ['original'], 11)
        engine = context.engine
        engine.until(1)
        engine.save('t1')
        fork = fork_context(engine, context, mode='active', policy='reuse', snapshot='t1')
        expected = engine.run()
        actual = fork.run()
        for field in ('canvas','sc_embeddings','sc_logits','done'):
            np.testing.assert_array_equal(getattr(actual,field), getattr(expected,field))
        for a,b in zip(engine.recorder.events,fork.recorder.events,strict=True):
            for key in ('before','sampled','accepted','after','entropy'):
                np.testing.assert_array_equal(a[key], b[key])


if __name__ == '__main__':
    unittest.main()
