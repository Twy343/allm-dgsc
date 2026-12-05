"""Run with JAX_PLATFORMS=cpu JAX_NUM_CPU_DEVICES=2 in the allm environment.

Real tiny model sharding and native sampler checks; not a GPU/checkpoint result.
"""
import unittest
import jax
import numpy as np
from kauldron import kd

import test_dynamic_revision_integration as integration
from exp_code.dynamic_revision.context import prepare_context


class TwoDeviceRevisionTests(integration.ConditionIntegrationTests):
    @classmethod
    def setUpClass(cls):
        if jax.device_count()!=2:
            raise unittest.SkipTest('Requires exactly two devices')
        super().setUpClass()
        rule=kd.sharding.FSDPSharding(min_size_to_shard_mb=0)
        cls.chat.params=jax.device_put(cls.chat.params,rule(cls.chat.params))
        cls.chat.context_sharding=kd.sharding.REPLICATED

    def test_weights_are_physically_sharded_and_cache_replicated(self):
        leaves=jax.tree.leaves(self.chat.params)
        self.assertTrue(any(not x.sharding.is_fully_replicated for x in leaves))
        self.assertTrue(all(len(x.sharding.device_set)==2 for x in leaves))
        context=prepare_context(self.chat,['original'],11)
        self.assertTrue(all(x.sharding.is_fully_replicated and len(x.sharding.device_set)==2
                            for x in jax.tree.leaves(context.engine.cache)))

    def test_sharded_native_canvas_equals_debugger(self):
        context=prepare_context(self.chat,['original'],11)
        engine=context.engine
        engine.run()
        sample=jax.jit(lambda params,cache,rng,mask:engine.sampler.sample_next_canvas(
            canvas_length=256,max_denoising_steps=4,batch_size=1,
            params=params,cache=cache,rng=rng,full_attention_mask=mask))
        native=sample(self.chat.params,engine.cache,context.canvas_rng,engine.full_attention_mask)
        np.testing.assert_array_equal(native,engine.state.canvas)


if __name__=='__main__':unittest.main()
