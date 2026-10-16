"""
Tests for prefill_chunk.py (--prefill_chunk_tokens): a block's LLM forward in causal chunks appended to the same
cache equals the one-shot forward.

    python -m unittest tests.test_prefill_chunk -v
    python -m unittest discover -s tests -p test_prefill_chunk.py -v   (if another package named "tests" shadows ours)

- chunk_bounds / check_prefill_chunk_tokens.
- A tiny random Qwen2-VL text decoder (float32, CPU) with DynamicCache and mrope position ids [3, 1, L]: a first
  block (system + frames), an eviction of cached vision tokens (like process_kv_cache), then a second block. Chunked
  == one-shot for the hidden states of every token, the last-token hidden state and the cache, for sdpa and eager.
- QuantKVLayer.attend: chunk queries after their chunk is appended == one-shot, over a quantized past.
- The same decoder with QuantizedKVCache (needs a transformers whose Qwen2-VL attention goes through
  ALL_ATTENTION_FUNCTIONS, like 4.57).
- OfflineVideoEval._block_wise_prefill(_quant) with prefill_chunk_tokens (skipped without qwen_vl_utils / the
  transformers 4.57 cache API).
CPU only.
"""

import importlib.util
import os
import sys
import unittest

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from prefill_chunk import check_prefill_chunk_tokens, chunk_bounds, prefill_forward  # noqa: E402
from quant_kv import QuantizedKVCache, install_quant_attention  # noqa: E402

HIDDEN, HEADS, KV_HEADS, LAYERS = 64, 4, 2, 2
SYS_LEN, ROWS, COLS = 5, 2, 3  # T = 6 tokens per frame
CHUNKS = (1, 4, 6, 7, 13, 1000)


def tiny_text_model(attn="sdpa"):
    """Random Qwen2-VL text decoder (mrope, GQA): Qwen2VLTextModel (transformers >= 4.52) or Qwen2VLModel (older)"""
    from transformers.models.qwen2_vl import configuration_qwen2_vl as cfg_mod
    from transformers.models.qwen2_vl import modeling_qwen2_vl as mod
    kw = dict(vocab_size=64, hidden_size=HIDDEN, intermediate_size=128, num_hidden_layers=LAYERS,
              num_attention_heads=HEADS, num_key_value_heads=KV_HEADS, max_position_embeddings=1024,
              rope_scaling={"type": "mrope", "mrope_section": [2, 3, 3]})
    if hasattr(mod, "Qwen2VLTextModel"):
        config, cls = cfg_mod.Qwen2VLTextConfig(**kw), mod.Qwen2VLTextModel
    else:
        config, cls = cfg_mod.Qwen2VLConfig(**kw), mod.Qwen2VLModel
    config._attn_implementation = attn
    torch.manual_seed(0)
    return cls(config).eval()


def mrope_positions(frames, rows=ROWS, cols=COLS, sys_len=SYS_LEN):
    """[3, 1, sys_len + frames * rows * cols] like get_rope_index: text 0.. on all axes, then (t, h, w) + sys_len"""
    text = torch.arange(sys_len).expand(3, -1)
    t, h, w = torch.meshgrid(torch.arange(frames), torch.arange(rows), torch.arange(cols), indexing="ij")
    vision = torch.stack([t.flatten(), h.flatten(), w.flatten()]) + sys_len
    return torch.cat([text, vision], dim=1).unsqueeze(1)


def cache_kv(cache, layer_idx):
    """(keys, values) of a DynamicCache layer, for the transformers 4.57 (.layers) and older cache APIs"""
    if hasattr(cache, "layers"):
        return cache.layers[layer_idx].keys, cache.layers[layer_idx].values
    return cache.key_cache[layer_idx], cache.value_cache[layer_idx]


def set_cache_kv(cache, layer_idx, k, v):
    if hasattr(cache, "layers"):
        cache.layers[layer_idx].keys, cache.layers[layer_idx].values = k, v
    else:
        cache.key_cache[layer_idx], cache.value_cache[layer_idx] = k, v


def evict(cache, keep):
    """Keep the system tokens and the vision tokens `keep` (indices after the system tokens), every layer and head"""
    for i in range(LAYERS):
        k, v = cache_kv(cache, i)
        idx = torch.cat([torch.arange(SYS_LEN), SYS_LEN + keep])
        set_cache_kv(cache, i, k[:, :, idx], v[:, :, idx])


class Recorder:
    """Wraps the language model, collecting every call's last_hidden_state"""

    def __init__(self, model):
        self.model, self.hidden = model, []

    def __call__(self, **kwargs):
        out = self.model(**kwargs)
        self.hidden.append(out.last_hidden_state)
        return out

    def all_hidden(self):
        return torch.cat(self.hidden, dim=1)


class TestChunkBounds(unittest.TestCase):
    def test_bounds(self):
        self.assertEqual(chunk_bounds(10, 0), [(0, 10)])
        self.assertEqual(chunk_bounds(10, 10), [(0, 10)])
        self.assertEqual(chunk_bounds(10, 100), [(0, 10)])
        self.assertEqual(chunk_bounds(10, 4), [(0, 4), (4, 8), (8, 10)])
        self.assertEqual(chunk_bounds(10, 1), [(i, i + 1) for i in range(10)])

    def test_validation(self):
        for ok in (0, 1, 4096):
            check_prefill_chunk_tokens(ok)
        for bad in (-1, 2.5, "8"):
            with self.assertRaises(ValueError):
                check_prefill_chunk_tokens(bad)

    def test_position_length_mismatch(self):
        with self.assertRaises(ValueError):
            prefill_forward(None, torch.zeros(1, 5, 2), torch.zeros(3, 1, 4, dtype=torch.long), None, 2)


@unittest.skipUnless(importlib.util.find_spec("transformers"), "needs transformers")
class TestDynamicCache(unittest.TestCase):
    def _two_blocks(self, model, chunk_tokens, frames=(4, 3)):
        """Block 1: system + frames[0] frames; evict to 2 frames; block 2: frames[1] frames"""
        from transformers import DynamicCache
        T = ROWS * COLS
        pos = mrope_positions(sum(frames))
        g = torch.Generator().manual_seed(1)
        embeds = torch.randn(1, pos.shape[-1], HIDDEN, generator=g)
        n1 = SYS_LEN + frames[0] * T
        rec = Recorder(model)
        with torch.no_grad():
            cache, last1 = prefill_forward(rec, embeds[:, :n1], pos[..., :n1], DynamicCache(), chunk_tokens)
            # Per-head eviction would need per-head indices; keeping the same tokens in all heads is enough here
            evict(cache, torch.tensor([1, 3, 5, 8, 13, 20, 21, 22, 23, 9, 10, 11]).sort().values)
            cache, last2 = prefill_forward(rec, embeds[:, n1:], pos[..., n1:], cache, chunk_tokens)
        return cache, last1, last2, rec.all_hidden()

    def test_chunked_equals_one_shot(self):
        for attn in ("sdpa", "eager"):
            model = tiny_text_model(attn)
            ref_cache, ref1, ref2, ref_hidden = self._two_blocks(model, 0)
            self.assertEqual(ref_hidden.shape[1], SYS_LEN + 7 * ROWS * COLS)
            for chunk in CHUNKS:
                with self.subTest(attn=attn, chunk=chunk):
                    cache, last1, last2, hidden = self._two_blocks(model, chunk)
                    torch.testing.assert_close(hidden, ref_hidden, atol=1e-5, rtol=1e-5)
                    torch.testing.assert_close(last1, ref1, atol=1e-5, rtol=1e-5)
                    torch.testing.assert_close(last2, ref2, atol=1e-5, rtol=1e-5)
                    torch.testing.assert_close(last2, ref_hidden[:, -1], atol=1e-5, rtol=1e-5)
                    for i in range(LAYERS):
                        for a, b in zip(cache_kv(cache, i), cache_kv(ref_cache, i)):
                            torch.testing.assert_close(a, b, atol=1e-5, rtol=1e-5)
                    self.assertEqual(cache.get_seq_length(), SYS_LEN + 12 + 3 * ROWS * COLS)

    def test_decode_after_chunked_prefill(self):
        """The next forward (the question) sees the same cache"""
        model = tiny_text_model()
        outs = []
        for chunk in (0, 5):
            cache, *_ = self._two_blocks(model, chunk)
            pos = torch.arange(4).view(1, 1, -1).expand(3, 1, -1) + SYS_LEN + 7
            with torch.no_grad():
                outs.append(model(inputs_embeds=torch.ones(1, 4, HIDDEN), position_ids=pos, past_key_values=cache,
                                  use_cache=True).last_hidden_state)
        torch.testing.assert_close(outs[0], outs[1], atol=1e-5, rtol=1e-5)

    def test_causal_within_chunk(self):
        """Changing a later token of the block changes nothing before it, chunked or not"""
        from transformers import DynamicCache
        model = tiny_text_model()
        pos = mrope_positions(3)
        g = torch.Generator().manual_seed(2)
        embeds = torch.randn(1, pos.shape[-1], HIDDEN, generator=g)
        changed = embeds.clone()
        changed[:, 15:] += 1.0
        for chunk in (0, 4, 10):
            hidden = []
            for e in (embeds, changed):
                rec = Recorder(model)
                with torch.no_grad():
                    prefill_forward(rec, e, pos, DynamicCache(), chunk)
                hidden.append(rec.all_hidden())
            torch.testing.assert_close(hidden[0][:, :15], hidden[1][:, :15], atol=1e-6, rtol=1e-6)
            self.assertFalse(torch.allclose(hidden[0][:, 15:], hidden[1][:, 15:]))


class TestQuantLayerAttend(unittest.TestCase):
    """QuantKVLayer.attend aligns a chunk's queries bottom-right to the FP16 part: chunked == one-shot"""

    def _layer_with_past(self):
        g = torch.Generator().manual_seed(0)
        cache = QuantizedKVCache(num_layers=1, num_kv_heads=2, head_dim=64, bits=4, sys_len=3, q_chunk=3, k_tile=5,
                                 use_flash=False, fp_elem_bytes=4)
        n = 3 + 10 * 4
        cache.update(torch.randn(1, 2, n, 64, generator=g), torch.randn(1, 2, n, 64, generator=g), 0)
        cache.compress(cache.layers[0].nbytes() // 2, 4, 2, "infinipot-v", 0.25)
        self.assertGreater(cache.layers[0].num_quant(), 0)
        return cache

    def test_chunked_attend(self):
        g = torch.Generator().manual_seed(3)
        k, v = torch.randn(1, 2, 11, 64, generator=g), torch.randn(1, 2, 11, 64, generator=g)
        q = torch.randn(1, 4, 11, 64, generator=g)
        ref_cache = self._layer_with_past()
        ref_cache.update(k, v, 0)
        ref = ref_cache.layers[0].attend(q, 0.125)
        for chunk in (1, 2, 4, 11):
            with self.subTest(chunk=chunk):
                cache = self._layer_with_past()
                outs = []
                for a, b in chunk_bounds(11, chunk):
                    cache.update(k[:, :, a:b], v[:, :, a:b], 0)
                    outs.append(cache.layers[0].attend(q[:, :, a:b], 0.125))
                torch.testing.assert_close(torch.cat(outs, dim=1), ref, atol=1e-5, rtol=1e-5)
                torch.testing.assert_close(cache.layers[0].fp_k, ref_cache.layers[0].fp_k, rtol=0, atol=0)
                self.assertEqual(cache.layers[0].seen, ref_cache.layers[0].seen)


def _uses_attention_interface():
    if not importlib.util.find_spec("transformers"):
        return False
    from transformers.models.qwen2_vl import modeling_qwen2_vl as mod
    return hasattr(mod, "ALL_ATTENTION_FUNCTIONS")


@unittest.skipUnless(_uses_attention_interface(), "needs Qwen2-VL attention through ALL_ATTENTION_FUNCTIONS")
class TestQuantizedCacheModel(unittest.TestCase):
    def _prefill(self, model, chunk_tokens):
        T = ROWS * COLS
        pos = mrope_positions(10)
        g = torch.Generator().manual_seed(4)
        embeds = torch.randn(1, pos.shape[-1], HIDDEN, generator=g)
        cache = QuantizedKVCache(num_layers=LAYERS, num_kv_heads=KV_HEADS, head_dim=HIDDEN // HEADS, bits=4,
                                 sys_len=SYS_LEN, group_size=16, q_chunk=4, k_tile=7, use_flash=False,
                                 fp_elem_bytes=4)
        n1 = SYS_LEN + 6 * T
        rec = Recorder(model)
        with torch.no_grad():
            cache, _ = prefill_forward(rec, embeds[:, :n1], pos[..., :n1], cache, chunk_tokens)
            self.assertTrue(cache.compress(cache.nbytes() // 2, T, 2, "infinipot-v", 0.25))
            cache, last = prefill_forward(rec, embeds[:, n1:], pos[..., n1:], cache, chunk_tokens)
        return cache, last, rec.all_hidden()

    def test_chunked_equals_one_shot(self):
        install_quant_attention()
        model = tiny_text_model("sdpa")
        ref_cache, ref_last, ref_hidden = self._prefill(model, 0)
        self.assertGreater(ref_cache.layers[0].num_quant(), 0)
        for chunk in (1, 5, 6, 17):
            with self.subTest(chunk=chunk):
                cache, last, hidden = self._prefill(model, chunk)
                torch.testing.assert_close(hidden, ref_hidden, atol=1e-5, rtol=1e-5)
                torch.testing.assert_close(last, ref_last, atol=1e-5, rtol=1e-5)
                for la, lb in zip(cache.layers, ref_cache.layers):
                    torch.testing.assert_close(la.fp_k, lb.fp_k, atol=1e-5, rtol=1e-5)
                    torch.testing.assert_close(la.fp_v, lb.fp_v, atol=1e-5, rtol=1e-5)
                    self.assertTrue(torch.equal(la.pos, lb.pos))


def _eval_path_available():
    if not (importlib.util.find_spec("qwen_vl_utils") and importlib.util.find_spec("transformers")):
        return False
    from transformers import DynamicCache
    return hasattr(DynamicCache(), "layers")  # transformers 4.57 cache API used by the eval code


@unittest.skipUnless(_eval_path_available(), "needs qwen_vl_utils and the transformers 4.57 cache API")
class TestEvaluatorPrefill(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import test_quant_kv
        from qwen_inference_ovu import OfflineVideoEval
        cls.tq = test_quant_kv
        cls.model = test_quant_kv.tiny_qwen25vl()
        cls.Eval = OfflineVideoEval

    def _evaluator(self, kv_bits, chunk, **kw):
        kw = {"block_size": 8, "compress_frame_num": 6, "compression_method": "infinipot-v", **kw}
        return self.Eval("tiny/Qwen2.5-VL-tiny", model=self.model, processor=object(), kv_bits=kv_bits,
                         prefill_chunk_tokens=chunk, **kw)

    def test_fp16_block_path(self):
        from transformers import DynamicCache
        inputs, sys_len, T, frames = self.tq.tiny_inputs(frames=20)
        for kw in ({}, {"adaptive_pooling": True}, {"kept_kv_bits": 4}, {"fake_quant_bits": 4}):
            caches = {}
            for chunk in (0, 7):
                ev = self._evaluator(16, chunk, **kw)
                quantizer = None
                if ev.kept_kv_bits < 16:
                    from quant_kv import KeptKVQuantizer
                    quantizer = KeptKVQuantizer(len(self.model.model.language_model.layers), ev.kept_kv_bits)
                past, _ = ev._block_wise_prefill(inputs, inputs["input_ids"], DynamicCache(), sys_len, 5, T,
                                                 frames * T, frames, quantizer=quantizer)
                caches[chunk] = (past, ev.last_prefill_hidden)
            with self.subTest(**kw):
                (a, ha), (b, hb) = caches[0], caches[7]
                torch.testing.assert_close(ha, hb, atol=1e-4, rtol=1e-4)
                for la, lb in zip(a.layers, b.layers):
                    torch.testing.assert_close(la.keys, lb.keys, atol=1e-4, rtol=1e-4)
                    torch.testing.assert_close(la.values, lb.values, atol=1e-4, rtol=1e-4)

    def test_quant_block_path(self):
        inputs, sys_len, T, frames = self.tq.tiny_inputs(frames=40)
        caches = {}
        for chunk in (0, 7):
            ev = self._evaluator(4, chunk)
            caches[chunk], _ = ev._block_wise_prefill_quant(inputs, inputs["input_ids"], sys_len, T, frames)
        for la, lb in zip(caches[0].layers, caches[7].layers):
            torch.testing.assert_close(la.fp_k, lb.fp_k, atol=1e-4, rtol=1e-4)
            self.assertTrue(torch.equal(la.pos, lb.pos))


if __name__ == "__main__":
    unittest.main()
