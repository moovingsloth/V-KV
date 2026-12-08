"""
Tests for the KIVI INT format (--kv_quantizer kivi, quant_kv.kivi_* and QuantizedKVCache(quantizer="kivi"))

    python -m unittest tests.test_kivi -v

- Keys per channel over groups of 32 tokens, values per token in groups of 32; error within half a step.
- A kept token holds exactly the codes KIVI gives it on the whole stream (groups of 32 positions), across
  compressions and evictions.
- Residual: the recent FP16 frames cover at least kivi_residual tokens; old tokens short of a key group stay FP16.
- nbytes() is the sum of every stored tensor and equals the byte formula of docs/kivi_int4.md; budgets hold.
- A target below the FP16 part a compression must keep (system, carry, residual) raises with the cache unchanged;
  the INT prefill rejects such settings and takes the TaR share from the recent frames actually kept FP16.
- kv_bits 16 ignores --kv_quantizer; minmax / oscar are covered by test_quant_kv / test_int_kv_pool / test_oscar.
CPU only.
"""

import os
import sys
import unittest
from unittest import mock

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from vkv.quant_kv import (  # noqa: E402
    KIVI_GROUP, KIVI_RESIDUAL, FakeQuantEviction, QuantizedKVCache, _attention_math, dequantize_groups,
    kivi_dequantize_keys, kivi_group_bytes, kivi_quantize_keys, kivi_token_bytes, quantize_groups, tar_share_of_past,
)
from test_quant_kv import _reference_kv, tiny_inputs, tiny_qwen25vl  # noqa: E402


def _stream(H, n, D, seed, dtype=torch.float16):
    g = torch.Generator().manual_seed(seed)
    k = torch.randn(1, H, n, D, generator=g) * 2 + 0.5
    v = torch.randn(1, H, n, D, generator=g) * torch.rand(1, H, n, 1, generator=g)
    return k.to(dtype), v.to(dtype)


def _expand(stat, group=KIVI_GROUP):
    """Per-group key statistics [..., G, D] -> per token [..., G * group, D]"""
    return stat.repeat_interleave(group, dim=-2)


def _layer_bytes(layer):
    """Bytes of every tensor the layer holds (whatever _tensors lists)"""
    return sum(t.numel() * t.element_size() for t in vars(layer).values() if isinstance(t, torch.Tensor))


def _formula_bytes(layer):
    """docs/kivi_int4.md: 2 H D e N_fp + H N_q (2 D b / 8 + 4 D / 32 + 4) + G (4 H D + 4)"""
    cache = layer.cache
    H, D, e = cache.num_kv_heads, cache.head_dim, layer.fp_k.element_size()
    n_groups = 0 if layer.k_groups is None else layer.k_groups.numel()
    per_token = 2 * D * cache.bits // 8 + 2 * 2 * D // KIVI_GROUP + 4
    return 2 * H * D * e * layer.num_fp() + H * layer.num_quant() * per_token + n_groups * (2 * H * D * 2 + 4)


class TestKiviQuantizer(unittest.TestCase):
    def test_token_and_group_bytes(self):
        # K + V codes, V scale / zero per 32 values, int32 position; a key group: fp16 scale / zero per channel
        self.assertEqual(kivi_token_bytes(128, 4), 64 + 64 + 2 * 4 * 2 + 4)
        self.assertEqual(kivi_token_bytes(128, 4), 148)
        self.assertEqual(kivi_token_bytes(128, 2), 32 + 32 + 16 + 4)
        self.assertEqual(kivi_group_bytes(4, 128), 4 * 128 * 2 * 2 + 4)

    def test_roundtrip_error_bound(self):
        g = torch.Generator().manual_seed(0)
        k = torch.randn(1, 2, 96, 128, generator=g) * 3 + 1
        v = torch.randn(1, 2, 96, 128, generator=g) * 2
        for bits in (2, 4):
            packed, scale, zero = kivi_quantize_keys(k, bits)
            self.assertEqual(packed.shape, (1, 2, 96, 128 * bits // 8))
            self.assertEqual(scale.shape, (1, 2, 3, 128))  # one per channel and group of 32 tokens
            self.assertEqual(scale.dtype, torch.float16)
            k_hat = kivi_dequantize_keys(packed, _expand(scale), _expand(zero), bits, torch.float32)
            bound = _expand(scale).float() * 0.5 + 1e-2 * k.abs().max()
            self.assertTrue(bool(((k_hat - k).abs() <= bound).all()), f"bits={bits}")
            # Values: per token, groups of 32 along head_dim
            vp, vs, vz = quantize_groups(v, bits, KIVI_GROUP)
            self.assertEqual(vs.shape, (1, 2, 96, 4))
            v_hat = dequantize_groups(vp, vs, vz, bits, torch.float32, KIVI_GROUP)
            err = (v_hat - v).abs().reshape(1, 2, 96, 4, 32)
            self.assertTrue(bool((err <= vs.float().unsqueeze(-1) * 0.5 + 1e-2 * v.abs().max()).all()))
        # INT4 relative error of a Gaussian: well under 10 %
        packed, scale, zero = kivi_quantize_keys(k, 4)
        k_hat = kivi_dequantize_keys(packed, _expand(scale), _expand(zero), 4, torch.float32)
        self.assertLess(float((k_hat - k).norm() / k.norm()), 0.1)

    def test_outlier_channel_stays_in_its_channel(self):
        """KIVI's point: a key outlier channel does not widen the grid of the other channels"""
        g = torch.Generator().manual_seed(1)
        k = torch.randn(1, 1, 64, 128, generator=g)
        k[..., 7] += 50.0
        packed, scale, zero = kivi_quantize_keys(k, 4)
        k_kivi = kivi_dequantize_keys(packed, _expand(scale), _expand(zero), 4, torch.float32)
        k_tok = dequantize_groups(*quantize_groups(k, 4, KIVI_GROUP), 4, torch.float32, KIVI_GROUP)
        # The other channels of the outlier's value group (per token: one grid for channels 0-31)
        others = torch.zeros(128, dtype=torch.bool)
        others[:KIVI_GROUP] = True
        others[7] = False
        self.assertLess(float((k_kivi - k)[..., others].abs().mean()),
                        0.2 * float((k_tok - k)[..., others].abs().mean()))

    def test_constant_channel_is_exact(self):
        k = torch.full((1, 1, 32, 64), 0.75)
        packed, scale, zero = kivi_quantize_keys(k, 4)
        self.assertTrue(torch.equal(kivi_dequantize_keys(packed, _expand(scale), _expand(zero), 4, torch.float32), k))

    def test_partial_group_rejected(self):
        with self.assertRaises(AssertionError):  # 1 token is not a key group: the cache keeps it FP16
            kivi_quantize_keys(torch.randn(1, 1, 1, 64), 4)


class TestKiviCache(unittest.TestCase):
    H, D, sys_len, T = 2, 64, 3, 6

    def _cache(self, L=1, bits=4, residual=12, pool=False, **kw):
        cache = QuantizedKVCache(L, self.H, self.D, bits, self.sys_len, quantizer="kivi", use_flash=False,
                                 fp_elem_bytes=2, kivi_residual=residual, adaptive_pooling=pool, **kw)
        cache.frame_grid = (2, 3)
        return cache

    def _feed(self, cache, k, v):
        for l in range(len(cache.layers)):
            cache.update(k, v, l)

    def test_format_and_defaults(self):
        cache = QuantizedKVCache(2, 4, 128, 4, 10, quantizer="kivi")
        self.assertEqual((cache.group_size, cache.kivi_residual), (KIVI_GROUP, KIVI_RESIDUAL))
        self.assertEqual((cache.group_size, cache.kivi_residual), (32, 128))
        self.assertFalse(cache.key_channel_norm)
        self.assertFalse(cache.needs_key_stats)
        self.assertEqual(cache.quant_token_bytes, 148)
        self.assertEqual(cache.kivi_group_bytes, 4 * 128 * 4 + 4)

    def test_residual_and_carry(self):
        """Recent frames raised to cover kivi_residual tokens; old tokens short of a key group stay FP16"""
        s, T = self.sys_len, self.T
        for recent, residual, R in ((1, 12, 2), (3, 12, 3), (0, 1, 1), (2, 0, 2)):
            with self.subTest(recent=recent, residual=residual):
                cache = self._cache(residual=residual)
                layer = cache.layers[0]
                n = s + 20 * T
                self._feed(cache, *_stream(self.H, n, self.D, 0))
                self.assertTrue(cache.compress(10 ** 9, T, recent, "infinipot-v", 0.25))
                n_old = (20 - R) * T
                carry = n_old % KIVI_GROUP
                self.assertEqual(layer.fp_carry, carry)
                self.assertEqual(layer.num_fp(), s + carry + R * T)
                self.assertEqual(layer.num_quant(), n_old - carry)  # everything fits: all whole groups kept
                self.assertTrue(torch.equal(layer.fp_positions(),
                                            torch.cat([torch.arange(s), torch.arange(n - carry - R * T, n)])))
                self.assertTrue(torch.equal(layer.k_groups, torch.arange((n_old - carry) // KIVI_GROUP,
                                                                         dtype=torch.int32)))
        # The default residual: 128 tokens = 22 frames of 6 tokens, more than the 5 recent frames
        cache = self._cache(residual=KIVI_RESIDUAL)
        self._feed(cache, *_stream(self.H, s + 22 * T, self.D, 0))
        self.assertFalse(cache.compress(10 ** 9, T, 5, "infinipot-v", 0.25))  # all within the residual
        self._feed(cache, *_stream(self.H, 6 * T, self.D, 1))
        self.assertTrue(cache.compress(10 ** 9, T, 5, "infinipot-v", 0.25))
        self.assertEqual(cache.layers[0].num_fp(), s + 22 * T + 4)  # 6 old frames = 32 quantized + 4 carried
        # 64 tokens per frame (Video-MME 6K): 5 recent frames = 320 tokens already cover the residual
        cache = QuantizedKVCache(1, 1, 64, 4, 1, quantizer="kivi", use_flash=False)
        cache.update(*_stream(1, 1 + 8 * 64, 64, 2), 0)
        cache.compress(10 ** 9, 64, 5, "infinipot-v", 0.25)
        self.assertEqual(cache.layers[0].num_fp(), 1 + 5 * 64)

    def test_kept_tokens_have_stream_codes(self):
        """Over compressions with eviction (stored tokens dropped too), every kept token is KIVI of the whole
        stream at its position, never re-quantized"""
        s, T, H, D = self.sys_len, self.T, self.H, self.D
        k_all, v_all = _stream(H, s + 60 * T, D, 3)
        for pool in (False, True):
            for method in ("infinipot-v", "uniform", "swa"):
                with self.subTest(pool=pool, method=method):
                    cache = self._cache(pool=pool)
                    layer = cache.layers[0]
                    end, evicted_stored = s + 20 * T, False
                    self._feed(cache, k_all[:, :, :end], v_all[:, :, :end])
                    for step in range(5):
                        before = set() if layer.pos is None else set(layer.pos[0, 0].tolist())
                        target = cache.nbytes() * 6 // 10
                        self.assertTrue(cache.compress(target, T, 1, method, 0.25))
                        self.assertLessEqual(cache.nbytes(), target)
                        evicted_stored |= bool(before - set(layer.pos[0, 0].tolist()))
                        self._feed(cache, k_all[:, :, end:end + 8 * T], v_all[:, :, end:end + 8 * T])
                        end += 8 * T
                    self.assertTrue(evicted_stored)
                    n_q = layer.num_quant()
                    self.assertGreater(n_q, 0)
                    # KIVI of the whole stream: key groups of 32 positions from the first vision token
                    n_groups = int(layer.k_groups.max()) + 1
                    vis_k = k_all[:, :, s:s + n_groups * KIVI_GROUP]
                    vis_v = v_all[:, :, s:s + n_groups * KIVI_GROUP]
                    kp, ks, kz = kivi_quantize_keys(vis_k, 4)
                    k_ref = kivi_dequantize_keys(kp, _expand(ks), _expand(kz), 4, torch.float32)
                    v_ref = dequantize_groups(*quantize_groups(vis_v, 4, KIVI_GROUP), 4, torch.float32, KIVI_GROUP)
                    idx = (layer.pos.long() - s).unsqueeze(-1).expand(-1, -1, -1, D)
                    k_hat, v_hat = layer.dequant_range(0, n_q, torch.float32)
                    self.assertTrue(torch.equal(k_hat, k_ref.gather(2, idx)))
                    self.assertTrue(torch.equal(v_hat, v_ref.gather(2, idx)))
                    # Only live key groups are stored, each held by some head
                    live = torch.unique((layer.pos.long() - s) // KIVI_GROUP)
                    self.assertTrue(torch.equal(layer.k_groups.long(), live))
                    self.assertEqual(tuple(layer.k_scale.shape), (1, H, live.numel(), D))
                    # Positions sorted per head, FP16 part = the most recent tokens
                    self.assertTrue(bool((layer.pos.diff(dim=2) > 0).all()))
                    self.assertLess(int(layer.pos.max()), int(layer.fp_positions()[s]))

    def test_nbytes_accounting(self):
        """nbytes() = the bytes of every stored tensor = the formula of docs/kivi_int4.md, within the budget"""
        s, T = self.sys_len, self.T
        k_all, v_all = _stream(self.H, s + 50 * T, self.D, 4)
        for bits in (4, 2, 8):
            cache = self._cache(L=2, bits=bits)
            end = s + 20 * T
            self._feed(cache, k_all[:, :, :end], v_all[:, :, :end])
            for step in range(4):
                target = cache.nbytes() * 6 // 10
                cache.compress(target, T, 1, "infinipot-v", 0.25)
                for layer in cache.layers:
                    self.assertEqual(layer.nbytes(), _layer_bytes(layer))
                    self.assertEqual(layer.nbytes(), _formula_bytes(layer))
                    self.assertLessEqual(layer.nbytes(), target // 2)
                    # The stored tensors: codes and value stats per token, key stats per live group
                    n, G = layer.num_quant(), layer.k_groups.numel()
                    self.assertEqual(tuple(layer.k_codes.shape), (1, self.H, n, self.D * bits // 8))
                    self.assertEqual(tuple(layer.v_scale.shape), (1, self.H, n, self.D // KIVI_GROUP))
                    self.assertEqual(tuple(layer.k_zero.shape), (1, self.H, G, self.D))
                    self.assertEqual(layer.k_groups.dtype, torch.int32)
                    self.assertGreater(n, 0)
                self.assertEqual(cache.nbytes(), sum(_layer_bytes(l) for l in cache.layers))
                self.assertEqual(cache.stats()["kv_bytes"], cache.nbytes())
                self._feed(cache, k_all[:, :, end:end + 6 * T], v_all[:, :, end:end + 6 * T])
                end += 6 * T
                for layer in cache.layers:  # appended FP16 tokens are counted too
                    self.assertEqual(layer.nbytes(), _formula_bytes(layer))

    def test_sparse_groups_cost_tokens(self):
        """Group statistics are paid per live group: spread-out tokens leave fewer tokens than packed ones"""
        s, T = self.sys_len, self.T
        k, v = _stream(self.H, s + 40 * T, self.D, 5)
        kept = {}
        for method in ("uniform", "swa"):  # uniform spreads over every group, swa packs the newest ones
            cache = self._cache()
            self._feed(cache, k, v)
            cache.compress(cache.nbytes() // 4, T, 1, method, 0.25)
            kept[method] = cache.layers[0].num_quant()
            self.assertEqual(cache.layers[0].nbytes(), _formula_bytes(cache.layers[0]))
        self.assertLess(kept["uniform"], kept["swa"])

    def test_one_token(self):
        """A single old token stays FP16 (no whole key group); one kept token keeps one live group"""
        s, D = self.sys_len, self.D
        cache = QuantizedKVCache(1, self.H, D, 4, s, quantizer="kivi", use_flash=False, fp_elem_bytes=2,
                                 kivi_residual=0)
        layer = cache.layers[0]
        k, v = _stream(self.H, s + 64, D, 6)
        cache.update(k[:, :, :s + 1], v[:, :, :s + 1], 0)
        self.assertTrue(cache.compress(10 ** 9, 1, 0, "infinipot-v", 0.25))  # 1 frame of 1 token, no recent frames
        self.assertEqual((layer.num_quant(), layer.fp_carry, layer.num_fp()), (0, 1, s + 1))
        self.assertEqual(layer.nbytes(), _layer_bytes(layer))
        self.assertEqual(layer.nbytes(), _formula_bytes(layer))
        query = torch.randn(1, 4, 1, D).half()
        cache.update(k[:, :, s + 1:s + 2], v[:, :, s + 1:s + 2], 0)
        out = layer.attend(query, 0.125)
        ref, _ = _attention_math(query.transpose(1, 2), k[:, :, :s + 2].transpose(1, 2),
                                 v[:, :, :s + 2].transpose(1, 2), True, 0.125)
        torch.testing.assert_close(out.float(), ref, atol=1e-3, rtol=1e-3)
        # 33 old tokens: one key group quantized, one carried; a budget of one INT token keeps exactly one
        cache.update(k[:, :, s + 2:s + 33], v[:, :, s + 2:s + 33], 0)
        fp_bytes = 2 * self.H * D * 2 * (s + 1)
        cache.compress(fp_bytes + self.H * cache.quant_token_bytes + cache.kivi_group_bytes, 1, 0, "infinipot-v",
                       0.25)
        self.assertEqual((layer.num_quant(), layer.k_groups.numel(), layer.fp_carry), (1, 1, 1))
        self.assertEqual(layer.nbytes(), fp_bytes + self.H * cache.quant_token_bytes + cache.kivi_group_bytes)
        self.assertEqual(layer.nbytes(), _formula_bytes(layer))
        k_hat, v_hat = layer.dequant_range(0, 1, torch.float32)
        self.assertEqual(k_hat.shape, (1, self.H, 1, D))
        # Decode one token over [system | 1 INT token | FP16] == attention over the dequantized tokens
        cache.update(k[:, :, s + 33:s + 34], v[:, :, s + 33:s + 34], 0)
        ref_k, ref_v = _reference_kv(layer)
        out = layer.attend(query, 0.125)
        ref, _ = _attention_math(query.transpose(1, 2), ref_k.transpose(1, 2), ref_v.transpose(1, 2), True, 0.125)
        torch.testing.assert_close(out.float(), ref, atol=1e-3, rtol=1e-3)
        # Only the FP16 part fits (system + 2 carried tokens): every INT token and group is dropped
        fp_bytes = 2 * self.H * D * 2 * (s + 2)
        with self.assertRaises(ValueError):  # below the FP16 part: nothing changes
            cache.compress(fp_bytes - 1, 1, 0, "infinipot-v", 0.25)
        self.assertEqual((layer.num_quant(), layer.k_groups.numel()), (1, 1))
        self.assertTrue(cache.compress(fp_bytes, 1, 0, "infinipot-v", 0.25))
        self.assertEqual((layer.num_quant(), layer.k_groups.numel(), layer.fp_carry), (0, 0, 2))
        self.assertEqual(layer.nbytes(), fp_bytes)
        self.assertEqual(layer.nbytes(), _formula_bytes(layer))

    def test_target_below_fp16_part_raises(self):
        """Default residual 128 and a nonzero carry: the FP16 part (system + carry + residual frames) is the floor
        of a compression. Below it, compress raises and no layer changes; at it, no INT token is kept."""
        s, T, H, D = self.sys_len, 24, self.H, self.D
        tok = 2 * H * D * 2  # FP16 bytes of one token in one layer
        k, v = _stream(H, s + 8 * T, D, 12)
        for L in (1, 2):
            with self.subTest(L=L):
                cache = self._cache(L=L, residual=KIVI_RESIDUAL)
                cache.frame_grid = (4, 6)
                self._feed(cache, k, v)
                # 8 frames, 2 recent frames raised to ceil(128 / 24) = 6: 48 old tokens = 1 key group + 16 carried
                self.assertEqual(cache.fp16_recent_frames(T, 2), 6)
                floor = (s + 16 + 6 * T) * tok
                before = cache.nbytes()
                for target in ((s + 6 * T) * tok, floor - 1):  # six frames (the reported case), one byte short
                    with self.assertRaisesRegex(ValueError, "FP16 part"):
                        cache.compress(L * target, T, 2, "infinipot-v", 0.5)
                    self.assertEqual(cache.nbytes(), before)
                    for layer in cache.layers:
                        self.assertEqual((layer.num_fp(), layer.num_quant(), layer.fp_carry), (s + 8 * T, 0, 0))
                self.assertTrue(cache.compress(L * floor, T, 2, "infinipot-v", 0.5))
                for layer in cache.layers:
                    self.assertEqual((layer.num_quant(), layer.fp_carry, layer.nbytes()), (0, 16, floor))
                    self.assertEqual(layer.nbytes(), _formula_bytes(layer))
                # One INT token and its key group more: kept
                cache = self._cache(L=L, residual=KIVI_RESIDUAL)
                cache.frame_grid = (4, 6)
                self._feed(cache, k, v)
                target = floor + H * cache.quant_token_bytes + cache.kivi_group_bytes
                self.assertTrue(cache.compress(L * target, T, 2, "infinipot-v", 0.5))
                for layer in cache.layers:
                    self.assertEqual((layer.num_quant(), layer.k_groups.numel(), layer.nbytes()), (1, 1, target))

    def test_attention_matches_reference(self):
        s, T = self.sys_len, self.T
        for q_chunk, k_tile in ((1024, 4096), (3, 5)):
            cache = self._cache(q_chunk=q_chunk, k_tile=k_tile)
            layer = cache.layers[0]
            k, v = _stream(self.H, s + 30 * T, self.D, 7, torch.float32)
            cache.update(k, v, 0)
            cache.compress(cache.nbytes() // 2, T, 1, "infinipot-v", 0.25)
            self.assertGreater(layer.num_quant(), 0)
            g = torch.Generator().manual_seed(8)
            cache.update(torch.randn(1, self.H, 7, self.D, generator=g), torch.randn(1, self.H, 7, self.D, generator=g), 0)
            query = torch.randn(1, 4, 7, self.D, generator=g)
            out = layer.attend(query, 0.125)
            ref_k, ref_v = _reference_kv(layer)
            ref, _ = _attention_math(query.transpose(1, 2), ref_k.transpose(1, 2), ref_v.transpose(1, 2), True, 0.125)
            torch.testing.assert_close(out, ref, atol=1e-5, rtol=1e-4)

    def test_pooling_changes_selection_not_codes(self):
        s, T = self.sys_len, 16  # 4 x 4 frames: room for the 3D / 2D kernels
        k, v = _stream(self.H, s + 30 * T, self.D, 9)
        caches = {}
        for pool in (True, False):
            cache = self._cache(L=4, pool=pool)
            cache.frame_grid = (4, 4)
            self._feed(cache, k, v)
            target = cache.nbytes() // 6
            cache.compress(target, T, 1, "infinipot-v", 0.0)
            self.assertLessEqual(cache.nbytes(), target)
            caches[pool] = cache
        for l in range(4):
            on, off = caches[True].layers[l], caches[False].layers[l]
            self.assertEqual(torch.equal(on.pos, off.pos), l == 3, f"layer {l}")  # layer 3 does not pool
            self.assertEqual(on.nbytes(), _formula_bytes(on))

    def test_coverage_and_core_tracking(self):
        s, T = self.sys_len, self.T
        k, v = _stream(self.H, s + 30 * T, self.D, 10)
        for method in ("infinipot-v-coverage", "infinipot-v-randextra"):
            cache = self._cache(track_core=True)
            self._feed(cache, k, v)
            target = cache.nbytes() // 2
            cache.compress(target, T, 1, method, 0.25)
            layer = cache.layers[0]
            self.assertLessEqual(cache.nbytes(), target)
            self.assertEqual(layer.core_mask.shape, layer.pos.shape)
            self.assertTrue(bool(layer.core_mask.any()))

    def test_fake_quant_not_supported(self):
        cache = self._cache()
        with self.assertRaises(NotImplementedError):
            FakeQuantEviction(cache, 2)
        with self.assertRaises(NotImplementedError):
            cache.layers[0].roundtrip(*_stream(self.H, 32, self.D, 0))


class TestKiviEndToEnd(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from vkv.qwen_inference_ovu import OfflineVideoEval
        cls.model = tiny_qwen25vl()
        cls.Eval = OfflineVideoEval

    def _evaluator(self, kv_bits, **kw):
        kw = {"block_size": 8, "compress_frame_num": 6, "compression_method": "infinipot-v", **kw}
        return self.Eval("tiny/Qwen2.5-VL-tiny", model=self.model, processor=object(), kv_bits=kv_bits, **kw)

    def test_int8_cli_and_prefill(self):
        from vkv.qwen_inference_ovu import build_parser

        args = build_parser().parse_args(["--dataset", "mlvu", "--kv_bits", "8", "--kv_quantizer", "kivi"])
        self.assertEqual(args.kv_bits, 8)
        inputs, sys_len, tokens_per_frame, frames = tiny_inputs(frames=32)
        ev = self._evaluator(8, kv_quantizer="kivi", kivi_group_size=8, kivi_residual=12)
        cache, _ = ev._block_wise_prefill_quant(inputs, inputs["input_ids"], sys_len, tokens_per_frame, frames)
        self.assertEqual(cache.bits, 8)
        self.assertTrue(any(layer.num_quant() > 0 for layer in cache.layers))
        for event in ev.last_block_log:
            if event["compressed"]:
                self.assertLessEqual(event["bytes_after_compress"], event["target_bytes"])
        for layer in cache.layers:
            self.assertEqual(layer.nbytes(), _layer_bytes(layer))

    def test_prefill_and_decode(self):
        """Pool and no-Pool INT4 KIVI prefill keeps the byte budgets; decoding equals attention over the
        dequantized tokens"""
        inputs, sys_len, T, frames = tiny_inputs(frames=64, grid_h=8, grid_w=12)  # 24 tokens per frame
        for pool in (False, True):
            with self.subTest(pool=pool):
                # Residual of 3 frames of 24 tokens: more than the 2 recent frames
                ev = self._evaluator(4, kv_quantizer="kivi", adaptive_pooling=pool, attn_k_tile=50, kivi_residual=72)
                self.assertEqual(ev.recent_fp16_frames, 2)
                cache, pos_full = ev._block_wise_prefill_quant(inputs, inputs["input_ids"], sys_len, T, frames)
                log = ev.last_block_log
                self.assertEqual(log[-1]["frame_end"], frames)
                self.assertGreater(sum(e["compressed"] for e in log), 1)
                for e in log:
                    self.assertLessEqual(e["bytes_after_insert"], e["budget_pre"])
                    if e["compressed"]:
                        self.assertLessEqual(e["bytes_after_compress"], e["target_bytes"])
                self.assertEqual(cache.quantizer, "kivi")
                self.assertEqual(cache.adaptive_pooling, pool)
                stats = cache.stats()
                self.assertGreater(stats["quant_tokens_per_head"], 0)
                self.assertGreater(stats["kivi_key_groups"], 0)
                for layer in cache.layers:
                    self.assertEqual(layer.nbytes(), _layer_bytes(layer))
                    self.assertEqual(layer.nbytes(), _formula_bytes(layer))
                    self.assertGreaterEqual(layer.num_fp() - sys_len - layer.fp_carry, 3 * T)
                # Layers may keep different token counts (their key groups fragment differently), which a
                # DynamicCache reference cannot mask: compare the attention of every layer instead
                ids = inputs["input_ids"][:, -4:]
                pos = (torch.arange(4) + pos_full[0, 0, -1] + 1).view(1, 1, -1).expand(3, 1, -1)
                with torch.no_grad():
                    logits = self.model(ids, past_key_values=cache, position_ids=pos).logits
                self.assertTrue(bool(torch.isfinite(logits).all()))
                g = torch.Generator().manual_seed(11)
                for layer in cache.layers:  # the 4 decoded tokens are in the FP16 part now
                    query = torch.randn(1, 4, 4, layer.fp_k.shape[-1], generator=g)
                    ref_k, ref_v = _reference_kv(layer)
                    ref, _ = _attention_math(query.transpose(1, 2), ref_k.transpose(1, 2), ref_v.transpose(1, 2),
                                             True, 0.125)
                    torch.testing.assert_close(layer.attend(query, 0.125), ref, atol=1e-5, rtol=1e-4)
                config = ev.experiment_config("videomme")
                self.assertEqual((config["kv_quantizer"], config["kivi_group_size"], config["kivi_residual"]),
                                 ("kivi", 32, 72))
                self.assertFalse(config["key_channel_norm"])

    def test_prefill_rejects_residual_beyond_budget(self):
        """Default residual 128 at 24 tokens per frame = 6 recent FP16 frames: no room in compress_frame_num 6"""
        inputs, sys_len, T, frames = tiny_inputs(frames=16, grid_h=8, grid_w=12)
        ev = self._evaluator(4, kv_quantizer="kivi")
        with self.assertRaisesRegex(ValueError, "compress_frame_num=6"):
            ev._block_wise_prefill_quant(inputs, inputs["input_ids"], sys_len, T, frames)
        ev = self._evaluator(4, kv_quantizer="kivi", block_size=10, compress_frame_num=7)  # 1 frame left: runs
        cache, _ = ev._block_wise_prefill_quant(inputs, inputs["input_ids"], sys_len, T, frames)
        for e in ev.last_block_log:
            if e["compressed"]:
                self.assertLessEqual(e["bytes_after_compress"], e["target_bytes"])

    def test_prefill_tar_share_uses_kept_recent_frames(self):
        """TaR share of the past from the recent frames kept FP16 (2 raised to 3 by the residual of 72 tokens)"""
        inputs, sys_len, T, frames = tiny_inputs(frames=32, grid_h=8, grid_w=12)
        ev = self._evaluator(4, kv_quantizer="kivi", kivi_residual=72, tar_ratio=0.5)
        calls = []
        compress = QuantizedKVCache.compress

        def spy(cache, target_bytes, token_per_frame, recent_frames, method, tar_share):
            calls.append((cache, target_bytes, recent_frames, tar_share))
            return compress(cache, target_bytes, token_per_frame, recent_frames, method, tar_share)

        with mock.patch.object(QuantizedKVCache, "compress", autospec=True, side_effect=spy):
            ev._block_wise_prefill_quant(inputs, inputs["input_ids"], sys_len, T, frames)
        self.assertTrue(calls)
        for cache, target, recent, share in calls:
            self.assertEqual((recent, cache.fp16_recent_frames(T, recent)), (2, 3))
            target_frames = (target / cache.fp16_token_bytes - sys_len) / T
            self.assertEqual(share, tar_share_of_past(0.5, target_frames, 3))
        self.assertEqual(calls[0][3], 0.0)  # 6 target frames: 3 TaR frames = the 3 recent ones (was 0.25 with 2)

    def test_prefill_checks_target_after_compress(self):
        """A compression that leaves more than its target in the cache stops the prefill"""
        inputs, sys_len, T, frames = tiny_inputs(frames=32, grid_h=8, grid_w=12)
        ev = self._evaluator(4, kv_quantizer="kivi", kivi_residual=72)
        with mock.patch.object(QuantizedKVCache, "compress", return_value=True):  # claims success, keeps all
            with self.assertRaisesRegex(RuntimeError, "after compression exceeds the target"):
                ev._block_wise_prefill_quant(inputs, inputs["input_ids"], sys_len, T, frames)

    def test_kv_bits_16_unchanged(self):
        """kv_bits 16 ignores --kv_quantizer: same FP16 eviction cache and config as the default"""
        from transformers import DynamicCache
        inputs, sys_len, T, frames = tiny_inputs(frames=20)
        caches, configs = [], []
        for kw in ({}, {"kv_quantizer": "kivi"}):
            ev = self._evaluator(16, **kw)
            past, _ = ev._block_wise_prefill(inputs, inputs["input_ids"], DynamicCache(), sys_len, 5, T,
                                             frames * T, frames)
            caches.append(past)
            configs.append(ev.experiment_config("videomme"))
        self.assertEqual(configs[0], configs[1])
        self.assertNotIn("kivi_residual", configs[0])
        for a, b in zip(caches[0].layers, caches[1].layers):
            self.assertTrue(torch.equal(a.keys, b.keys))
            self.assertTrue(torch.equal(a.values, b.values))

    def test_invalid_combinations(self):
        with self.assertRaises(NotImplementedError):
            self._evaluator(16, kv_quantizer="kivi", kept_kv_bits=4)
        with self.assertRaises(NotImplementedError):
            self._evaluator(16, kv_quantizer="kivi", fake_quant_bits=4)
        with self.assertRaises(ValueError):
            self._evaluator(4, kv_quantizer="kivi2")


if __name__ == "__main__":
    unittest.main()
