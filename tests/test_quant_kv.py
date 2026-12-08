"""
Tests for the INT4 / INT2 KV storage path (quant_kv.py and OfflineVideoEval._block_wise_prefill_quant)

    python -m unittest discover -s tests -v

Runs on CPU with a tiny randomly initialized Qwen2.5-VL. On a GPU, the FlashAttention path is also checked
against the math reference.
"""

import os
import sys
import types
import unittest

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from vkv.kvcache_utils import process_kv_cache  # noqa: E402
from vkv.quant_kv import (  # noqa: E402
    QuantizedKVCache, QuantKVLayer, _attention_math, attention_with_lse, dequantize_groups, flash_attn_func,
    install_quant_attention, pack_codes, quant_token_bytes, quantize_groups, tar_share_of_past, unpack_codes,
)


def _fill(cache, n_tokens, dtype=torch.float32, seed=0, scale=1.0):
    g = torch.Generator().manual_seed(seed)
    H, D = cache.num_kv_heads, cache.head_dim
    for layer_idx in range(len(cache.layers)):
        k = torch.randn(1, H, n_tokens, D, generator=g) * scale
        v = torch.randn(1, H, n_tokens, D, generator=g)
        cache.update(k.to(dtype), v.to(dtype), layer_idx)


def _reference_kv(layer: QuantKVLayer):
    """[system | dequantized past | FP16 recent] per head, as plain tensors (what attention must see)"""
    sys_len = layer.cache.sys_len
    parts_k, parts_v = [layer.fp_k[:, :, :sys_len]], [layer.fp_v[:, :, :sys_len]]
    if layer.num_quant():
        k, v = layer.dequant_range(0, layer.num_quant(), layer.fp_k.dtype)
        parts_k.append(k)
        parts_v.append(v)
    parts_k.append(layer.fp_k[:, :, sys_len:])
    parts_v.append(layer.fp_v[:, :, sys_len:])
    return torch.cat(parts_k, dim=2), torch.cat(parts_v, dim=2)


class TestPacking(unittest.TestCase):
    def test_pack_roundtrip(self):
        for bits in (2, 4, 8):
            codes = torch.randint(0, 1 << bits, (3, 5, 128), dtype=torch.uint8)
            packed = pack_codes(codes, bits)
            self.assertEqual(packed.shape[-1], 128 * bits // 8)
            self.assertEqual(packed.dtype, torch.uint8)
            self.assertTrue(torch.equal(unpack_codes(packed, bits), codes))

    def test_pack_layout(self):
        # INT2: value i of a byte sits at bits [2i, 2i + 2)
        codes = torch.tensor([[1, 2, 3, 0]], dtype=torch.uint8)
        self.assertEqual(pack_codes(codes, 2).item(), 1 | (2 << 2) | (3 << 4))
        codes = torch.tensor([[7, 12]], dtype=torch.uint8)
        self.assertEqual(pack_codes(codes, 4).item(), 7 | (12 << 4))

    def test_quantize_error_bound(self):
        x = torch.randn(2, 4, 50, 128) * 3 + 1
        for bits in (2, 4):
            packed, scale, zero = quantize_groups(x, bits)
            self.assertEqual(scale.shape, (2, 4, 50, 2))  # 64 values per group
            x_hat = dequantize_groups(packed, scale, zero, bits, torch.float32)
            err = (x_hat - x).abs().reshape(2, 4, 50, 2, 64)
            # Half a quantization step plus fp16 rounding of scale / zero point
            bound = scale.float().unsqueeze(-1) * 0.5 + 1e-2 * x.abs().max()
            self.assertTrue(bool((err <= bound).all()), f"bits={bits} max err {err.max()}")
            codes = unpack_codes(packed, bits)
            self.assertLess(int(codes.max()), 1 << bits)

    def test_constant_group_is_exact(self):
        x = torch.full((1, 1, 3, 128), 0.75)
        packed, scale, zero = quantize_groups(x, 2)
        self.assertTrue(torch.equal(dequantize_groups(packed, scale, zero, 2, torch.float32), x))

    def test_token_bytes(self):
        # K and V: codes + 2 groups x (fp16 scale + fp16 zero), plus an int32 position
        self.assertEqual(quant_token_bytes(128, 4), 2 * (64 + 2 * 4) + 4)
        self.assertEqual(quant_token_bytes(128, 2), 2 * (32 + 2 * 4) + 4)
        self.assertEqual(quant_token_bytes(128, 4), 148)
        self.assertEqual(quant_token_bytes(128, 2), 84)


class TestAttention(unittest.TestCase):
    def _explicit_causal(self, q, k, v, scale):
        """Loop reference: query i attends to keys 0 .. i + (Sk - Sq)"""
        sq, sk, groups = q.shape[1], k.shape[1], q.shape[2] // k.shape[2]
        out = torch.zeros(q.shape)
        for i in range(sq):
            n = i + sk - sq + 1
            for h in range(q.shape[2]):
                s = (k[0, :n, h // groups] @ q[0, i, h]) * scale
                out[0, i, h] = torch.softmax(s, dim=0) @ v[0, :n, h // groups]
        return out

    def test_math_attention_is_bottom_right_causal(self):
        g = torch.Generator().manual_seed(1)
        q, k, v = torch.randn(1, 5, 4, 16, generator=g), torch.randn(1, 9, 2, 16, generator=g), torch.randn(1, 9, 2, 16, generator=g)
        out, lse = _attention_math(q, k, v, True, 0.25)
        torch.testing.assert_close(out, self._explicit_causal(q, k, v, 0.25), atol=1e-5, rtol=1e-5)
        self.assertEqual(lse.shape, (1, 4, 5))

    def _layer_with_past(self, bits, q_chunk, k_tile):
        cache = QuantizedKVCache(num_layers=1, num_kv_heads=2, head_dim=64, bits=bits, sys_len=3,
                                 q_chunk=q_chunk, k_tile=k_tile, use_flash=False, fp_elem_bytes=4)
        _fill(cache, 3 + 10 * 4)  # system + 10 frames of 4 tokens
        cache.compress(target_bytes=cache.layers[0].nbytes() // 2, token_per_frame=4, recent_frames=2,
                       method="infinipot-v", tar_share=0.25)
        self.assertGreater(cache.layers[0].num_quant(), 0)
        return cache

    def test_quant_attention_matches_reference(self):
        for bits in (2, 4):
            for q_chunk, k_tile in ((1024, 4096), (3, 5)):
                cache = self._layer_with_past(bits, q_chunk, k_tile)
                layer = cache.layers[0]
                g = torch.Generator().manual_seed(2)
                # New block of 7 tokens: appended to the FP16 part, attended causally
                k_new, v_new = torch.randn(1, 2, 7, 64, generator=g), torch.randn(1, 2, 7, 64, generator=g)
                cache.update(k_new, v_new, 0)
                query = torch.randn(1, 4, 7, 64, generator=g)
                out = layer.attend(query, 0.125)
                ref_k, ref_v = _reference_kv(layer)
                ref, _ = _attention_math(query.transpose(1, 2), ref_k.transpose(1, 2), ref_v.transpose(1, 2),
                                         True, 0.125)
                torch.testing.assert_close(out, ref, atol=1e-5, rtol=1e-4)

    def test_causality(self):
        cache = self._layer_with_past(4, 2, 3)
        layer = cache.layers[0]
        g = torch.Generator().manual_seed(3)
        k_new, v_new = torch.randn(1, 2, 6, 64, generator=g), torch.randn(1, 2, 6, 64, generator=g)
        query = torch.randn(1, 4, 6, 64, generator=g)
        cache.update(k_new, v_new, 0)
        out = layer.attend(query, 0.125)
        # Changing the last 2 new tokens must not change the outputs of the first 4
        layer.fp_k[:, :, -2:] += 5.0
        layer.fp_v[:, :, -2:] -= 3.0
        out2 = layer.attend(query, 0.125)
        torch.testing.assert_close(out[:, :4], out2[:, :4])
        self.assertFalse(torch.allclose(out[:, 4:], out2[:, 4:]))

    @unittest.skipUnless(torch.cuda.is_available() and flash_attn_func is not None, "needs CUDA + flash_attn")
    def test_flash_matches_math_on_gpu(self):
        g = torch.Generator(device="cuda").manual_seed(4)
        q = torch.randn(1, 300, 28, 128, device="cuda", dtype=torch.bfloat16, generator=g)
        k = torch.randn(1, 700, 4, 128, device="cuda", dtype=torch.bfloat16, generator=g)
        v = torch.randn(1, 700, 4, 128, device="cuda", dtype=torch.bfloat16, generator=g)
        for causal in (True, False):
            out_f, lse_f = attention_with_lse(q, k, v, causal, 128 ** -0.5, use_flash=True)
            out_m, lse_m = attention_with_lse(q, k, v, causal, 128 ** -0.5, use_flash=False)
            torch.testing.assert_close(out_f.float(), out_m, atol=2e-2, rtol=2e-2)
            torch.testing.assert_close(lse_f, lse_m, atol=2e-2, rtol=1e-3)
        cache = QuantizedKVCache(1, 4, 128, 2, sys_len=10, q_chunk=128, k_tile=256, use_flash=True)
        n = 10 + 40 * 16  # system + 40 frames of 16 tokens
        cache.update(k[:, :n].transpose(1, 2).contiguous(), v[:, :n].transpose(1, 2).contiguous(), 0)
        cache.compress(cache.nbytes() // 3, 16, 8, "infinipot-v", 0.25)
        cache.update(k[:, :48].transpose(1, 2).contiguous(), v[:, :48].transpose(1, 2).contiguous(), 0)
        layer = cache.layers[0]
        out = layer.attend(q[:, :48].transpose(1, 2), 128 ** -0.5)
        cache.use_flash = False
        ref = layer.attend(q[:, :48].transpose(1, 2), 128 ** -0.5)
        torch.testing.assert_close(out.float(), ref.float(), atol=2e-2, rtol=2e-2)


class TestSelection(unittest.TestCase):
    def test_first_compression_matches_original_infinipot_v(self):
        """With token counts matched, TaR + VaN picks exactly the tokens of kvcache_utils.process_kv_cache"""
        T, block, C, sys_len, H, D = 6, 8, 6, 3, 2, 64
        R = int(0.25 * block)
        g = torch.Generator().manual_seed(5)
        keys = torch.randn(1, H, sys_len + block * T, D, generator=g)
        values = torch.randn(1, H, sys_len + block * T, D, generator=g) * torch.rand(1, H, sys_len + block * T, 1, generator=g)

        layer_ns = types.SimpleNamespace(keys=keys.clone(), values=values.clone())
        past = types.SimpleNamespace(layers=[layer_ns], get_seq_length=lambda: keys.shape[2])
        model = types.SimpleNamespace(model=types.SimpleNamespace(language_model=types.SimpleNamespace(layers=[0])),
                                      config=types.SimpleNamespace())
        process_kv_cache(past, model, sys_len, 0, T, C, method="infinipot-v", tar_ratio=0.5, query_ratio=0.25)
        # Recover which original tokens were kept (vision tokens are distinct random vectors)
        kept = layer_ns.keys[0, :, sys_len:]
        orig = keys[0, :, sys_len:]
        orig_sets = []
        for h in range(H):
            match = (kept[h].unsqueeze(1) == orig[h].unsqueeze(0)).all(-1).float().argmax(-1)
            orig_sets.append(set(match.tolist()))

        cache = QuantizedKVCache(1, H, D, 4, sys_len=sys_len, use_flash=False, fp_elem_bytes=4)
        cache.update(keys, values, 0)
        layer = cache.layers[0]
        n_old = (block - R) * T
        all_pos = torch.arange(sys_len, sys_len + n_old, dtype=torch.int32).view(1, 1, -1).expand(1, H, -1)
        sel = layer._select((C - R) * T, "infinipot-v", tar_share_of_past(0.5, C, R),
                            keys[:, :, sys_len:sys_len + n_old], values[:, :, sys_len:sys_len + n_old],
                            all_pos, keys[:, :, sys_len + n_old:], R, T)
        recent = set(range(n_old, block * T))
        for h in range(H):
            self.assertEqual(set(sel[0, h].tolist()) | recent, orig_sets[h], f"head {h}")

    def test_tar_share(self):
        self.assertAlmostEqual(tar_share_of_past(0.5, 24, 8), 0.25)
        self.assertEqual(tar_share_of_past(0.5, 24, 12), 0.0)
        self.assertEqual(tar_share_of_past(1.0, 24, 8), 1.0)
        self.assertEqual(tar_share_of_past(0.5, 8, 8), 0.0)

    def test_randextra_keeps_infinipot_core(self):
        """infinipot-v-randextra = the infinipot-v selection of core_keep tokens plus random others, reproducibly"""
        T, block, sys_len, H, D, R = 6, 8, 3, 2, 64, 2
        g = torch.Generator().manual_seed(7)
        keys = torch.randn(1, H, sys_len + block * T, D, generator=g)
        values = torch.randn(1, H, sys_len + block * T, D, generator=g)
        n_old = (block - R) * T
        args = (keys[:, :, sys_len:sys_len + n_old], values[:, :, sys_len:sys_len + n_old],
                torch.arange(sys_len, sys_len + n_old, dtype=torch.int32).view(1, 1, -1).expand(1, H, -1),
                keys[:, :, sys_len + n_old:], R, T)
        picks = []
        for _ in range(2):
            cache = QuantizedKVCache(1, H, D, 4, sys_len=sys_len, use_flash=False, fp_elem_bytes=4, seed=3)
            cache.update(keys, values, 0)
            layer = cache.layers[0]
            layer.core_keep = 10
            core = layer._select(10, "infinipot-v", 0.25, *args)
            sel = layer._select(25, "infinipot-v-randextra", 0.25, *args)
            self.assertEqual(sel.shape[-1], 25)
            for h in range(H):
                self.assertTrue(set(core[0, h].tolist()) <= set(sel[0, h].tolist()), f"head {h}")
                self.assertEqual(len(set(sel[0, h].tolist())), 25)
            picks.append(sel)
        self.assertTrue(torch.equal(picks[0], picks[1]))

    def test_swa_keeps_most_recent(self):
        cache = QuantizedKVCache(1, 2, 64, 4, sys_len=2, use_flash=False, fp_elem_bytes=4)
        _fill(cache, 2 + 8 * 4)
        cache.compress(cache.nbytes() // 2, 4, 2, "swa", 0.0)
        layer = cache.layers[0]
        n = layer.num_quant()
        first_recent = layer.seen - 2 * 4
        expected = torch.arange(first_recent - n, first_recent, dtype=torch.int32)
        for h in range(2):
            self.assertTrue(torch.equal(layer.pos[0, h], expected))


class TestCoverage(unittest.TestCase):
    """infinipot-v-coverage(-rand): the InfiniPot-V core plus extras that fill the least covered cells first"""
    T, sys_len, H, D, R = 6, 3, 2, 64, 2
    grid = (2, 3)

    def _setup(self, n_frames=12, time_bin=2, space_block=1, seed=11):
        T, sys_len, H, D, R = self.T, self.sys_len, self.H, self.D, self.R
        g = torch.Generator().manual_seed(seed)
        n = sys_len + n_frames * T
        keys = torch.randn(1, H, n, D, generator=g)
        values = torch.randn(1, H, n, D, generator=g) * torch.rand(1, H, n, 1, generator=g)
        cache = QuantizedKVCache(1, H, D, 4, sys_len=sys_len, use_flash=False, fp_elem_bytes=4, seed=3,
                                 coverage_time_bin=time_bin, coverage_space_block=space_block)
        cache.frame_grid = self.grid
        cache.update(keys, values, 0)
        n_old = (n_frames - R) * T
        args = (keys[:, :, sys_len:sys_len + n_old], values[:, :, sys_len:sys_len + n_old],
                torch.arange(sys_len, sys_len + n_old, dtype=torch.int32).view(1, 1, -1).expand(1, H, -1),
                keys[:, :, sys_len + n_old:], R, T)
        return cache, cache.layers[0], args

    def _cells(self, layer, args):
        return layer._cells(args[2], self.T)

    def test_cells(self):
        cache, layer, args = self._setup(time_bin=2, space_block=2)
        cell, n_cells = self._cells(layer, args)
        # 10 past frames -> 5 time bins; 2 x 3 grid in 2 x 2 squares -> 1 x 2 cells per bin
        self.assertEqual(n_cells, 5 * 2)
        pos = args[2][0, 0].long() - self.sys_len
        frame, patch = pos // self.T, pos % self.T
        expected = (frame // 2) * 2 + (patch % 3) // 2
        self.assertTrue(torch.equal(cell[0, 0], expected))

    def test_empty_cells_first_best_score_within_cell(self):
        cache, layer, args = self._setup()
        layer.core_keep = 12
        cell, n_cells = self._cells(layer, args)
        score = layer._infinipot_score(12, 0.25, *args)
        core = layer._select(12, "infinipot-v", 0.25, *args)
        for h in range(self.H):
            core_cells = set(cell[0, h, core[0, h]].tolist())
            empty = [c for c in range(n_cells) if c not in core_cells]
            keep = 12 + len(empty)
            sel = layer._select(keep, "infinipot-v-coverage", 0.25, *args)[0, h]
            self.assertEqual(len(set(sel.tolist())), keep)
            self.assertTrue(set(core[0, h].tolist()) <= set(sel.tolist()))
            self.assertEqual(set(cell[0, h, sel].tolist()), set(range(n_cells)))
            # The extra in each empty cell is that cell's best-scoring candidate
            for c in empty:
                in_cell = (cell[0, h] == c).nonzero().flatten()
                best = in_cell[score[0, h, in_cell].argmax()].item()
                self.assertIn(best, sel.tolist())

    def test_water_filling(self):
        """A cell holds at most one token more than any cell that still has unkept candidates (beyond its core)"""
        for method in ("infinipot-v-coverage", "infinipot-v-coverage-rand"):
            cache, layer, args = self._setup(n_frames=20)
            layer.core_keep = 20
            cell, n_cells = self._cells(layer, args)
            core = layer._select(20, "infinipot-v", 0.25, *args)
            for keep in (30, 47, 80):
                sel = layer._select(keep, method, 0.25, *args)
                for h in range(self.H):
                    self.assertTrue(set(core[0, h].tolist()) <= set(sel[0, h].tolist()))
                    n = torch.bincount(cell[0, h], minlength=n_cells)
                    k = torch.bincount(cell[0, h, sel[0, h]], minlength=n_cells)
                    c = torch.bincount(cell[0, h, core[0, h]], minlength=n_cells)
                    open_cells = k < n
                    if open_cells.any():
                        floor = k[open_cells].min()
                        filled = k > c  # cells that received extras
                        self.assertTrue((k[filled] <= floor + 1).all(), f"{method} keep {keep} head {h}")

    def test_coverage_rand_reproducible_and_differs_from_scored(self):
        picks = []
        for _ in range(2):
            cache, layer, args = self._setup()
            layer.core_keep = 12
            picks.append(layer._select(30, "infinipot-v-coverage-rand", 0.25, *args))
        self.assertTrue(torch.equal(picks[0], picks[1]))
        scored = layer._select(30, "infinipot-v-coverage", 0.25, *args)
        self.assertFalse(torch.equal(picks[0].sort(dim=2).values, scored.sort(dim=2).values))

    def test_needs_frame_grid(self):
        cache, layer, args = self._setup()
        cache.frame_grid = None
        layer.core_keep = 12
        with self.assertRaisesRegex(ValueError, "frame_grid"):
            layer._select(30, "infinipot-v-coverage", 0.25, *args)

    def test_core_mask_and_positions(self):
        for method in ("infinipot-v", "infinipot-v-coverage"):
            cache = QuantizedKVCache(2, 2, 64, 4, sys_len=2, use_flash=False, fp_elem_bytes=4, track_core=True)
            cache.frame_grid = (2, 2)
            _fill(cache, 2 + 40 * 4)
            cache.compress((2 + 10 * 4) * cache.fp16_token_bytes, 4, 2, method, 0.25)
            dump = cache.positions()
            layer = cache.layers[0]
            self.assertEqual(dump["fp_len"], 2 + 2 * 4)
            self.assertEqual(dump["seen"], 2 + 40 * 4)
            self.assertEqual(tuple(dump["pos"][0].shape), (2, layer.num_quant()))
            self.assertGreater(layer.num_quant(), layer.core_keep)
            # The core is what FP16 eviction keeps in the same bytes: 8 past frames, less the key channel
            # statistics (half an FP16 token)
            self.assertEqual(layer.core_keep, 8 * 4 - 1)
            counts = dump["core_mask"][0].sum(dim=1)
            if method == "infinipot-v-coverage":
                self.assertTrue((counts == layer.core_keep).all())
            else:  # infinipot-v at the larger INT4 budget keeps most of its own core
                self.assertTrue((counts > layer.core_keep // 2).all())


class TestCacheLifecycle(unittest.TestCase):
    def test_order_budget_and_no_requantization(self):
        T, R, sys_len = 4, 2, 3
        for bits in (2, 4):
            cache = QuantizedKVCache(2, 2, 64, bits, sys_len=sys_len, use_flash=False, fp_elem_bytes=4)
            tok = cache.fp16_token_bytes
            budget_post = (sys_len + 6 * T) * tok
            _fill(cache, sys_len + 8 * T, seed=10)
            for step in range(6):
                layer = cache.layers[0]
                before = None
                if layer.num_quant():
                    before = {h: dict(zip(layer.pos[0, h].tolist(), layer.k_codes[0, h].unbind(0)))
                              for h in range(2)}
                self.assertTrue(cache.compress(budget_post, T, R, "infinipot-v", 0.25))
                self.assertLessEqual(cache.nbytes(), budget_post)
                for layer in cache.layers:
                    n_q = layer.num_quant()
                    # Real tensor sizes match the per-token accounting
                    self.assertEqual(layer.nbytes(),
                                     2 * 2 * 64 * 4 * layer.num_fp() + 2 * n_q * cache.quant_token_bytes
                                     + (2 * 2 * 64 * 2 if cache.key_channel_norm else 0))
                    fp_pos = layer.fp_positions()
                    self.assertTrue(torch.equal(fp_pos[sys_len:], torch.arange(layer.seen - R * T, layer.seen)))
                    for h in range(2):
                        pos = layer.pos[0, h]
                        self.assertTrue(bool((pos[1:] > pos[:-1]).all()), "stored tokens must stay in time order")
                        self.assertTrue(bool((pos >= sys_len).all()) and bool((pos < layer.seen - R * T).all()))
                if before is not None:
                    layer = cache.layers[0]
                    for h in range(2):
                        for p, codes in zip(layer.pos[0, h].tolist(), layer.k_codes[0, h].unbind(0)):
                            if p in before[h]:
                                self.assertTrue(torch.equal(codes, before[h][p]), "a stored token was re-quantized")
                _fill(cache, 2 * T, seed=20 + step)

    def test_freed_without_garbage_collector(self):
        """A finished question's cache must be released by refcounting alone, not by a later gc pass"""
        import gc
        import weakref
        gc.disable()
        try:
            cache = QuantizedKVCache(2, 2, 64, 4, sys_len=3, use_flash=False, fp_elem_bytes=4)
            _fill(cache, 3 + 8 * 4)
            cache.compress(cache.nbytes() // 2, 4, 2, "infinipot-v", 0.25)
            refs = [weakref.ref(cache), weakref.ref(cache.layers[0]), weakref.ref(cache.layers[0].k_codes)]
            del cache
            self.assertTrue(all(r() is None for r in refs))
        finally:
            gc.enable()

    def test_more_tokens_than_fp16_at_same_budget(self):
        T, sys_len, H, D = 16, 3, 4, 128
        kept = {}
        for bits in (4, 2):
            cache = QuantizedKVCache(1, H, D, bits, sys_len=sys_len, use_flash=False, fp_elem_bytes=2)
            # 112 old frames: more candidates than either format can keep
            _fill(cache, sys_len + 120 * T, dtype=torch.bfloat16)
            cache.compress((sys_len + 24 * T) * cache.fp16_token_bytes, T, 8, "infinipot-v", 0.25)
            kept[bits] = cache.stats()["retained_vision_tokens_per_head"]
        fp16_kept = 24 * T
        # Past budget 16 frames: FP16 512 B/token/head vs INT4 148 B, INT2 84 B
        self.assertEqual(kept[4], 8 * T + (16 * T * 512 - 2 * D * 2) // 148)
        self.assertEqual(kept[2], 8 * T + (16 * T * 512 - 2 * D * 2) // 84)
        self.assertGreater(kept[4], 2.5 * fp16_kept)
        self.assertGreater(kept[2], 4 * fp16_kept)


# ---------------------------------------------------------------------------
# End to end with a tiny random Qwen2.5-VL
# ---------------------------------------------------------------------------

VOCAB = 256
VISION_START, VISION_END, VIDEO_TOKEN, IMAGE_TOKEN = VOCAB - 4, VOCAB - 3, VOCAB - 2, VOCAB - 1


def tiny_qwen25vl():
    from transformers import Qwen2_5_VLConfig, Qwen2_5_VLForConditionalGeneration
    config = Qwen2_5_VLConfig(
        text_config=dict(vocab_size=VOCAB, hidden_size=256, intermediate_size=512, num_hidden_layers=2,
                         num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=4096,
                         rope_scaling={"type": "mrope", "mrope_section": [8, 12, 12]}),
        vision_config=dict(depth=2, hidden_size=64, intermediate_size=128, num_heads=2, out_hidden_size=256,
                           patch_size=14, spatial_merge_size=2, temporal_patch_size=2, window_size=112,
                           fullatt_block_indexes=[1], in_channels=3),
        vision_start_token_id=VISION_START, vision_end_token_id=VISION_END,
        video_token_id=VIDEO_TOKEN, image_token_id=IMAGE_TOKEN,
    )
    torch.manual_seed(0)
    model = Qwen2_5_VLForConditionalGeneration._from_config(config, attn_implementation="sdpa")
    return model.eval()


def tiny_inputs(frames=20, grid_h=4, grid_w=6, sys_len=5, inst_len=4):
    g = torch.Generator().manual_seed(7)
    T = grid_h * grid_w // 4
    input_ids = torch.cat([
        torch.randint(0, VOCAB - 4, (sys_len,), generator=g), torch.tensor([VISION_START]),
        torch.full((frames * T,), VIDEO_TOKEN), torch.tensor([VISION_END]),
        torch.randint(0, VOCAB - 4, (inst_len,), generator=g),
    ]).unsqueeze(0)
    return {
        "input_ids": input_ids,
        "attention_mask": torch.ones_like(input_ids),
        "pixel_values_videos": torch.randn(frames * grid_h * grid_w, 3 * 2 * 14 * 14, generator=g),
        "video_grid_thw": torch.tensor([[frames, grid_h, grid_w]]),
    }, sys_len + 1, T, frames


class TestEndToEnd(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from vkv.qwen_inference_ovu import OfflineVideoEval
        cls.model = tiny_qwen25vl()
        cls.Eval = OfflineVideoEval

    def _evaluator(self, kv_bits, **kw):
        kw = {"block_size": 8, "compress_frame_num": 6, "compression_method": "infinipot-v", **kw}
        return self.Eval("tiny/Qwen2.5-VL-tiny", model=self.model, processor=object(), kv_bits=kv_bits, **kw)

    def test_block_budgets(self):
        inputs, sys_len, T, frames = tiny_inputs(frames=64)  # long enough that stored tokens get evicted (INT2 keeps ~270 per head)
        for bits in (4, 2):
            ev = self._evaluator(bits)
            cache, _ = ev._block_wise_prefill_quant(inputs, inputs["input_ids"], sys_len, T, frames)
            log = ev.last_block_log
            self.assertEqual(log[-1]["frame_end"], frames)
            self.assertEqual(sum(e["frame_end"] - e["frame_start"] for e in log), frames)
            self.assertEqual(log[0]["frame_end"], 8)  # first block = block_size frames
            self.assertGreater(sum(e["compressed"] for e in log), 1)
            tok = cache.fp16_token_bytes
            for e in log:
                self.assertLessEqual(e["bytes_after_insert"], e["budget_pre"])
                self.assertEqual(e["budget_pre"], (sys_len + 8 * T) * tok)
                if e["compressed"]:
                    self.assertLessEqual(e["bytes_after_compress"], e["target_bytes"])
                    self.assertGreaterEqual(e["target_bytes"], e["budget_post"])
            self.assertGreater(cache.stats()["quant_tokens_per_head"], 0)
            self.assertLess(cache.stats()["retained_vision_tokens_per_head"], frames * T)
            # The FP16 original keeps at most block_size frames of vision tokens
            self.assertGreater(cache.stats()["retained_vision_tokens_per_head"], 8 * T)

    def test_prefill_cache_released(self):
        """Nothing the evaluator or the model keeps may hold the cache of a finished prefill"""
        import gc
        import weakref
        inputs, sys_len, T, frames = tiny_inputs()
        ev = self._evaluator(2)
        gc.disable()
        try:
            cache, _ = ev._block_wise_prefill_quant(inputs, inputs["input_ids"], sys_len, T, frames)
            ref = weakref.ref(cache)
            del cache
            self.assertIsNone(ref())
        finally:
            gc.enable()

    def test_first_block_matches_fp16_path(self):
        """Before any compression the quantized path must compute exactly what the DynamicCache path computes"""
        from transformers import DynamicCache
        inputs, sys_len, T, frames = tiny_inputs(frames=8)
        ev = self._evaluator(4, block_size=8)
        cache, pos_full = ev._block_wise_prefill_quant(inputs, inputs["input_ids"], sys_len, T, frames)
        ev16 = self._evaluator(16, block_size=8)
        past, pos16 = ev16._block_wise_prefill(inputs, inputs["input_ids"], DynamicCache(), sys_len, 5, T,
                                               frames * T, frames)
        for l_q, l_16 in zip(cache.layers, past.layers):
            torch.testing.assert_close(l_q.fp_k, l_16.keys)
            torch.testing.assert_close(l_q.fp_v, l_16.values)
        # One decode step through both caches
        ids = inputs["input_ids"][:, -4:]
        pos = (torch.arange(4) + pos_full[0, 0, -1] + 1).view(1, 1, -1).expand(3, 1, -1)
        with torch.no_grad():
            a = self.model(ids, past_key_values=cache, position_ids=pos).logits
            b = self.model(ids, past_key_values=past, position_ids=pos).logits
        torch.testing.assert_close(a, b, atol=1e-4, rtol=1e-4)

    def test_decode_matches_dequantized_reference(self):
        """Tiled attention over INT storage == ordinary attention over the dequantized tokens"""
        from transformers import DynamicCache
        inputs, sys_len, T, frames = tiny_inputs()
        for bits in (4, 2):
            ev = self._evaluator(bits, attn_k_tile=7, attn_q_chunk=2)
            cache, pos_full = ev._block_wise_prefill_quant(inputs, inputs["input_ids"], sys_len, T, frames)
            ref = DynamicCache()
            for i, layer in enumerate(cache.layers):
                k, v = _reference_kv(layer)
                ref.update(k, v, i)
            ids = inputs["input_ids"][:, -4:]
            pos = (torch.arange(4) + pos_full[0, 0, -1] + 1).view(1, 1, -1).expand(3, 1, -1)
            with torch.no_grad():
                a = self.model(ids, past_key_values=cache, position_ids=pos).logits
                b = self.model(ids, past_key_values=ref, position_ids=pos).logits
            torch.testing.assert_close(a, b, atol=1e-4, rtol=1e-4)

    def test_invalid_budgets_raise(self):
        inputs, sys_len, T, frames = tiny_inputs()
        with self.assertRaises(ValueError):
            self._evaluator(4, block_size=6, compress_frame_num=6)._block_wise_prefill_quant(
                inputs, inputs["input_ids"], sys_len, T, frames)
        with self.assertRaises(ValueError):
            self._evaluator(4, recent_fp16_frames=6)._block_wise_prefill_quant(
                inputs, inputs["input_ids"], sys_len, T, frames)
        # A compression that frees nothing leaves no room for the next frame
        ev = self._evaluator(4)
        original = QuantizedKVCache.compress
        QuantizedKVCache.compress = lambda self, *a, **k: False
        try:
            with self.assertRaisesRegex(RuntimeError, "cannot take a single frame"):
                ev._block_wise_prefill_quant(inputs, inputs["input_ids"], sys_len, T, frames)
        finally:
            QuantizedKVCache.compress = original

    def test_coverage_prefill_dump_and_analysis(self):
        import tempfile
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts", "analysis"))
        import kv_coverage
        inputs, sys_len, T, frames = tiny_inputs(frames=64)
        with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR")) as out:
            stats = {}
            for method in ("infinipot-v", "infinipot-v-coverage"):
                ev = self._evaluator(4, compression_method=method, dump_positions=1, coverage_time_bin=4,
                                     coverage_space_block=1)
                ev.processor = types.SimpleNamespace(tokenizer=types.SimpleNamespace(
                    eos_token_id=0, decode=lambda ids, **kw: "A"))
                ev.MAX_GEN_TOKENS = 2
                ev.block_process(inputs)
                self.assertTrue(ev.last_stats["kv_budget_ok"])
                result = {"video_name": "vid", "duration": "long", "frame_count": frames}
                ev._dump_positions(os.path.join(out, method), "vid", result)
                ev._dump_positions(os.path.join(out, method), "other", result)  # limit: 1 video
                files = os.listdir(os.path.join(out, method, "positions"))
                self.assertEqual(files, ["vid.pt"])
                dump = torch.load(os.path.join(out, method, "positions", "vid.pt"), weights_only=False)
                self.assertEqual(dump["frame_grid"], (2, 3))
                stats[method] = kv_coverage.video_stats(dump, [(1, 1), (4, 1)])
                for k, v in stats[method].items():
                    if k.startswith(("cov", "core", "union", "frames")):
                        self.assertTrue(0 <= v <= 1, k)
                self.assertLessEqual(stats[method]["core 1x1"], stats[method]["cov 1x1"])
            # 1x1 cells are single tokens: coverage there is just the token count, the same for both
            self.assertAlmostEqual(stats["infinipot-v-coverage"]["cov 1x1"], stats["infinipot-v"]["cov 1x1"])
            # Spending the extras on empty cells covers more of the past than ranking them by score
            self.assertGreater(stats["infinipot-v-coverage"]["cov 4x1"], stats["infinipot-v"]["cov 4x1"])

    def test_coverage_needs_quantized_cache(self):
        with self.assertRaises(NotImplementedError):
            self._evaluator(16, compression_method="infinipot-v-coverage")

    def test_attention_wrapper_passes_through(self):
        install_quant_attention()
        from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
        self.assertIsNotNone(getattr(ALL_ATTENTION_FUNCTIONS["sdpa"], "_quant_kv_original", None))
        install_quant_attention()  # idempotent
        self.assertIsNone(getattr(ALL_ATTENTION_FUNCTIONS["sdpa"]._quant_kv_original, "_quant_kv_original", None))


if __name__ == "__main__":
    unittest.main()
