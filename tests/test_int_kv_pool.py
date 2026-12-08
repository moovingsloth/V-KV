"""
Tests for adaptive pooling with INT4 / INT2 KV (--kv_bits 4 / 2 --adaptive_pooling)

    python -m pytest tests/test_int_kv_pool.py -v

- The kv_bits 16 path (kvcache_utils.process_kv_cache, OfflineVideoEval._block_wise_prefill) is identical to main's
  (tests/reference/ref_kvcache_utils_main.py), with and without pooling.
- The INT path pools the VaN of the dequantized tokens at their positions in the video, keeps the byte budget, and
  quantizes the kept FP16 candidates through the unchanged INT4 / INT2 / OSCAR quantizer.
CPU only.
"""

import os
import sys
import tempfile
import types
import unittest
from unittest import mock

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import vkv.kvcache_utils as kvcache_utils  # noqa: E402
import vkv.quant_kv as quant_kv  # noqa: E402
import tests.reference.ref_kvcache_utils_main as ref  # noqa: E402
from vkv.kvcache_utils import layer_pooling, pool_scores, pool_scores_at_positions  # noqa: E402
from vkv.quant_kv import (  # noqa: E402
    OSCAR_K_ROTATION, OSCAR_V_ROTATION, KeptKVQuantizer, QuantizedKVCache, oscar_dequantize, oscar_quantize,
)
from test_quant_kv import tiny_inputs, tiny_qwen25vl  # noqa: E402


def _random_kv(L, H, n, D, seed, dtype=torch.float32):
    g = torch.Generator().manual_seed(seed)
    out = []
    for _ in range(L):
        k = torch.randn(1, H, n, D, generator=g) * 2 + 0.5
        v = torch.randn(1, H, n, D, generator=g) * torch.rand(1, H, n, 1, generator=g)
        out.append((k.to(dtype), v.to(dtype)))
    return out


def _past(kv, height_width=None):
    layers = [types.SimpleNamespace(keys=k.clone(), values=v.clone()) for k, v in kv]
    past = types.SimpleNamespace(layers=layers, get_seq_length=lambda: layers[0].keys.shape[2])
    config = types.SimpleNamespace()
    if height_width is not None:
        config.height_width = height_width
    model = types.SimpleNamespace(model=types.SimpleNamespace(language_model=types.SimpleNamespace(layers=layers)),
                                  config=config)
    return past, model


def _rotations(L, D, seed):
    g = torch.Generator().manual_seed(seed)
    return torch.stack([torch.linalg.qr(torch.randn(D, D, generator=g, dtype=torch.float64))[0].float()
                        for _ in range(L)])


# ---------------------------------------------------------------------------
# kv_bits 16: identical to main
# ---------------------------------------------------------------------------

class TestFP16PathUnchanged(unittest.TestCase):
    sys_len = 3

    def _run(self, fn, kv, extra, hw, C, T, method, pool, quantizer):
        """Two compressions with a new block in between; returns the caches and kept indices after each"""
        past, model = _past(kv, hw)
        out = []
        for i, block in enumerate([None] + extra):
            if block is not None:
                for layer, (k, v) in zip(past.layers, block):
                    layer.keys = torch.cat([layer.keys, k], dim=2)
                    layer.values = torch.cat([layer.values, v], dim=2)
            past, idx = fn(past, model, self.sys_len, 0, T, C, method=method, tar_ratio=0.5, query_ratio=0.25,
                           adaptive_pooling=pool, quantizer=quantizer)
            out.append(([(l.keys.clone(), l.values.clone()) for l in past.layers], idx))
        return out

    def test_process_kv_cache_matches_main(self):
        # (rows, cols, height_width): a tensor as _block_wise_prefill sets it, an int, and the 14-row fallback
        grids = [(2, 3, torch.tensor(2)), (4, 4, 4), (14, 1, None)]
        for dtype in (torch.float32, torch.bfloat16):
            for L in (1, 4, 8):  # 1: 3D only; 4 / 8: 3D, 2D, 1D and no pooling
                for rows, cols, hw in grids:
                    T = rows * cols
                    for method in ("infinipot-v", "uniform", "swa"):
                        for pool in (False, True):
                            for kept_bits in (16, 4):
                                with self.subTest(dtype=dtype, L=L, grid=(rows, cols), method=method, pool=pool,
                                                  kept_bits=kept_bits):
                                    kv = _random_kv(L, 2, self.sys_len + 10 * T, 128, 1, dtype)
                                    extra = [_random_kv(L, 2, 3 * T, 128, 2, dtype)]
                                    q = (lambda: KeptKVQuantizer(L, 4)) if kept_bits == 4 else (lambda: None)
                                    try:
                                        old = self._run(ref.process_kv_cache, kv, extra, hw, 6, T, method, pool,
                                                        q())
                                    except NotImplementedError as e:  # bf16 avg_pool3d has no CPU kernel
                                        with self.assertRaisesRegex(NotImplementedError, str(e)):
                                            self._run(kvcache_utils.process_kv_cache, kv, extra, hw, 6, T, method,
                                                      pool, q())
                                        continue
                                    new = self._run(kvcache_utils.process_kv_cache, kv, extra, hw, 6, T, method,
                                                    pool, q())
                                    for (kv_n, idx_n), (kv_o, idx_o) in zip(new, old):
                                        for (kn, vn), (ko, vo) in zip(kv_n, kv_o):
                                            self.assertTrue(torch.equal(kn, ko))
                                            self.assertTrue(torch.equal(vn, vo))
                                        for a, b in zip(idx_n, idx_o):
                                            self.assertTrue(torch.equal(a, b))

    def test_pooling_changes_fp16_selection(self):
        """Sanity check that the comparison above covers pooling: it does change what FP16 eviction keeps"""
        kv = _random_kv(1, 2, self.sys_len + 10 * 16, 128, 1)
        on = self._run(kvcache_utils.process_kv_cache, kv, [], 4, 6, 16, "infinipot-v", True, None)
        off = self._run(kvcache_utils.process_kv_cache, kv, [], 4, 6, 16, "infinipot-v", False, None)
        self.assertFalse(torch.equal(on[0][1][0], off[0][1][0]))


class TestFP16PrefillUnchanged(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import vkv.qwen_inference_ovu as qwen_inference_ovu
        cls.module = qwen_inference_ovu
        cls.model = tiny_qwen25vl()

    def _prefill(self, **kw):
        from transformers import DynamicCache
        kw = {"block_size": 8, "compress_frame_num": 6, "compression_method": "infinipot-v", **kw}
        ev = self.module.OfflineVideoEval("tiny/Qwen2.5-VL-tiny", model=self.model, processor=object(), **kw)
        inputs, sys_len, T, frames = tiny_inputs(frames=30, grid_h=8, grid_w=12)  # 4 x 6 tokens: kernels >= 3
        past, pos = ev._block_wise_prefill(inputs, inputs["input_ids"], DynamicCache(), sys_len, 5, T, frames * T,
                                           frames)
        return past, pos

    def test_block_wise_prefill_matches_main(self):
        # Pooling is not a no-op here (a 2 x 3 token grid would shrink every 2D / 3D kernel below 2)
        self.assertFalse(torch.equal(self._prefill(adaptive_pooling=True)[0].layers[0].keys,
                                     self._prefill(adaptive_pooling=False)[0].layers[0].keys))
        for kw in ({}, {"fake_quant_bits": 4}):
            for pool in (False, True):
                with self.subTest(pool=pool, **kw):
                    past, pos = self._prefill(adaptive_pooling=pool, **kw)
                    with mock.patch.object(self.module, "process_kv_cache", ref.process_kv_cache):
                        past_ref, pos_ref = self._prefill(adaptive_pooling=pool, **kw)
                    self.assertTrue(torch.equal(pos, pos_ref))
                    for l, l_ref in zip(past.layers, past_ref.layers):
                        self.assertTrue(torch.equal(l.keys, l_ref.keys))
                        self.assertTrue(torch.equal(l.values, l_ref.values))


# ---------------------------------------------------------------------------
# Pooling at arbitrary positions
# ---------------------------------------------------------------------------

class TestPoolAtPositions(unittest.TestCase):
    def test_whole_frames_equal_pool_scores(self):
        F, rows, cols = 6, 4, 5
        T = rows * cols
        score = torch.rand(3, F * T, generator=torch.Generator().manual_seed(0))
        pos = torch.arange(F * T).expand(3, -1)
        for nd, size in ((1, 3), (2, 5), (3, 7), (3, 3)):
            with self.subTest(nd=nd, size=size):
                self.assertTrue(torch.equal(pool_scores_at_positions(score, pos, T, rows, nd, size),
                                            pool_scores(score, nd, size, F, rows)))
        self.assertTrue(torch.equal(pool_scores_at_positions(score, pos, T, rows, -1, 1), score))

    def test_missing_tokens_brute_force(self):
        """Mean of the tokens present under the kernel x (kernel cells inside the video) / kernel size"""
        F, rows, cols, H = 8, 7, 7, 2
        T = rows * cols
        g = torch.Generator().manual_seed(1)
        positions = []
        for h in range(H):
            keep = torch.randperm(F * T, generator=g)[:F * T // 3]
            keep = torch.cat([torch.tensor([0, F * T - 1]), keep]).unique()  # every head spans the same frames
            positions.append(keep[torch.randperm(len(keep), generator=g)][:120])  # unsorted, same count per head
        positions[0][:2] = torch.tensor([0, F * T - 1])
        pos = torch.stack(positions)
        score = torch.rand(pos.shape, generator=g, dtype=torch.float64)
        for nd, size in ((1, 3), (2, 5), (3, 7)):
            with self.subTest(nd=nd):
                self._check_brute_force(score, pos, rows, cols, nd, size)

    def _check_brute_force(self, score, pos, rows, cols, nd, size):
        """pool_scores_at_positions against the mean of the tokens present under each kernel, by enumeration"""
        T = rows * cols
        got = pool_scores_at_positions(score, pos, T, rows, nd, size)
        first = int(pos.min()) // T * T
        F = (int(pos.max()) - first) // T + 1
        r = size // 2
        for h in range(pos.shape[0]):
            present = {int(p) - first: float(s) for p, s in zip(pos[h], score[h])}
            for i, p in enumerate(pos[h].tolist()):
                p -= first
                f, y, x = p // T, p % T // cols, p % cols
                if nd == 1:
                    cells = [p + d for d in range(-r, r + 1) if 0 <= p + d < F * T]
                else:
                    fs = range(f - r, f + r + 1) if nd == 3 else [f]
                    cells = [(ff * rows + yy) * cols + xx for ff in fs for yy in range(y - r, y + r + 1)
                             for xx in range(x - r, x + r + 1)
                             if 0 <= ff < F and 0 <= yy < rows and 0 <= xx < cols]
                vals = [present[c] for c in cells if c in present]
                expected = sum(vals) / len(vals) * len(cells) / size ** nd
                self.assertAlmostEqual(got[h, i].item(), expected, places=10)

    def test_single_token(self):
        """One token per head (N == 1), 1 to 4 heads: 1D pooling returns the token x (kernel cells inside the video)
        / kernel; 2D / 3D return the scores unchanged when the heads share one frame (kernel shrinks to the span)"""
        rows = cols = 14
        T = rows * cols
        # The review's probe
        self.assertTrue(torch.equal(pool_scores_at_positions(torch.tensor([[1.0]]), torch.tensor([[100]]),
                                                             T, rows, 1, 3), torch.tensor([[1.0]])))
        g = torch.Generator().manual_seed(3)
        for heads in (1, 4):
            score = torch.rand(heads, 1, generator=g, dtype=torch.float64)
            for pos in (torch.tensor([[100]] * heads), torch.tensor([[0], [T - 1], [5 * T + 7], [100000 * T]][:heads])):
                for nd, size in ((1, 3), (1, 5), (2, 5), (3, 7)):
                    with self.subTest(heads=heads, pos=pos.flatten().tolist(), nd=nd, size=size):
                        got = pool_scores_at_positions(score, pos, T, rows, nd, size)
                        self.assertEqual(got.shape, (heads, 1))
                        if nd > 1 and int(pos.max()) // T == int(pos.min()) // T:
                            self.assertTrue(torch.equal(got, score))
                        else:
                            self._check_brute_force(score, pos, rows, cols, nd, size)

    def _sparse_positions(self, T, gap, seed):
        """Per head: tokens of a few frames, some frames 1-4 apart (inside / at / past the 3D-7 kernel reach) and
        clusters `gap` frames apart; heads occupy different frames"""
        g = torch.Generator().manual_seed(seed)
        heads = []
        for frames in ([0, 1, 3, 7, gap, gap + 2, 2 * gap], [2, 6, 12, gap + 1, gap + 4, 2 * gap - 3, 2 * gap]):
            tok = torch.cat([f * T + torch.randperm(T, generator=g)[:5] for f in frames])
            heads.append(tok[torch.randperm(len(tok), generator=g)])
        return torch.stack(heads)

    def test_sparse_far_apart_brute_force(self):
        """Missing-token and boundary semantics hold on widely separated positions (frame axis compacted)"""
        rows = cols = 7
        T = rows * cols
        g = torch.Generator().manual_seed(2)
        for gap in (9, 100000):
            pos = self._sparse_positions(T, gap, gap) + 3 * T  # not starting at frame 0
            score = torch.rand(pos.shape, generator=g, dtype=torch.float64)
            for nd, size in ((1, 3), (2, 5), (3, 7)):
                with self.subTest(gap=gap, nd=nd):
                    self._check_brute_force(score, pos, rows, cols, nd, size)
        # 1D across frame boundaries: last / first patch of frames 1 apart and 2 apart
        pos = torch.tensor([[T - 1, T, 3 * T - 1, 5 * T, 5 * T + 1, 100000 * T]])
        self._check_brute_force(torch.rand(pos.shape, generator=g, dtype=torch.float64), pos, rows, cols, 1, 3)

    def test_grid_bounded_by_tokens_not_span(self):
        """The pooling grid and every buffer allocated have the same size however far apart the positions are"""
        rows, T = 14, 196
        real_pool, real_new_zeros = kvcache_utils.pool_scores, torch.Tensor.new_zeros

        def sizes(score, pos, nd, size):
            seen = []

            def pool(x, *args):
                seen.append(x.numel())
                return real_pool(x, *args)

            def new_zeros(self, shape, *args, **kw):
                seen.append(torch.Size(shape).numel())
                return real_new_zeros(self, shape, *args, **kw)

            with mock.patch.object(kvcache_utils, "pool_scores", pool), \
                    mock.patch.object(torch.Tensor, "new_zeros", new_zeros):
                pool_scores_at_positions(score, pos, T, rows, nd, size)
            return seen

        # The review's probe: 4 heads, 2 tokens each, at the first and the last token of 100000 frames
        score = torch.rand(4, 2)
        for nd, size in ((1, 3), (2, 5), (3, 7)):
            with self.subTest(nd=nd):
                near = sizes(score, torch.tensor([[0, 10 * T - 1]] * 4), nd, size)
                far = sizes(score, torch.tensor([[0, 100000 * T - 1]] * 4), nd, size)
                self.assertEqual(near, far)
                self.assertLessEqual(max(far), 4 * max(size, 2 * (size // 2 + 1)) * T)
        # Sparse heads with a growing gap: the same grid once the gap is past the kernel reach
        score = torch.rand(2, 35)
        for nd, size in ((1, 3), (2, 5), (3, 7)):
            with self.subTest(nd=nd, sparse=True):
                base = sizes(score, self._sparse_positions(T, 20, 0), nd, size)
                for gap in (100, 10000, 1000000):
                    self.assertEqual(sizes(score, self._sparse_positions(T, gap, 0), nd, size), base)
                self.assertLessEqual(max(base), 2 * 35 * (size // 2 + 1) * T)


# ---------------------------------------------------------------------------
# INT4 / INT2 cache with pooling
# ---------------------------------------------------------------------------

class TestQuantCachePool(unittest.TestCase):
    sys_len, H, D, rows, cols, R = 3, 2, 128, 4, 5, 2
    T = rows * cols

    def _cache(self, bits=4, pool=True, L=1, dtype=torch.float16, frames=12, seed=0, **kw):
        cache = QuantizedKVCache(L, self.H, self.D, bits, sys_len=self.sys_len, use_flash=False,
                                 adaptive_pooling=pool, **kw)
        cache.frame_grid = (self.rows, self.cols)
        for l, (k, v) in enumerate(_random_kv(L, self.H, self.sys_len + frames * self.T, self.D, seed, dtype)):
            cache.update(k, v, l)
        return cache

    def _target(self, cache, frames):
        """FP16-equivalent bytes of the system tokens and `frames` frames for one layer"""
        return int((self.sys_len + frames * self.T) * cache.fp16_token_bytes) // len(cache.layers)

    def _expected_keep(self, layer, target):
        H, D = self.H, self.D
        stat = sum(t.numel() * t.element_size() for t in (layer.k_mean, layer.k_std) if t is not None)
        fp = 2 * H * D * layer.fp_k.element_size() * (self.sys_len + self.R * self.T)
        return (target - fp - stat) // (H * layer.cache.quant_token_bytes)

    def test_first_compression_pools_like_fp16(self):
        """On whole frames the pooled VaN is FP16 InfiniPot-V's: pool_scores over every vision token in the cache"""
        cache = self._cache(dtype=torch.float32, frames=10)
        layer = cache.layers[0]
        s, n_old = self.sys_len, (10 - self.R) * self.T
        old_k, old_v = layer.fp_k[:, :, s:s + n_old], layer.fp_v[:, :, s:s + n_old]
        all_pos = torch.arange(s, s + n_old, dtype=torch.int32).view(1, 1, -1).expand(1, self.H, -1)
        score = layer._infinipot_score(50, 0.0, old_k, old_v, all_pos, layer.fp_k[:, :, s + n_old:], self.R, self.T)
        van = layer.fp_v[0, :, s:].float().norm(dim=-1)
        nd, size = layer_pooling(0, 1)
        self.assertEqual((nd, size), (3, 7))
        expected = pool_scores(van, nd, size, 10, self.rows)[:, :n_old]
        self.assertTrue(torch.equal(score[0], expected))
        self.assertFalse(torch.equal(score[0], van[:, :n_old]))

    def test_int4_pool_shape_dtype_count(self):
        frames = 12
        on, off = self._cache(), self._cache(pool=False)
        target = self._target(on, 3.5)
        for cache in (on, off):
            self.assertTrue(cache.layers[0].compress(target, self.T, self.R, "infinipot-v", 0.0))
        layer = on.layers[0]
        keep = self._expected_keep(layer, target)
        self.assertGreater(keep, 0)
        self.assertLess(keep, (frames - self.R) * self.T)  # tokens were evicted
        self.assertEqual(layer.num_quant(), keep)
        self.assertEqual(off.layers[0].num_quant(), keep)  # pooling does not change the budget
        self.assertEqual(layer.num_fp(), self.sys_len + self.R * self.T)
        self.assertLessEqual(layer.nbytes(), target)
        self.assertEqual(layer.k_codes.dtype, torch.uint8)
        self.assertEqual(tuple(layer.k_codes.shape), (1, self.H, keep, self.D * 4 // 8))
        self.assertEqual(tuple(layer.v_codes.shape), (1, self.H, keep, self.D * 4 // 8))
        self.assertEqual(layer.k_scale.dtype, torch.float16)
        self.assertEqual(tuple(layer.k_scale.shape), (1, self.H, keep, self.D // 64))
        self.assertEqual(layer.pos.dtype, torch.int32)
        k, v = layer.dequant_range(0, keep, torch.float16)
        self.assertEqual((k.dtype, v.dtype), (torch.float16, torch.float16))
        self.assertEqual(tuple(k.shape), (1, self.H, keep, self.D))
        # Kept positions: distinct, in temporal order, all older than the recent FP16 frames
        pos = layer.pos[0].long()
        self.assertTrue(bool((pos[:, 1:] > pos[:, :-1]).all()))
        self.assertTrue(bool((pos >= self.sys_len).all()))
        self.assertTrue(bool((pos < layer.seen - self.R * self.T).all()))
        # The kept tokens are the top `keep` by the pooled VaN of FP16 InfiniPot-V (over all frames, recent included)
        (_, v_in), =_random_kv(1, self.H, self.sys_len + frames * self.T, self.D, 0, torch.float16)
        van = v_in[0, :, self.sys_len:].float().norm(dim=-1)
        pooled = pool_scores(van, 3, 7, frames, self.rows)[:, :(frames - self.R) * self.T]
        expected = pooled.topk(keep, dim=-1).indices.sort(dim=-1).values + self.sys_len
        self.assertTrue(torch.equal(pos, expected))
        self.assertFalse(torch.equal(pos, off.layers[0].pos[0].long()))  # pooling changed the selection

    def test_int4_pool_with_tar_and_layers(self):
        """TaR share and several layers: the last quarter of the layers has no pooling (same as without)"""
        on, off = self._cache(L=4), self._cache(L=4, pool=False)
        target = self._target(on, 3.5) * 4
        on.compress(target, self.T, self.R, "infinipot-v", 0.3)
        off.compress(target, self.T, self.R, "infinipot-v", 0.3)
        for l in range(4):
            same = torch.equal(on.layers[l].pos, off.layers[l].pos)
            self.assertEqual(same, l == 3, f"layer {l}")
            self.assertEqual(on.layers[l].num_quant(), off.layers[l].num_quant())

    def test_stored_tokens_not_requantized(self):
        """Second compression: the VaN of stored tokens comes from their dequantized values, kept stored tokens keep
        their codes, and kept FP16 candidates are quantized by the unchanged quantizer"""
        cache = self._cache(frames=10)
        layer = cache.layers[0]
        cache.compress(self._target(cache, 3.5), self.T, self.R, "infinipot-v", 0.0)
        prev = {name: getattr(layer, name).clone() for name in
                ("k_codes", "k_scale", "k_zero", "v_codes", "v_scale", "v_zero", "pos")}
        n_prev = layer.num_quant()
        _, v_prev_hat = layer.dequant_range(0, n_prev, torch.float32)
        for k, v in _random_kv(1, self.H, 4 * self.T, self.D, 5, torch.float16):
            cache.update(k, v, 0)
        s, n_vis = self.sys_len, layer.num_fp() - self.sys_len
        n_old = n_vis - self.R * self.T
        old_k, old_v = layer.fp_k[:, :, s:s + n_old].clone(), layer.fp_v[:, :, s:s + n_old].clone()
        first_new = layer.seen - n_vis

        captured = {}
        real = quant_kv.pool_scores_at_positions

        def capture(score, *args):
            captured["score"] = score.clone()
            return real(score, *args)

        with mock.patch.object(quant_kv, "pool_scores_at_positions", capture):
            cache.compress(self._target(cache, 3), self.T, self.R, "infinipot-v", 0.0)
        self.assertTrue(torch.equal(captured["score"][:, :n_prev], v_prev_hat[0].norm(dim=-1)))

        pos = layer.pos[0].long()
        stored = pos < first_new
        self.assertTrue(bool(stored.any()) and bool((~stored).any()))
        self.assertLess(int(stored.sum(dim=-1).max()), n_prev)  # some stored tokens were evicted
        new_codes = layer._quantize(old_k, old_v)
        names = ("k_codes", "k_scale", "k_zero", "v_codes", "v_scale", "v_zero")
        for h in range(self.H):
            prev_idx = torch.searchsorted(prev["pos"][0, h].long(), pos[h][stored[h]])
            new_idx = pos[h][~stored[h]] - first_new
            for name, fresh in zip(names, new_codes):
                got = getattr(layer, name)[0, h]
                self.assertTrue(torch.equal(got[stored[h]], prev[name][0, h, prev_idx]), name)
                self.assertTrue(torch.equal(got[~stored[h]], fresh[0, h, new_idx]), name)

    def test_int2_oscar_pool(self):
        L, frames = 2, 12
        rot_k, rot_v = _rotations(L, self.D, 0), _rotations(L, self.D, 1)
        kw = dict(quantizer="oscar", oscar_rot_k=rot_k, oscar_rot_v=rot_v)
        on, off = self._cache(bits=2, L=L, **kw), self._cache(bits=2, L=L, pool=False, **kw)
        kv = _random_kv(L, self.H, self.sys_len + frames * self.T, self.D, 0, torch.float16)
        target = self._target(on, 3) * L
        on.compress(target, self.T, self.R, "infinipot-v", 0.0)
        off.compress(target, self.T, self.R, "infinipot-v", 0.0)
        self.assertEqual(on.quantizer, "oscar")
        self.assertEqual(on.quant_token_bytes, 2 * (self.D * 2 // 8 + 2 * 4) + 4)  # one fp32 scale / zero per row
        for l, layer in enumerate(on.layers):
            keep = self._expected_keep(layer, target // L)
            self.assertEqual(layer.num_quant(), keep)
            self.assertEqual(off.layers[l].num_quant(), keep)
            self.assertEqual(tuple(layer.k_codes.shape), (1, self.H, keep, self.D * 2 // 8))
            self.assertEqual(layer.k_scale.dtype, torch.float32)
            self.assertEqual(tuple(layer.k_scale.shape), (1, self.H, keep, 1))
            self.assertIsNotNone(layer.k_mean)  # OSCAR key centering
            self.assertIsNone(layer.k_std)
            # Stored = OSCAR INT2 of the original FP16 tokens at the kept positions
            k_in, v_in = kv[l]
            idx = layer.pos.long().unsqueeze(-1).expand(-1, -1, -1, self.D)
            k_sel, v_sel = k_in.gather(2, idx), v_in.gather(2, idx)
            k_ref = oscar_dequantize(*oscar_quantize(k_sel.float() - layer.k_mean.float(), rot_k[l],
                                                     on.oscar_clip_k, 2), rot_k[l], 2, torch.float32)
            k_ref = (k_ref + layer.k_mean.float()).to(torch.float16)
            v_ref = oscar_dequantize(*oscar_quantize(v_sel, rot_v[l], on.oscar_clip_v, 2), rot_v[l], 2,
                                     torch.float16)
            k_hat, v_hat = layer.dequant_range(0, keep, torch.float16)
            self.assertTrue(torch.equal(k_hat, k_ref))
            self.assertTrue(torch.equal(v_hat, v_ref))
        self.assertFalse(torch.equal(on.layers[0].pos, off.layers[0].pos))

    def test_pool_needs_frame_grid(self):
        cache = self._cache()
        cache.frame_grid = None
        with self.assertRaises(ValueError):
            cache.compress(self._target(cache, 3.5), self.T, self.R, "infinipot-v", 0.0)


# ---------------------------------------------------------------------------
# OfflineVideoEval with --kv_bits 4 / 2 --adaptive_pooling
# ---------------------------------------------------------------------------

class TestEndToEnd(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from vkv.qwen_inference_ovu import OfflineVideoEval
        cls.model = tiny_qwen25vl()
        cls.Eval = OfflineVideoEval
        cls.tmp = tempfile.TemporaryDirectory()
        L = len(cls.model.model.language_model.layers)
        cfg = cls.model.config.text_config
        D = cfg.hidden_size // cfg.num_attention_heads
        for name, seed in ((OSCAR_K_ROTATION, 0), (OSCAR_V_ROTATION, 1)):
            rot = _rotations(L, D, seed)
            torch.save({"layers": {i: {"rotation": rot[i]} for i in range(L)}}, os.path.join(cls.tmp.name, name))

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def _evaluator(self, kv_bits, **kw):
        kw = {"block_size": 8, "compress_frame_num": 6, "compression_method": "infinipot-v", **kw}
        return self.Eval("tiny/Qwen2.5-VL-tiny", model=self.model, processor=object(), kv_bits=kv_bits, **kw)

    def test_prefill_with_pooling(self):
        inputs, sys_len, T, frames = tiny_inputs(frames=64, grid_h=8, grid_w=12)  # stored tokens get evicted
        for bits, quantizer in ((4, "minmax"), (2, "oscar")):
            with self.subTest(bits=bits, quantizer=quantizer):
                kw = {"kv_quantizer": quantizer}
                if quantizer == "oscar":
                    kw["oscar_rotation_dir"] = self.tmp.name
                caches = {}
                for pool in (True, False):
                    ev = self._evaluator(bits, adaptive_pooling=pool, **kw)
                    caches[pool], _ = ev._block_wise_prefill_quant(inputs, inputs["input_ids"], sys_len, T, frames)
                    log = ev.last_block_log
                    self.assertEqual(log[-1]["frame_end"], frames)
                    self.assertGreater(sum(e["compressed"] for e in log), 1)
                    for e in log:
                        self.assertLessEqual(e["bytes_after_insert"], e["budget_pre"])
                        if e["compressed"]:
                            self.assertLessEqual(e["bytes_after_compress"], e["target_bytes"])
                cache = caches[True]
                self.assertTrue(cache.adaptive_pooling)
                self.assertFalse(caches[False].adaptive_pooling)
                self.assertEqual(cache.stats()["retained_tokens_per_head"],
                                 caches[False].stats()["retained_tokens_per_head"])
                self.assertEqual(cache.quantizer, quantizer)
                stat_dtype = torch.float32 if quantizer == "oscar" else torch.float16
                for layer in cache.layers:
                    n = layer.num_quant()
                    self.assertGreater(n, 0)
                    self.assertEqual(layer.k_codes.shape[-1], layer.fp_k.shape[-1] * bits // 8)
                    self.assertEqual(layer.k_scale.dtype, stat_dtype)
                    k, _ = layer.dequant_range(0, n, self.model.dtype)
                    self.assertEqual(k.dtype, self.model.dtype)
                # Layer 0 (3D) and 1 (2D) pool, so the selection differs from the run without pooling
                self.assertFalse(all(torch.equal(a.pos, b.pos) for a, b in zip(cache.layers, caches[False].layers)))


if __name__ == "__main__":
    unittest.main()
