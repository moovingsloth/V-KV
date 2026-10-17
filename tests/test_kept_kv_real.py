"""
Tests for the real INT storage of --kept_kv_bits (quant_kv.KeptKVCache, docs/kept_kv_real.md): FP16 InfiniPot-V
eviction unchanged, the kept vision tokens stored as INT codes + scales (KIVI INT4 groups of 64, OSCAR INT2)

    python -m unittest tests.test_kept_kv_real -v

- Off (--kept_kv_bits 16) and the simulated minmax --kept_kv_bits are identical to 0923788
  (tests/ref_qwen_inference_ovu_0923788.py).
- The kept indices per head are the FP16 path's: exactly at the first compression, at every compression when the
  ranking is robust to the quantization error; the token counts always.
- Stored tensors, group statistics and kv_bytes (hand computation, < the FP16 bytes of the same tokens).
- KIVI group statistics never include evicted tokens.
- Attention over the real INT cache = attention over its dequantized tensors in a DynamicCache.
CPU only; OSCAR uses random orthogonal rotations written under TMPDIR.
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

import qwen_inference_ovu  # noqa: E402
import ref_qwen_inference_ovu_0923788 as ref  # noqa: E402
from kvcache_utils import process_kv_cache  # noqa: E402
from quant_kv import (  # noqa: E402
    OSCAR_K_ROTATION, OSCAR_V_ROTATION, KeptKVCache, KeptKVQuantizer, _attention_math, dequantize_groups,
    kivi_dequantize_keys, kivi_quantize_keys, kivi_quantize_keys_ragged, oscar_dequantize, oscar_quantize,
    quantize_groups,
)
from test_quant_kv import tiny_inputs, tiny_qwen25vl  # noqa: E402

TEST_TMP = os.environ.get("TMPDIR") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".tmp")
os.makedirs(TEST_TMP, exist_ok=True)


def random_rotations(num_layers, head_dim, seed=0):
    g = torch.Generator().manual_seed(seed)
    q, _ = torch.linalg.qr(torch.randn(num_layers, head_dim, head_dim, generator=g, dtype=torch.float64))
    return q.float()


def write_rotations(path, num_layers, head_dim):
    for name, seed in ((OSCAR_K_ROTATION, 1), (OSCAR_V_ROTATION, 2)):
        rot = random_rotations(num_layers, head_dim, seed)
        torch.save({"layers": {i: {"rotation": rot[i]} for i in range(num_layers)}}, os.path.join(path, name))


def _stub_model(num_layers):
    return types.SimpleNamespace(model=types.SimpleNamespace(language_model=types.SimpleNamespace(
        layers=[0] * num_layers)), config=types.SimpleNamespace())


def _layer_bytes(layer):
    return sum(t.numel() * t.element_size() for t in vars(layer).values() if isinstance(t, torch.Tensor))


# Quantizer settings under test: (name, bits, KeptKVCache kwargs)
MODES = [("kivi", 4, {"quantizer": "kivi", "kivi_group_size": 64}),
         ("oscar", 2, {"quantizer": "oscar"}),
         ("minmax", 4, {"quantizer": "minmax"})]


class TestKiviRagged(unittest.TestCase):
    def test_full_groups_match_kivi(self):
        g = torch.Generator().manual_seed(0)
        k = torch.randn(1, 3, 256, 64, generator=g) * 3
        for bits in (4, 2):
            ref_out = kivi_quantize_keys(k, bits, 64)
            out = kivi_quantize_keys_ragged(k, torch.zeros(3, dtype=torch.long), torch.full((3,), 256), bits, 64)
            for a, b in zip(ref_out, out[:3]):
                self.assertTrue(torch.equal(a, b))
            self.assertEqual(out[3].tolist(), [[64] * 4] * 3)

    def test_ragged_groups(self):
        g = torch.Generator().manual_seed(1)
        k = torch.randn(1, 3, 200, 64, generator=g)
        start, end = torch.tensor([0, 10, 70]), torch.full((3,), 200)
        packed, scale, zero, lengths, group = kivi_quantize_keys_ragged(k, start, end, 4, 64)
        self.assertEqual(lengths.tolist(), [[64, 64, 64, 8], [64, 64, 62, 0], [64, 64, 2, 0]])
        for h in range(3):
            s = int(start[h])
            for gi, n in enumerate(lengths[h].tolist()):
                if n == 0:
                    continue
                a = s + gi * 64
                rp, rs, rz = kivi_quantize_keys(k[:, h:h + 1, a:a + n], 4, n)  # statistics over this group only
                self.assertTrue(torch.equal(packed[:, h:h + 1, a:a + n], rp))
                self.assertTrue(torch.equal(scale[:, h:h + 1, gi:gi + 1], rs))
                self.assertTrue(torch.equal(zero[:, h:h + 1, gi:gi + 1], rz))
            self.assertTrue(bool((packed[0, h, :s] == 0).all()))
            self.assertTrue(bool((group[0, h, :s] == scale.shape[2]).all()))


class TestKeptKVCacheSelection(unittest.TestCase):
    """Cache level: KeptKVCache.compress_fp16(process_kv_cache) vs process_kv_cache on the FP16 tensors"""
    sys_len, H, D, T, C, L = 3, 2, 64, 4, 3, 2

    def _cache(self, mode, **kw):
        _, bits, ckw = mode
        if ckw["quantizer"] == "oscar":
            ckw = dict(ckw, oscar_rot_k=random_rotations(self.L, self.D, 1),
                       oscar_rot_v=random_rotations(self.L, self.D, 2))
        return KeptKVCache(self.L, self.H, self.D, bits, self.sys_len, use_flash=False, fp_elem_bytes=4,
                           **ckw, **kw)

    def _blocks(self, seed, n_blocks=6, robust=False):
        """First block of 4 frames, then 1 frame per block; robust: per-head geometric value norms (ratio 1.5)"""
        g = torch.Generator().manual_seed(seed)
        sizes = [self.sys_len + 4 * self.T] + [self.T] * (n_blocks - 1)
        n = sum(sizes)
        k = torch.randn(self.L, 1, self.H, n, self.D, generator=g) * 2 + 0.5
        v = torch.randn(self.L, 1, self.H, n, self.D, generator=g)
        if robust:
            v = v / v.norm(dim=-1, keepdim=True)
            for h in range(self.H):
                rank = torch.randperm(n, generator=g).float()
                v[:, :, h] *= (1.5 ** (rank - n / 2)).view(1, 1, -1, 1)
        out, a = [], 0
        for size in sizes:
            out.append((k[:, :, :, a:a + size], v[:, :, :, a:a + size]))
            a += size
        return out

    def _compress_kwargs(self, tar_ratio):
        return dict(model=_stub_model(self.L), system_size=self.sys_len, inst_size=0, token_per_frame=self.T,
                    compress_frame_num=self.C, method="infinipot-v", tar_ratio=tar_ratio, query_ratio=0.25)

    def _run(self, mode, blocks, tar_ratio=0.5):
        """Both paths over the same blocks -> (FP16 indices, kept indices, stored counts per head, cache)"""
        kw = self._compress_kwargs(tar_ratio)
        layers = [types.SimpleNamespace(keys=None, values=None) for _ in range(self.L)]
        past = types.SimpleNamespace(layers=layers, get_seq_length=lambda: layers[0].keys.shape[2])
        cache = self._cache(mode)
        idx16, idxq, n_stored = [], [], []
        for i, (k, v) in enumerate(blocks):
            for l in range(self.L):
                layers[l].keys = k[l] if i == 0 else torch.cat([layers[l].keys, k[l]], dim=2)
                layers[l].values = v[l] if i == 0 else torch.cat([layers[l].values, v[l]], dim=2)
                cache.update(k[l], v[l], l)
            if i == len(blocks) - 1:
                break  # the last block is not compressed
            n_prev = cache.layers[0].num_quant()
            _, idx = process_kv_cache(past, **kw)
            idx16.append(idx)
            idxq.append(cache.compress_fp16(process_kv_cache, **kw))
            n_stored.append((idxq[-1][0] < n_prev).sum(dim=1))
        return idx16, idxq, n_stored, cache

    def test_first_compression_identical_counts_always(self):
        for mode in MODES:
            with self.subTest(mode=mode[0]):
                idx16, idxq, _, cache = self._run(mode, self._blocks(3))
                for a, b in zip(idx16[0], idxq[0]):
                    self.assertTrue(torch.equal(a, b))
                for step16, stepq in zip(idx16, idxq):
                    for a, b in zip(step16, stepq):
                        self.assertEqual(a.shape, b.shape)
                for layer in cache.layers:
                    self.assertEqual(layer.num_quant(), self.C * self.T)
                    self.assertEqual(layer.num_fp(), self.sys_len + self.T)  # the last block, not quantized yet

    def test_every_compression_identical_when_ranking_is_robust(self):
        """VaN-only ranking with value norms 1.5x apart: the quantization error cannot reorder them"""
        for mode in MODES:
            with self.subTest(mode=mode[0]):
                idx16, idxq, n_stored, _ = self._run(mode, self._blocks(4, robust=True), tar_ratio=0.0)
                for step16, stepq in zip(idx16, idxq):
                    for a, b in zip(step16, stepq):
                        self.assertTrue(torch.equal(a, b))
                # Heads keep different numbers of stored tokens (ragged KIVI groups are exercised)
                self.assertTrue(any(len(set(s.tolist())) > 1 for s in n_stored[1:]))

    def test_stored_tokens_never_requantized(self):
        """After a compression, the kept stored tokens dequantize exactly as before it"""
        for mode in MODES:
            with self.subTest(mode=mode[0]):
                blocks = self._blocks(5)
                kw = self._compress_kwargs(0.5)
                cache = self._cache(mode)
                for i, (k, v) in enumerate(blocks[:-1]):
                    for l in range(self.L):
                        cache.update(k[l], v[l], l)
                    before = [layer.fp16_kv() for layer in cache.layers]
                    n_prev = cache.layers[0].num_quant()
                    idx = cache.compress_fp16(process_kv_cache, **kw)
                    for layer, (kb, vb), ix in zip(cache.layers, before, idx):
                        ka, va = layer.fp16_kv()
                        s = self.sys_len
                        sel = ix.unsqueeze(0).unsqueeze(-1).expand(-1, -1, -1, self.D)
                        kept_k, kept_v = kb[:, :, s:].gather(2, sel), vb[:, :, s:].gather(2, sel)
                        old = (ix < n_prev).unsqueeze(0).unsqueeze(-1)
                        self.assertTrue(torch.equal(torch.where(old, ka[:, :, s:], 0), torch.where(old, kept_k, 0)))
                        self.assertTrue(torch.equal(torch.where(old, va[:, :, s:], 0), torch.where(old, kept_v, 0)))
                        if i > 0:
                            self.assertTrue(bool(old.any()))


class TestKeptKVStorageAndBytes(TestKeptKVCacheSelection):
    def _finalized(self, mode, seed=6):
        _, _, _, cache = self._run(mode, self._blocks(seed, n_blocks=7, robust=True), tar_ratio=0.0)
        cache.finalize()  # KIVI: the last block (one frame of 4 tokens, < 64) stays FP16
        return cache

    def test_codes_and_bytes(self):
        H, D, s = self.H, self.D, self.sys_len
        for name, bits, _ in MODES:
            with self.subTest(mode=name):
                cache = self._finalized(next(m for m in MODES if m[0] == name))
                total = 0
                for layer in cache.layers:
                    N, n_fp = layer.num_quant(), layer.num_fp()
                    for t in (layer.k_codes, layer.v_codes):
                        self.assertEqual(t.dtype, torch.uint8)
                        self.assertEqual(tuple(t.shape), (1, H, N, D * bits // 8))
                    self.assertIsNone(layer.pos)  # temporal order per head: no positions stored
                    fp = 2 * H * D * 4 * n_fp
                    codes = 2 * H * N * D * bits // 8
                    if name == "kivi":
                        G = 64
                        self.assertEqual(N + n_fp - s, (self.C + 1) * self.T)  # retained = FP16 run's
                        self.assertEqual(n_fp - s, self.T)  # the last block: < 64 tokens stay FP16
                        n_groups = layer.k_glen.numel()
                        self.assertEqual(int(layer.k_glen.sum()), H * N)
                        self.assertTrue(bool(((layer.k_glen >= 1) & (layer.k_glen <= G)).all()))
                        self.assertEqual(tuple(layer.k_scale.shape), (n_groups, D))
                        self.assertEqual(tuple(layer.v_scale.shape), (1, H, N, D // G))
                        expected = fp + codes + 2 * H * N * (D // G) * 2 + n_groups * (2 * D * 2 + 4)
                    elif name == "oscar":
                        self.assertEqual(n_fp, s)  # every vision token quantized
                        self.assertEqual(layer.k_scale.dtype, torch.float32)
                        expected = fp + codes + 2 * H * N * 2 * 4 + H * D * 2  # + the key mean (fp16)
                    else:
                        expected = fp + codes + 2 * H * N * 2 * (D // 64) * 2 + 2 * H * D * 2  # + key mean / std
                    self.assertEqual(layer.nbytes(), expected)
                    self.assertEqual(layer.nbytes(), _layer_bytes(layer))
                    total += expected
                stats = cache.stats()
                self.assertEqual(stats["kv_bytes"], total)
                retained = (self.C + 1) * self.T
                self.assertEqual(stats["retained_vision_tokens_per_head"], retained)
                self.assertEqual(stats["kv_bytes_if_fp16"], self.L * 2 * H * D * 4 * (s + retained))
                self.assertLess(stats["kv_bytes"], stats["kv_bytes_if_fp16"])
                self.assertEqual((stats["kept_kv_bits"], stats["kv_quantizer"]), (bits, name))

    def test_kivi_groups_live_while_a_token_is(self):
        mode = MODES[0]
        cache = self._cache(mode)
        blocks = self._blocks(7, robust=True)
        kw = self._compress_kwargs(0.0)
        for i, (k, v) in enumerate(blocks[:-1]):
            for l in range(self.L):
                cache.update(k[l], v[l], l)
            layer = cache.layers[0]
            if layer.num_quant():
                old_rows = layer._kivi_group_rows(0, layer.num_quant())
                old_scale = layer.k_scale.clone()
            idx = cache.compress_fp16(process_kv_cache, **kw)[0]
            if i == 0:
                continue
            # Every surviving stored token keeps its group's statistics, bit for bit
            n_prev = old_rows.shape[2]
            new_rows = layer._kivi_group_rows(0, layer.num_quant())
            for h in range(self.H):
                stored = idx[h] < n_prev
                before = old_scale[old_rows[0, h, idx[h][stored]]]
                after = layer.k_scale[new_rows[0, h, :int(stored.sum())]]
                self.assertTrue(torch.equal(before, after))
            # Heads' groups are contiguous and in head order
            first = layer.k_glen.long().cumsum(0) - layer.k_glen.long()
            heads = first // layer.num_quant()
            self.assertTrue(bool((heads.diff() >= 0).all()))

    def test_kivi_stats_exclude_evicted_outlier(self):
        """An evicted token with a huge key channel does not widen the kept tokens' key group"""
        H, D, T, s = 1, 64, 4, self.sys_len
        g = torch.Generator().manual_seed(8)
        n = s + 4 * T
        k = torch.randn(1, H, n, D, generator=g)
        v = torch.randn(1, H, n, D, generator=g)
        outlier = s + 5
        k[0, 0, outlier, 0] = 1000.0
        v[0, 0, outlier] *= 1e-3  # smallest value norm: VaN evicts it
        cache = KeptKVCache(1, H, D, 4, s, use_flash=False, fp_elem_bytes=4, quantizer="kivi", kivi_group_size=64)
        cache.update(k, v, 0)
        kw = dict(self._compress_kwargs(0.0), model=_stub_model(1))
        idx = cache.compress_fp16(process_kv_cache, **kw)[0]
        self.assertNotIn(outlier - s, idx[0].tolist())
        layer = cache.layers[0]
        kept = k[:, :, s:].gather(2, idx.view(1, H, -1, 1).expand(-1, -1, -1, D))
        _, scale, zero = kivi_quantize_keys(kept, 4, kept.shape[2])  # one partial group of the kept tokens
        self.assertEqual(layer.k_glen.tolist(), [self.C * T])
        self.assertTrue(torch.equal(layer.k_scale, scale[0, 0]))
        self.assertTrue(torch.equal(layer.k_zero, zero[0, 0]))
        self.assertLess(float(layer.k_scale[0, 0]), 1.0)  # with the outlier it would be ~1000 / 15

    def test_oscar_codes(self):
        """OSCAR: per-token codes of the centered, rotated keys; the key mean from the first block's vision tokens"""
        mode = MODES[1]
        blocks = self._blocks(9)
        cache = self._cache(mode)
        k0, v0 = blocks[0]
        for l in range(self.L):
            cache.update(k0[l], v0[l], l)
        idx = cache.compress_fp16(process_kv_cache, **self._compress_kwargs(0.5))
        for l, layer in enumerate(cache.layers):
            vis_k = k0[l][:, :, self.sys_len:]
            mean = vis_k.float().mean(dim=2, keepdim=True).to(torch.float16)
            self.assertTrue(torch.equal(layer.k_mean, mean))
            sel = idx[l].view(1, self.H, -1, 1).expand(-1, -1, -1, self.D)
            kept_k = vis_k.gather(2, sel)
            kept_v = v0[l][:, :, self.sys_len:].gather(2, sel)
            rot_k, rot_v = layer._rotations(kept_k.device)
            ref_k = oscar_quantize(kept_k.float() - mean.float(), rot_k, cache.oscar_clip_k, 2)
            ref_v = oscar_quantize(kept_v, rot_v, cache.oscar_clip_v, 2)
            for a, b in zip(ref_k + ref_v, (layer.k_codes, layer.k_scale, layer.k_zero,
                                            layer.v_codes, layer.v_scale, layer.v_zero)):
                self.assertTrue(torch.equal(a, b))
            k_hat, _ = layer.dequant_range(0, layer.num_quant(), torch.float32)
            self.assertTrue(torch.allclose(k_hat, oscar_dequantize(*ref_k, rot_k, 2, torch.float32) + mean.float()))

    def test_minmax_real_matches_simulated(self):
        """Real minmax storage holds exactly what KeptKVQuantizer simulates after a compression"""
        blocks = self._blocks(10)
        kw = self._compress_kwargs(0.5)
        k0, v0 = blocks[0]
        layers = [types.SimpleNamespace(keys=k0[l].clone(), values=v0[l].clone()) for l in range(self.L)]
        past = types.SimpleNamespace(layers=layers, get_seq_length=lambda: layers[0].keys.shape[2])
        q = KeptKVQuantizer(self.L, 4)
        process_kv_cache(past, quantizer=q, **kw)
        cache = self._cache(MODES[2])
        for l in range(self.L):
            cache.update(k0[l], v0[l], l)
        cache.compress_fp16(process_kv_cache, **kw)
        for l, layer in enumerate(cache.layers):
            k, v = layer.fp16_kv()
            self.assertTrue(torch.equal(k, layers[l].keys))
            self.assertTrue(torch.equal(v, layers[l].values))

    def test_attend_matches_dequantized(self):
        """Tiled attention over the real cache = attention over its dequantized tensors (causal over the new ones)"""
        for mode in MODES:
            with self.subTest(mode=mode[0]):
                cache = self._finalized(mode)
                cache.q_chunk, cache.k_tile = 3, 7  # several query chunks and key tiles
                g = torch.Generator().manual_seed(11)
                for layer in cache.layers:
                    new_k = torch.randn(1, self.H, 5, self.D, generator=g)
                    new_v = torch.randn(1, self.H, 5, self.D, generator=g)
                    layer.append(new_k, new_v)
                    q = torch.randn(1, 2 * self.H, 5, self.D, generator=g)
                    out = layer.attend(q, self.D ** -0.5)
                    k, v = layer.fp16_kv()
                    ref_out, _ = _attention_math(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), True,
                                                 self.D ** -0.5)
                    self.assertTrue(torch.allclose(out, ref_out, atol=1e-5), (out - ref_out).abs().max())


class TestKeptKVRealEndToEnd(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = tiny_qwen25vl()
        cls.Eval = qwen_inference_ovu.OfflineVideoEval
        cls.tmp = tempfile.TemporaryDirectory(dir=TEST_TMP)
        num_layers = len(cls.model.model.language_model.layers)
        write_rotations(cls.tmp.name, num_layers, 64)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def _evaluator(self, **kw):
        kw = {"block_size": 8, "compress_frame_num": 6, "compression_method": "infinipot-v", **kw}
        if kw.get("kv_quantizer") == "oscar":
            kw.setdefault("oscar_rotation_dir", self.tmp.name)
        return self.Eval("tiny/Qwen2.5-VL-tiny", model=self.model, processor=object(), **kw)

    KIVI = {"kept_kv_bits": 4, "kv_quantizer": "kivi", "kivi_group_size": 64}
    OSCAR = {"kept_kv_bits": 2, "kv_quantizer": "oscar"}

    def _block_process(self, ev, inputs):
        """block_process without decoding; returns the cache the generation stage would get"""
        seen = []
        ev._generation_stage = lambda inputs, past, pos: seen.append(past) or "A"
        ev.block_process(inputs)
        return seen[0]

    def test_off_and_simulated_identical_to_0923788(self):
        inputs, _, _, _ = tiny_inputs(frames=30, grid_h=8, grid_w=12)
        timing = ("prefill_time", "decode_time", "compress_time_s", "compress_overhead_pct")
        for kw in ({}, {"adaptive_pooling": True}, {"kept_kv_bits": 4}, {"kept_kv_bits": 2, "adaptive_pooling": True},
                   {"fake_quant_bits": 4}):
            with self.subTest(**kw):
                ev = self._evaluator(**kw)
                past = self._block_process(ev, inputs)
                with mock.patch.object(self.Eval, "_block_wise_prefill", ref.RefFP16Prefill._block_wise_prefill), \
                        mock.patch.object(self.Eval, "block_process", ref.RefFP16Prefill.block_process):
                    ev_ref = self._evaluator(**kw)
                    past_ref = self._block_process(ev_ref, inputs)
                self.assertIs(type(past), type(past_ref))
                for l, l_ref in zip(past.layers, past_ref.layers):
                    self.assertTrue(torch.equal(l.keys, l_ref.keys))
                    self.assertTrue(torch.equal(l.values, l_ref.values))
                self.assertEqual({k: v for k, v in ev.last_stats.items() if k not in timing},
                                 {k: v for k, v in ev_ref.last_stats.items() if k not in timing})
                self.assertNotIn("kept_kv_storage", ev.experiment_config("videomme"))

    def test_same_kept_tokens_as_fp16(self):
        inputs, sys_len, T, frames = tiny_inputs(frames=30, grid_h=8, grid_w=12)  # 24 tokens per frame
        calls = []
        real = qwen_inference_ovu.process_kv_cache

        def record(**kw):
            out = real(**kw)
            calls.append(out[1])
            return out

        with mock.patch.object(qwen_inference_ovu, "process_kv_cache", record):
            ev16 = self._evaluator()
            past16 = self._block_process(ev16, inputs)
            idx16, calls[:] = list(calls), []
            for kw in (self.KIVI, self.OSCAR, {"kept_kv_bits": 4, "kept_kv_storage": "real"}):
                with self.subTest(**kw):
                    ev = self._evaluator(**kw)
                    cache = self._block_process(ev, inputs)
                    self.assertIsInstance(cache, KeptKVCache)
                    idx, calls[:] = list(calls), []
                    self.assertEqual(len(idx), len(idx16))
                    self.assertGreater(len(idx), 2)
                    # The first compression sees the FP16 run's cache (only the first block, no INT token yet):
                    # the same indices in every layer. Later ones score dequantized tokens and blocks computed
                    # over the INT cache: the same counts
                    for a, b in zip(idx[0], idx16[0]):
                        self.assertTrue(torch.equal(a, b))
                    for step, step16 in zip(idx, idx16):
                        for a, b in zip(step, step16):
                            self.assertEqual(a.shape, b.shape)
                    st, st16 = ev.last_stats, ev16.last_stats
                    self.assertEqual(st["retained_vision_tokens_per_head"], st16["retained_vision_tokens_per_head"])
                    self.assertEqual(st["retained_tokens_per_head"], past16.layers[0].keys.shape[2])
                    self.assertEqual(st["kv_bytes_if_fp16"], st16["kv_bytes"])
                    self.assertLess(st["kv_bytes"], 0.5 * st["kv_bytes_if_fp16"])
                    self.assertEqual(st["kv_bytes"], cache.nbytes())
                    self.assertEqual(st["kept_kv_bits"], kw["kept_kv_bits"])
                    self.assertEqual(st["kv_quantizer"], kw.get("kv_quantizer", "minmax"))
                    self.assertEqual(st["kept_kv_storage"], "real")
                    self.assertGreater(st["quant_tokens_per_head"], 0)
                    if kw.get("kv_quantizer") == "kivi":
                        # The last block (2 new frames x 24 tokens = 48 < 64) stays FP16 at finalize
                        self.assertEqual(st["fp16_tokens"] - sys_len, 2 * T)
                        self.assertEqual(st["kivi_fp16_leftover_tokens"], 2 * T)
                    else:
                        self.assertEqual(st["fp16_tokens"], sys_len)

    def test_decode_matches_dequantized_dynamic_cache(self):
        from transformers import DynamicCache
        inputs, sys_len, T, frames = tiny_inputs(frames=30, grid_h=8, grid_w=12)
        for kw in (self.KIVI, self.OSCAR):
            with self.subTest(**kw):
                cache = self._block_process(self._evaluator(**kw), inputs)
                dyn = DynamicCache()
                for i, layer in enumerate(cache.layers):
                    k, v = layer.fp16_kv()
                    dyn.update(k.clone(), v.clone(), i)
                ids = inputs["input_ids"][:, -6:]
                start = cache.get_seq_length()
                outs = []
                for past in (cache, dyn):
                    hidden = []
                    for step in range(3):  # the question, then two decoding steps
                        tok = ids if step == 0 else ids[:, step:step + 1]
                        n = tok.shape[1]
                        pos = past.get_seq_length() + torch.arange(n).view(1, 1, -1).expand(3, 1, -1)
                        with torch.no_grad():
                            out = self.model.model.language_model(input_ids=tok, past_key_values=past,
                                                                  position_ids=pos, use_cache=True)
                        hidden.append(out.last_hidden_state)
                    outs.append(hidden)
                self.assertEqual(cache.get_seq_length(), start + 8)
                for a, b in zip(*outs):
                    self.assertTrue(torch.allclose(a, b, atol=1e-4), (a - b).abs().max())

    def test_config_and_cli(self):
        ev = self._evaluator(**self.KIVI)
        config = ev.experiment_config("videomme")
        self.assertEqual((config["kept_kv_bits"], config["kv_quantizer"], config["kivi_group_size"],
                          config["kept_kv_storage"]), (4, "kivi", 64, "real"))
        self.assertNotIn("kivi_residual", config)
        self.assertIsNone(config["recent_fp16_frames"])
        config = self._evaluator(**self.OSCAR).experiment_config("videomme")
        self.assertEqual((config["kept_kv_bits"], config["kv_quantizer"], config["oscar_rotation_dir"]),
                         (2, "oscar", self.tmp.name))
        parser = qwen_inference_ovu.build_parser()
        args = parser.parse_args(["--dataset", "videomme", "--kv_bits", "16", "--kept_kv_bits", "4",
                                  "--kv_quantizer", "kivi", "--kivi_group_size", "64"])
        self.assertEqual((args.kept_kv_bits, args.kv_quantizer, args.kivi_group_size, args.kept_kv_storage),
                         (4, "kivi", 64, "auto"))
        args = parser.parse_args(["--dataset", "videomme", "--kept_kv_bits", "2", "--kv_quantizer", "oscar",
                                  "--oscar_rotation_dir", "d"])
        self.assertEqual((args.kept_kv_bits, args.kv_quantizer), (2, "oscar"))
        # minmax stays simulated by default
        self.assertEqual(self._evaluator(kept_kv_bits=4).kept_kv_storage, "simulated")
        self.assertEqual(self._evaluator(**self.KIVI).kept_kv_storage, "real")
        self.assertIsNone(self._evaluator().kept_kv_storage)

    def test_invalid_combinations(self):
        with self.assertRaises(NotImplementedError):  # KeptKVQuantizer simulates minmax only
            self._evaluator(kept_kv_storage="simulated", **self.KIVI)
        with self.assertRaises(ValueError):
            self._evaluator(kept_kv_storage="fake", **self.KIVI)
        with self.assertRaises(ValueError):  # both quantize the FP16 eviction path
            self._evaluator(fake_quant_bits=2, **self.OSCAR)
        with self.assertRaises(NotImplementedError):
            self._evaluator(kv_quantizer="kivi", fake_quant_bits=4)
        with self.assertRaises(ValueError):
            self._evaluator(kv_bits=4, **self.KIVI)


if __name__ == "__main__":
    unittest.main()
