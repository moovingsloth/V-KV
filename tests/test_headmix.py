"""
Tests for head-wise mixed-precision KV storage (quant_kv.HeadMixKVCache, MixedKVLayer) and the eviction score
recorder (quant_kv.EvictionRecorder)

    python -m pytest tests/test_headmix.py -v

(a) / (b) a cache whose heads are all 4-bit (all 2-bit) is the uniform KIVI (OSCAR) cache bit for bit; (c) a mixed
layer: per-head codes and attention equal the uniform caches' when the selection is the same, bytes = sum of the
groups within their shares, 2-bit heads keep more tokens; (d) bad head_bits rejected. End to end through
OfflineVideoEval: tests/test_headmix_e2e.py. CPU only; OSCAR rotations are random orthogonal matrices.
"""

import json
import os
import sys
import tempfile
import unittest

import numpy as np
import torch

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from vkv.quant_kv import (  # noqa: E402
    OSCAR_K_ROTATION, OSCAR_V_ROTATION, EvictionRecorder, HeadMixKVCache, MixedKVLayer, QuantizedKVCache,
    _attention_math, cache_vision_mask, head_bits_summary, load_head_bits, tar_share_of_past, validate_head_bits,
)
from test_quant_kv import _reference_kv  # noqa: E402

TEST_TMP = os.environ.get("TMPDIR") or os.path.join(ROOT, ".tmp")
os.makedirs(TEST_TMP, exist_ok=True)

L, H, D, SYS, T = 2, 4, 64, 3, 8
GRID = (2, 4)


def random_rotations(num_layers, head_dim, seed=0):
    g = torch.Generator().manual_seed(seed)
    q, _ = torch.linalg.qr(torch.randn(num_layers, head_dim, head_dim, generator=g, dtype=torch.float64))
    return q.float()


def write_rotation_dir(path, num_layers, head_dim):
    """--oscar_rotation_dir layout of compute_kv_rotation.py with random rotations"""
    os.makedirs(path, exist_ok=True)
    for name, seed in ((OSCAR_K_ROTATION, 0), (OSCAR_V_ROTATION, 1)):
        rot = random_rotations(num_layers, head_dim, seed)
        torch.save({"layers": {i: {"rotation": rot[i]} for i in range(num_layers)}}, os.path.join(path, name))
    return path


def _stream(n, seed, heads=H):
    g = torch.Generator().manual_seed(seed)
    k = torch.randn(1, heads, n, D, generator=g) * 2 + 0.5
    v = torch.randn(1, heads, n, D, generator=g) * torch.rand(1, heads, n, 1, generator=g)
    return k.half(), v.half()


COMMON = {"use_flash": False, "fp_elem_bytes": 2, "kivi_residual": T, "kivi_group_size": 32, "adaptive_pooling": True}


def _uniform(bits, heads=H):
    if bits == 2:
        return QuantizedKVCache(L, heads, D, 2, SYS, quantizer="oscar", oscar_rot_k=random_rotations(L, D),
                                oscar_rot_v=random_rotations(L, D, 1), **COMMON)
    return QuantizedKVCache(L, heads, D, 4, SYS, quantizer="kivi", **COMMON)


def _mixed(head_bits):
    return HeadMixKVCache(L, H, D, head_bits, SYS, oscar_rot_k=random_rotations(L, D),
                          oscar_rot_v=random_rotations(L, D, 1), **COMMON)


def _run(cache, frames_per_block=(12, 4, 4, 4, 4, 4), target_frames=8, recent=2, seed=0, recorder=False,
         compress_last=False):
    """Prefill-like loop: append blocks of frames, compress to target_frames after each but the last (and after the
    last one too with compress_last)"""
    cache.frame_grid = GRID
    rec = None
    if recorder:
        rec = EvictionRecorder(L, H, sum(frames_per_block) * T, SYS, T, GRID)
        cache.set_evict_recorder(rec)
    k, v = _stream(SYS + sum(frames_per_block) * T, seed)
    start = 0
    for i, n in enumerate(frames_per_block):
        end = (SYS if i == 0 else 0) + start + n * T
        for l in range(L):
            cache.update(k[:, :, start:end], v[:, :, start:end], l)
        start = end
        if i < len(frames_per_block) - 1 or compress_last:
            target = (SYS + target_frames * T) * cache.fp16_token_bytes
            if isinstance(cache, HeadMixKVCache):
                share = lambda r: tar_share_of_past(0.5, target_frames, r)  # noqa: E731
            else:
                share = tar_share_of_past(0.5, target_frames, cache.fp16_recent_frames(T, recent))
            cache.compress(target, T, recent, "infinipot-v", share)
            assert cache.nbytes() <= target
    return rec


def _layer_tensors(layer):
    return [layer.fp_k, layer.fp_v, layer.k_codes, layer.k_scale, layer.k_zero, layer.v_codes, layer.v_scale,
            layer.v_zero, layer.pos, layer.k_mean, layer.k_std, layer.k_groups]


def _assert_same_layer(test, a, b):
    test.assertEqual(a.fp_carry, b.fp_carry)
    test.assertEqual(a.seen, b.seen)
    for x, y in zip(_layer_tensors(a), _layer_tensors(b)):
        if x is None or y is None:
            test.assertIs(x, y)
        else:
            test.assertTrue(torch.equal(x, y))


class TestHeadBitsFile(unittest.TestCase):
    def test_formats(self):
        bits = [[4, 2, 4, 2], [2, 2, 4, 4]]
        with tempfile.TemporaryDirectory(dir=TEST_TMP) as d:
            paths = {"list.json": bits, "dict.json": {"head_bits": bits, "ratio": 0.5, "rule": "x"}}
            for name, obj in paths.items():
                with open(os.path.join(d, name), "w") as f:
                    json.dump(obj, f)
            np.save(os.path.join(d, "bits.npy"), np.array(bits, dtype=np.int8))
            for name in ("list.json", "dict.json", "bits.npy"):
                out = load_head_bits(os.path.join(d, name), 2, 4)
                self.assertEqual(out.tolist(), bits)
                self.assertEqual(out.dtype, torch.int64)
            with open(os.path.join(d, "nokey.json"), "w") as f:
                json.dump({"bits": bits}, f)
            with self.assertRaisesRegex(ValueError, "head_bits"):
                load_head_bits(os.path.join(d, "nokey.json"), 2, 4)
            with self.assertRaisesRegex(ValueError, ".json or .npy"):
                load_head_bits(os.path.join(d, "bits.txt"), 2, 4)
            # Shape is checked against the model
            with self.assertRaisesRegex(ValueError, r"shape \[2, 4\]"):
                load_head_bits(os.path.join(d, "list.json"), 28, 4)

    def test_bad_values_rejected(self):
        for bad in ([[4, 2, 4, 8], [4, 4, 4, 4]], [[4, 2, 4, 3], [4, 4, 4, 4]], [[4, 2, 4, 16], [4, 4, 4, 4]],
                    [[4.5, 2, 4, 2], [4, 4, 4, 4]], [[True, False, True, True]] * 2, [[4, 2, 4], [4, 4, 4, 4]],
                    [[4, 2, 4, 2]], [4, 2, 4, 2, 4, 2, 4, 2], [["4", "2", "4", "2"]] * 2, None):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                validate_head_bits(bad, 2, 4)
        self.assertEqual(validate_head_bits([[4.0, 2.0, 4.0, 2.0]] * 2, 2, 4).tolist(), [[4, 2, 4, 2]] * 2)

    def test_summary(self):
        bits = torch.tensor([[4, 2, 4, 2], [2, 2, 2, 4]])
        self.assertEqual(head_bits_summary(bits), {"avg_kv_bits": 2.75, "n_heads_4bit": 3, "n_heads_2bit": 5})

    def test_cache_rejects(self):
        with self.assertRaisesRegex(ValueError, "oscar_rot_k"):
            HeadMixKVCache(L, H, D, [[4, 2, 4, 4], [4] * 4], SYS)
        HeadMixKVCache(L, H, D, [[4] * 4] * 2, SYS)  # all 4-bit: no rotations needed
        with self.assertRaisesRegex(ValueError, "fixed per head"):
            HeadMixKVCache(L, H, D, [[4] * 4] * 2, SYS, quantizer="kivi")
        with self.assertRaises(ValueError):
            HeadMixKVCache(L, H, D, [[4] * 3] * 2, SYS)


class TestCacheUniformEquivalence(unittest.TestCase):
    """(a) / (b) at the cache level: a HeadMixKVCache with one bit width is that uniform cache, bit for bit"""

    def test_all4_is_kivi_and_all2_is_oscar(self):
        for bits in (4, 2):
            with self.subTest(bits=bits):
                mix, ref = _mixed([[bits] * H] * L), _uniform(bits)
                _run(mix)
                _run(ref)
                self.assertTrue(all(not isinstance(layer, MixedKVLayer) for layer in mix.layers))
                self.assertEqual(mix.nbytes(), ref.nbytes())
                for a, b in zip(mix.layers, ref.layers):
                    self.assertGreater(b.num_quant(), 0)
                    _assert_same_layer(self, a, b)
                g = torch.Generator().manual_seed(1)
                for a, b in zip(mix.layers, ref.layers):
                    k, v = _stream(3, 9)
                    a.append(k, v)
                    b.append(k, v)
                    query = torch.randn(1, 2 * H, 3, D, generator=g).half()
                    self.assertTrue(torch.equal(a.attend(query, 0.125), b.attend(query, 0.125)))
                self.assertEqual(mix.stats()["retained_vision_tokens_per_head"],
                                 ref.stats()["retained_vision_tokens_per_head"])
                self.assertEqual(mix.stats()["kv_bytes"], ref.stats()["kv_bytes"])


class TestMixedLayer(unittest.TestCase):
    """(c) a layer with KIVI INT4 and OSCAR INT2 heads"""
    BITS = ((4, 2, 4, 2), (2, 4, 4, 4))

    def test_structure_and_gqa_mapping(self):
        mix = _mixed(self.BITS)
        layer = mix.layers[0]
        self.assertIsInstance(layer, MixedKVLayer)
        self.assertEqual([(b, h.tolist()) for b, h, _ in layer.groups], [(4, [0, 2]), (2, [1, 3])])
        self.assertEqual(layer.groups[0][2].cache.quantizer, "kivi")
        self.assertEqual(layer.groups[1][2].cache.quantizer, "oscar")
        self.assertEqual([(b, h.tolist()) for b, h, _ in mix.layers[1].groups], [(4, [1, 2, 3]), (2, [0])])
        _run(mix)
        g = torch.Generator().manual_seed(2)
        k, v = _stream(5, 3)
        mix.update(k, v, 0)
        query = torch.randn(1, 2 * H, 5, D, generator=g).half()
        out = layer.attend(query, 0.125)
        self.assertEqual(out.shape, (1, 5, 2 * H, D))
        for _, heads, sub in layer.groups:
            ref_k, ref_v = _reference_kv(sub)
            for j, h in enumerate(heads.tolist()):
                for r in range(2):  # query heads 2h, 2h + 1 read KV head h
                    q = query[:, 2 * h + r:2 * h + r + 1]
                    ref, _ = _attention_math(q.transpose(1, 2), ref_k[:, j:j + 1].transpose(1, 2),
                                             ref_v[:, j:j + 1].transpose(1, 2), True, 0.125)
                    torch.testing.assert_close(out[:, :, 2 * h + r:2 * h + r + 1].float(), ref, atol=2e-3, rtol=1e-3)

    def test_same_selection_same_outputs(self):
        """No eviction (every candidate fits): every head's codes and attention equal the uniform cache's head"""
        mix, ref4, ref2 = _mixed(self.BITS), _uniform(4), _uniform(2)
        for cache in (mix, ref4, ref2):
            _run(cache, frames_per_block=(12, 4, 4), target_frames=40)
        layer = mix.layers[0]
        g = torch.Generator().manual_seed(4)
        k, v = _stream(3, 5)
        query = torch.randn(1, 2 * H, 3, D, generator=g).half()
        mix.update(k, v, 0)
        out = layer.attend(query, 0.125)
        for (bits, heads, sub), ref in zip(layer.groups, (ref4, ref2)):
            self.assertEqual(sub.num_quant(), ref.layers[0].num_quant())
            self.assertGreater(sub.num_quant(), 0)
            ref.update(k, v, 0)
            ref_out = ref.layers[0].attend(query, 0.125)
            q_idx = (heads.view(-1, 1) * 2 + torch.arange(2)).flatten()
            torch.testing.assert_close(out[:, :, q_idx], ref_out[:, :, q_idx], atol=1e-3, rtol=0)
            rl = ref.layers[0]
            self.assertTrue(torch.equal(sub.pos, rl.pos[:, heads]))
            self.assertTrue(torch.equal(sub.k_codes, rl.k_codes[:, heads]))
            self.assertTrue(torch.equal(sub.v_codes, rl.v_codes[:, heads]))

    def test_bytes_and_tokens(self):
        """Bytes = sum of the groups within each group's share; INT2 heads keep more tokens than INT4 heads"""
        mix = _mixed(self.BITS)
        _run(mix, frames_per_block=(12, 6, 6, 6, 6, 6, 6), target_frames=8, compress_last=True)
        target = (SYS + 8 * T) * mix.fp16_token_bytes // L
        for layer in mix.layers:
            self.assertEqual(layer.nbytes(), sum(sub.nbytes() for _, _, sub in layer.groups))
            self.assertLessEqual(layer.nbytes(), target)
            for (_, heads, sub), share in zip(layer.groups, layer.group_targets(target)):
                self.assertEqual(share, target * heads.numel() // H)
                self.assertLessEqual(sub.nbytes(), share)
        st = mix.stats()
        vis = torch.tensor(st["retained_vision_tokens_per_kv_head"])
        bits = torch.tensor(self.BITS)
        # Eviction happened in both formats
        self.assertLess(int(vis.max()), 50 * T)
        self.assertGreater(int(vis[bits == 2].min()), int(vis[bits == 4].max()))
        self.assertEqual(st["kv_bytes"], st["kv_bytes_4bit"] + st["kv_bytes_2bit"])
        self.assertEqual(st["kv_bytes"], mix.nbytes())
        self.assertAlmostEqual(st["retained_vision_tokens_per_head"], float(vis.double().mean()))
        self.assertAlmostEqual(st["retained_vision_tokens_per_head_2bit"], float(vis[bits == 2].double().mean()))
        self.assertEqual((st["n_heads_4bit"], st["n_heads_2bit"], st["avg_kv_bits"]), (5, 3, 3.25))

    def test_kivi_plan_checked_before_any_compress(self):
        mix = _mixed(self.BITS)
        mix.frame_grid = GRID
        k, v = _stream(SYS + 20 * T, 0)
        for l in range(L):
            mix.update(k, v, l)
        before = mix.nbytes()
        # Too small for the KIVI heads' FP16 part (system + 2 recent frames)
        with self.assertRaisesRegex(ValueError, "cannot meet its target"):
            mix.compress((SYS + 1 * T) * mix.fp16_token_bytes, T, 2, "infinipot-v", 0.25)
        self.assertEqual(mix.nbytes(), before)

    def test_unsupported(self):
        mix = _mixed(self.BITS)
        with self.assertRaises(NotImplementedError):
            mix.fill_recent_frames(0, T, 2)
        with self.assertRaises(NotImplementedError):
            mix.positions()


class TestEvictionRecorder(unittest.TestCase):
    def _check(self, cache, rec):
        dump = rec.finalize(cache)
        N = 48 * T
        for key in ("score", "van", "tar", "tar_pick", "score_step", "evict_step", "kept"):
            self.assertEqual(dump[key].shape, (L, H, N), key)
        self.assertEqual(dump["score"].dtype, np.float16)
        self.assertEqual(dump["evict_step"].dtype, np.int16)
        self.assertEqual(dump["frame"].shape, (N,))
        self.assertEqual(int(dump["frame"][-1]), 47)
        self.assertEqual(dump["row"].max(), GRID[0] - 1)
        self.assertEqual(dump["col"].max(), GRID[1] - 1)
        self.assertEqual(int(dump["global_pos"][0]), SYS)
        self.assertTrue(bool(dump["kept_matches_cache"]))
        kept = torch.from_numpy(dump["kept"])
        self.assertTrue(torch.equal(kept, cache_vision_mask(cache, N)))
        self.assertTrue(((dump["evict_step"] >= 0) == ~dump["kept"]).all())
        # Evicted tokens were ranked by the step that evicted them
        ev = dump["evict_step"] >= 0
        self.assertTrue(ev.any())
        self.assertTrue((dump["score_step"][ev] == dump["evict_step"][ev]).all())
        self.assertTrue(np.isfinite(dump["van"][ev]).all())
        # Ranking score: +inf exactly for TaR picks, else the pooled VaN
        scored = dump["score_step"] >= 0
        self.assertTrue(np.isinf(dump["score"][dump["tar_pick"]]).all())
        rest = scored & ~dump["tar_pick"]
        self.assertTrue((dump["score"][rest] == dump["van"][rest]).all())
        self.assertEqual(dump["cand_count"].shape, (6, L, H))
        self.assertTrue((dump["kept_count"] <= dump["cand_count"]).all())
        meta = json.loads(str(dump["meta"]))
        self.assertEqual((meta["num_steps"], meta["token_per_frame"], meta["n_vision"]), (6, T, N))
        return dump

    def test_uniform_and_mixed(self):
        frames = (12, 6, 6, 6, 6, 6, 6)
        for make in (lambda: _uniform(4), lambda: _uniform(2), lambda: _mixed(TestMixedLayer.BITS)):
            cache = make()
            rec = _run(cache, frames_per_block=frames, recorder=True)
            dump = self._check(cache, rec)
            # Recording does not change what is kept
            plain = make()
            _run(plain, frames_per_block=frames)
            self.assertTrue(torch.equal(cache_vision_mask(plain, 48 * T), torch.from_numpy(dump["kept"])))
            self.assertEqual(plain.nbytes(), cache.nbytes())


if __name__ == "__main__":
    unittest.main()
