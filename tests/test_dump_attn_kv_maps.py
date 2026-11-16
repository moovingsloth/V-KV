"""CPU unit tests for attention-map / KV-distribution helpers (no GPU, no model weights).

    python -m unittest tests.test_dump_attn_kv_maps -v
"""

from __future__ import annotations

import json
import os
import sys
import unittest

import torch
import torch.nn.functional as F

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import attn_kv_math as math_mod  # noqa: E402
import dump_attn_kv_maps as dump  # noqa: E402


def _full_attn(q, k, scale=None, causal=False, q_offset=0):
    hq, n_q, dim = q.shape
    k_rep = math_mod.kv_group_repeat(k, hq)
    if scale is None:
        scale = dim ** -0.5
    logits = torch.matmul(q.float(), k_rep.float().transpose(-1, -2)) * scale
    if causal:
        q_pos = torch.arange(n_q) + q_offset
        k_pos = torch.arange(k.shape[1])
        logits = logits.masked_fill(k_pos[None, None, :] > q_pos[None, :, None], float("-inf"))
    return F.softmax(logits, dim=-1)


class TestChunkedSoftmax(unittest.TestCase):
    def test_matches_full_matrix_mha(self):
        g = torch.Generator().manual_seed(0)
        q = torch.randn(4, 7, 8, generator=g)
        k = torch.randn(4, 13, 8, generator=g)
        got = math_mod.chunked_attn_weights(q, k, q_chunk=3, k_tile=5)
        ref = _full_attn(q, k)
        self.assertTrue(torch.allclose(got, ref, atol=1e-5, rtol=1e-5), (got - ref).abs().max())
        self.assertTrue(torch.allclose(got.sum(dim=-1), torch.ones(4, 7), atol=1e-5))

    def test_matches_full_matrix_gqa(self):
        g = torch.Generator().manual_seed(1)
        q = torch.randn(8, 5, 16, generator=g)   # 8 query heads
        k = torch.randn(2, 11, 16, generator=g)  # 4:1 GQA
        got = math_mod.chunked_attn_weights(q, k, q_chunk=2, k_tile=4)
        ref = _full_attn(q, k)
        self.assertEqual(got.shape, (8, 5, 11))
        self.assertTrue(torch.allclose(got, ref, atol=1e-5, rtol=1e-5), (got - ref).abs().max())

    def test_causal_mask(self):
        g = torch.Generator().manual_seed(2)
        q = torch.randn(2, 4, 6, generator=g)
        k = torch.randn(2, 9, 6, generator=g)
        got = math_mod.chunked_attn_weights(q, k, q_chunk=2, k_tile=3, causal=True, q_offset=5)
        ref = _full_attn(q, k, causal=True, q_offset=5)
        self.assertTrue(torch.allclose(got, ref, atol=1e-5, rtol=1e-5))
        # query 0 (pos 5) cannot see keys 6..8
        self.assertTrue(torch.all(got[:, 0, 6:] == 0))

    def test_single_token_and_tiny_tiles(self):
        g = torch.Generator().manual_seed(3)
        q = torch.randn(3, 1, 4, generator=g)
        k = torch.randn(1, 17, 4, generator=g)
        got = math_mod.chunked_attn_weights(q, k, q_chunk=1, k_tile=1)
        ref = _full_attn(q, k)
        self.assertTrue(torch.allclose(got, ref, atol=1e-5, rtol=1e-5))

    def test_rejects_bad_gqa(self):
        q = torch.randn(3, 2, 4)
        k = torch.randn(2, 5, 4)
        with self.assertRaises(ValueError):
            math_mod.chunked_attn_weights(q, k)


class TestBlockAverage(unittest.TestCase):
    def test_uniform_bins_mean(self):
        # Square 8x8, 2 bins: both axes use the same global positions 0..7.
        attn = torch.arange(2 * 8 * 8, dtype=torch.float32).view(2, 8, 8)
        got = math_mod.block_average_map(attn, n_bins=2)
        self.assertEqual(got.shape, (2, 2, 2))
        ref = torch.stack(
            [
                torch.stack([attn[:, 0:4, 0:4].mean(dim=(1, 2)), attn[:, 0:4, 4:8].mean(dim=(1, 2))], dim=-1),
                torch.stack([attn[:, 4:8, 0:4].mean(dim=(1, 2)), attn[:, 4:8, 4:8].mean(dim=(1, 2))], dim=-1),
            ],
            dim=1,
        )
        self.assertTrue(torch.allclose(got, ref, atol=1e-5), (got - ref).abs().max())

    def test_accumulate_matches_direct(self):
        g = torch.Generator().manual_seed(4)
        attn = torch.rand(3, 12, 12, generator=g)
        direct = math_mod.block_average_map(attn, n_bins=4, total_len=12)
        acc_s = torch.zeros(3, 4, 4, dtype=torch.float64)
        acc_c = torch.zeros(4, 4, dtype=torch.float64)
        math_mod.accumulate_block_map(acc_s, acc_c, attn[:, :5], 4, 0, 12)
        math_mod.accumulate_block_map(acc_s, acc_c, attn[:, 5:], 4, 5, 12)
        got = math_mod.finalize_block_map(acc_s, acc_c)
        self.assertTrue(torch.allclose(got, direct, atol=1e-5, rtol=1e-5), (got - direct).abs().max())


class TestKeyDownsample(unittest.TestCase):
    def test_mean_of_halves(self):
        attn = torch.arange(2 * 3 * 8, dtype=torch.float32).view(2, 3, 8)
        got = dump.block_downsample_keys(attn, 2)
        ref = torch.stack([attn[:, :, 0:4].mean(-1), attn[:, :, 4:8].mean(-1)], dim=-1)
        self.assertTrue(torch.allclose(got, ref, atol=1e-5))

    def test_pad_when_shorter_than_bins(self):
        attn = torch.ones(1, 2, 3)
        got = dump.block_downsample_keys(attn, 5)
        self.assertEqual(got.shape, (1, 2, 5))
        self.assertTrue(torch.equal(got[:, :, :3], attn))
        self.assertTrue(torch.all(got[:, :, 3:] == 0))


class TestTokenMetadata(unittest.TestCase):
    def test_frame_row_col(self):
        # system 2, vision 2 frames x 2x2, question 3
        vis = 99
        ids = [1, 2] + [vis] * 8 + [3, 4, 5]
        input_ids = torch.tensor([ids])
        meta = math_mod.token_metadata(input_ids, vis, system_size=2, grid_rows=2, grid_cols=2, rope_pos=None, cache_len=13)
        self.assertEqual(meta["type"].tolist(), [0, 0] + [1] * 8 + [2, 2, 2])
        self.assertEqual(meta["frame"].tolist(), [-1, -1, 0, 0, 0, 0, 1, 1, 1, 1, -1, -1, -1])
        self.assertEqual(meta["row"].tolist(), [-1, -1, 0, 0, 1, 1, 0, 0, 1, 1, -1, -1, -1])
        self.assertEqual(meta["col"].tolist(), [-1, -1, 0, 1, 0, 1, 0, 1, 0, 1, -1, -1, -1])

    def test_rejects_ragged_vision(self):
        ids = torch.tensor([[1, 99, 99, 99, 2]])
        with self.assertRaises(ValueError):
            math_mod.token_metadata(ids, 99, 1, 2, 2, None, 5)


class TestCompressedTokenMetadata(unittest.TestCase):
    # (system, kept vision = 46 frames x tokens/frame, question, tokens/frame, uncompressed vision)
    # from job 123124 slots 0-3 (fullkv meta.json + infinipot-v_error.txt).
    CASES = [(15, 46 * 130, 55, 130, 49920), (15, 46 * 130, 76, 130, 49920),
             (15, 46 * 312, 83, 312, 23088), (15, 46 * 120, 94, 120, 46080)]
    ERR_COUNTS = [6035, 6056, 14435, 5614]

    def test_truncated_ids_reproduce_123124_error(self):
        # Old path: token_metadata on input_ids[:cache_len] of the uncompressed prompt.
        for (sys_n, kept, n_q, tpf, vis_full), err in zip(self.CASES, self.ERR_COUNTS):
            ids = torch.tensor([[1] * sys_n + [99] * vis_full + [2] * n_q])
            cache_len = sys_n + kept + n_q
            with self.assertRaisesRegex(ValueError, f"vision token count {err} is not divisible by {tpf}"):
                math_mod.token_metadata(ids, 99, sys_n, 1, tpf, None, cache_len)

    def test_layout_types(self):
        for sys_n, kept, n_q, _tpf, _ in self.CASES:
            cache_len = sys_n + kept + n_q
            rope = torch.arange(3 * cache_len).view(3, 1, cache_len)
            meta = math_mod.compressed_token_metadata(sys_n, sys_n + kept, cache_len, rope)
            t = meta["type"]
            self.assertEqual(t.shape[0], cache_len)
            self.assertEqual(int((t == math_mod.TOKEN_SYSTEM).sum()), sys_n)
            self.assertEqual(int((t == math_mod.TOKEN_VISION).sum()), kept)
            self.assertEqual(int((t == math_mod.TOKEN_TEXT).sum()), n_q)
            self.assertTrue(torch.all(t[sys_n:sys_n + kept] == math_mod.TOKEN_VISION))
            self.assertTrue(torch.all(meta["frame"] == -1))
            self.assertEqual(tuple(meta["rope_pos"].shape), (3, cache_len))
            # masses now split by segment instead of all landing on "system"
            row = torch.full((2, cache_len), 1.0 / cache_len)
            m = math_mod.segment_mass_and_entropy(row, t)["mass_system_vision_text"]
            self.assertAlmostEqual(float(m[0, 1]), kept / cache_len, places=5)

    def test_rejects_bad_layout(self):
        with self.assertRaises(ValueError):
            math_mod.compressed_token_metadata(10, 5, 20, None)


class TestKvDistribution(unittest.TestCase):
    def test_shapes_and_absmax(self):
        x = torch.zeros(2, 10, 4)
        x[0, 3, 1] = -5.0
        x[1, 7, 2] = 2.5
        stats = math_mod.kv_distribution(x, n_samples=8, seed=0)
        self.assertEqual(tuple(stats["chan_absmax"].shape), (2, 4))
        self.assertEqual(float(stats["chan_absmax"][0, 1]), 5.0)
        self.assertEqual(float(stats["chan_absmax"][1, 2]), 2.5)
        self.assertEqual(tuple(stats["token_l2"].shape), (2, 10))
        self.assertAlmostEqual(float(stats["token_l2"][0, 3]), 5.0, places=5)
        self.assertEqual(tuple(stats["samples"].shape), (2, 8))
        self.assertEqual(tuple(stats["chan_absmean"].shape), (2, 4))
        self.assertTrue(torch.allclose(stats["quantile_levels"], torch.tensor(math_mod.QUANTILES)))


class TestSegmentMass(unittest.TestCase):
    def test_mass_and_entropy(self):
        typ = torch.tensor([0, 0, 1, 1, 1, 2], dtype=torch.int8)
        row = torch.tensor([[0.1, 0.1, 0.2, 0.2, 0.2, 0.2], [0.0, 0.0, 1.0, 0.0, 0.0, 0.0]])
        out = math_mod.segment_mass_and_entropy(row, typ)
        self.assertTrue(torch.allclose(out["mass_system_vision_text"][0], torch.tensor([0.2, 0.6, 0.2])))
        self.assertTrue(torch.allclose(out["mass_system_vision_text"][1], torch.tensor([0.0, 1.0, 0.0])))
        # one-hot row has entropy 0
        self.assertAlmostEqual(float(out["entropy"][1]), 0.0, places=5)
        self.assertGreater(float(out["entropy"][0]), 0.0)


class TestManifest(unittest.TestCase):
    def test_slot0_is_ego82(self):
        path = os.path.join(ROOT, "scripts", "attn_kv_maps_videos.json")
        videos = dump.load_manifest(path)
        self.assertEqual(len(videos), 4)
        self.assertEqual(videos[0]["dataset"], "mlvu")
        self.assertEqual(videos[0]["video_rel"], "3_ego/ego_82.mp4")
        self.assertEqual(videos[1]["dataset"], "mlvu")
        self.assertEqual(videos[2]["dataset"], "videomme")
        self.assertEqual(videos[3]["dataset"], "videomme")
        self.assertEqual({videos[2]["duration"], videos[3]["duration"]}, {"short", "long"})

    def test_rejects_wrong_slot0(self):
        bad = {
            "videos": [
                {"slot": 0, "dataset": "mlvu", "video_rel": "2_needle/needle_11.mp4"},
                {"slot": 1, "dataset": "mlvu", "video_rel": "3_ego/ego_82.mp4"},
                {"slot": 2, "dataset": "videomme", "duration": "short", "index_in_duration": 0},
                {"slot": 3, "dataset": "videomme", "duration": "long", "index_in_duration": 0},
            ]
        }
        import tempfile
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
            json.dump(bad, f)
            path = f.name
        try:
            with self.assertRaises(ValueError):
                dump.load_manifest(path)
        finally:
            os.remove(path)

    def test_basename_match(self):
        self.assertTrue(dump._video_basename_match("/data/dlehddnjs245/datasets/InfiniPot-V/MLVU/video/3_ego/ego_82.mp4", "3_ego/ego_82.mp4"))
        self.assertFalse(dump._video_basename_match("/data/.../3_ego/ego_21.mp4", "3_ego/ego_82.mp4"))


class TestSegmentBounds(unittest.TestCase):
    def test_bounds(self):
        b = math_mod.segment_bounds(3, 10, 4)
        self.assertEqual(b, {
            "system_start": 0, "system_end": 3,
            "vision_start": 3, "vision_end": 13,
            "question_start": 13, "question_end": 17,
        })


if __name__ == "__main__":
    unittest.main()
