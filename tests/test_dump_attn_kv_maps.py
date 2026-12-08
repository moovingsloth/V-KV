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
sys.path.insert(0, os.path.join(ROOT, "scripts", "analysis"))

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
        path = os.path.join(ROOT, "scripts", "analysis", "attn_kv_maps_videos.json")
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


def _hf_repeat_kv(x, n_rep):
    """transformers repeat_kv on [Hkv, L, D] (query head h -> KV head h // n_rep)."""
    hkv, length, dim = x.shape
    return x[:, None].expand(hkv, n_rep, length, dim).reshape(hkv * n_rep, length, dim)


class TestQtfig2Positions(unittest.TestCase):
    def test_rows_and_kinds(self):
        # system 3, 4 frame groups of 2x3 tokens, question 2 -> N = 3 + 24 + 2 = 29
        sel = math_mod.qtfig2_query_positions(3, 4, 2, 3, 2, [(10, 12)])
        centre = (2 // 2) * 3 + 3 // 2  # row 1, col 1 -> offset 4
        frame_rows = [3 + g * 6 + centre for g in range(4)]  # 7, 13, 19, 25
        expected = sorted(set([0, 1, 2] + frame_rows + [27, 28] + [10, 11, 12]))
        self.assertEqual(sel["query_pos"].tolist(), expected)
        self.assertEqual(int(sel["total_len"]), 29)
        kinds = dict(zip(sel["query_pos"].tolist(), sel["query_kind"].tolist()))
        self.assertEqual(kinds[0], math_mod.QT_KIND_SYSTEM)
        self.assertEqual(kinds[7], math_mod.QT_KIND_FRAME_CENTER)
        self.assertEqual(kinds[28], math_mod.QT_KIND_QUESTION)
        self.assertEqual(kinds[11], math_mod.QT_KIND_EXTRA)
        frames = dict(zip(sel["query_pos"].tolist(), sel["query_frame"].tolist()))
        self.assertEqual(frames[0], -1)
        self.assertEqual(frames[13], 1)
        self.assertEqual(frames[11], 1)
        self.assertEqual(frames[27], -1)

    def test_overlap_is_ored_and_unique(self):
        sel = math_mod.qtfig2_query_positions(3, 4, 2, 3, 2, [(6, 8)])  # 7 is a frame centre
        pos = sel["query_pos"].tolist()
        self.assertEqual(len(pos), len(set(pos)))
        kinds = dict(zip(pos, sel["query_kind"].tolist()))
        self.assertEqual(kinds[7], math_mod.QT_KIND_FRAME_CENTER | math_mod.QT_KIND_EXTRA)

    def test_extra_out_of_range(self):
        with self.assertRaises(ValueError):
            math_mod.qtfig2_query_positions(3, 4, 2, 3, 2, [(20, 29)])

    def test_parse_ranges(self):
        self.assertEqual(math_mod.parse_index_ranges("5274-5860, 7"), [(5274, 5860), (7, 7)])
        self.assertEqual(math_mod.parse_index_ranges(""), [])
        with self.assertRaises(ValueError):
            math_mod.parse_index_ranges("9-3")


class TestSelectedRows(unittest.TestCase):
    def test_matches_full_causal_gqa(self):
        g = torch.Generator().manual_seed(5)
        q_all = torch.randn(8, 17, 16, generator=g)  # 8 query heads, 17 positions
        k = torch.randn(2, 17, 16, generator=g)      # 2 KV heads (4:1)
        ref = _full_attn(q_all, k, causal=True, q_offset=0)  # [Hq, 17, 17]
        pos = torch.tensor([0, 3, 4, 11, 16])
        got = math_mod.selected_attn_rows(q_all[:, pos], k, pos, row_chunk=2, k_tile=5)
        self.assertEqual(got.shape, (5, 8, 17))
        self.assertTrue(torch.allclose(got, ref[:, pos].transpose(0, 1), atol=1e-5, rtol=1e-5))
        self.assertTrue(torch.all(got[0, :, 1:] == 0))  # causal zeros after the query
        self.assertTrue(torch.allclose(got.sum(-1), torch.ones(5, 8), atol=1e-5))

    def test_gqa_matches_hf_repeat_kv(self):
        g = torch.Generator().manual_seed(6)
        prob = torch.softmax(torch.randn(3, 8, 9, generator=g), dim=-1)
        v = torch.randn(2, 9, 4, generator=g)
        got = math_mod.attn_output_from_probs(prob, v)
        ref = torch.einsum("rhl,hld->rhd", prob, _hf_repeat_kv(v, 4))
        self.assertTrue(torch.allclose(got, ref, atol=1e-6))
        # head 5 must use KV head 1 (5 // 4), not KV head 5 % 2
        self.assertTrue(torch.allclose(got[:, 5], prob[:, 5] @ v[1], atol=1e-6))


class TestQtfig2Qwen2Shapes(unittest.TestCase):
    def test_28_to_4_heads_d128(self):
        g = torch.Generator().manual_seed(8)
        q_all = torch.randn(28, 40, 128, generator=g)
        k = torch.randn(4, 40, 128, generator=g)
        v = torch.randn(4, 40, 128, generator=g)
        ref = _full_attn(q_all, k, causal=True)  # repeat_interleave reference
        pos = torch.tensor([0, 9, 21, 39])
        got = math_mod.selected_attn_rows(q_all[:, pos].to(torch.bfloat16), k.to(torch.bfloat16), pos,
                                          row_chunk=3, k_tile=16)
        ref_bf = _full_attn(q_all.to(torch.bfloat16).float(), k.to(torch.bfloat16).float(), causal=True)
        self.assertTrue(torch.allclose(got, ref_bf[:, pos].transpose(0, 1), atol=1e-4))
        out = math_mod.attn_output_from_probs(got, v)
        want = torch.einsum("rhl,hld->rhd", got, _hf_repeat_kv(v, 7))
        self.assertTrue(torch.allclose(out, want, atol=1e-4))

    def test_check_rows_cover_every_kind(self):
        sel = math_mod.qtfig2_query_positions(3, 4, 2, 3, 2, [(10, 12)])
        idx = math_mod.qtfig2_check_rows(sel["query_kind"])
        kinds = sel["query_kind"][idx]
        for bit in (1, 2, 4, 8):
            self.assertTrue(bool(((kinds & bit) > 0).any()), bit)
        self.assertIn(int(sel["query_pos"].numel()) - 1, idx)


class TestQtfig2Hook(unittest.TestCase):
    def _hooks(self, n_layers=3):
        from types import SimpleNamespace
        mods = [SimpleNamespace(name=f"attn{i}") for i in range(n_layers)]
        layers = [SimpleNamespace(self_attn=m) for m in mods]
        model = SimpleNamespace(model=SimpleNamespace(language_model=SimpleNamespace(layers=layers)))
        return dump.AttentionHooks(model, collect_attn2d=False), mods

    def test_chunked_prefill_and_question(self):
        g = torch.Generator().manual_seed(7)
        hq, hkv, dim, n = 4, 2, 8, 20
        q = torch.randn(hq, n, dim, generator=g)
        k = torch.randn(hkv, n, dim, generator=g)
        v = torch.randn(hkv, n, dim, generator=g)
        prob_ref = _full_attn(q, k, causal=True)                       # [Hq, N, N]
        out_ref = torch.matmul(prob_ref, _hf_repeat_kv(v, hq // hkv))  # [Hq, N, D]
        hooks, mods = self._hooks()
        pos = torch.tensor([0, 2, 6, 7, 12, 18, 19])
        hooks.setup_qtfig2([1], pos, n, hq, dim, row_chunk=2, k_tile=3)
        for mode, (s, e) in (("prefill", (0, 7)), ("prefill", (7, 15)), ("text", (15, 20))):
            hooks.mode = mode
            out = (out_ref[:, s:e].transpose(0, 1).unsqueeze(0), None)  # [1, S, Hq, D]
            for li, m in enumerate(mods):
                hooks.record_qtfig2(m, q[None, :, s:e], k[None, :, :e], out, None)
        hooks.mode = None
        qt = hooks.qt
        self.assertTrue(bool(qt["filled"][1].all()) and bool(qt["rows_done"][1].all()))
        self.assertEqual(set(qt["out"]), {1})
        self.assertTrue(torch.allclose(qt["out"][1].float(), out_ref.transpose(0, 1), atol=2e-3))
        want = prob_ref[:, pos].transpose(0, 1)
        self.assertTrue(torch.allclose(qt["prob"][1].float(), want, atol=1e-3))
        recon = math_mod.attn_output_from_probs(qt["prob"][1], v)
        self.assertTrue(torch.allclose(recon, out_ref[:, pos].transpose(0, 1), atol=5e-3))

    def test_rejects_unsorted_rows(self):
        hooks, _ = self._hooks()
        with self.assertRaises(ValueError):
            hooks.setup_qtfig2([1], torch.tensor([3, 1]), 10, 4, 8)
        with self.assertRaises(ValueError):
            hooks.setup_qtfig2([5], torch.tensor([1, 3]), 10, 4, 8)


def _fake_hooks(n_layers=3):
    from types import SimpleNamespace
    mods = [SimpleNamespace(name=f"attn{i}") for i in range(n_layers)]
    layers = [SimpleNamespace(self_attn=m) for m in mods]
    model = SimpleNamespace(model=SimpleNamespace(language_model=SimpleNamespace(layers=layers)))
    return dump.AttentionHooks(model, collect_attn2d=False), mods, model


def _qkv(n_layers, hq, hkv, n, dim, seed):
    g = torch.Generator().manual_seed(seed)
    q = torch.randn(n_layers, hq, n, dim, generator=g)
    k = torch.randn(n_layers, hkv, n, dim, generator=g)
    v = torch.randn(n_layers, hkv, n, dim, generator=g)
    prob = torch.stack([_full_attn(q[i], k[i], causal=True) for i in range(n_layers)])          # [L, Hq, N, N]
    out = torch.stack([torch.matmul(prob[i], _hf_repeat_kv(v[i], hq // hkv)) for i in range(n_layers)])  # [L, Hq, N, D]
    return q, k, v, prob, out


class TestQtVdimMath(unittest.TestCase):
    def test_output_is_prob_times_v(self):
        # (3) o_i = sum_j a_ij v_j, rebuilt from fake (1) probs and (2) V of one head
        g = torch.Generator().manual_seed(11)
        prob = torch.softmax(torch.randn(76, 300, generator=g), dim=-1)
        v = torch.randn(300, 128, generator=g)
        o = torch.einsum("ij,jd->id", prob.double(), v.double()).float()
        got = math_mod.head_attn_output(prob, v)
        self.assertEqual(got.shape, (76, 128))
        self.assertTrue(torch.allclose(got, o, atol=1e-5))
        stats = math_mod.check_head_output(prob.half(), v.half(), o.half(), rel_tol=0.01)
        self.assertLess(stats["rel_l2_err"], 0.01)

    def test_check_rejects_wrong_output(self):
        g = torch.Generator().manual_seed(12)
        prob = torch.softmax(torch.randn(5, 40, generator=g), dim=-1)
        v = torch.randn(40, 8, generator=g)
        o = prob @ v
        with self.assertRaises(AssertionError):
            math_mod.check_head_output(prob, v, o + 0.5 * o.norm() / o.numel() ** 0.5)
        with self.assertRaises(AssertionError):  # rows that do not sum to 1
            math_mod.check_head_output(prob * 0.9, v, (prob * 0.9) @ v)
        with self.assertRaises(ValueError):
            math_mod.head_attn_output(prob, v[:-1])

    def test_raw_bytes_needle11(self):
        b = math_mod.qt_vdim_raw_bytes(28, 28, 76, 50011, 128, 28)
        self.assertEqual(b["prob"], 28 * 28 * 76 * 50011 * 2)  # ~5.96 GB with every head
        self.assertEqual(b["v"], 28 * 50011 * 128 * 2)
        self.assertEqual(b["attn_out_head"], 28 * 76 * 128 * 2)
        self.assertEqual(math_mod.qt_vdim_raw_bytes(28, 1, 76, 50011, 128, 28)["prob"], 28 * 76 * 50011 * 2)


class TestQtVdimHook(unittest.TestCase):
    def test_question_rows_every_layer(self):
        n_layers, hq, hkv, dim, n, n_q = 3, 28, 4, 8, 30, 6
        q, k, v, prob, out = _qkv(n_layers, hq, hkv, n, dim, seed=13)
        hooks, mods, _ = _fake_hooks(n_layers)
        q_start = n - n_q
        pos = torch.arange(q_start, n)
        hooks.setup_qt_vdim(pos, n, hq, dim, list(range(hq)), row_chunk=4, k_tile=7)
        for mode, (s, e) in (("prefill", (0, 11)), ("prefill", (11, q_start)), ("text", (q_start, n))):
            hooks.mode = mode
            for li, m in enumerate(mods):
                o = (out[li][:, s:e].transpose(0, 1).unsqueeze(0), None)  # [1, S, Hq, D]
                hooks.record_qt_vdim(m, q[li][None, :, s:e], k[li][None, :, :e], o, None)
        hooks.mode = None
        qv = hooks.qv
        head, kv_head = 14, 14 // (hq // hkv)
        self.assertEqual(kv_head, 2)
        for li in range(n_layers):
            self.assertTrue(bool(qv["rows_done"][li].all()))
            self.assertTrue(torch.allclose(qv["prob"][li].float(), prob[li][:, pos].transpose(0, 1), atol=1e-3))
            self.assertTrue(torch.allclose(qv["out"][li].float(), out[li][:, pos].transpose(0, 1), atol=2e-3))
            # (3) == (1) @ (2) on the saved fp16 arrays
            stats = math_mod.check_head_output(qv["prob"][li][:, head], v[li][kv_head].half(), qv["out"][li][:, head],
                                               rel_tol=0.01)
            self.assertLess(stats["rel_l2_err"], 0.01)

    def test_subset_heads(self):
        n_layers, hq, hkv, dim, n = 2, 28, 4, 8, 20
        q, k, _v, prob, out = _qkv(n_layers, hq, hkv, n, dim, seed=14)
        hooks, mods, _ = _fake_hooks(n_layers)
        pos = torch.arange(15, n)
        hooks.setup_qt_vdim(pos, n, hq, dim, [14], row_chunk=2)
        hooks.mode = "text"
        for li, m in enumerate(mods):
            hooks.record_qt_vdim(m, q[li][None, :, 15:], k[li][None], (out[li][:, 15:].transpose(0, 1)[None], None), None)
        self.assertEqual(tuple(hooks.qv["prob"][0].shape), (5, 1, n))
        self.assertTrue(torch.allclose(hooks.qv["prob"][1][:, 0].float(), prob[1][14, 15:], atol=1e-3))

    def test_rejects_bad_setup(self):
        hooks, _, _ = _fake_hooks()
        with self.assertRaises(ValueError):
            hooks.setup_qt_vdim(torch.tensor([3, 1]), 10, 4, 8, [0])
        with self.assertRaises(ValueError):
            hooks.setup_qt_vdim(torch.tensor([1, 3]), 10, 4, 8, [4])


class TestQtVdimEndToEnd(unittest.TestCase):
    """analyze_qt_vdim with a fake model/cache: prefill chunks + question forward, checks, files, meta."""

    def _run(self, out_dir, corrupt_layer=None, prob_heads=None):
        from types import SimpleNamespace
        n_layers, hq, hkv, dim = 2, 28, 4, 8
        vid, frames, rows, cols = 99, 2, 2, 3
        ids = [1, 2, 3, 98] + [vid] * (frames * rows * cols) + [97, 4, 5, 6, 7, 8]
        input_ids = torch.tensor([ids])
        n = len(ids)
        q_start = 4 + frames * rows * cols
        q, k, v, prob, out = _qkv(n_layers, hq, hkv, n, dim, seed=15)
        if corrupt_layer is not None:
            out[corrupt_layer, 14] += 1.0
        hooks, mods, model = _fake_hooks(n_layers)
        model.config = SimpleNamespace(video_token_id=vid, text_config=SimpleNamespace(
            num_attention_heads=hq, num_key_value_heads=hkv, hidden_size=hq * dim))

        class Cache:
            def __init__(self):
                self.len = 0
                self.layers = [SimpleNamespace(values=v[i][None]) for i in range(n_layers)]

            def get_seq_length(self):
                return self.len

        def run_rows(cache, s, e):
            for li, m in enumerate(mods):
                o = (out[li][:, s:e].transpose(0, 1).unsqueeze(0), None)
                hooks.record_qt_vdim(m, q[li][None, :, s:e], k[li][None, :, :e], o, None)
            cache.len = e

        def prefill(inputs, input_ids_, cache, system_size, *rest):
            cache = Cache()  # stands in for the DynamicCache the real prefill fills
            for s, e in ((0, 7), (7, q_start)):
                run_rows(cache, s, e)
            return cache, torch.zeros(3, 1, q_start, dtype=torch.long)

        class Model:
            config = model.config

            def __call__(self, post, past_key_values=None, position_ids=None):
                run_rows(past_key_values, q_start, n)

        ev = SimpleNamespace(model=Model(), _block_wise_prefill=prefill)
        inputs = {"input_ids": input_ids, "video_grid_thw": torch.tensor([[frames, rows * 2, cols * 2]])}
        meta = dump.analyze_qt_vdim(ev, hooks, inputs, {"video": "fake.mp4", "dataset": "mlvu"}, out_dir,
                                    head=14, prob_heads=prob_heads, row_chunk=3, k_tile=5, formatted_question="Q?")
        return meta, prob, v, out, q_start, n

    def test_files_meta_and_reload(self):
        import tempfile

        import numpy as np
        with tempfile.TemporaryDirectory() as d:
            meta, _prob, v, _out, q_start, n = self._run(d)
            self.assertEqual(meta["question_start"], q_start)
            self.assertEqual(meta["question_tokens"], n - q_start)
            self.assertEqual((meta["head"], meta["kv_head"]), (14, 2))
            self.assertTrue(meta["prob_heads_all"])
            self.assertIn("commit", meta["repo"])
            with open(os.path.join(d, "meta.json")) as f:
                self.assertEqual(json.load(f)["arrays"]["qt_vdim.npz:v"]["shape"], [2, n, 8])
            self.assertEqual(sorted(os.listdir(d)), sorted(dump.qt_vdim_file_names(2) + ["meta.json"]))
            # close every npz: an open handle leaves .nfs files that block cleanup on NFS (seraph /data)
            with np.load(os.path.join(d, "qt_vdim.npz")) as zf:
                z = {key: zf[key] for key in zf.files}
            self.assertEqual(z["v"].shape, (2, n, 8))
            self.assertEqual(z["v"].dtype, np.float16)
            self.assertEqual(z["attn_out"].shape, (2, n - q_start, 8))
            for li in range(2):
                with np.load(os.path.join(d, f"qt_prob_L{li:02d}.npz")) as pf:
                    p = pf["prob"]
                self.assertEqual(p.shape, (n - q_start, 28, n))
                self.assertEqual(p.dtype, np.float16)
                # (3) rebuilt from the saved (1) and (2)
                recon = p[:, 14].astype(np.float32) @ z["v"][li].astype(np.float32)
                self.assertTrue(np.allclose(recon, z["attn_out"][li].astype(np.float32), atol=5e-3))
                self.assertTrue(np.allclose(z["v"][li], v[li][2].numpy(), atol=2e-3))

    def test_head14_only(self):
        import tempfile

        import numpy as np
        with tempfile.TemporaryDirectory() as d:
            meta, *_ = self._run(d, prob_heads=[14])
            self.assertFalse(meta["prob_heads_all"])
            with np.load(os.path.join(d, "qt_prob_L00.npz")) as pf:
                self.assertEqual(pf["prob"].shape[1], 1)

    def test_mismatch_writes_nothing(self):
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(AssertionError):
                self._run(d, corrupt_layer=1)
            self.assertEqual(os.listdir(d), [])


if __name__ == "__main__":
    unittest.main()
