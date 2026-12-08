"""CPU unit tests for the video-to-video attention dump (no GPU, no model weights).

    python -m unittest tests.test_v2v_attn -v
"""

from __future__ import annotations

import os
import sys
import unittest
from types import SimpleNamespace

import torch
import torch.nn.functional as F

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts", "analysis"))

import dump_attn_kv_maps as dump  # noqa: E402
import v2v_math as vm  # noqa: E402

S, NF, T, POST = 3, 4, 5, 4          # system tokens, frames, tokens per frame, question part
HQ, HKV, D, L = 4, 2, 8, 2
VS, VE = S, S + NF * T
N = VE + POST


def _rep(x, hq):
    return x.repeat_interleave(hq // x.shape[0], dim=0)


def _data(seed=0):
    g = torch.Generator().manual_seed(seed)
    q = torch.randn(L, HQ, N, D, generator=g)
    k = torch.randn(L, HKV, N, D, generator=g) * 1.5
    v = torch.randn(L, HKV, N, D, generator=g)
    k[:, :, 0] *= 4  # an attention-sink-like first token
    prob, out = [], []
    for i in range(L):
        logits = torch.matmul(q[i].double(), _rep(k[i], HQ).double().transpose(-1, -2)) * D ** -0.5
        causal = torch.arange(N)[None, :] > torch.arange(N)[:, None]
        p = F.softmax(logits.masked_fill(causal[None], float("-inf")), dim=-1)
        prob.append(p)
        out.append(torch.matmul(p, _rep(v[i], HQ).double()))  # [Hq, N, D]
    return q, k, v, torch.stack(prob), torch.stack(out)


def _reference(prob, v):
    """Brute-force frame / system / key statistics from the full [L, Hq, N, N] matrix."""
    pv = prob[:, :, VS:VE] * _rep_layers(v.norm(dim=-1))[:, :, None, :]  # rows = video queries
    pv = pv / pv.sum(-1, keepdim=True)
    res = {}
    for name, m in (("p", prob[:, :, VS:VE]), ("pv", pv)):
        rows = m  # [L, Hq, R, N]
        frames = rows[..., VS:VE].reshape(L, HQ, NF * T, NF, T).sum(-1)       # [L, Hq, R, F]
        res[f"{name}_frame"] = frames.reshape(L, HQ, NF, T, NF).mean(3)      # mean over query tokens of frame
        res[f"{name}_system"] = rows[..., :S].sum(-1).reshape(L, HQ, NF, T).mean(-1)
        res[f"{name}_first"] = rows[..., 0].reshape(L, HQ, NF, T).mean(-1)
        res[f"{name}_other"] = rows[..., VE:].sum(-1).reshape(L, HQ, NF, T).mean(-1)
    res["key_mean_prob"] = prob[:, :, VS:VE].sum(2) / (VE - VS)
    return res


def _rep_layers(vn):  # [L, Hkv, N] -> [L, Hq, N]
    return vn.repeat_interleave(HQ // HKV, dim=1)


def _hooks():
    mods = [SimpleNamespace(name=f"attn{i}") for i in range(L)]
    layers = [SimpleNamespace(self_attn=m) for m in mods]
    model = SimpleNamespace(model=SimpleNamespace(language_model=SimpleNamespace(layers=layers)))
    return dump.AttentionHooks(model, collect_attn2d=False), mods


def _run(q, k, v, out, row_chunk=3, layers=(0, 1), forwards=((0, VS + 2 * T), (VS + 2 * T, VE)), bad=False):
    hooks, mods = _hooks()
    acc = vm.V2VAccumulator(list(layers), HQ, HKV, N, system_size=S, video_start=VS, frames=NF,
                            tokens_per_frame=T, row_chunk=row_chunk)
    hooks.v2v = acc
    for mode, (s, e) in [("prefill", f) for f in forwards] + [("text", (VE, N))]:
        hooks.mode = mode
        for li, m in enumerate(mods):
            o = out[li][:, s:e].transpose(0, 1).unsqueeze(0).float()  # [1, S, Hq, D]
            if bad:
                o = o + 1.0
            hooks.record_v2v(m, q[li][None, :, s:e], k[li][None, :, :e], v[li][None, :, :e], (o, None), None)
    hooks.mode = None
    return acc


class TestV2VAccumulator(unittest.TestCase):
    def test_matches_brute_force(self):
        q, k, v, prob, out = _data(1)
        ref = _reference(prob, v)
        for chunk in (1, 3, 7, 100):
            res = _run(q, k, v, out, row_chunk=chunk).finalize()
            for name, want in ref.items():
                self.assertTrue(torch.allclose(res[name].double(), want, atol=1e-5), (chunk, name))
        # rows: frames + system + other = 1, and causal (no mass on later frames)
        tot = res["p_frame"].sum(-1) + res["p_system"] + res["p_other"]
        self.assertTrue(torch.allclose(tot, torch.ones_like(tot), atol=1e-5))
        self.assertTrue(bool((torch.triu(res["p_frame"], diagonal=1) == 0).all()))
        self.assertTrue(float(res["p_other"].abs().max()) < 1e-7)

    def test_per_frame_forwards_and_layer_subset(self):
        q, k, v, prob, out = _data(2)
        ref = _reference(prob, v)
        fw = [(0, VS + T)] + [(VS + f * T, VS + (f + 1) * T) for f in range(1, NF)]
        res = _run(q, k, v, out, layers=(1,), forwards=fw).finalize()
        self.assertEqual(res["p_frame"].shape, (1, HQ, NF, NF))
        self.assertTrue(torch.allclose(res["pv_frame"][0].double(), ref["pv_frame"][1], atol=1e-5))
        self.assertTrue(torch.allclose(res["key_mean_prob"][0].double(), ref["key_mean_prob"][1], atol=1e-6))

    def test_wrong_output_raises(self):
        q, k, v, prob, out = _data(3)
        with self.assertRaises(AssertionError):
            _run(q, k, v, out, bad=True)

    def test_missing_rows_raise(self):
        q, k, v, prob, out = _data(4)
        acc = _run(q, k, v, out, forwards=((0, VS + 2 * T),))
        with self.assertRaises(RuntimeError):
            acc.finalize()

    def test_chunk_probs_masks_future(self):
        q, k, v, prob, out = _data(5)
        pos = torch.arange(VS + 3, VS + 9)
        p = vm.chunk_probs(q[0][:, pos], k[0][:, :VS + 10], pos, scale=D ** -0.5)
        self.assertTrue(torch.allclose(p.double(), prob[0][:, pos, :VS + 10], atol=1e-6))


class TestHelpers(unittest.TestCase):
    def test_parse_layers(self):
        self.assertEqual(vm.parse_layers("all", 28), list(range(28)))
        self.assertEqual(vm.parse_layers("0-13", 28), list(range(14)))
        self.assertEqual(vm.parse_layers("14-27", 28), list(range(14, 28)))
        self.assertEqual(vm.parse_layers("5,3", 28), [3, 5])
        self.assertEqual(vm.layer_tag(list(range(28))), "L00-27")
        self.assertEqual(vm.layer_tag([3, 5]), "L03_05")
        for bad in ("27-30", "5-3", ""):
            with self.assertRaises(ValueError):
                vm.parse_layers(bad if bad else ",", 28)

    def test_key_visible(self):
        vis = vm.key_visible_queries(N, VS, VE)
        self.assertEqual(int(vis[0]), VE - VS)
        self.assertEqual(int(vis[VS]), VE - VS)
        self.assertEqual(int(vis[VE - 1]), 1)
        self.assertEqual(int(vis[VE]), 0)

    def test_frame_summaries(self):
        m = torch.tensor([[1.0, 0, 0], [0.25, 0.75, 0], [0.1, 0.3, 0.6]])
        s = vm.frame_summaries(m)
        self.assertAlmostEqual(float(s["diag"]), (1 + 0.75 + 0.6) / 3, places=6)
        self.assertAlmostEqual(float(s["prev"]), (0.25 + 0.3) / 2, places=6)
        self.assertAlmostEqual(float(s["near2"]), 0.3 + 0.1, places=6)
        self.assertAlmostEqual(float(s["video"]), 1.0, places=6)

    def test_video_layout(self):
        import dump_v2v_attn as d
        vid = 99
        ids = torch.tensor([[1, 2, 3] + [vid] * (NF * T) + [7, 8, 9, 10]])
        grid = torch.tensor([[NF, 2, 10]])  # merge 2 -> 1 x 5 = T tokens per frame
        lay = d.video_layout(ids, grid, vid)
        self.assertEqual((lay["system_size"], lay["video_start"], lay["video_end"], lay["total_len"]),
                         (S, VS, VE, N))
        self.assertEqual((lay["frames"], lay["tokens_per_frame"], lay["post_tokens"]), (NF, T, POST))
        with self.assertRaises(RuntimeError):
            d.video_layout(torch.tensor([[1, vid, 2, vid]]), torch.tensor([[2, 2, 2]]), vid)


class TestRunV2VEndToEnd(unittest.TestCase):
    """run_v2v with a fake model/cache: two prefill forwards + question forward, files, meta, reload."""

    def _run(self, out_dir, layers="all", corrupt=False):
        import dump_v2v_attn as d
        vid = 99
        ids = [1, 2, vid - 1] + [vid] * (NF * T) + [97, 4, 5, 6]
        input_ids = torch.tensor([ids])
        q, k, v, prob, out = _data(9)
        if corrupt:
            out = out.clone()
            out[1, 3] += 1.0
        hooks, mods = _hooks()
        cfg = SimpleNamespace(video_token_id=vid, text_config=SimpleNamespace(
            num_attention_heads=HQ, num_key_value_heads=HKV, hidden_size=HQ * D))

        class Cache:
            def __init__(self):
                self.len = 0
                self.layers = [SimpleNamespace(values=v[i][None]) for i in range(L)]

            def get_seq_length(self):
                return self.len

        def run_rows(cache, s, e):
            for li, m in enumerate(mods):
                o = (out[li][:, s:e].transpose(0, 1).unsqueeze(0).float(), None)
                hooks.record_v2v(m, q[li][None, :, s:e], k[li][None, :, :e], v[li][None, :, :e], o, None)
            cache.len = e

        def prefill(inputs, input_ids_, cache, system_size, *rest):
            cache = Cache()
            for s, e in ((0, VS + 2 * T), (VS + 2 * T, VE)):
                run_rows(cache, s, e)
            return cache, torch.zeros(3, 1, VE, dtype=torch.long)

        class Model:
            config = cfg

            def __call__(self, post, past_key_values=None, position_ids=None):
                run_rows(past_key_values, VE, N)

        ev = SimpleNamespace(model=Model(), _block_wise_prefill=prefill)
        inputs = {"input_ids": input_ids, "video_grid_thw": torch.tensor([[NF, 2, 2 * T]])}
        meta = d.run_v2v(ev, hooks, inputs, {"video": "fake.mp4", "dataset": "mlvu"}, out_dir, layers_spec=layers,
                         row_chunk=4, rel_tol=0.05, formatted_question="Q?", slot=1)
        return meta, prob, v

    def test_files_meta_and_reload(self):
        import json
        import tempfile

        import numpy as np
        with tempfile.TemporaryDirectory() as dd:
            meta, prob, v = self._run(dd)
            self.assertEqual(sorted(os.listdir(dd)), ["v2v_L00-01.npz", "v2v_meta_L00-01.json"])
            self.assertEqual((meta["frames"], meta["tokens_per_frame"]), (NF, T))
            self.assertEqual(meta["token_ranges"]["video"], [VS, VE])
            self.assertEqual(meta["cache_len"], N)
            with open(os.path.join(dd, "v2v_meta_L00-01.json")) as f:
                self.assertEqual(json.load(f)["arrays"]["frame_prob"]["shape"], [L, HQ, NF, NF])
            with np.load(os.path.join(dd, "v2v_L00-01.npz")) as zf:
                z = {key: zf[key] for key in zf.files}
            ref = _reference(prob, v)
            self.assertEqual(z["frame_prob"].dtype, np.float16)
            self.assertTrue(np.allclose(z["frame_prob"], ref["p_frame"].numpy(), atol=2e-3))
            self.assertTrue(np.allclose(z["frame_pv"], ref["pv_frame"].numpy(), atol=2e-3))
            self.assertTrue(np.allclose(z["first_prob"], ref["p_first"].numpy(), atol=1e-5))
            self.assertTrue(np.allclose(z["system_pv"], ref["pv_system"].numpy(), atol=1e-5))
            self.assertTrue(np.allclose(z["key_mean_prob"], ref["key_mean_prob"].numpy(), atol=1e-6))
            self.assertEqual(z["v_norm"].shape, (L, HKV, N))
            self.assertTrue(np.allclose(z["v_norm"], v.norm(dim=-1).numpy(), atol=1e-2))
            self.assertEqual(z["token_frame"][VS + T], 1)
            self.assertEqual(z["summary_diag_prob"].shape, (L, HQ))

    def test_layer_subset_tag(self):
        import tempfile
        with tempfile.TemporaryDirectory() as dd:
            meta, *_ = self._run(dd, layers="1")
            self.assertEqual(meta["layers"], [1])
            self.assertIn("v2v_L01.npz", os.listdir(dd))

    def test_mismatch_writes_nothing(self):
        import tempfile
        with tempfile.TemporaryDirectory() as dd:
            with self.assertRaises(AssertionError):
                self._run(dd, corrupt=True)
            self.assertEqual(os.listdir(dd), [])


if __name__ == "__main__":
    unittest.main()
