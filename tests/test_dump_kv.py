"""
Tests for scripts/analysis/dump_kv_analysis.py on a tiny random Qwen2.5-VL (CPU)

    python -m unittest discover -s tests -v
"""

import json
import os
import shutil
import sys
import tempfile
import unittest

import torch

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts", "analysis"))

import dump_kv_analysis as dump  # noqa: E402
import test_quant_kv  # noqa: E402
from vkv.quant_kv import OSCAR_K_ROTATION, OSCAR_V_ROTATION  # noqa: E402
from test_oscar import TEST_TMP, random_rotations  # noqa: E402


def save_composed_rotations(rot_dir, num_layers, head_dim, seed=0):
    """Rotation files in compute_kv_rotation.py's format: R = U H P_br with random U and eigenvalues"""
    hadamard = dump.oscar_rot.build_hadamard(head_dim)
    bases = {}
    for i, name in enumerate((OSCAR_K_ROTATION, OSCAR_V_ROTATION)):
        u = random_rotations(num_layers, head_dim, seed + i).double()
        eig = torch.rand(num_layers, head_dim, generator=torch.Generator().manual_seed(seed + 10 + i)).double()
        layers = {}
        for l in range(num_layers):
            rot = u[l] @ hadamard @ dump.oscar_rot.make_br_perm_matrix(eig[l])
            layers[l] = {"layer_id": l, "rotation": rot.float(), "eigenvalues": eig[l].float()}
        torch.save({"layers": layers}, os.path.join(rot_dir, name))
        bases["kv"[i]] = u
    return bases


class TestDump(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
        from vkv.qwen_inference_ovu import OfflineVideoEval
        cls.saved_attn = {n: ALL_ATTENTION_FUNCTIONS[n] for n in ("flash_attention_2", "sdpa")}
        cls.model = test_quant_kv.tiny_qwen25vl()
        cls.ev = OfflineVideoEval("tiny", model=cls.model, processor=object(), kv_bits=16, block_size=8,
                                  compress_frame_num=0, compression_method="none")
        cls.tmp = tempfile.mkdtemp(dir=TEST_TMP)
        cls.bases = save_composed_rotations(cls.tmp, 2, 64)
        cls.quant = dump.Quantizers(dump.load_rotation_parts(cls.tmp, 2, 64), 64)
        cls.capture = dump.QueryCapture(cls.model)
        cls.capture.install()
        cls.inputs, cls.sys_len, cls.T, cls.frames = test_quant_kv.tiny_inputs(frames=20)
        cls.out = os.path.join(cls.tmp, "00_short_vid")
        cls.item = {"video": "vid.mp4", "duration": "short", "answer": "B", "questions": "q?"}
        cls.summary = dump.dump_video(cls.ev, cls.capture, cls.quant, cls.inputs, cls.item, cls.out,
                                      list(dump.ALL_MODES), [0, 1, 2, 3], torch.float32, n_vision_queries=50)

    @classmethod
    def tearDownClass(cls):
        from transformers.modeling_utils import AttentionInterface
        for name, fn in cls.saved_attn.items():
            AttentionInterface.register(name, fn)
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def _reference(self):
        """Plain FP16 prefill + question forward"""
        from transformers import DynamicCache
        inputs, ids = self.inputs, self.inputs["input_ids"]
        vid = self.model.config.video_token_id
        mask_idx = (ids[0] == vid).nonzero(as_tuple=True)[0]
        inst = ids[0, mask_idx[-1] + 2:].shape[-1] + 1
        with torch.no_grad():
            pkv, pos_full = self.ev._block_wise_prefill(inputs, ids, DynamicCache(), self.sys_len, inst, self.T,
                                                        ids.shape[1] - self.sys_len - inst, self.frames)
            post = ids[:, mask_idx[-1] + 1:]
            pos = (torch.arange(post.shape[1]) + pos_full[0, 0, -1] + 1).view(1, 1, -1).expand(3, 1, -1)
            out = self.model(post, past_key_values=pkv, position_ids=pos, output_hidden_states=True)
        return pkv, out

    def test_layout_and_metadata(self):
        for f in ("meta.json", "summary.json", "tokens.pt", "kv/layer_00.pt", "kv/layer_01.pt"):
            self.assertTrue(os.path.exists(os.path.join(self.out, f)), f)
        self.assertFalse(os.path.exists(self.out + ".partial"))
        for m in dump.ALL_MODES:
            self.assertTrue(os.path.exists(os.path.join(self.out, "modes", f"{m}.pt")))
        with open(os.path.join(self.out, "meta.json")) as f:
            meta = json.load(f)
        tok = torch.load(os.path.join(self.out, "tokens.pt"))
        L = meta["cache_len"]
        self.assertEqual(meta["vision_tokens"], self.frames * self.T)
        self.assertEqual(int((tok["type"] == dump.TOKEN_VISION).sum()), self.frames * self.T)
        self.assertEqual(int((tok["type"] == dump.TOKEN_SYSTEM).sum()), self.sys_len)
        self.assertEqual(tok["rope_pos"].shape, (3, L))
        vis = tok["type"] == dump.TOKEN_VISION
        self.assertEqual(int(tok["frame"][vis].max()), self.frames - 1)
        self.assertEqual(int(tok["row"][vis].max()), meta["grid_rows"] - 1)
        self.assertEqual(int(tok["col"][vis].max()), meta["grid_cols"] - 1)
        layer = torch.load(os.path.join(self.out, "kv", "layer_01.pt"))
        self.assertEqual(layer["k"].shape, (2, L, 64))
        self.assertEqual(layer["q_text"].shape, (4, meta["question_tokens"], 64))
        self.assertEqual(layer["q_vision"].shape[1], 50)
        self.assertTrue(bool(((layer["q_vision_pos"] >= self.sys_len)
                              & (layer["q_vision_pos"] < self.sys_len + self.frames * self.T)).all()))

    def test_saved_kv_and_fp16_mode_match_plain_forward(self):
        pkv, out = self._reference()
        for l in range(2):
            layer = torch.load(os.path.join(self.out, "kv", f"layer_{l:02d}.pt"))
            torch.testing.assert_close(layer["k"], pkv.layers[l].keys[0])
            torch.testing.assert_close(layer["v"], pkv.layers[l].values[0])
        fp16 = torch.load(os.path.join(self.out, "modes", "fp16.pt"))
        torch.testing.assert_close(fp16["hidden"].float(), torch.stack([h[0] for h in out.hidden_states]).half().float())
        torch.testing.assert_close(fp16["logprobs_last"], torch.log_softmax(out.logits[0, -1].float(), -1))

    def test_vision_query_sample(self):
        """q_vision: one query per sampled vision position, positions sorted, GQA head layout"""
        layer = torch.load(os.path.join(self.out, "kv", "layer_00.pt"))
        q, pos, k = layer["q_vision"], layer["q_vision_pos"], layer["k"]
        self.assertEqual(q.shape[1], len(pos))
        self.assertTrue(bool((pos[1:] > pos[:-1]).all()))
        self.assertTrue(torch.isfinite(q).all())
        self.assertGreater(float(q.norm()), 0.0)
        self.assertEqual(k.shape[0] * 2, q.shape[0])  # GQA: 4 query heads over 2 KV heads

    def test_modes_summary(self):
        s = self.summary["modes"]
        self.assertEqual(set(s), set(dump.ALL_MODES))
        self.assertNotIn("kl_fp16_mode_last", s["fp16"])
        for m in dump.ALL_MODES[1:]:
            self.assertGreaterEqual(s[m]["kl_fp16_mode_last"], -1e-6)
            self.assertEqual(len(s[m]["hidden_cos_mean"]), 3)  # embeddings + 2 layers
            self.assertAlmostEqual(s[m]["hidden_cos_mean"][0], 1.0, places=5)  # embeddings are not quantized
            self.assertIn("answer_margin", s[m])
        # INT4 stays closer to FP16 than INT2 at the last layer
        self.assertGreater(s["int4"]["hidden_cos_last"][-1], s["int2"]["hidden_cos_last"][-1])

    def test_key_centering_removes_common_offset(self):
        """A large shared key offset (k_proj bias) ruins per-row INT2 unless the channel mean is subtracted"""
        g = torch.Generator().manual_seed(1)
        k = torch.randn(2, 200, 64, generator=g) + 30 * torch.randn(1, 1, 64, generator=g)
        v = torch.randn(2, 200, 64, generator=g)
        err = {m: float((self.quant(m, 0, k, v)[0] - k).norm() / (k - k.mean(1, keepdim=True)).norm())
               for m in ("oscar2", "oscar2c")}
        self.assertLess(err["oscar2c"], 0.5 * err["oscar2"])
        # Values are not centered: oscar2 and oscar2c quantize them identically
        torch.testing.assert_close(self.quant("oscar2", 0, k, v)[1], self.quant("oscar2c", 0, k, v)[1])

    def test_eigenbasis_recovered_and_modes_distinct(self):
        for t in "kv":
            torch.testing.assert_close(self.quant.rot[t]["eigenbasis"], self.bases[t].float(), atol=1e-5, rtol=1e-5)
        g = torch.Generator().manual_seed(0)
        k, v = torch.randn(2, 30, 64, generator=g), torch.randn(2, 30, 64, generator=g)
        outs = {m: self.quant(m, 0, k, v)[0] for m in dump.ALL_MODES[1:]}
        names = list(outs)
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                self.assertFalse(torch.equal(outs[names[i]], outs[names[j]]), (names[i], names[j]))


if __name__ == "__main__":
    unittest.main()
