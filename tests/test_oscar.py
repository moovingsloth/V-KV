"""
Tests for the OSCAR quantizer (quant_kv.oscar_*, QuantizedKVCache(quantizer="oscar")) and the equal-token fake
quantization of the FP16 eviction path (quant_kv.FakeQuantEviction)

    python -m unittest discover -s tests -v

CPU only. The rotations are fitted with third_party/OSCAR/rotation/compute_kv_rotation.py (git submodule).
"""

import os
import shutil
import subprocess
import sys
import tempfile
import types
import unittest

import torch

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
OSCAR_ROTATION = os.path.join(ROOT, "third_party", "OSCAR", "rotation")
sys.path.insert(0, OSCAR_ROTATION)

import compute_kv_rotation as oscar_rot  # noqa: E402
from vkv.kvcache_utils import process_kv_cache  # noqa: E402
from vkv.quant_kv import (  # noqa: E402
    OSCAR_K_ROTATION, OSCAR_V_ROTATION, FakeQuantEviction, QuantizedKVCache, dequantize_groups, load_oscar_rotations,
    oscar_clip_index, oscar_dequantize, oscar_quantize, quant_token_bytes, quantize_groups,
)
import test_quant_kv  # noqa: E402  (module import: unittest must not collect its TestEndToEnd twice)
from test_quant_kv import _fill, tiny_inputs  # noqa: E402

# Temporary files stay under the data root (env.sh / aurora_env.sh set TMPDIR there)
TEST_TMP = os.environ.get("TMPDIR") or os.path.join(ROOT, ".tmp")
os.makedirs(TEST_TMP, exist_ok=True)


def random_rotations(num_layers, head_dim, seed=0):
    g = torch.Generator().manual_seed(seed)
    q, _ = torch.linalg.qr(torch.randn(num_layers, head_dim, head_dim, generator=g, dtype=torch.float64))
    return q.float()


def outlier_kv(n, kv_heads, head_dim, seed=0):
    """Keys with a few large channels and a shared low-rank structure, like post-RoPE LLM keys"""
    g = torch.Generator().manual_seed(seed)
    basis = torch.randn(8, head_dim, generator=g)
    k = torch.randn(n, kv_heads, 8, generator=g) @ basis + 0.1 * torch.randn(n, kv_heads, head_dim, generator=g)
    k[..., :3] += 20 * torch.randn(n, kv_heads, 3, generator=g).abs()
    v = torch.randn(n, kv_heads, head_dim, generator=g)
    return k, v


def write_dump(dump_dir, num_layers, n, q_heads, kv_heads, head_dim, seed=0):
    """compute_kv_rotation.py layout: layer_<i>/{q,k,v}/<chunk>.pt with [tokens, heads, D] (chunk 0 is skipped)"""
    g = torch.Generator().manual_seed(seed)
    for layer in range(num_layers):
        k, v = outlier_kv(n, kv_heads, head_dim, seed=seed + layer)
        q = torch.randn(n, q_heads, head_dim, generator=g)
        q[..., 3:10] *= 6  # queries care about a few directions
        for name, t in (("q", q), ("k", k), ("v", v)):
            os.makedirs(os.path.join(dump_dir, f"layer_{layer}", name), exist_ok=True)
            torch.save(t.to(torch.bfloat16), os.path.join(dump_dir, f"layer_{layer}", name, "1.pt"))


def fit_rotations(out_dir, num_layers=2, head_dim=64, q_heads=4, kv_heads=2, n=600):
    dump = os.path.join(out_dir, "qkv_dumps")
    write_dump(dump, num_layers, n, q_heads, kv_heads, head_dim)
    subprocess.run([sys.executable, os.path.join(OSCAR_ROTATION, "compute_kv_rotation.py"), "--dump-path", dump,
                    "--output-dir", out_dir, "--method", "qqt_sst", "--composition", "r_h_pbr",
                    "--head-dim", str(head_dim)], check=True, capture_output=True)
    return (load_oscar_rotations(os.path.join(out_dir, OSCAR_K_ROTATION), num_layers, head_dim),
            load_oscar_rotations(os.path.join(out_dir, OSCAR_V_ROTATION), num_layers, head_dim))


class TestOscarQuantizer(unittest.TestCase):
    def test_token_bytes_equal_minmax_int2(self):
        # One group of 128 with fp32 scale / zero point costs the same as two groups of 64 with fp16 ones
        self.assertEqual(quant_token_bytes(128, 2, 128, torch.float32), 2 * (32 + 8) + 4)
        self.assertEqual(quant_token_bytes(128, 2, 128, torch.float32), quant_token_bytes(128, 2))
        cache = QuantizedKVCache(1, 2, 128, 2, sys_len=0, quantizer="oscar", oscar_rot_k=random_rotations(1, 128),
                                 oscar_rot_v=random_rotations(1, 128, 1))
        self.assertEqual(cache.quant_token_bytes, 84)
        self.assertFalse(cache.key_channel_norm)

    def test_clip_index_matches_oscar_kernel(self):
        self.assertEqual(oscar_clip_index(0.96, 128), 122)
        self.assertEqual(oscar_clip_index(0.92, 128), 117)
        self.assertEqual(oscar_clip_index(1.0, 128), 127)
        self.assertEqual(oscar_clip_index(0.0, 128), -1)

    def test_identity_without_clip_is_rowwise_minmax(self):
        x = torch.randn(3, 5, 128)
        packed, scale, zero = oscar_quantize(x, torch.eye(128), 0.0, 2)
        ref = quantize_groups(x, 2, 128, torch.float32)
        for a, b in zip((packed, scale, zero), ref):
            self.assertTrue(torch.equal(a, b))
        self.assertEqual(scale.dtype, torch.float32)
        self.assertEqual(scale.shape, (3, 5, 1))
        x_hat = oscar_dequantize(packed, scale, zero, torch.eye(128), 2, torch.float32)
        torch.testing.assert_close(x_hat, dequantize_groups(*ref, 2, torch.float32, 128))

    def test_clip_bounds_each_row(self):
        x = torch.randn(4, 64)
        x[:, 0] = 100.0  # one outlier per row
        packed, scale, zero = oscar_quantize(x, torch.eye(64), 0.9, 2)
        x_hat = oscar_dequantize(packed, scale, zero, torch.eye(64), 2, torch.float32)
        thr = x.abs().sort(dim=-1).values[:, oscar_clip_index(0.9, 64)]
        self.assertTrue(bool((x_hat.abs().amax(-1) <= thr * (1 + 1e-5)).all()))

    def test_rotation_roundtrip_and_error(self):
        x = torch.randn(2, 50, 64)
        rot = random_rotations(1, 64)[0]
        for bits in (2, 4):
            x_hat = oscar_dequantize(*oscar_quantize(x, rot, 0.0, bits), rot, bits, torch.float32)
            rel = ((x_hat - x).norm() / x.norm()).item()
            self.assertLess(rel, 0.6 if bits == 2 else 0.15)

    def test_calibrated_rotation_reduces_int2_logit_error(self):
        """
        Integration check of the submodule's qqt / sst fit: loadable, orthogonal, and rotation + clipping cut the INT2
        logit error on outlier keys well below plain per-row INT2. (Synthetic data; it does not show OSCAR beating a
        plain Hadamard rotation, which needs real attention statistics.)
        """
        with tempfile.TemporaryDirectory(dir=TEST_TMP) as d:
            rot_k, rot_v = fit_rotations(d, num_layers=1)
        k, v = outlier_kv(400, 2, 64, seed=0)  # same distribution as the calibration
        q = torch.randn(64, 2, 64)
        q[..., 3:10] *= 6
        eye = torch.eye(64)

        def logit_err(rot, clip):
            k_hat = oscar_dequantize(*oscar_quantize(k, rot, clip, 2), rot, 2, torch.float32)
            ref = torch.einsum("qhd,khd->hqk", q, k)
            return ((torch.einsum("qhd,khd->hqk", q, k_hat) - ref).norm() / ref.norm()).item()

        self.assertLess(logit_err(rot_k[0], 0.96), 0.6 * logit_err(eye, 0.0))
        self.assertLessEqual(logit_err(rot_k[0], 0.96), logit_err(rot_k[0], 0.0))
        orth = (rot_k[0] @ rot_k[0].T - eye).abs().max().item()
        self.assertLess(orth, 1e-5)

    def test_load_rejects_wrong_shape(self):
        with tempfile.TemporaryDirectory(dir=TEST_TMP) as d:
            path = os.path.join(d, "r.pt")
            torch.save({"layers": {0: {"rotation": torch.eye(32)}}}, path)
            with self.assertRaises(ValueError):
                load_oscar_rotations(path, 1, 64)
            with self.assertRaises(ValueError):
                load_oscar_rotations(path, 2, 32)


class TestOscarCache(unittest.TestCase):
    def _cache(self, bits=2, layers=2, H=2, D=64, sys_len=3, center=True):
        return QuantizedKVCache(layers, H, D, bits, sys_len=sys_len, use_flash=False, fp_elem_bytes=4,
                                quantizer="oscar", oscar_rot_k=random_rotations(layers, D),
                                oscar_rot_v=random_rotations(layers, D, 1), oscar_center_keys=center)

    def test_stored_tokens_dequantize_with_their_layer_rotation(self):
        T, R, sys_len = 4, 2, 3
        for center in (True, False):
            cache = self._cache(center=center)
            _fill(cache, sys_len + 8 * T, seed=3)
            original = [(l.fp_k.clone(), l.fp_v.clone()) for l in cache.layers]
            cache.compress(10 ** 9, T, R, "infinipot-v", 0.25)  # budget large enough to keep every old token
            for i, layer in enumerate(cache.layers):
                n_old = 6 * T
                self.assertEqual(layer.num_quant(), n_old)
                k, v = layer.dequant_range(0, n_old, torch.float32)
                old_k = original[i][0][:, :, sys_len:sys_len + n_old]
                if center:
                    # Mean of the first compression's old tokens, stored in fp16, never a std
                    torch.testing.assert_close(layer.k_mean.float(), old_k.mean(dim=2, keepdim=True),
                                               atol=1e-3, rtol=1e-3)
                    self.assertIsNone(layer.k_std)
                    mean = layer.k_mean.float()
                else:
                    self.assertIsNone(layer.k_mean)
                    mean = torch.zeros(())
                k_ref = oscar_dequantize(*oscar_quantize(old_k - mean, cache.oscar_rot_k[i], cache.oscar_clip_k, 2),
                                         cache.oscar_rot_k[i], 2, torch.float32) + mean
                torch.testing.assert_close(k, k_ref)
                rel = ((v - original[i][1][:, :, sys_len:sys_len + n_old]).norm() / v.norm()).item()
                self.assertLess(rel, 0.7)
                self.assertEqual(layer.k_scale.dtype, torch.float32)
                self.assertEqual(layer.k_scale.shape[-1], 1)

    def test_centering_removes_shared_key_offset(self):
        """Keys with a large common offset (Qwen2's k_proj bias): centering restores the INT2 SQNR"""
        T, R, sys_len = 4, 2, 3
        sqnr = {}
        for center in (True, False):
            cache = self._cache(center=center, layers=1)
            g = torch.Generator().manual_seed(5)
            offset = 30 * torch.randn(1, 2, 1, 64, generator=g)
            k = torch.randn(1, 2, sys_len + 8 * T, 64, generator=g) + offset
            cache.update(k, torch.randn(k.shape, generator=g), 0)
            cache.compress(10 ** 9, T, R, "infinipot-v", 0.25)
            k_hat, _ = cache.layers[0].dequant_range(0, 6 * T, torch.float32)
            k_old = k[:, :, sys_len:sys_len + 6 * T]
            sqnr[center] = 10 * torch.log10((k_old - offset).pow(2).sum() / (k_hat - k_old).pow(2).sum()).item()
        self.assertGreater(sqnr[True], sqnr[False] + 10)

    def test_byte_budget_and_accounting(self):
        T, R, sys_len = 4, 2, 3
        for center in (True, False):
            cache = self._cache(center=center)
            budget = (sys_len + 6 * T) * cache.fp16_token_bytes
            _fill(cache, sys_len + 40 * T, seed=4)
            self.assertTrue(cache.compress(budget, T, R, "infinipot-v", 0.25))
            self.assertLessEqual(cache.nbytes(), budget)
            for layer in cache.layers:
                # head_dim 64: 2 x (16 B codes + fp32 scale and zero) + int32 position; fp16 key mean per head
                self.assertEqual(cache.quant_token_bytes, 52)
                self.assertEqual(layer.nbytes(), 2 * 2 * 64 * 4 * layer.num_fp() + 2 * layer.num_quant() * 52
                                 + (2 * 64 * 2 if center else 0))
            self.assertEqual(cache.stats()["kv_quantizer"], "oscar")
            self.assertEqual(cache.stats()["oscar_center_keys"], center)

    def test_missing_rotations_raise(self):
        with self.assertRaises(ValueError):
            QuantizedKVCache(1, 2, 64, 2, sys_len=0, quantizer="oscar")
        with self.assertRaises(ValueError):
            QuantizedKVCache(2, 2, 64, 2, sys_len=0, quantizer="oscar", oscar_rot_k=random_rotations(1, 64),
                             oscar_rot_v=random_rotations(1, 64))


class TestFakeQuantEviction(unittest.TestCase):
    T, block, C, sys_len, H, D, R = 6, 8, 6, 3, 2, 64, 2

    def _setup(self, quantizer):
        g = torch.Generator().manual_seed(11)
        n = self.sys_len + self.block * self.T
        keys = torch.randn(1, self.H, n, self.D, generator=g)
        values = torch.randn(1, self.H, n, self.D, generator=g) * torch.rand(1, self.H, n, 1, generator=g)
        layer = types.SimpleNamespace(keys=keys.clone(), values=values.clone())
        past = types.SimpleNamespace(layers=[layer], get_seq_length=lambda: layer.keys.shape[2])
        model = types.SimpleNamespace(model=types.SimpleNamespace(language_model=types.SimpleNamespace(layers=[0])),
                                      config=types.SimpleNamespace())
        kw = {}
        if quantizer == "oscar":
            kw = dict(oscar_rot_k=random_rotations(1, self.D), oscar_rot_v=random_rotations(1, self.D, 1))
        codec = QuantizedKVCache(1, self.H, self.D, 2, sys_len=self.sys_len, use_flash=False, fp_elem_bytes=4,
                                 quantizer=quantizer, **kw)
        return past, model, FakeQuantEviction(codec, self.R), keys, values

    def _compress(self, past, model, fq):
        n_vis = past.get_seq_length() - self.sys_len
        past, kept = process_kv_cache(past, model, self.sys_len, 0, self.T, self.C, method="infinipot-v",
                                      tar_ratio=0.5, query_ratio=0.25)
        fq.apply(past, kept, n_vis, self.T)
        return kept

    def test_same_tokens_old_ones_quantized_once(self):
        for quantizer in ("oscar", "minmax"):
            past, model, fq, keys, values = self._setup(quantizer)
            ref = types.SimpleNamespace(layers=[types.SimpleNamespace(keys=keys.clone(), values=values.clone())],
                                        get_seq_length=lambda: keys.shape[2])
            _, kept_ref = process_kv_cache(ref, model, self.sys_len, 0, self.T, self.C, method="infinipot-v",
                                           tar_ratio=0.5, query_ratio=0.25)
            kept = self._compress(past, model, fq)
            # First compression: selection on FP16 values, identical to plain FP16 eviction
            self.assertTrue(torch.equal(kept[0], kept_ref[0]))
            layer, layer_ref = past.layers[0], ref.layers[0]
            torch.testing.assert_close(layer.keys[:, :, :self.sys_len], keys[:, :, :self.sys_len])
            n_vis = self.block * self.T
            old = kept[0] < n_vis - self.R * self.T  # [H, keep]
            vis_k, ref_k = layer.keys[0, :, self.sys_len:], layer_ref.keys[0, :, self.sys_len:]
            self.assertTrue(torch.equal(vis_k[~old], ref_k[~old]), "recent frames must stay FP16")
            self.assertFalse(torch.equal(vis_k[old], ref_k[old]))
            expect_k, expect_v = fq.codec.layers[0].roundtrip(layer_ref.keys[:, :, self.sys_len:],
                                                             layer_ref.values[:, :, self.sys_len:])
            torch.testing.assert_close(vis_k[old], expect_k[0][old])
            torch.testing.assert_close(layer.values[0, :, self.sys_len:][old], expect_v[0][old])
            self.assertTrue(torch.equal(fq.done[0], old))

            # Second compression: tokens quantized before are kept bit-identical (never re-quantized)
            before = layer.keys[0, :, self.sys_len:].clone()
            done_before = fq.done[0].clone()
            g = torch.Generator().manual_seed(12)
            new = torch.randn(1, self.H, 2 * self.T, self.D, generator=g)
            layer.keys = torch.cat([layer.keys, new], dim=2)
            layer.values = torch.cat([layer.values, new.abs()], dim=2)
            kept2 = self._compress(past, model, fq)
            vis_k = layer.keys[0, :, self.sys_len:]
            for h in range(self.H):
                for j, src in enumerate(kept2[0][h].tolist()):
                    if src < done_before.shape[1] and done_before[h, src]:
                        self.assertTrue(torch.equal(vis_k[h, j], before[h, src]))
                        self.assertTrue(bool(fq.done[0][h, j]))
            n_vis2 = self.C * self.T + 2 * self.T
            self.assertTrue(torch.equal(fq.done[0], kept2[0] < n_vis2 - self.R * self.T))

    def test_stats_bytes(self):
        past, model, fq, _, _ = self._setup("oscar")
        self._compress(past, model, fq)
        st = fq.stats(past)
        n_q = int(fq.done[0].sum())
        L = past.layers[0].keys.shape[2]
        mean_bytes = self.H * self.D * 2  # centered OSCAR keys: fp16 mean per head and channel
        self.assertEqual(st["kv_bytes_if_quantized"], n_q * 52 + (self.H * L - n_q) * 2 * self.D * 4 + mean_bytes)
        self.assertEqual(st["quant_tokens_per_head"], n_q / self.H)


class TestCalibrationCapture(unittest.TestCase):
    def test_capture_matches_kv_cache(self):
        """scripts/calibration/oscar_calibrate.py records post-RoPE q / k / v; its keys and values are the cached ones"""
        from transformers import DynamicCache
        from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS, AttentionInterface
        sys.path.insert(0, os.path.join(ROOT, "scripts", "calibration"))
        from oscar_calibrate import QKVCapture
        from vkv.qwen_inference_ovu import OfflineVideoEval

        model = test_quant_kv.tiny_qwen25vl()
        saved = {n: ALL_ATTENTION_FUNCTIONS[n] for n in ("flash_attention_2", "sdpa")}
        try:
            capture = QKVCapture(model)
            capture.install()
            inputs, sys_len, T, frames = tiny_inputs(frames=8)
            ev = OfflineVideoEval("tiny", model=model, processor=object(), kv_bits=16, block_size=8,
                                  compress_frame_num=6, compression_method="infinipot-v")
            capture.active = True
            past, _ = ev._block_wise_prefill(inputs, inputs["input_ids"], DynamicCache(), sys_len, 5, T,
                                             frames * T, frames)
            capture.active = False
            for layer, parts in enumerate(capture.data):
                k = torch.cat(parts["k"]).float()
                v = torch.cat(parts["v"]).float()
                q = torch.cat(parts["q"])
                self.assertEqual(q.shape, (sys_len + frames * T, 4, 64))
                torch.testing.assert_close(k, past.layers[layer].keys[0].transpose(0, 1).float(),
                                           atol=1e-2, rtol=1e-2)
                torch.testing.assert_close(v, past.layers[layer].values[0].transpose(0, 1).float(),
                                           atol=1e-2, rtol=1e-2)
            with tempfile.TemporaryDirectory(dir=TEST_TMP) as d:
                self.assertEqual(capture.save(d, 1), sys_len + frames * T)
                self.assertTrue(os.path.exists(os.path.join(d, "layer_1", "q", "1.pt")))
            # Subsampling keeps the same positions in every layer
            capture.reset()
            capture.keep_prob = 0.1
            picks = [capture._pick(layer, 1000) for layer in range(2)]
            self.assertTrue(torch.equal(picks[0], picks[1]))
            self.assertEqual(len(picks[0]), 100)
        finally:
            for name, fn in saved.items():
                AttentionInterface.register(name, fn)


class TestOscarEndToEnd(test_quant_kv.TestEndToEnd):
    """Re-runs the INT path checks on the tiny model with the OSCAR quantizer"""

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.rot_dir = tempfile.mkdtemp(dir=TEST_TMP)
        num_layers, head_dim = 2, 64
        for name, seed in ((OSCAR_K_ROTATION, 0), (OSCAR_V_ROTATION, 1)):
            rot = random_rotations(num_layers, head_dim, seed)
            torch.save({"layers": {i: {"rotation": rot[i]} for i in range(num_layers)}},
                       os.path.join(cls.rot_dir, name))

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.rot_dir, ignore_errors=True)
        super().tearDownClass()

    def _evaluator(self, kv_bits, **kw):
        kw = {"kv_quantizer": "oscar", "oscar_rotation_dir": self.rot_dir, **kw}
        return super()._evaluator(kv_bits, **kw)

    def test_fake_quant_fp16_path(self):
        from transformers import DynamicCache
        inputs, sys_len, T, frames = tiny_inputs(frames=40)
        ev = self._evaluator(16, fake_quant_bits=2)
        past, _ = ev._block_wise_prefill(inputs, inputs["input_ids"], DynamicCache(), sys_len, 5, T, frames * T,
                                         frames)
        plain = self.Eval("tiny", model=self.model, processor=object(), kv_bits=16, block_size=8,
                          compress_frame_num=6, compression_method="infinipot-v")
        past16, _ = plain._block_wise_prefill(inputs, inputs["input_ids"], DynamicCache(), sys_len, 5, T,
                                              frames * T, frames)
        st = ev.fake_quant.stats(past)
        self.assertGreater(st["quant_tokens_per_head"], 0)
        self.assertLess(st["kv_bytes_if_quantized"], sum(2 * l.keys.numel() * 4 for l in past.layers))
        # Same number of tokens as plain FP16 eviction
        self.assertEqual(past.layers[0].keys.shape, past16.layers[0].keys.shape)
        self.assertEqual(ev.experiment_config("videomme")["kv_quantizer"], "oscar")

    def test_fake_quant_stats_in_block_process(self):
        """block_process records the fake quantization's bytes next to the FP16 ones (EFFICIENCY_KEYS)"""
        inputs, _, _, _ = tiny_inputs(frames=40)
        ev = self._evaluator(16, fake_quant_bits=2)
        ev.processor = types.SimpleNamespace(tokenizer=types.SimpleNamespace(eos_token_id=-1))

        def generate(*args):
            ev.last_generated_ids = torch.tensor([1])
            return "A"

        ev._generation_stage = generate
        ev.block_process(inputs)
        st = ev.last_stats
        self.assertEqual(st["fake_quant_bits"], 2)
        self.assertGreater(st["quant_tokens_per_head"], 0)
        self.assertLess(st["kv_bytes_if_quantized"], st["kv_bytes"])

    def test_fake_quant_needs_fp16(self):
        with self.assertRaises(ValueError):
            self._evaluator(2, fake_quant_bits=2)

    def test_decode_matches_dequantized_reference(self):
        super().test_decode_matches_dequantized_reference()
        ev = self._evaluator(2)
        self.assertEqual(ev._new_quant_cache(3).quantizer, "oscar")


if __name__ == "__main__":
    unittest.main()
