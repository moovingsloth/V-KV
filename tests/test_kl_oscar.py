"""
CPU smoke test of the int2_oscar mode of scripts/analysis/kl_accuracy_corr.py: the OSCAR INT2 round trip (QuantKVLayer.roundtrip
of a QuantizedKVCache with quantizer "oscar", the quantizer of --kv_quantizer oscar) of the vision tokens of a tiny
random cache, with tiny random orthogonal rotations. No model.

    python -m unittest discover -s tests -v
"""

import math
import os
import sys
import types
import unittest

import torch

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts", "analysis"))

from kl_accuracy_corr import MODES, KeptRoundTrip, KLProbe  # noqa: E402
from vkv.quant_kv import KeptKVQuantizer, QuantizedKVCache  # noqa: E402

LAYERS, HQ, HK, D, SYS_LEN, N_VIS, Q = 2, 4, 2, 64, 3, 48, 5


def random_rotations(num_layers, head_dim, seed=0):
    g = torch.Generator().manual_seed(seed)
    q, _ = torch.linalg.qr(torch.randn(num_layers, head_dim, head_dim, generator=g, dtype=torch.float64))
    return q.float()


def oscar_codec_factory(num_layers, kv_heads, head_dim, seed=0, **kw):
    """new_codec(sys_len, bits) for KLProbe: an OSCAR QuantizedKVCache with random orthogonal rotations"""
    rot_k, rot_v = random_rotations(num_layers, head_dim, seed), random_rotations(num_layers, head_dim, seed + 1)

    def new_codec(sys_len, bits):
        return QuantizedKVCache(num_layers, kv_heads, head_dim, bits, sys_len, quantizer="oscar", oscar_rot_k=rot_k,
                                oscar_rot_v=rot_v, **kw)
    return new_codec


def offset_cache(seed=0, offset=20.0):
    """
    FP16-cache stand-in (system + vision tokens). Keys share a large per-channel offset (k_proj's bias in Qwen2-VL,
    94-100 % of the key energy, docs/oscar_int2.md); values are plain Gaussian.
    """
    g = torch.Generator().manual_seed(seed)
    layers = []
    for _ in range(LAYERS):
        shift = offset * torch.randn(1, HK, 1, D, generator=g)
        layers.append(types.SimpleNamespace(keys=torch.randn(1, HK, SYS_LEN + N_VIS, D, generator=g) + shift,
                                            values=torch.randn(1, HK, SYS_LEN + N_VIS, D, generator=g)))
    cache = types.SimpleNamespace(layers=layers)
    cache.get_seq_length = lambda: cache.layers[0].keys.shape[2]
    return cache


def key_error(rt, cache):
    """Mean squared error of the round-tripped vision keys over all layers"""
    total = 0.0
    for layer, c in enumerate(cache.layers):
        k, v = c.keys[:, :, SYS_LEN:], c.values[:, :, SYS_LEN:]
        k_hat, _ = rt.roundtrip(layer, k, v)
        total += (k_hat - k).pow(2).mean().item()
    return total / LAYERS


class Int2OscarRoundTripTest(unittest.TestCase):
    def setUp(self):
        self.cache = offset_cache()
        self.new_codec = oscar_codec_factory(LAYERS, HK, D)

    def _oscar(self, **kw):
        new_codec = oscar_codec_factory(LAYERS, HK, D, **kw) if kw else self.new_codec
        return KeptRoundTrip(LAYERS, 2, "oscar", codec=new_codec(SYS_LEN, 2))

    def test_mode_names(self):
        self.assertEqual(MODES, {"int4": (4, "minmax"), "int2_oscar": (2, "oscar")})  # no plain min-max INT2 mode

    def test_output_finite_same_shape(self):
        rt = self._oscar()
        for layer, c in enumerate(self.cache.layers):
            k, v = c.keys[:, :, SYS_LEN:], c.values[:, :, SYS_LEN:]
            k_hat, v_hat = rt.roundtrip(layer, k, v)
            for x, ref in ((k_hat, k), (v_hat, v)):
                self.assertEqual((x.shape, x.dtype), (ref.shape, ref.dtype))
                self.assertTrue(torch.isfinite(x).all())
            self.assertFalse(torch.equal(k_hat, k))  # it did quantize

    def test_error_vs_plain_int2_with_key_offset(self):
        oscar = key_error(self._oscar(), self.cache)
        plain = key_error(KeptRoundTrip(LAYERS, 2, "minmax", key_channel_norm=False), self.cache)
        published = key_error(self._oscar(oscar_center_keys=False), self.cache)
        # The shared offset fills plain INT2's grid (and uncentered OSCAR's); centered OSCAR quantizes what varies
        self.assertLess(oscar, 0.1 * plain)
        self.assertLess(oscar, 0.1 * published)
        # Comparable to min-max INT2 with per-channel key normalization (#6's int2 / kept_kv_bits 2)
        normalized = key_error(KeptRoundTrip(LAYERS, 2, "minmax", key_channel_norm=True), self.cache)
        self.assertLess(oscar, 2.0 * normalized)

    def test_finalize_matches_roundtrip(self):
        """finalize (the int2_oscar decoding cache) = roundtrip (what the KL hook compares) on the vision tokens"""
        qcache = types.SimpleNamespace(layers=[types.SimpleNamespace(keys=c.keys.clone(), values=c.values.clone())
                                               for c in self.cache.layers])
        self._oscar().finalize(qcache, SYS_LEN)
        rt = self._oscar()
        for layer, (c, q) in enumerate(zip(self.cache.layers, qcache.layers)):
            self.assertTrue(torch.equal(q.keys[:, :, :SYS_LEN], c.keys[:, :, :SYS_LEN]))  # system tokens stay FP16
            k_hat, v_hat = rt.roundtrip(layer, c.keys[:, :, SYS_LEN:], c.values[:, :, SYS_LEN:])
            self.assertTrue(torch.equal(q.keys[:, :, SYS_LEN:], k_hat))
            self.assertTrue(torch.equal(q.values[:, :, SYS_LEN:], v_hat))

    def test_needs_oscar_codec(self):
        with self.assertRaises(ValueError):
            KeptRoundTrip(LAYERS, 2, "oscar")
        minmax_codec = QuantizedKVCache(LAYERS, HK, D, 2, SYS_LEN)
        with self.assertRaises(ValueError):
            KeptRoundTrip(LAYERS, 2, "oscar", codec=minmax_codec)
        with self.assertRaises(ValueError):  # bits must match the codec's
            KeptRoundTrip(LAYERS, 4, "oscar", codec=self.new_codec(SYS_LEN, 2))

    def test_kl_finite_nonnegative(self):
        g = torch.Generator().manual_seed(3)
        probe = KLProbe(LAYERS, {"int2_oscar": MODES["int2_oscar"]}, new_codec=self.new_codec)
        probe.start(self.cache, SYS_LEN)
        for layer, c in enumerate(self.cache.layers):
            q = torch.randn(1, HQ, Q, D, generator=g)
            key = torch.cat([c.keys, torch.randn(1, HK, Q, D, generator=g)], dim=2)
            value = torch.cat([c.values, torch.randn(1, HK, Q, D, generator=g)], dim=2)
            probe.hook(types.SimpleNamespace(layer_idx=layer), q, key, value, D ** -0.5)
        self.assertFalse(probe.active)
        res = probe.result("int2_oscar")
        self.assertEqual(len(res["kl_layers"]), LAYERS)
        for value in (res["kl"], res["kl_prompt"], res["attn_out_err"], *res["kl_layers"]):
            self.assertTrue(math.isfinite(value))
            self.assertGreaterEqual(value, 0.0)
        self.assertGreater(res["kl"], 0.0)

    def test_int4_unchanged(self):
        """int4 stays KeptKVQuantizer: KeptRoundTrip's minmax path is its _new_tokens + _roundtrip"""
        rt = KeptRoundTrip(LAYERS, 4, "minmax")
        ref = KeptKVQuantizer(LAYERS, 4)
        for layer, c in enumerate(self.cache.layers):
            k, v = c.keys[:, :, SYS_LEN:], c.values[:, :, SYS_LEN:]
            ref._new_tokens(layer, k)
            for got, want in zip(rt.roundtrip(layer, k, v), ref._roundtrip(layer, k, v)):
                self.assertTrue(torch.equal(got, want))


if __name__ == "__main__":
    unittest.main()
