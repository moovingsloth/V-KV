"""
CPU smoke test of real OSCAR rotations before a GPU job (scripts/analysis/kl_accuracy_corr.sbatch, --kv_quantizer oscar):
loads k_rotation_qqt_r_h_pbr.pt / v_rotation_sst_r_h_pbr.pt from a directory, checks them against Qwen2-VL-7B (28
layers, head_dim 128, every layer orthogonal), and runs the int2_oscar round trip of scripts/analysis/kl_accuracy_corr.py
(QuantizedKVCache quantizer "oscar", key centering on) and its attention KL hook on random tensors. Keys carry a
large shared per-channel offset like Qwen2-VL's (k_proj bias); centered OSCAR INT2 must beat plain min-max INT2 on
them. Prints OSCAR_SMOKE_OK and exits 0 if every check passes, exits 1 otherwise. No model, no GPU.

    python scripts/calibration/oscar_smoke.py <rotation dir>
"""

import argparse
import math
import os
import sys
import types

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from kl_accuracy_corr import MODES, KeptRoundTrip, KLProbe  # noqa: E402
from vkv.quant_kv import (OSCAR_CLIP_K, OSCAR_CLIP_V, OSCAR_K_ROTATION, OSCAR_V_ROTATION,  # noqa: E402
                      QuantizedKVCache, load_oscar_rotations)

# Qwen2-VL-7B-Instruct language model
NUM_LAYERS, NUM_HEADS, NUM_KV_HEADS, HEAD_DIM = 28, 28, 4, 128


def fail(msg):
    print(f"OSCAR_SMOKE_FAIL: {msg}", flush=True)
    sys.exit(1)


def load(rot_dir, name):
    path = os.path.join(rot_dir, name)
    if not os.path.isfile(path):
        fail(f"{path} not found")
    layers = torch.load(path, map_location="cpu")["layers"]
    if len(layers) != NUM_LAYERS:
        fail(f"{name} has {len(layers)} layers, Qwen2-VL-7B has {NUM_LAYERS}")
    try:  # every layer present, [HEAD_DIM, HEAD_DIM], orthogonal
        return load_oscar_rotations(path, NUM_LAYERS, HEAD_DIM)
    except ValueError as e:
        fail(str(e))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("rotation_dir")
    ap.add_argument("--tokens", type=int, default=512, help="Vision tokens of the random cache")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    rot_k, rot_v = load(args.rotation_dir, OSCAR_K_ROTATION), load(args.rotation_dir, OSCAR_V_ROTATION)
    print(f"rotations {tuple(rot_k.shape)} {tuple(rot_v.shape)} from {args.rotation_dir}", flush=True)

    g = torch.Generator().manual_seed(args.seed)
    sys_len, n_vis, n_prompt, dtype = 16, args.tokens, 8, torch.bfloat16
    cache = types.SimpleNamespace(layers=[])
    for _ in range(NUM_LAYERS):
        offset = 10.0 * torch.randn(1, NUM_KV_HEADS, 1, HEAD_DIM, generator=g)
        keys = torch.randn(1, NUM_KV_HEADS, sys_len + n_vis, HEAD_DIM, generator=g) + offset
        values = torch.randn(1, NUM_KV_HEADS, sys_len + n_vis, HEAD_DIM, generator=g)
        cache.layers.append(types.SimpleNamespace(keys=keys.to(dtype), values=values.to(dtype)))
    cache.get_seq_length = lambda: cache.layers[0].keys.shape[2]

    def new_codec(sys_len, bits):  # as OfflineVideoEval._new_quant_cache with --kv_quantizer oscar
        return QuantizedKVCache(NUM_LAYERS, NUM_KV_HEADS, HEAD_DIM, bits, sys_len, quantizer="oscar",
                                oscar_rot_k=rot_k, oscar_rot_v=rot_v, oscar_clip_k=OSCAR_CLIP_K,
                                oscar_clip_v=OSCAR_CLIP_V, oscar_center_keys=True)

    bits, quantizer = MODES["int2_oscar"]
    oscar = KeptRoundTrip(NUM_LAYERS, bits, quantizer, codec=new_codec(sys_len, bits))
    plain = KeptRoundTrip(NUM_LAYERS, bits, "minmax", key_channel_norm=False)
    err = {"oscar": [0.0, 0.0], "plain": [0.0, 0.0]}  # key, value MSE summed over layers
    for layer, c in enumerate(cache.layers):
        k, v = c.keys[:, :, sys_len:], c.values[:, :, sys_len:]
        for name, rt in (("oscar", oscar), ("plain", plain)):
            k_hat, v_hat = rt.roundtrip(layer, k, v)
            if k_hat.shape != k.shape or v_hat.shape != v.shape or k_hat.dtype != dtype:
                fail(f"{name} layer {layer}: round trip changed shape or dtype")
            if not (torch.isfinite(k_hat).all() and torch.isfinite(v_hat).all()):
                fail(f"{name} layer {layer}: non-finite round trip")
            err[name][0] += (k_hat.float() - k.float()).pow(2).mean().item() / NUM_LAYERS
            err[name][1] += (v_hat.float() - v.float()).pow(2).mean().item() / NUM_LAYERS
    print(f"key MSE: int2_oscar {err['oscar'][0]:.4f} vs plain int2 {err['plain'][0]:.4f}; "
          f"value MSE: int2_oscar {err['oscar'][1]:.4f} vs plain int2 {err['plain'][1]:.4f}", flush=True)
    if not err["oscar"][0] < err["plain"][0]:
        fail("OSCAR INT2 key error is not below plain INT2 on offset keys")

    probe = KLProbe(NUM_LAYERS, {"int2_oscar": MODES["int2_oscar"]}, new_codec=new_codec)
    probe.start(cache, sys_len)
    for layer, c in enumerate(cache.layers):
        q = torch.randn(1, NUM_HEADS, n_prompt, HEAD_DIM, generator=g).to(dtype)
        key = torch.cat([c.keys, torch.randn(1, NUM_KV_HEADS, n_prompt, HEAD_DIM, generator=g).to(dtype)], dim=2)
        value = torch.cat([c.values, torch.randn(1, NUM_KV_HEADS, n_prompt, HEAD_DIM, generator=g).to(dtype)], dim=2)
        probe.hook(types.SimpleNamespace(layer_idx=layer), q, key, value, HEAD_DIM ** -0.5)
    res = probe.result("int2_oscar")
    print(f"KL int2_oscar: kl {res['kl']:.5f}, kl_prompt {res['kl_prompt']:.5f}, "
          f"attn_out_err {res['attn_out_err']:.4f}", flush=True)
    for name in ("kl", "kl_prompt", "attn_out_err"):
        if not (math.isfinite(res[name]) and res[name] >= 0):
            fail(f"{name} = {res[name]} is not finite and >= 0")
    print("OSCAR_SMOKE_OK", flush=True)


if __name__ == "__main__":
    main()
