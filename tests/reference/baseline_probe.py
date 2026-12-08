"""
Outputs of the block path on the tiny Qwen2.5-VL with the code in <code_dir>, for tests/test_force_keep.py
(TestBaselineIdentical): the current tree against a commit's files extracted to a directory.

    python tests/reference/baseline_probe.py <code_dir> <out.pt> <oscar_rotation_dir>

For FP16 (with / without adaptive pooling), INT4 minmax, INT4 KIVI, INT4 KIVI + adaptive pooling + equal bytes and
INT2 OSCAR: block_process' response, its last_stats without the timings, and every tensor of the cache before
decoding. Only options both versions have.
"""

import os
import sys
import types

code_dir, out_path, rot_dir = sys.argv[1:4]
tests_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, code_dir)
# Import the modules under test first, from code_dir; the test helpers below then find them in sys.modules
if os.path.isdir(os.path.join(code_dir, "vkv")):
    import vkv.dataset_utils as dataset_utils  # noqa: F401
    import vkv.kvcache_utils as kvcache_utils
    import vkv.quant_kv as quant_kv
    import vkv.qwen_inference_ovu as qwen_inference_ovu
    expected_dir = os.path.join(code_dir, "vkv")
else:
    import dataset_utils  # noqa: F401
    import kvcache_utils
    import quant_kv
    import qwen_inference_ovu
    vkv_pkg = types.ModuleType("vkv")
    vkv_pkg.__path__ = []
    vkv_pkg.dataset_utils = dataset_utils
    vkv_pkg.kvcache_utils = kvcache_utils
    vkv_pkg.quant_kv = quant_kv
    vkv_pkg.qwen_inference_ovu = qwen_inference_ovu
    sys.modules["vkv"] = vkv_pkg
    sys.modules["vkv.dataset_utils"] = dataset_utils
    sys.modules["vkv.kvcache_utils"] = kvcache_utils
    sys.modules["vkv.quant_kv"] = quant_kv
    sys.modules["vkv.qwen_inference_ovu"] = qwen_inference_ovu
    expected_dir = code_dir

for module in (kvcache_utils, quant_kv, qwen_inference_ovu):
    assert os.path.samefile(os.path.dirname(module.__file__), expected_dir), module.__file__
sys.path.insert(1, tests_dir)

import torch
from test_quant_kv import tiny_inputs, tiny_qwen25vl

TIMINGS = ("prefill_time", "decode_time", "decode_time_s", "decode_tok_per_s", "compress_time_s",
           "compress_overhead_pct", "compress_time")
# The old baseline predates decode-tps logging; response already checks every generated token.
DECODE_COUNTS = ("gen_tokens", "decode_timed_tokens")
QUANT_TENSORS = ("fp_k", "fp_v", "k_codes", "k_scale", "k_zero", "v_codes", "v_scale", "v_zero", "pos", "k_mean",
                 "k_std", "k_groups", "core_mask")

CONFIGS = {
    "fp16": {},
    "fp16_pool": {"adaptive_pooling": True},
    "fp16_swa": {"compression_method": "swa"},
    "int4_minmax": {"kv_bits": 4},
    "int4_kivi": {"kv_bits": 4, "kv_quantizer": "kivi", "kivi_group_size": 8, "kivi_residual": 12},
    "int4_kivi_pool_eq": {"kv_bits": 4, "kv_quantizer": "kivi", "kivi_group_size": 8, "kivi_residual": 12,
                          "adaptive_pooling": True, "equal_bytes": True},
    "int2_oscar": {"kv_bits": 2, "kv_quantizer": "oscar", "oscar_rotation_dir": rot_dir},
}


def snapshot(cache):
    out = {}
    if isinstance(cache, quant_kv.QuantizedKVCache):
        for l, layer in enumerate(cache.layers):
            for name in QUANT_TENSORS:
                t = getattr(layer, name, None)
                if t is not None:
                    out[f"{l}.{name}"] = t.clone()
            out[f"{l}.fp_carry"] = layer.fp_carry
    else:
        for l, layer in enumerate(cache.layers):
            out[f"{l}.keys"], out[f"{l}.values"] = layer.keys.clone(), layer.values.clone()
    return out


def main():
    model = tiny_qwen25vl()
    inputs, _, _, _ = tiny_inputs(frames=40)
    tokenizer = types.SimpleNamespace(eos_token_id=-1, decode=lambda ids, **kw: " ".join(map(str, ids.tolist())))
    results = {}
    for name, kw in CONFIGS.items():
        kw = {"block_size": 8, "compress_frame_num": 6, "compression_method": "infinipot-v", **kw}
        ev = qwen_inference_ovu.OfflineVideoEval("tiny/Qwen2.5-VL-tiny", model=model,
                                                 processor=types.SimpleNamespace(tokenizer=tokenizer), **kw)
        ev.MAX_GEN_TOKENS = 4
        captured = {}
        original = ev._generation_stage

        def stage(inp, past_key_values, position_ids_full, original=original, captured=captured):
            captured["cache"] = snapshot(past_key_values)
            return original(inp, past_key_values, position_ids_full)

        ev._generation_stage = stage
        response = ev.block_process(dict(inputs))
        stats = {k: v for k, v in ev.last_stats.items() if k not in TIMINGS + DECODE_COUNTS}
        config = {k: v for k, v in ev.experiment_config("videomme").items() if not k.startswith("git_")}
        results[name] = {"response": response, "stats": stats, "cache": captured["cache"], "config": config,
                         "block_log": [{k: v for k, v in e.items() if k not in TIMINGS} for e in ev.last_block_log]}
    torch.save(results, out_path)


if __name__ == "__main__":
    main()
