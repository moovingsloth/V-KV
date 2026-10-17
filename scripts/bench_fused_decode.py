"""
Decode efficiency of the fused low-bit KV attention (fused_kv.py) vs the PyTorch path and FP16 (docs/fused_kernel.md)

End to end (default): one setting per process, real Video-MME videos (dumped inputs of the paper sampling), batch 1.
For each video: the block-wise prefill of qwen_inference_ovu.py (timed), the question prefill (timed), then
--gen_tokens greedy decode steps with EOS ignored, each timed between torch.cuda.synchronize() calls. Reported:
decode ms/token (median over the steps after --warmup), prefill time, peak torch.cuda.max_memory_allocated, KV bytes
and kept tokens, the GPU model. A CUDA OOM is recorded as the result of the setting.

    source scripts/aurora_env.sh && source scripts/fused_env.sh
    $PYTHON_BIN scripts/bench_fused_decode.py --setting int4_kivi_eqbudget_fused --out results/efficiency/fused/e2e

Microbenchmark (--micro): one layer's decode attention on synthetic KV (28 query heads, 4 KV heads, D 128):
PyTorch path (QuantKVLayer.attend tiles), fused kernel, FlashAttention over FP16 KV, and KIVI's own two GEMVs on the
no-eviction layout, median of CUDA-event timings.

Settings: FP16 = original eviction (kv_bits 16); INT = QuantizedKVCache (kv_bits 4 / 2). "eqbudget": the same
FP16-equivalent byte budget as fp16_6k (block 46 / compress 34 frames); "6k": a smaller budget that keeps about as
many tokens as fp16_6k (~5.5K per head on 120-token frames); fp16_17k: FP16 with as many tokens as the INT runs at
equal budget would need (block 142 / compress 130).
"""

import argparse
import gc
import json
import math
import os
import platform
import statistics
import subprocess
import sys
import time

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

DATA = "/data/dlehddnjs245/datasets/InfiniPot-V/videomme"
MODEL = "/data/dlehddnjs245/datasets/InfiniPot-V/models/Qwen2-VL-7B-Instruct"
ROT_DIR = ("/data/dlehddnjs245/projects/InfiniPot-V/.claude/worktrees/2bit-quantization-submodule-7fe1cc/results/"
           "oscar/Qwen2-VL-7B-Instruct/mlvu_v8_t4096")
PAPER = dict(max_frames_num=768, video_max_pixels=0, video_total_pixels=19267584, tar_ratio=0.5,
             compression_method="infinipot-v", load_dumped=True, low_mem_prefill="on")


def _int(bits, quantizer, block, compress, fused, recent=5):
    kw = dict(kv_bits=bits, kv_quantizer=quantizer, block_size=block, compress_frame_num=compress,
              recent_fp16_frames=recent, query_ratio=0.125, fused_kv_attn=fused)
    if quantizer == "oscar":
        kw["oscar_rotation_dir"] = ROT_DIR
    return kw


SETTINGS = {
    "fp16_6k": dict(kv_bits=16, block_size=46, compress_frame_num=34, query_ratio=0.125),
    "fp16_17k": dict(kv_bits=16, block_size=142, compress_frame_num=130, query_ratio=5.5 / 142),
}
for _fused in (True, False):
    _tag = "fused" if _fused else "torch"
    SETTINGS[f"int4_kivi_eqbudget_{_tag}"] = _int(4, "kivi", 46, 34, _fused)
    SETTINGS[f"int4_kivi_6k_{_tag}"] = _int(4, "kivi", 23, 17, _fused)
    SETTINGS[f"int2_oscar_eqbudget_{_tag}"] = _int(2, "oscar", 46, 34, _fused)
    SETTINGS[f"int2_oscar_6k_{_tag}"] = _int(2, "oscar", 17, 11, _fused)


# Accuracy-table setup (scripts/submit_dev_queue.sh): InfiniPot-V eviction (TaR + VaN + pooling) on the INT KV
# cache, FP16-equivalent budgets 3k = block 23 / compress 17 and 6k = 46 / 34, recent FP16 frames at the default
# int(query_ratio x block). These are the main efficiency settings; the ones above are the kernel-only appendix.
ACC_BUDGETS = {"3k": (23, 17), "6k": (46, 34)}
for _b, (_blk, _cmp) in ACC_BUDGETS.items():
    SETTINGS[f"acc_fp16_{_b}"] = dict(kv_bits=16, block_size=_blk, compress_frame_num=_cmp, query_ratio=0.125)
    for _fused in (True, False):
        _tag = "fused" if _fused else "torch"
        for _name, _bits, _q in (("int4_kivi", 4, "kivi"), ("int2_oscar", 2, "oscar")):
            _kw = _int(_bits, _q, _blk, _cmp, _fused)
            _kw.pop("recent_fp16_frames")
            SETTINGS[f"acc_{_name}_{_b}_{_tag}"] = _kw


def gpu_info():
    p = torch.cuda.get_device_properties(0)
    try:
        smi = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader",
                              "-i", os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0]],
                             capture_output=True, text=True, timeout=30).stdout.strip()
    except Exception:
        smi = None
    return {"name": p.name, "capability": f"{p.major}.{p.minor}", "total_mem_gib": p.total_memory / 2 ** 30,
            "nvidia_smi": smi, "host": platform.node(), "torch": torch.__version__, "cuda": torch.version.cuda}


def pick_videos(n, duration, video_list=None):
    """First question of the first n Video-MME videos of the given duration (any duration with video_list, restricted
    to the listed videos)"""
    from dataset_utils import EvalDataset
    data = EvalDataset(data_path=DATA, dataset="videomme").data
    if video_list:
        from qwen_inference_ovu import filter_by_video_list, read_video_list
        data, _ = filter_by_video_list(data, read_video_list(video_list))
    seen, out = set(), []
    for item in data:
        if (not video_list and item["duration"] != duration) or item["video"] in seen:
            continue
        seen.add(item["video"])
        out.append(item)
        if len(out) == n:
            break
    return out


def run_e2e(args):
    from dataset_utils import format_question
    from qwen_inference_ovu import OfflineVideoEval
    from quant_kv import dynamic_cache_stats

    setting = SETTINGS[args.setting]
    timings = {}

    class BenchEval(OfflineVideoEval):
        def _generation_stage(self, inputs, past_key_values, position_ids_full):
            """qwen_inference_ovu's greedy loop, timed per step, args.gen_tokens steps (EOS ignored)"""
            input_ids = inputs["input_ids"]
            vid = self.model.config.video_token_id
            inst_start = (input_ids[0] == vid).nonzero(as_tuple=True)[0][-1] + 1
            cur = input_ids[:, inst_start:]
            n_inst = cur.shape[-1]
            pos = torch.arange(n_inst, device=cur.device).expand(1, -1)
            pos = (pos + position_ids_full[0, 0, -1] + 1).unsqueeze(0).expand(3, -1, -1)
            steps, tokens = [], []
            with torch.no_grad():
                for i in range(args.gen_tokens + 1):
                    torch.cuda.synchronize()
                    t = time.perf_counter()
                    out = self.model(cur, past_key_values=past_key_values, position_ids=pos)
                    nxt = out[0][:, -1, :].argmax(dim=-1, keepdim=True)
                    torch.cuda.synchronize()
                    steps.append(time.perf_counter() - t)
                    past_key_values = out[1]
                    tokens.append(int(nxt))
                    cur, pos = nxt, pos[:, :, -1:] + 1
                    del out
            timings.update(question_prefill_s=steps[0], question_tokens=n_inst, decode_steps_s=steps[1:],
                           tokens=tokens, cache=past_key_values)
            return self.processor.tokenizer.decode(tokens, skip_special_tokens=True)

    from transformers import AutoProcessor, Qwen2VLForConditionalGeneration
    model = Qwen2VLForConditionalGeneration.from_pretrained(args.model_path, dtype="auto", device_map="cuda:0",
                                                            attn_implementation="flash_attention_2")
    processor = AutoProcessor.from_pretrained(args.model_path)
    weights_gib = torch.cuda.memory_allocated() / 2 ** 30
    ev = BenchEval(args.model_path, model=model, processor=processor, **PAPER, **setting)
    if setting.get("fused_kv_attn"):
        import fused_kv
        fused_kv.load_extension()

    records = []
    for item in pick_videos(args.videos, args.duration, args.video_list):
        rec = {"video": os.path.basename(item["video"]), "duration": item["duration"]}
        timings.clear()
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        try:
            inputs = ev.prepare_video_input(item["video"], format_question(item, "videomme"))
            rec["frames"] = int(inputs["video_grid_thw"][0, 0])
            rec["token_per_frame"] = int(inputs["video_grid_thw"][0, 1:].prod()) // 4
            ev.block_process(inputs)
            stats = dict(ev.last_stats)
            cache = timings.pop("cache")
            steps = timings["decode_steps_s"][args.warmup:]
            rec.update(
                status="ok",
                video_prefill_s=stats["prefill_time"],
                question_prefill_s=timings["question_prefill_s"],
                question_tokens=timings["question_tokens"],
                decode_ms_per_token_median=1e3 * statistics.median(steps),
                decode_ms_per_token_mean=1e3 * statistics.fmean(steps),
                decode_ms_per_token_p10=1e3 * sorted(steps)[len(steps) // 10],
                decode_ms_per_token_p90=1e3 * sorted(steps)[len(steps) * 9 // 10],
                decode_steps_timed=len(steps),
                peak_mem_allocated_gib=torch.cuda.max_memory_allocated() / 2 ** 30,
                peak_mem_reserved_gib=torch.cuda.max_memory_reserved() / 2 ** 30,
                kv_bytes_after_prefill=stats["kv_bytes"],
                retained_tokens_per_head=stats["retained_tokens_per_head"],
                retained_vision_tokens_per_head=stats["retained_vision_tokens_per_head"],
                quant_tokens_per_head=stats.get("quant_tokens_per_head", 0),
                fp16_tokens=stats["fp16_tokens"],
                tokens=timings["tokens"],
            )
            kv_end = cache.stats() if hasattr(cache, "stats") else dynamic_cache_stats(cache, stats["system_tokens"])
            rec["kv_bytes_after_decode"] = kv_end["kv_bytes"]
            if setting.get("fused_kv_attn"):
                import fused_kv
                rec["fused_aux_bytes"] = sum(fused_kv.aux_bytes(l) for l in cache.layers)
            del cache
        except torch.OutOfMemoryError as e:
            rec.update(status="OOM", error=str(e).splitlines()[0],
                       peak_mem_allocated_gib=torch.cuda.max_memory_allocated() / 2 ** 30)
        timings.clear()
        records.append(rec)
        print(json.dumps({k: v for k, v in rec.items() if k != "tokens"}), flush=True)
    return {"setting": args.setting, "config": setting, "paper_sampling": PAPER, "weights_gib": weights_gib,
            "gen_tokens": args.gen_tokens, "warmup": args.warmup, "gpu": gpu_info(), "videos": records}


# ---------------------------------------------------------------------------
# Microbenchmark: one layer's decode attention on synthetic KV
# ---------------------------------------------------------------------------

def _time(fn, iters=50, warmup=10):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(iters):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        fn()
        b.record()
        b.synchronize()
        times.append(a.elapsed_time(b))
    return statistics.median(times)


def run_micro(args):
    import fused_kv
    from quant_kv import QuantizedKVCache, attention_with_lse, kivi_quantize_keys, quantize_groups
    t_load = time.time()
    fused_kv.load_extension()
    torch.cuda.synchronize()
    startup_s = time.time() - t_load
    H, Hq, D, T, sys_len = 4, 28, 128, 120, 15
    dtype = torch.bfloat16
    scale = 1 / math.sqrt(D)
    g = torch.Generator(device="cuda").manual_seed(0)
    rows = []
    rot = torch.linalg.qr(torch.randn(2, D, D, dtype=torch.float64))[0].float()
    for quantizer, bits in (("kivi", 4), ("kivi", 2), ("oscar", 4), ("oscar", 2)):
        for n_q in (2048, 4096, 8192, 16384, 24576):
            kw = dict(oscar_rot_k=rot[:1], oscar_rot_v=rot[1:]) if quantizer == "oscar" else {}
            res = {}
            for fused in (False, True):
                cache = QuantizedKVCache(1, H, D, bits, sys_len=sys_len, quantizer=quantizer, fused_attn=fused,
                                         fp_elem_bytes=2, **kw)
                cache.frame_grid = (10, 12)
                layer = cache.layers[0]
                n_frames = -(-n_q // T) + 6
                k = (torch.randn(1, H, sys_len + n_frames * T, D, device="cuda", generator=g) * 2 + 1).to(dtype)
                v = torch.randn(1, H, sys_len + n_frames * T, D, device="cuda", generator=g).to(dtype)
                cache.update(k, v, 0)
                # Keep n_q of the old tokens: budget = FP16 part + n_q tokens (+ key groups)
                fp = 2 * H * D * 2 * (sys_len + 5 * T)
                extra = cache.kivi_group_bytes * (n_frames * T // 32) if quantizer == "kivi" else 0
                cache.compress(fp + H * cache.quant_token_bytes * n_q + extra, T, 5, "uniform", 0.0)
                q = torch.randn(1, Hq, 1, D, device="cuda", generator=g).to(dtype)
                cache.update(k[:, :, :1], v[:, :, :1], 0)
                res[fused] = _time(lambda: layer.attend(q, scale))
                n_kept, n_fp = layer.num_quant(), layer.num_fp()
                kv_bytes = layer.nbytes()
                del cache, layer, k, v
            # FlashAttention over FP16 KV with the same tokens and with the same bytes
            q16 = torch.randn(1, 1, Hq, D, device="cuda", generator=g).to(dtype)
            fa = {}
            for name, n in (("fp16_same_tokens", n_kept + n_fp), ("fp16_same_bytes", kv_bytes // (2 * H * D * 2))):
                kf = torch.randn(1, n, H, D, device="cuda", generator=g).to(dtype)
                fa[name] = _time(lambda: attention_with_lse(q16, kf, kf, True, scale))
                del kf
            row = dict(quantizer=quantizer, bits=bits, quant_tokens=n_kept, fp16_tokens=n_fp, layer_kv_bytes=kv_bytes,
                       torch_path_ms=res[False], fused_ms=res[True], speedup=res[False] / res[True], **{
                           f"{k}_ms": v for k, v in fa.items()},
                       fp16_same_bytes_tokens=kv_bytes // (2 * H * D * 2))
            if quantizer == "kivi":
                # KIVI's own kernels on the no-eviction layout (keys packed along tokens): scores GEMV, softmax,
                # value GEMV (cuda_bmm_fA_qB_outer x 2), quantized tokens only
                ext = fused_kv.load_extension()
                n = n_kept // 32 * 32
                kk = torch.randn(H, n, D, device="cuda", generator=g) * 2 + 1
                vv = torch.randn(H, n, D, device="cuda", generator=g)
                kc, ks, kz = kivi_quantize_keys(kk, bits)
                from quant_kv import unpack_codes
                qB = fused_kv.kivi_token_pack(unpack_codes(kc, bits), bits).contiguous()
                vc, vs, vz = quantize_groups(vv, bits, 32)
                vB = fused_kv.as_int32_pack(vc).transpose(1, 2).contiguous()  # [H, D / per, n]
                vs_t, vz_t = vs.transpose(1, 2).contiguous(), vz.transpose(1, 2).contiguous()
                qh = torch.randn(Hq, 1, D, device="cuda", generator=g).half()

                def kivi_two_gemv():
                    s = ext.gemv_forward_cuda_outer_dim(qh, qB, ks, kz, bits, 32, Hq, H)
                    p = torch.softmax(s.float() * scale, dim=-1).half()
                    return ext.gemv_forward_cuda_outer_dim(p, vB, vs_t, vz_t, bits, 32, Hq, H)
                row["kivi_gemv_ms"] = _time(kivi_two_gemv)
            rows.append(row)
            print(json.dumps(row), flush=True)
    return {"micro": rows, "gpu": gpu_info(), "dtype": str(dtype), "fused_startup_s": startup_s}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--setting", choices=sorted(SETTINGS))
    ap.add_argument("--micro", action="store_true")
    ap.add_argument("--model_path", default=MODEL)
    ap.add_argument("--videos", type=int, default=3)
    ap.add_argument("--duration", default="long", choices=["short", "medium", "long"])
    ap.add_argument("--video_list", default=None, help="Only these Video-MME videos (e.g. the dev subset list)")
    ap.add_argument("--gen_tokens", type=int, default=96)
    ap.add_argument("--warmup", type=int, default=16)
    ap.add_argument("--out", required=True, help="Output directory (one JSON per setting)")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    if args.micro:
        res, name = run_micro(args), "micro"
    else:
        if args.setting is None:
            ap.error("--setting or --micro")
        res, name = run_e2e(args), args.setting
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from provenance import git_info
    if isinstance(res, dict):
        res["provenance"] = git_info()
    path = os.path.join(args.out, f"{name}.json")
    with open(path, "w") as f:
        json.dump(res, f, indent=1)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
