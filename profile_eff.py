"""
Efficiency profiling for qwen_inference_ovu.py --profile_eff

Per question (written to result["profile"] and one line of <profile_out>/profile_eff.jsonl):
- Synced times of the phases (vision encode, LM block forward, KV compression, decode) and of the compression steps
  score / quantize / gather, summed over layers and compressions.
- Memory per phase: peak and allocated bytes and KV bytes (max over the calls of the phase). weights = memory
  allocated right after model load; activations = peak - weights - KV (so they also hold the inputs, recorded
  separately as inputs_bytes, and the cuBLAS workspace allocated by the first matmul). Per-layer transient memory of
  attention (peak during the call - allocated when it started).
- KV bytes per tensor group at the end of prefill (INT4: fp_residual / codes / scale_zero / pos / stats), and the KV
  tokens kept per head then (tokens_per_head).
- FLOPs (first --profile_flops_samples questions): FlopCounterMode around the whole prefill (every LM block, summed,
  with per_block entries) and one decode step, with attention forced onto the math path so it is counted, next to the
  analytic 2 * linear params * q_len + 4 * q_len * k_len * head_dim * heads * layers per block (k_len = cache length
  after the block; full rectangle, no causal discount). The FP16 measured count is block-causal and the INT measured
  count a full rectangle, so runs are compared on the analytic value ("flops_basis" in the summary).
  The math path runs --profile_flops_q_chunk queries at a time (fp32 scores [heads, chunk, k_len]); the counted
  FLOPs do not depend on that chunk.
- torch.profiler over the first question of the first --profile_torch_videos videos: self CUDA time per kernel, in
  buckets by the profiler range around the op that launched it (dequant, quantize, vision, attention, mlp, compress
  [score / gather], other). The top kernels go to <profile_out>/torch_profile_<video>.txt.

- Fused INT KV attention (--fused / --fused_kv_attn): every record, result["profile"] and the summary carry
  fused_kv_attn (bool) and, when on, fused_max_q and fused_startup_s (one-time extension load, outside the question
  timers). attn_calls counts QuantKVLayer.attend calls by path (quant_kv.ATTEND_CALLS: fused / dequant / fp16) over
  the question and per phase, fused_calls the fused ones: with fused on, an unperturbed question's decode phase
  (question prefill + generated tokens) has only fused calls, which shows the timed path is the fused kernel.
  FlopCounterMode cannot see inside the fused kernel, so the counted decode step (and a counted LM block short
  enough for the fused path) takes the dequantize + math path instead, only while counting: those questions are
  perturbed, and their decode attn_calls show num_layers dequant calls. fused_aux_bytes: the fused path's KIVI
  lookup tables at the end of prefill (not in the KV bytes, as in cache.stats()).

Questions with FLOP counting or torch.profiler have "perturbed": true; their times are slower than normal.
Nothing here runs without --profile_eff: the hooks in quant_kv.py / kvcache_utils.py are no-ops while
quant_kv.PROFILER is None.

Every record and the summary carry the run's meta, with profile_flops_q_chunk, git_commit and git_dirty added.
"""

import json
import os
import subprocess
import time
from contextlib import contextmanager

import torch
from torch.autograd.profiler import record_function
from torch.utils.flop_counter import FlopCounterMode

import quant_kv
from quant_kv import QuantKVLayer, _attention_math

# Kernel buckets, by priority: a kernel goes to the first of these ranges that encloses the op that launched it
BUCKET_RANGES = ("dequant", "quantize", "vision", "attention", "mlp", "compress")
BUCKETS = BUCKET_RANGES + ("other",)
# FP16 path while counting FLOPs: queries [a, a + FLOPS_Q_CHUNK) attend to the keys up to the last one they may see
# (causal), which fixes the counted attention FLOPs (the INT paths do the same with their attn_q_chunk)
FLOPS_Q_CHUNK = 1024
DEFAULT_FLOPS_Q_CHUNK = 1024  # --profile_flops_q_chunk: queries per math-attention step (memory only)
# Fused INT KV attention settings copied from the meta into result["profile"] and the summary (fused_kv_attn always,
# the others when it is on)
FUSED_KEYS = ("fused_kv_attn", "fused_max_q", "fused_startup_s")


def fused_settings(meta) -> dict:
    """fused_kv_attn (bool) and, when it is on, fused_max_q / fused_startup_s from a run's meta"""
    if not meta.get("fused_kv_attn"):
        return {"fused_kv_attn": False}
    return {key: meta.get(key) for key in FUSED_KEYS}


def attn_calls_since(start: dict) -> dict:
    """quant_kv.ATTEND_CALLS minus an earlier copy of it"""
    return {path: n - start.get(path, 0) for path, n in quant_kv.ATTEND_CALLS.items()}


def git_state(repo=os.path.dirname(os.path.abspath(__file__))) -> dict:
    """Commit of the code (git rev-parse HEAD) and whether tracked files differ from it"""
    def git(*args):
        return subprocess.run(["git", "-C", repo, *args], capture_output=True, text=True, check=True).stdout.strip()
    try:
        return {"git_commit": git("rev-parse", "HEAD"),
                "git_dirty": bool(git("status", "--porcelain", "--untracked-files=no"))}
    except (OSError, subprocess.CalledProcessError):
        return {"git_commit": None, "git_dirty": None}


def kv_nbytes(cache) -> int:
    """Bytes of a QuantizedKVCache or a DynamicCache (0 for None / empty)"""
    if cache is None:
        return 0
    if hasattr(cache, "nbytes"):
        return cache.nbytes()
    return sum(t.numel() * t.element_size() for layer in cache.layers
               for t in (getattr(layer, "keys", None), getattr(layer, "values", None)) if torch.is_tensor(t))


def tokens_per_head(cache):
    """KV tokens kept per KV head, mean over layers (every head of a layer keeps as many; layers could differ)"""
    lengths = [cache.get_seq_length(i) for i in range(len(cache.layers))]
    return lengths[0] if len(set(lengths)) == 1 else sum(lengths) / len(lengths)


def kv_breakdown(cache) -> dict:
    """Bytes per tensor group: INT4 / INT2 cache groups, or keys / values of a DynamicCache"""
    if hasattr(cache, "nbytes_breakdown"):
        return cache.nbytes_breakdown()
    out = {"keys": 0, "values": 0}
    for layer in cache.layers:
        for name in out:
            t = getattr(layer, name, None)
            if torch.is_tensor(t):
                out[name] += t.numel() * t.element_size()
    return out


def _math_attention(query, key, value, scaling, chunk=FLOPS_Q_CHUNK, q_chunk=None):
    """
    query [B, Hq, Sq, D], key / value [B, Hk, Sk, D] -> [B, Sq, Hq, D]: bottom-right causal attention (like
    FlashAttention) through quant_kv._attention_math, query chunk by chunk, so FlopCounterMode sees the matmuls.
    `chunk` sets which keys each query chunk is multiplied with (and so the FLOPs); `q_chunk` splits it further
    without changing them.
    """
    q, k, v = query.transpose(1, 2), key.transpose(1, 2), value.transpose(1, 2)
    sq, sk = q.shape[1], k.shape[1]
    outs = []
    for a in range(0, sq, chunk):
        b = min(sq, a + chunk)
        kv_end = sk - (sq - b)
        out, _ = _attention_math(q[:, a:b], k[:, :kv_end], v[:, :kv_end], True, scaling, q_chunk)
        outs.append(out.to(query.dtype))
    return outs[0] if len(outs) == 1 else torch.cat(outs, dim=1)


def kernel_buckets(events) -> tuple:
    """
    Self device time (us) of every kernel in a torch.profiler event list, attributed to BUCKETS
    Returns (bucket -> us, {(kernel, bucket): [us, calls]})
    """
    buckets = dict.fromkeys(BUCKETS, 0.0)
    kernels = {}
    for evt in events:
        if not evt.kernels:
            continue
        ranges = set()
        e = evt
        while e is not None:
            ranges.add(e.name)
            e = e.cpu_parent
        bucket = next((b for b in BUCKET_RANGES if b in ranges), "other")
        for k in evt.kernels:
            buckets[bucket] += k.duration
            entry = kernels.setdefault((k.name, bucket), [0.0, 0])
            entry[0] += k.duration
            entry[1] += 1
    return buckets, kernels


def kernel_table(kernels, total_us, rows=30) -> str:
    lines = [f"{'kernel':<100} {'bucket':<10} {'calls':>8} {'total ms':>10} {'share':>7}"]
    for (name, bucket), (us, calls) in sorted(kernels.items(), key=lambda kv: -kv[1][0])[:rows]:
        share = us / total_us if total_us else 0.0
        lines.append(f"{name[:100]:<100} {bucket:<10} {calls:>8} {us / 1e3:>10.3f} {share:>7.2%}")
    return "\n".join(lines)


class EffProfiler:
    """See the module docstring. One instance per run; install() hooks it into quant_kv and the model."""

    def __init__(self, model, out_dir, weights_bytes=None, torch_videos=3, flops_samples=3, meta=None,
                 flops_q_chunk=DEFAULT_FLOPS_Q_CHUNK):
        if flops_q_chunk < 1:
            raise ValueError(f"flops_q_chunk must be >= 1, got {flops_q_chunk}")
        self.model = model
        self.cuda = torch.cuda.is_available()
        self.out_dir = out_dir
        os.makedirs(out_dir, exist_ok=True)
        self.jsonl_path = os.path.join(out_dir, "profile_eff.jsonl")
        self.weights_bytes = weights_bytes if weights_bytes is not None else (
            torch.cuda.memory_allocated() if self.cuda else None)
        self.torch_videos = torch_videos
        self.flops_samples = flops_samples
        self.flops_q_chunk = flops_q_chunk
        self.meta = {**(meta or {}), "profile_flops_q_chunk": flops_q_chunk, **git_state()}
        self.meta.update(fused_settings(self.meta))

        lm = model.model.language_model
        text_config = getattr(model.config, "text_config", model.config)
        self.num_layers = len(lm.layers)
        self.num_heads = text_config.num_attention_heads
        self.head_dim = text_config.hidden_size // text_config.num_attention_heads
        self.lm_linear_params = sum(m.weight.numel() for m in lm.layers.modules() if isinstance(m, torch.nn.Linear))
        self.lm_head_params = model.lm_head.weight.numel()
        self._lm_attn = {id(layer.self_attn): i for i, layer in enumerate(lm.layers)}
        self._mlps = [layer.mlp for layer in lm.layers]

        self.sample = None
        self._peaks = []  # open memory scopes: [max allocated, max reserved] seen before peak resets inside them
        self._samples_started = 0
        self._torch_videos_done = set()
        self._torch_prof = None
        self._hooks = []
        self._mlp_ranges = []
        self._attention_originals = {}

    # -- installation ---------------------------------------------------------
    def install(self):
        from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS, AttentionInterface
        quant_kv.PROFILER = self
        for mlp in self._mlps:
            self._hooks.append(mlp.register_forward_pre_hook(self._mlp_enter))
            self._hooks.append(mlp.register_forward_hook(self._mlp_exit))
        for name in ("flash_attention_2", "sdpa"):
            original = ALL_ATTENTION_FUNCTIONS[name]
            self._attention_originals[name] = original
            AttentionInterface.register(name, self._wrap_attention(original))
        return self

    def close(self):
        """Undo install()"""
        from transformers.modeling_utils import AttentionInterface
        for hook in self._hooks:
            hook.remove()
        self._hooks = []
        for name, original in self._attention_originals.items():
            AttentionInterface.register(name, original)
        self._attention_originals = {}
        if quant_kv.PROFILER is self:
            quant_kv.PROFILER = None

    def _mlp_enter(self, module, args):
        rf = record_function("mlp")
        rf.__enter__()
        self._mlp_ranges.append(rf)

    def _mlp_exit(self, module, args, output):
        self._mlp_ranges.pop().__exit__(None, None, None)

    def _wrap_attention(self, original):
        prof = self

        def forward(module, query, key, value, attention_mask, *args, **kwargs):
            layer = prof._lm_attn.get(id(module))
            with record_function("attention"):
                # Vision tower; QuantKVLayer.attend measures its own transient memory
                if layer is None or isinstance(key, QuantKVLayer):
                    return original(module, query, key, value, attention_mask, *args, **kwargs)
                with prof.attend_scope(layer):
                    if quant_kv.FORCE_MATH_ATTENTION:
                        scaling = kwargs.get("scaling")
                        scaling = module.scaling if scaling is None else scaling
                        return _math_attention(query, key, value, scaling, q_chunk=prof.flops_q_chunk), None
                    return original(module, query, key, value, attention_mask, *args, **kwargs)

        # install_quant_attention must still see whether the function underneath is its own wrapper
        forward._quant_kv_original = getattr(original, "_quant_kv_original", None)
        return forward

    # -- memory scopes --------------------------------------------------------
    def _sync(self):
        if self.cuda:
            torch.cuda.synchronize()

    def _reset_peak(self):
        """reset_peak_memory_stats, keeping the peaks so far in every open scope"""
        alloc, res = torch.cuda.max_memory_allocated(), torch.cuda.max_memory_reserved()
        for p in self._peaks:
            p[0], p[1] = max(p[0], alloc), max(p[1], res)
        torch.cuda.reset_peak_memory_stats()

    def _open_scope(self):
        self._reset_peak()
        self._peaks.append([0, 0])

    def _close_scope(self):
        p = self._peaks.pop()
        return max(p[0], torch.cuda.max_memory_allocated()), max(p[1], torch.cuda.max_memory_reserved())

    @contextmanager
    def attend_scope(self, layer: int):
        """Transient memory of one attention call of `layer`; keeps the max per layer"""
        if not self.cuda or self.sample is None:
            yield
            return
        self._open_scope()
        base = torch.cuda.memory_allocated()
        try:
            yield
        finally:
            peak, _ = self._close_scope()
            transient = self.sample["transient"]
            transient[layer] = max(transient.get(layer, 0), peak - base)

    # -- regions inside the compression (quant_kv.profile_begin / profile_end) ----
    def region_begin(self, name: str, timed: bool):
        rf = record_function(name)
        rf.__enter__()
        t0 = None
        if timed:
            self._sync()
            t0 = time.perf_counter()
        return name, rf, t0

    def region_end(self, region):
        name, rf, t0 = region
        if t0 is not None:
            self._sync()
            if self.sample is not None:
                times = self.sample["compress_steps_s"]
                times[name] = times.get(name, 0.0) + time.perf_counter() - t0
        rf.__exit__(None, None, None)

    # -- per-sample phases ----------------------------------------------------
    @contextmanager
    def phase(self, name: str, cache=None):
        """Synced time, peak / allocated memory and KV bytes of one call of a phase (vision, lm_block, compress, decode)"""
        s = self.sample
        if s is None:
            yield
            return
        self._sync()
        kv_before = 0
        if self.cuda:
            if s["inputs_bytes"] is None:
                s["inputs_bytes"] = torch.cuda.memory_allocated() - self.weights_bytes
            kv_before = kv_nbytes(cache)
            self._open_scope()
        calls0 = dict(quant_kv.ATTEND_CALLS)
        t0 = time.perf_counter()
        with record_function(name):
            yield
        self._sync()
        rec = s["phases"].setdefault(name, {"count": 0, "time_s": 0.0})
        rec["count"] += 1
        rec["time_s"] += time.perf_counter() - t0
        calls = rec.setdefault("attn_calls", dict.fromkeys(quant_kv.ATTEND_CALLS, 0))
        for path, n in attn_calls_since(calls0).items():
            calls[path] = calls.get(path, 0) + n
        if self.cuda:
            peak, _ = self._close_scope()
            kv = max(kv_before, kv_nbytes(cache))
            for key, value in (("peak_bytes", peak), ("alloc_bytes", torch.cuda.memory_allocated()),
                               ("kv_bytes", kv), ("activation_bytes", peak - self.weights_bytes - kv)):
                rec[key] = max(rec.get(key, value), value)

    @contextmanager
    def flops(self, kind: str, measure: bool, cache, q_len: int):
        """
        FlopCounterMode in a FLOPs sample around every call of `kind` "block" with `measure`, summed into
        s["flops"]["block"] (per_block keeps each one), and around the first call of "decode" with `measure`
        """
        s = self.sample
        if s is None or not measure or not s["count_flops"] or (kind == "decode" and kind in s["flops"]):
            yield
            return
        counter = FlopCounterMode(display=False)
        quant_kv.FORCE_MATH_ATTENTION, quant_kv.MATH_Q_CHUNK = True, self.flops_q_chunk
        try:
            with counter:
                yield
        finally:
            quant_kv.FORCE_MATH_ATTENTION, quant_kv.MATH_Q_CHUNK = False, None
        k_len = cache.get_seq_length()
        linear = 2 * (self.lm_linear_params + (self.lm_head_params if kind == "decode" else 0)) * q_len
        attention = 4 * q_len * k_len * self.head_dim * self.num_heads * self.num_layers
        rec = {
            "measured": counter.get_total_flops(),
            "analytic": linear + attention,
            "analytic_linear": linear,
            "analytic_attention": attention,
            "measured_by_op": {str(op): n for op, n in counter.get_flop_counts().get("Global", {}).items()},
            "q_len": q_len,
            "k_len": k_len,
        }
        if kind == "decode":
            s["flops"][kind] = rec
            return
        # Whole prefill: q_len is the total over blocks, k_len the cache length after the last one
        total = s["flops"].setdefault(kind, {
            "measured": 0, "analytic": 0, "analytic_linear": 0, "analytic_attention": 0, "measured_by_op": {},
            "q_len": 0, "k_len": None, "num_blocks": 0, "per_block": []})
        for key in ("measured", "analytic", "analytic_linear", "analytic_attention", "q_len"):
            total[key] += rec[key]
        for op, n in rec["measured_by_op"].items():
            total["measured_by_op"][op] = total["measured_by_op"].get(op, 0) + n
        total["k_len"] = k_len
        total["num_blocks"] += 1
        total["per_block"].append({key: rec[key] for key in ("q_len", "k_len", "measured", "analytic")})

    def kv_snapshot(self, cache):
        """KV bytes per tensor group and KV tokens kept per head at the end of prefill"""
        if self.sample is not None:
            self.sample["kv_breakdown_bytes"] = kv_breakdown(cache)
            self.sample["tokens_per_head"] = tokens_per_head(cache)
            if getattr(cache, "fused_attn", False):
                import fused_kv
                self.sample["fused_aux_bytes"] = sum(fused_kv.aux_bytes(layer) for layer in cache.layers)

    # -- sample lifecycle -----------------------------------------------------
    def begin_sample(self, data_item):
        video = data_item["video"]
        self.sample = {
            "inputs_bytes": None, "phases": {}, "compress_steps_s": {}, "transient": {}, "flops": {},
            "kv_breakdown_bytes": None, "tokens_per_head": None, "fused_aux_bytes": None,
            "count_flops": self._samples_started < self.flops_samples, "attn_calls0": dict(quant_kv.ATTEND_CALLS),
        }
        self._samples_started += 1
        if self.cuda:
            self._open_scope()
        self._torch_prof = None
        if len(self._torch_videos_done) < self.torch_videos and video not in self._torch_videos_done:
            self._torch_videos_done.add(video)
            activities = [torch.profiler.ProfilerActivity.CPU]
            if self.cuda:
                activities.append(torch.profiler.ProfilerActivity.CUDA)
            self._torch_prof = torch.profiler.profile(activities=activities)
            self._torch_prof.__enter__()

    def end_sample(self, result):
        """Fill result["profile"] (and the whole-question peak memory, which the phase resets would hide); append it
        to profile_eff.jsonl"""
        s, self.sample = self.sample, None
        torch_profile = None
        if self._torch_prof is not None:
            self._torch_prof.__exit__(None, None, None)
            torch_profile = self._summarize_torch_profile(self._torch_prof, result["video_name"])
            self._torch_prof = None

        phases = s["phases"]
        steps = s["compress_steps_s"]
        attn_calls = attn_calls_since(s["attn_calls0"])
        profile = {
            **fused_settings(self.meta),
            "attn_calls": attn_calls,
            "fused_calls": attn_calls["fused"],
            "weights_bytes": self.weights_bytes,
            "inputs_bytes": s["inputs_bytes"],
            "time_s": {
                "prefill": result.get("prefill_time"),
                "decode": result.get("decode_time"),
                **{name: phases[name]["time_s"] for name in ("vision", "lm_block", "compress") if name in phases},
                **{name: steps.get(name, 0.0) for name in ("score", "quantize", "gather")},
            },
            "num_compressions": phases.get("compress", {}).get("count", 0),
            "phases": phases,
            "kv_breakdown_bytes": s["kv_breakdown_bytes"],
            "tokens_per_head": s["tokens_per_head"],
            **({"fused_aux_bytes": s["fused_aux_bytes"]} if s["fused_aux_bytes"] is not None else {}),
            "flops": s["flops"] or None,
            "torch_profile": torch_profile,
            "perturbed": bool(s["flops"]) or torch_profile is not None,
        }
        if self.cuda:
            peak, peak_reserved = self._close_scope()
            per_layer = [s["transient"].get(i) for i in range(self.num_layers)]
            profile.update(
                peak_bytes=peak,
                peak_reserved_bytes=peak_reserved,
                kv_bytes=max((p["kv_bytes"] for p in phases.values()), default=0),
                activation_bytes=max((p["activation_bytes"] for p in phases.values()), default=None),
                transient_bytes=max((t for t in per_layer if t is not None), default=None),
                transient_bytes_per_layer=per_layer,
            )
            result["peak_mem_allocated_gib"] = peak / 2 ** 30
            result["peak_mem_reserved_gib"] = peak_reserved / 2 ** 30
        result["profile"] = profile

        record = {**self.meta, **{k: result.get(k) for k in (
            "video_name", "question", "duration", "task_type", "is_correct", "frame_count", "token_per_frame")},
            "profile": profile}
        with open(self.jsonl_path, "a") as f:
            f.write(json.dumps(record) + "\n")

    def _summarize_torch_profile(self, prof, video_name) -> dict:
        events = prof.events()
        buckets, kernels = kernel_buckets(events)
        total = sum(buckets.values())
        path = os.path.join(self.out_dir, f"torch_profile_{video_name}.txt")
        with open(path, "w") as f:
            f.write(f"Self device time by kernel (top 30 of {len(kernels)}), total {total / 1e3:.3f} ms\n")
            f.write("buckets: " + ", ".join(f"{b} {us / total if total else 0:.2%}" for b, us in buckets.items()))
            f.write("\n\n" + kernel_table(kernels, total) + "\n\n")
            sort_by = "self_cuda_time_total" if self.cuda else "self_cpu_time_total"
            f.write(prof.key_averages().table(sort_by=sort_by, row_limit=30) + "\n")
        return {
            "total_device_us": total,
            "buckets_us": buckets,
            "shares": {b: us / total for b, us in buckets.items()} if total else {},
            "table": path,
        }

    def write_summary(self):
        """profile_eff_summary.json: summarize_records over every line of profile_eff.jsonl"""
        with open(self.jsonl_path) as f:
            records = [json.loads(line) for line in f if line.strip()]
        summary = {"weights_bytes": self.weights_bytes, **fused_settings(self.meta), "meta": self.meta,
                   "settings": summarize_records(records)}
        path = os.path.join(self.out_dir, "profile_eff_summary.json")
        with open(path, "w") as f:
            json.dump(summary, f, indent=2)
        return path


# ---------------------------------------------------------------------------
# Aggregation (also used by scripts/summarize_profile_eff.py)
# ---------------------------------------------------------------------------

GIB = 2 ** 30


def _mean(values):
    values = [v for v in values if v is not None]
    return sum(values) / len(values) if values else None


def _max(values):
    values = [v for v in values if v is not None]
    return max(values) if values else None


def summarize_records(records) -> dict:
    """
    Per setting (record["setting"]): mean / max of memory in GiB, mean times (over unperturbed questions when there
    are any), kernel bucket shares (torch.profiler questions), measured vs analytic FLOPs (block: whole prefill),
    accuracy; block_count (prefill LM blocks), compression_count and tokens_per_head are means over all questions.
    Fused INT KV attention: fused_kv_attn ("mixed" if the setting's records differ), fused_max_q, fused_startup_s
    (None when off); fused_calls (per question, all questions) and decode_fused_calls / decode_dequant_calls (decode
    phase, timed questions) as means; None for records written before they were recorded.
    """
    groups = {}
    for r in records:
        groups.setdefault(r.get("setting") or "?", []).append(r)
    out = {}
    for setting, rs in groups.items():
        profs = [r["profile"] for r in rs]
        row = {"n": len(rs), "accuracy": sum(bool(r.get("is_correct")) for r in rs) / len(rs),
               "kv_bits": rs[0].get("kv_bits")}
        fused = {bool(r.get("fused_kv_attn")) for r in rs}
        row["fused_kv_attn"] = fused.pop() if len(fused) == 1 else "mixed"
        for key in ("fused_max_q", "fused_startup_s"):
            row[key] = next((r[key] for r in rs if r.get("fused_kv_attn") and r.get(key) is not None), None)
        for key in ("weights", "kv", "activation", "transient", "peak"):
            values = [p.get(f"{key}_bytes") for p in profs]
            values = [v / GIB for v in values if v is not None]
            row[f"{key}_gib_mean"], row[f"{key}_gib_max"] = _mean(values), _max(values)
        timed = [p for p in profs if not p.get("perturbed")] or profs
        row["timed_n"] = len(timed)
        for key in ("prefill", "decode", "vision", "lm_block", "compress", "score", "quantize", "gather"):
            row[f"{key}_s"] = _mean([p["time_s"].get(key) for p in timed])
        row["num_compressions"] = _mean([p.get("num_compressions") for p in timed])
        row["block_count"] = _mean([p["phases"].get("lm_block", {}).get("count") for p in profs])
        row["compression_count"] = _mean([p.get("num_compressions") for p in profs])
        row["tokens_per_head"] = _mean([p.get("tokens_per_head") for p in profs])
        row["fused_calls"] = _mean([p.get("fused_calls") for p in profs])
        for path in ("fused", "dequant"):
            row[f"decode_{path}_calls"] = _mean([p["phases"].get("decode", {}).get("attn_calls", {}).get(path)
                                                 for p in timed])
        torch_profs = [p["torch_profile"] for p in profs if p.get("torch_profile")]
        row["torch_n"] = len(torch_profs)
        for bucket in BUCKETS:
            row[f"{bucket}_share"] = _mean([t["shares"].get(bucket) for t in torch_profs])
        for kind in ("block", "decode"):
            fl = [p["flops"][kind] for p in profs if p.get("flops") and kind in p["flops"]]
            if kind == "block":
                # Records from before the whole-prefill count hold one block (no num_blocks): kept out of the means
                row["block_flops_legacy_single_block_n"] = sum("num_blocks" not in f for f in fl)
                fl = [f for f in fl if "num_blocks" in f]
            row[f"{kind}_flops_n"] = len(fl)
            row[f"{kind}_flops_measured"] = _mean([f["measured"] for f in fl])
            row[f"{kind}_flops_analytic"] = _mean([f["analytic"] for f in fl])
            row[f"{kind}_flops_ratio"] = _mean([f["measured"] / f["analytic"] for f in fl if f["analytic"]])
            if kind == "block":
                row["block_flops_num_blocks"] = _mean([f.get("num_blocks") for f in fl])
        row["flops_basis"] = "analytic_full_rectangle"
        out[setting] = row
    return out
