"""
Tests for the INT KV selection ablations (--tar / --van / --uniform_select with --kv_bits 4 / 2; docs/ablation_notes.md)

    python -m pytest tests/test_int4_ablation.py -q

- Defaults are bit-identical to main 6668085 (tests/reference/ref_quant_kv_main.py, the code of baseline job 112986): the
  InfiniPot-V scores and selected indices, every stored tensor after a series of compressions (minmax / kivi / oscar,
  with and without adaptive pooling) and the whole INT prefill of OfflineVideoEval.
- tar off = the ranking of the reference with the whole past budget on VaN (tar_share 0); van off = the reference's
  TaR-only ranking (tar_share 1), adaptive pooling has no effect; uniform = evenly spaced candidates, no scores.
- Every mode keeps the same byte budget. minmax: exactly the same number of tokens. kivi: the same number while the
  kept tokens hold the same key groups, otherwise fewer for the mode that spreads over more groups (never more bytes).
CPU only.
"""

import os
import sys
from unittest import mock

import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import vkv.quant_kv as quant_kv  # noqa: E402
import tests.reference.ref_quant_kv_main as ref  # noqa: E402
from tests.reference.ref_qwen_inference_ovu_main import RefPrefill  # noqa: E402
from vkv.quant_kv import QuantizedKVCache  # noqa: E402
from test_quant_kv import tiny_inputs, tiny_qwen25vl  # noqa: E402

SYS, H, D, ROWS, COLS, R = 3, 2, 64, 4, 5, 2
T = ROWS * COLS
QUANTIZERS = ("minmax", "kivi", "oscar")
# (tar, van, method) of each selection mode
MODES = {
    "tar+van": (True, True, "infinipot-v"),
    "tar": (True, False, "infinipot-v"),  # (A) VaN off
    "van": (False, True, "infinipot-v"),  # (B) TaR off
    "uniform": (True, True, "uniform"),  # (C)
}


def _rotations(L, seed):
    g = torch.Generator().manual_seed(seed)
    return torch.linalg.qr(torch.randn(L, D, D, generator=g))[0].contiguous()


def _kwargs(quantizer, pool, L):
    kw = dict(use_flash=False, adaptive_pooling=pool, quantizer=quantizer, track_core=True)
    if quantizer == "kivi":
        kw["kivi_residual"] = R * T  # the R recent frames cover KIVI's residual
    if quantizer == "oscar":
        kw.update(oscar_rot_k=_rotations(L, 1), oscar_rot_v=_rotations(L, 2))
    return kw


def _new_cache(module, quantizer="kivi", pool=True, L=4, bits=4, **kw):
    cache = module.QuantizedKVCache(L, H, D, bits, sys_len=SYS, **{**_kwargs(quantizer, pool, L), **kw})
    cache.frame_grid = (ROWS, COLS)
    return cache


def _stream(L, n, seed):
    """Per layer (k, v) fp16 [1, H, n, D]: keys with a shared offset (like Qwen2's k_proj bias), values of varied norm"""
    g = torch.Generator().manual_seed(seed)
    out = []
    for _ in range(L):
        k = torch.randn(1, H, n, D, generator=g) + 0.5
        v = torch.randn(1, H, n, D, generator=g) * torch.rand(1, H, n, 1, generator=g) * 2
        out.append((k.half(), v.half()))
    return out


def _feed(cache, stream, start, end):
    for l, (k, v) in enumerate(stream):
        cache.update(k[:, :, start:end], v[:, :, start:end], l)


def _target(cache, frames):
    return (SYS + frames * T) * cache.fp16_token_bytes


# Blocks of frames fed after the first one and the compression target (frames) before each
SCHEDULE = [(8, 4), (4, 4), (6, 5), (4, 4), (6, 4)]


def _run_schedule(caches, method="infinipot-v", tar_share=0.3, seed=0, check=None):
    """Feed the same stream to every cache and compress them alike; check(step, targets) after each compression"""
    L = len(caches[0].layers)
    n_frames = 12 + sum(block for block, _ in SCHEDULE)
    stream = _stream(L, SYS + n_frames * T, seed)
    end = SYS + 12 * T
    for cache in caches:
        _feed(cache, stream, 0, end)
    for step, (block, frames) in enumerate(SCHEDULE):
        target = _target(caches[0], frames)
        methods = method if isinstance(method, (list, tuple)) else [method] * len(caches)
        for cache, m in zip(caches, methods):
            assert cache.compress(target, T, R, m, tar_share)
            assert cache.nbytes() <= target
        if check is not None:
            check(step, target)
        for cache in caches:
            _feed(cache, stream, end, end + block * T)
        end += block * T


def _assert_same_state(a, b):
    for la, lb in zip(a.layers, b.layers):
        for ta, tb in zip(la._tensors(), lb._tensors()):
            assert (ta is None) == (tb is None)
            if ta is not None:
                assert ta.dtype == tb.dtype and torch.equal(ta, tb)
        assert (la.seen, la.fp_carry) == (lb.seen, lb.fp_carry)
        assert (la.core_mask is None) == (lb.core_mask is None)
        if la.core_mask is not None:
            assert torch.equal(la.core_mask, lb.core_mask)


def _candidates(layer, recent_frames=R):
    """Arguments of _infinipot_score / _select for the next compression of a non-KIVI-carry layer"""
    s = layer.cache.sys_len
    n_vis = layer.num_fp() - s - layer.fp_carry
    n_old = layer.fp_carry + n_vis - recent_frames * T
    old_k, old_v = layer.fp_k[:, :, s:s + n_old], layer.fp_v[:, :, s:s + n_old]
    first = layer.seen - (layer.num_fp() - s)
    old_pos = torch.arange(first, first + n_old, dtype=torch.int32).view(1, 1, -1).expand(1, H, -1)
    all_pos = old_pos if layer.num_quant() == 0 else torch.cat([layer.pos, old_pos], dim=2)
    return old_k, old_v, all_pos, layer.fp_k[:, :, s + n_old:], recent_frames, T


# ---------------------------------------------------------------------------
# Defaults are bit-identical to the reference (main 6668085)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("quantizer", QUANTIZERS)
@pytest.mark.parametrize("pool", [False, True])
@pytest.mark.parametrize("bits", [4, 2])
def test_default_compressions_match_reference(quantizer, pool, bits):
    """Every stored tensor (codes, scales, positions, key groups, FP16 part, core mask) equals the reference's after
    each compression of a stream that evicts stored tokens; 4 layers cover every pooling (3D, 2D, 1D, none)"""
    new, old = _new_cache(quant_kv, quantizer, pool, bits=bits), _new_cache(ref, quantizer, pool, bits=bits)
    assert (new.tar, new.van) == (True, True)
    _run_schedule([new, old], check=lambda step, target: _assert_same_state(new, old))


@pytest.mark.parametrize("quantizer", QUANTIZERS)
@pytest.mark.parametrize("method", ["infinipot-v-coverage", "infinipot-v-randextra", "uniform", "swa"])
def test_default_other_methods_match_reference(quantizer, method):
    new, old = _new_cache(quant_kv, quantizer, True, seed=4), _new_cache(ref, quantizer, True, seed=4)
    _run_schedule([new, old], method=method, check=lambda step, target: _assert_same_state(new, old))


@pytest.mark.parametrize("quantizer", ["minmax", "kivi"])
@pytest.mark.parametrize("pool", [False, True])
@pytest.mark.parametrize("tar_share", [0.0, 0.3, 1.0])
def test_default_scores_and_indices_match_reference(quantizer, pool, tar_share):
    """_infinipot_score (VaN, pooled, TaR +inf) and _select are identical, on fresh FP16 candidates and on stored
    (dequantized) ones"""
    new, old = _new_cache(quant_kv, quantizer, pool), _new_cache(ref, quantizer, pool)
    stream = _stream(4, SYS + 30 * T, 3)
    for cache in (new, old):
        _feed(cache, stream, 0, SYS + 14 * T)
    for round_ in range(2):
        for ln, lo in zip(new.layers, old.layers):
            args = _candidates(ln)
            n_cand = args[2].shape[2]
            for keep in (1, n_cand // 3, n_cand - 1):
                score_new = ln._infinipot_score(keep, tar_share, *args)
                score_old = lo._infinipot_score(keep, tar_share, *_candidates(lo))
                assert score_new.dtype == score_old.dtype and torch.equal(score_new, score_old)
                sel_new = ln._select(keep, "infinipot-v", tar_share, *args)
                assert torch.equal(sel_new, lo._select(keep, "infinipot-v", tar_share, *_candidates(lo)))
        # Second round: with stored (quantized) tokens among the candidates
        for cache in (new, old):
            cache.compress(_target(cache, 6), T, R, "infinipot-v", tar_share)
            _feed(cache, stream, SYS + 14 * T, SYS + 22 * T)
        _assert_same_state(new, old)


# ---------------------------------------------------------------------------
# Semantics of each ablation
# ---------------------------------------------------------------------------

def _scores(quantizer, pool, **flags):
    """(new layer with flags, reference layer, candidate args) after one compression, same state"""
    new, old = _new_cache(quant_kv, quantizer, pool, **flags), _new_cache(ref, quantizer, pool)
    stream = _stream(4, SYS + 30 * T, 5)
    for cache in (new, old):
        _feed(cache, stream, 0, SYS + 12 * T)
        cache.compress(_target(cache, 6), T, R, "infinipot-v", 0.3)
        _feed(cache, stream, SYS + 12 * T, SYS + 20 * T)
    return new, old


@pytest.mark.parametrize("quantizer", ["minmax", "kivi"])
@pytest.mark.parametrize("pool", [False, True])
def test_tar_off_is_van_only(quantizer, pool):
    """tar off: whatever the TaR share, the reference's ranking with tar_share 0 (pooled VaN, no +inf)"""
    new, old = _scores(quantizer, pool, tar=False)
    for ln, lo in zip(new.layers, old.layers):
        args, n = _candidates(ln), _candidates(ln)[2].shape[2]
        for keep in (n // 4, n // 2):
            score = ln._infinipot_score(keep, 0.4, *args)
            assert torch.isfinite(score).all()
            assert torch.equal(score, lo._infinipot_score(keep, 0.0, *_candidates(lo)))
            assert torch.equal(ln._select(keep, "infinipot-v", 0.4, *args),
                               lo._select(keep, "infinipot-v", 0.0, *_candidates(lo)))


@pytest.mark.parametrize("quantizer", ["minmax", "kivi"])
@pytest.mark.parametrize("pool", [False, True])
def test_van_off_is_tar_only(quantizer, pool):
    """van off: the top `keep` by TaR, i.e. the reference's selection with tar_share 1, pooled or not"""
    new, old = _scores(quantizer, pool, van=False)
    for ln, lo in zip(new.layers, old.layers):
        args, n = _candidates(ln), _candidates(ln)[2].shape[2]
        for keep in (n // 4, n // 2):
            score = ln._infinipot_score(keep, 0.4, *args)
            assert int((score == float("inf")).sum()) == H * keep and int((score == 0).sum()) == H * (n - keep)
            sel = ln._select(keep, "infinipot-v", 0.4, *args).sort(dim=2).values
            expected = lo._select(keep, "infinipot-v", 1.0, *_candidates(lo)).sort(dim=2).values
            assert torch.equal(sel, expected)


# track_core off: the core mask records what pooled InfiniPot-V would keep, a diagnostic that pooling does change

def test_van_off_pooling_has_no_effect():
    caches = [_new_cache(quant_kv, "kivi", pool, van=False, track_core=False) for pool in (False, True)]
    _run_schedule(caches, check=lambda step, target: _assert_same_state(*caches))


def test_uniform_pooling_has_no_effect_and_is_evenly_spaced():
    caches = [_new_cache(quant_kv, "minmax", pool, track_core=False) for pool in (False, True)]
    _run_schedule(caches, method="uniform", check=lambda step, target: _assert_same_state(*caches))
    layer = caches[0].layers[0]
    args = _candidates(layer)
    n = args[2].shape[2]
    keep = n // 3
    sel = layer._select(keep, "uniform", 0.3, *args)
    order = args[2].argsort(dim=2)
    picks = torch.tensor([int(i * n / keep) for i in range(keep)])
    assert torch.equal(sel, order[:, :, picks])


def test_van_off_needs_tar_queries():
    cache = _new_cache(quant_kv, "minmax", True, van=False)
    layer = cache.layers[0]
    _feed(cache, _stream(len(cache.layers), SYS + 8 * T, 0), 0, SYS + 8 * T)
    with pytest.raises(ValueError, match="TaR queries"):
        layer._infinipot_score(10, 0.3, *_candidates(layer, recent_frames=0))


def test_tar_and_van_both_off_rejected():
    with pytest.raises(ValueError, match="uniform"):
        _new_cache(quant_kv, "kivi", True, tar=False, van=False)


# ---------------------------------------------------------------------------
# Same budget in every mode
# ---------------------------------------------------------------------------

def _mode_caches(quantizer, pool=True):
    return [_new_cache(quant_kv, quantizer, pool, tar=tar, van=van) for tar, van, _ in MODES.values()]


def test_same_budget_minmax_same_token_count():
    """minmax: the bytes depend on the token count only, so every mode keeps exactly the same tokens per head"""
    caches = _mode_caches("minmax")
    counts = []

    def check(step, target):
        n = [[layer.num_quant() for layer in cache.layers] for cache in caches]
        assert all(c == n[0] for c in n), n
        assert len({cache.nbytes() for cache in caches}) == 1
        layer = caches[0].layers[0]
        fp = 2 * H * D * 2 * (SYS + R * T) + sum(t.numel() * t.element_size() for t in (layer.k_mean, layer.k_std))
        assert n[0][0] == (target // len(caches[0].layers) - fp) // (H * caches[0].quant_token_bytes)
        counts.append(n[0][0])

    _run_schedule(caches, method=[m for _, _, m in MODES.values()], check=check)
    assert len(counts) == len(SCHEDULE) and min(counts) > 0


def test_same_budget_kivi():
    """kivi: every mode gets the same byte budget and starts its fit from the same token count, min(candidates,
    budget // token bytes); the count kept is then fitted to the bytes of the tokens and of the key groups they hold,
    which depend on the tokens chosen (tests/test_kivi.py: spread-out tokens hold more groups). Never more bytes than
    the target."""
    caches = _mode_caches("kivi")
    owner = {id(layer): i for i, cache in enumerate(caches) for layer in cache.layers}
    requests = [[] for _ in caches]
    select = quant_kv.QuantKVLayer._select

    def spy(layer, keep, method, tar_share, old_k, old_v, all_pos, *args, **kwargs):
        requests[owner[id(layer)]].append((layer.layer_idx, keep, all_pos.shape[2]))
        return select(layer, keep, method, tar_share, old_k, old_v, all_pos, *args, **kwargs)

    def check(step, target):
        per_layer = target // len(caches[0].layers)
        caps = []
        for cache, calls in zip(caches, requests):
            first = {}
            for layer_idx, keep, n_cand in calls:  # first request of each layer in this compression
                first.setdefault(layer_idx, (keep, n_cand))
            calls.clear()
            assert sorted(first) == list(range(len(cache.layers)))
            for layer in cache.layers:
                assert layer.nbytes() <= per_layer
                assert 0 < layer.num_quant() <= first[layer.layer_idx][0]
                cap = (per_layer - 2 * H * D * 2 * layer.num_fp()) // (H * cache.quant_token_bytes)
                keep, n_cand = first[layer.layer_idx]
                assert keep == min(n_cand, cap)
                caps.append(cap)
        assert len(set(caps)) == 1  # the same token budget in every mode and layer

    with mock.patch.object(quant_kv.QuantKVLayer, "_select", spy):
        _run_schedule(caches, method=[m for _, _, m in MODES.values()], check=check)


# ---------------------------------------------------------------------------
# OfflineVideoEval (--kv_bits 4 --kv_quantizer kivi --adaptive_pooling, as baseline job 112986)
# ---------------------------------------------------------------------------

REF_METHODS = ("compress", "kivi_plan", "_compress_kivi", "_kivi_fit", "_candidate_chunks", "_select",
               "_infinipot_score", "_pool_van", "_cells", "_coverage_fill", "_mark_core")


@pytest.fixture(scope="module")
def tiny():
    from vkv.qwen_inference_ovu import OfflineVideoEval
    return OfflineVideoEval, tiny_qwen25vl()


def _evaluator(tiny, kv_bits=4, **kw):
    Eval, model = tiny
    kw = {"block_size": 8, "compress_frame_num": 6, "compression_method": "infinipot-v", "kv_quantizer": "kivi",
          "adaptive_pooling": True, "kivi_residual": 72, "tar_ratio": 0.5, "query_ratio": 0.25, **kw}
    return Eval("tiny/Qwen2.5-VL-tiny", model=model, processor=object(), kv_bits=kv_bits, **kw)


def _prefill(ev, frames=48):
    inputs, sys_len, T_, n = tiny_inputs(frames=frames, grid_h=8, grid_w=12)  # 24 tokens per frame
    cache, _ = ev._block_wise_prefill_quant(inputs, inputs["input_ids"], sys_len, T_, n)
    return cache


def _same_log(a, b):
    drop = ("compress_time",)
    return [{k: v for k, v in e.items() if k not in drop} for e in a] == \
        [{k: v for k, v in e.items() if k not in drop} for e in b]


@pytest.mark.parametrize("pool", [False, True])
def test_prefill_default_matches_reference(tiny, pool):
    """The default INT prefill (kivi, pooling as in job 112986) keeps exactly the cache and block log of the reference
    prefill (main's _new_quant_cache / _block_wise_prefill_quant and selection code patched in)"""
    ev = _evaluator(tiny, adaptive_pooling=pool)
    cache = _prefill(ev)
    log = ev.last_block_log
    assert sum(e["compressed"] for e in log) > 1
    patches = [mock.patch.object(quant_kv.QuantKVLayer, name, ref.QuantKVLayer.__dict__[name]) for name in REF_METHODS]
    patches.append(mock.patch.object(quant_kv.QuantizedKVCache, "compress", ref.QuantizedKVCache.compress))
    patches += [mock.patch.object(tiny[0], name, RefPrefill.__dict__[name])
                for name in ("_new_quant_cache", "_block_wise_prefill_quant")]
    for p in patches:
        p.start()
    try:
        ev_ref = _evaluator(tiny, adaptive_pooling=pool)
        cache_ref = _prefill(ev_ref)
    finally:
        for p in patches:
            p.stop()
    _assert_same_state(cache, cache_ref)
    assert _same_log(log, ev_ref.last_block_log)


@pytest.mark.parametrize("mode,flags", [
    ("tar", {"van": False}),  # (A) TaR + Pool, VaN off
    ("van+pool", {"tar": False}),  # (B) VaN + Pool, TaR off
    ("uniform", {"uniform_select": True}),  # (C)
])
def test_prefill_ablation_budget_and_metadata(tiny, mode, flags):
    """Each ablation runs the INT prefill with the default's byte budgets and records itself in the config"""
    default = _evaluator(tiny)
    _prefill(default)
    ev = _evaluator(tiny, **flags)
    calls = []
    compress = QuantizedKVCache.compress

    def spy(cache, target_bytes, token_per_frame, recent_frames, method, tar_share):
        calls.append(method)
        return compress(cache, target_bytes, token_per_frame, recent_frames, method, tar_share)

    with mock.patch.object(QuantizedKVCache, "compress", autospec=True, side_effect=spy):
        cache = _prefill(ev)
    assert set(calls) == {"uniform" if flags.get("uniform_select") else "infinipot-v"}
    assert (cache.tar, cache.van) == (flags.get("tar", True), flags.get("van", True))
    log = ev.last_block_log
    assert sum(e["compressed"] for e in log) > 1
    for e, e0 in zip(log, default.last_block_log):
        assert (e["budget_pre"], e["budget_post"]) == (e0["budget_pre"], e0["budget_post"])
        assert e["bytes_after_insert"] <= e["budget_pre"]
        if e["compressed"]:
            assert e["bytes_after_compress"] <= e["target_bytes"]
            assert e["target_bytes"] >= e["budget_post"]
    config = ev.experiment_config("mlvu")
    assert config["selection"] == mode
    assert (config["tar"], config["van"], config["uniform_select"]) == (
        "on" if flags.get("tar", True) else "off", "on" if flags.get("van", True) else "off",
        flags.get("uniform_select", False))
    assert config["adaptive_pooling"] is True
    assert config["adaptive_pooling_effective"] is (mode == "van+pool")


def test_default_config_records_selection(tiny):
    config = _evaluator(tiny).experiment_config("mlvu")
    assert (config["tar"], config["van"], config["uniform_select"], config["selection"],
            config["adaptive_pooling_effective"]) == ("on", "on", False, "tar+van+pool", True)
    fp16 = _evaluator(tiny, kv_bits=16, kv_quantizer="minmax").experiment_config("mlvu")
    assert not {"tar", "van", "uniform_select", "selection", "adaptive_pooling_effective"} & set(fp16)


def test_invalid_combinations(tiny):
    with pytest.raises(NotImplementedError):
        _evaluator(tiny, kv_bits=16, kv_quantizer="minmax", van=False)
    with pytest.raises(NotImplementedError):
        _evaluator(tiny, kv_bits=16, kv_quantizer="minmax", uniform_select=True)
    with pytest.raises(ValueError, match="infinipot-v"):
        _evaluator(tiny, compression_method="infinipot-v-coverage", tar=False)
    with pytest.raises(ValueError, match="both be off"):
        _evaluator(tiny, tar=False, van=False)
    with pytest.raises(ValueError, match="uniform_select"):
        _evaluator(tiny, tar=False, uniform_select=True)
    ev = _evaluator(tiny, kv_quantizer="minmax", recent_fp16_frames=0, van=False)
    with pytest.raises(ValueError, match="TaR queries"):
        _prefill(ev, frames=16)


def test_cli():
    from vkv.qwen_inference_ovu import build_parser
    args = build_parser().parse_args(["--dataset", "mlvu"])
    assert (args.tar, args.van, args.uniform_select) == ("on", "on", False)
    args = build_parser().parse_args(["--dataset", "mlvu", "--tar", "off", "--van", "on", "--uniform_select"])
    assert (args.tar, args.van, args.uniform_select) == ("off", "on", True)
    with pytest.raises(SystemExit):
        build_parser().parse_args(["--dataset", "mlvu", "--van", "no"])
