"""
Tests for the fused low-bit KV decode attention (fused_kv.py, kernels/kivi/fused_decode.cu; docs/fused_kernel.md)

    source env.sh && source scripts/fused_env.sh
    srun -p debug_ugrad --gres=gpu:1 -c8 --mem-per-cpu=4G -t 30 $PYTHON_BIN -m unittest tests.test_fused_kernel -v

Needs a CUDA GPU (skipped otherwise); the extension is JIT-compiled on first use.

- Kernel (quantized tokens and the FP16 part, causal, in one launch) vs an fp32 reference (dequantize every head's
  kept tokens in fp32, one softmax over the FP16 part and the quantized part) and vs the existing PyTorch path (quant_kv: dequantize to the model dtype, attention_with_lse per
  tile, _merge), for INT4 / INT2 x KIVI / OSCAR (and minmax), ragged per-head lengths (one head empty, lengths not a
  multiple of the tile), padding rows filled with NaN so any read of them shows, 1 and 13 queries, several split
  sizes, fp16 and bf16.
- QuantizedKVCache: attend with fused_attn on vs off after real compressions (kivi, oscar, minmax; INT4 and INT2).
- OSCAR key mean: the q . mean bias leaves the quantized part's softmax unchanged but shifts its lse (needed when
  merged with the FP16 part).
- Format: the uint8 packs read as int32 are KIVI's packs (pack_tensor along head_dim), and KIVI's vendored GEMV on
  kivi_token_pack keys gives the same scores.

Tolerances (fused vs fp32 reference): max abs err <= 1e-2 and max abs err / max |ref| <= 1e-2. Fused vs the PyTorch
path: the same bounds in fp16, 2e-2 in bf16 (the PyTorch path rounds the dequantized K / V to the model dtype first). The measured errors are
printed (FUSED_ERR lines) for docs/fused_kernel.md.
"""

import math
import os
import sys
import unittest

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from quant_kv import (  # noqa: E402
    KIVI_GROUP, QuantizedKVCache, _merge, attention_with_lse, dequantize_groups, kivi_dequantize_keys,
    kivi_quantize_keys, oscar_dequantize, oscar_quantize, quantize_groups,
)

CUDA = torch.cuda.is_available()
D, H, GROUP = 128, 4, 7  # Qwen2-VL-7B: 4 KV heads, 28 query heads
ATOL, RTOL = 1e-2, 1e-2
BF16_TOL = 2e-2  # bf16 (8-bit mantissa): the PyTorch path rounds the dequantized K / V to bf16 before attention
if CUDA:
    import fused_kv


def _err(out, ref):
    out, ref = out.float(), ref.float()
    abs_err = (out - ref).abs().max().item()
    return abs_err, abs_err / ref.abs().max().item()


def _random_rotation(seed):
    g = torch.Generator().manual_seed(seed)
    q, _ = torch.linalg.qr(torch.randn(D, D, generator=g, dtype=torch.float64))
    return q.float()


def _stream(n, seed):
    """Keys with a shared offset and an outlier channel (like Qwen2's k_proj bias), values with varying norms"""
    g = torch.Generator().manual_seed(seed)
    k = torch.randn(H, n, D, generator=g) * 1.5 + torch.randn(H, 1, D, generator=g) * 3
    k[:, :, 5] *= 6
    v = torch.randn(H, n, D, generator=g) * (0.5 + torch.rand(H, n, 1, generator=g))
    return k, v


def _pad(rows, n_max, fill):
    """Per-head tensors [n_h, ...] -> [H, n_max, ...] with `fill` in the padding"""
    out = torch.full((len(rows), n_max, *rows[0].shape[1:]), fill, dtype=rows[0].dtype)
    for h, r in enumerate(rows):
        out[h, :r.shape[0]] = r
    return out


def _poison_codes(rows, n_max):
    """Padding of the code arrays: random bits (the NaN statistics make any read of them visible)"""
    out = _pad(rows, n_max, 0)
    for h, r in enumerate(rows):
        out[h, r.shape[0]:] = torch.randint(0, 256, out[h, r.shape[0]:].shape, dtype=torch.uint8)
    return out


def build_case(quantizer, bits, lens, seed=0, sys_len=11):
    """
    Synthetic stored tokens of one layer with per-head lengths `lens`, in the kernel's layout (FusedKV on the GPU)
    and dequantized in fp32 (per head [n_h, D]) for the references.
    """
    n_max = max(max(lens), 1)
    g = torch.Generator().manual_seed(seed + 100)
    if quantizer == "kivi":
        # A stream of P positions quantized like _compress_kivi (key groups of 32 positions over the full stream);
        # each head keeps its own sorted subset; the live groups are those any head keeps a token of
        P = (max(lens) * 2 // KIVI_GROUP + 2) * KIVI_GROUP
        k, v = _stream(P, seed)
        kc, ksc, kzr = kivi_quantize_keys(k, bits, KIVI_GROUP)  # [H, P, D*b/8], [H, P/32, D]
        vc, vsc, vzr = quantize_groups(v, bits, KIVI_GROUP)
        sel = [torch.randperm(P, generator=g)[:n].sort().values for n in lens]
        live = torch.unique(torch.cat(sel) // KIVI_GROUP) if sum(lens) else torch.zeros(1, dtype=torch.long)
        rows_of = torch.full((P // KIVI_GROUP,), -1, dtype=torch.long)
        rows_of[live] = torch.arange(live.numel())
        k_hat, v_hat = [], []
        for h, s in enumerate(sel):
            if s.numel() == 0:
                k_hat.append(torch.zeros(0, D))
                v_hat.append(torch.zeros(0, D))
                continue
            grp = s // KIVI_GROUP
            k_hat.append(kivi_dequantize_keys(kc[h, s], ksc[h, grp], kzr[h, grp], bits, torch.float32))
            v_hat.append(dequantize_groups(vc[h, s], vsc[h, s], vzr[h, s], bits, torch.float32, KIVI_GROUP))
        pos = _pad([(s + sys_len).int() for s in sel], n_max, -1)
        kv = fused_kv.FusedKV(
            bits, 0, fused_kv.as_int32_pack(_poison_codes([kc[h, s] for h, s in enumerate(sel)], n_max)).cuda(),
            ksc[:, live].contiguous().cuda(), kzr[:, live].contiguous().cuda(),
            fused_kv.as_int32_pack(_poison_codes([vc[h, s] for h, s in enumerate(sel)], n_max)).cuda(),
            _pad([vsc[h, s] for h, s in enumerate(sel)], n_max, float("nan")).cuda(),
            _pad([vzr[h, s] for h, s in enumerate(sel)], n_max, float("nan")).cuda(),
            torch.tensor(lens, dtype=torch.int32).cuda(), pos=pos.cuda(),
            lut=torch.where(rows_of < 0, 0, rows_of).int().cuda(), sys_len=sys_len, group_shift=5)
        return kv, k_hat, v_hat

    k, v = _stream(n_max, seed)
    if quantizer == "oscar":
        rot_k, rot_v = _random_rotation(seed + 1), _random_rotation(seed + 2)
        mean = k.mean(dim=1, keepdim=True).half()  # [H, 1, D] (oscar_center_keys)
        kc, ksc, kzr = oscar_quantize(k - mean.float(), rot_k, 0.96, bits)
        vc, vsc, vzr = oscar_quantize(v, rot_v, 0.92, bits)
        k_full = oscar_dequantize(kc, ksc, kzr, rot_k, bits, torch.float32) + mean.float()
        v_full = oscar_dequantize(vc, vsc, vzr, rot_v, bits, torch.float32)
        key_map = torch.cat([rot_k.expand(H, D, D), mean.float().transpose(1, 2)], dim=-1)
        rot = rot_v
    else:  # minmax: keys normalized per channel, groups of 64
        mean, std = k.mean(dim=1, keepdim=True).half(), k.std(dim=1, keepdim=True).half()
        kc, ksc, kzr = quantize_groups((k - mean.float()) / std.float(), bits, 64)
        vc, vsc, vzr = quantize_groups(v, bits, 64)
        k_full = dequantize_groups(kc, ksc, kzr, bits, torch.float32, 64) * std.float() + mean.float()
        v_full = dequantize_groups(vc, vsc, vzr, bits, torch.float32, 64)
        key_map = torch.cat([torch.diag_embed(std[:, 0].float()), mean.float().transpose(1, 2)], dim=-1)
        rot = None
    nan = float("nan")
    kv = fused_kv.FusedKV(
        bits, 1, fused_kv.as_int32_pack(_poison_codes([kc[h, :n] for h, n in enumerate(lens)], n_max)).cuda(),
        _pad([ksc[h, :n] for h, n in enumerate(lens)], n_max, nan).cuda(),
        _pad([kzr[h, :n] for h, n in enumerate(lens)], n_max, nan).cuda(),
        fused_kv.as_int32_pack(_poison_codes([vc[h, :n] for h, n in enumerate(lens)], n_max)).cuda(),
        _pad([vsc[h, :n] for h, n in enumerate(lens)], n_max, nan).cuda(),
        _pad([vzr[h, :n] for h, n in enumerate(lens)], n_max, nan).cuda(),
        torch.tensor(lens, dtype=torch.int32).cuda(), key_map=key_map.contiguous().cuda(),
        rot_v=None if rot is None else rot.contiguous().cuda())
    return kv, [k_full[h, :n] for h, n in enumerate(lens)], [v_full[h, :n] for h, n in enumerate(lens)]


def fp_part(sq, n_fp, dtype, seed):
    g = torch.Generator().manual_seed(seed + 7)
    k, v = _stream(n_fp, seed + 7)
    q = torch.randn(1, H * GROUP, sq, D, generator=g)
    return q.to(dtype).cuda(), k.to(dtype).cuda(), v.to(dtype).cuda()


def reference(q, k_fp, v_fp, k_hat, v_hat, scale):
    """fp32: one softmax per query head over [FP16 part (causal, bottom-right), its KV head's quantized tokens]"""
    sq, n_fp = q.shape[2], k_fp.shape[1]
    out = torch.empty(1, sq, H * GROUP, D, dtype=torch.float64)
    allowed = torch.ones(sq, n_fp, dtype=torch.bool).tril(diagonal=n_fp - sq)
    for hq in range(H * GROUP):
        h = hq // GROUP
        qh = q[0, hq].double().cpu()
        s_fp = (qh @ k_fp[h].double().cpu().T).masked_fill(~allowed, float("-inf"))
        s_q = qh @ k_hat[h].double().T
        p = torch.softmax(torch.cat([s_fp, s_q], dim=1) * scale, dim=1)
        out[0, :, hq] = p @ torch.cat([v_fp[h].double().cpu(), v_hat[h].double()])
    return out


def pytorch_path(q, k_fp, v_fp, k_hat, v_hat, scale, tile=4096):
    """The existing path per KV head: FlashAttention over the FP16 part, then dequantized tiles in the model
    dtype through attention_with_lse, merged with _merge (QuantKVLayer.attend)"""
    dtype = q.dtype
    out = torch.empty(1, q.shape[2], H * GROUP, D, dtype=dtype, device=q.device)
    for h in range(H):
        qh = q[:, h * GROUP:(h + 1) * GROUP].transpose(1, 2)
        o, lse = attention_with_lse(qh, k_fp[h][None, :, None], v_fp[h][None, :, None], True, scale)
        n = k_hat[h].shape[0]
        for t0 in range(0, n, tile):
            kt = k_hat[h][t0:t0 + tile].to(dtype).cuda()[None, :, None]
            vt = v_hat[h][t0:t0 + tile].to(dtype).cuda()[None, :, None]
            ot, lt = attention_with_lse(qh, kt, vt, False, scale)
            o, lse = _merge(o, lse, ot, lt)
        out[:, :, h * GROUP:(h + 1) * GROUP] = o.to(dtype)
    return out


@unittest.skipUnless(CUDA, "needs a CUDA GPU")
class TestFusedKernel(unittest.TestCase):
    LENS = [1500, 777, 0, 67]  # ragged: one head keeps nothing, lengths not multiples of the 64-token tile

    def _check(self, quantizer, bits, lens=None, sq=1, dtype=torch.float16, chunk=None, n_fp=200, seed=0):
        lens = self.LENS if lens is None else lens
        scale = 1 / math.sqrt(D)
        kv, k_hat, v_hat = build_case(quantizer, bits, lens, seed)
        q, k_fp, v_fp = fp_part(sq, n_fp, dtype, seed)
        out, lse = fused_kv.fused_attention(q, kv, scale, k_fp[None].contiguous(), v_fp[None].contiguous(), chunk=chunk)
        ref = reference(q, k_fp, v_fp, k_hat, v_hat, scale)
        torch_out = pytorch_path(q, k_fp, v_fp, k_hat, v_hat, scale)
        e_ref, e_torch, e_torch_ref = _err(out.cpu(), ref), _err(out, torch_out), _err(torch_out.cpu(), ref)
        tag = f"{quantizer} INT{bits} {str(dtype)[6:]} sq={sq} lens={lens} chunk={chunk}"
        print(f"FUSED_ERR {tag}: fused-ref abs {e_ref[0]:.2e} rel {e_ref[1]:.2e} | fused-torch abs {e_torch[0]:.2e} "
              f"rel {e_torch[1]:.2e} | torch-ref abs {e_torch_ref[0]:.2e} rel {e_torch_ref[1]:.2e}", flush=True)
        self.assertFalse(out.isnan().any().item(), tag)
        tol = BF16_TOL if dtype == torch.bfloat16 else ATOL
        self.assertLessEqual(e_ref[0], tol, tag)
        self.assertLessEqual(e_ref[1], tol, tag)
        self.assertLessEqual(e_torch[0], tol, tag)
        self.assertLessEqual(e_torch[1], tol, tag)
        return out, lse

    def test_int4_kivi(self):
        self._check("kivi", 4)

    def test_int2_kivi(self):
        self._check("kivi", 2)

    def test_int4_oscar(self):
        self._check("oscar", 4)

    def test_int2_oscar(self):
        self._check("oscar", 2)

    def test_minmax(self):
        for bits in (4, 2):
            self._check("minmax", bits)

    def test_bf16(self):
        for quantizer in ("kivi", "oscar"):
            self._check(quantizer, 4, dtype=torch.bfloat16)

    def test_multiple_queries_and_splits(self):
        # 13 queries = 91 rows per KV head (12 row blocks); chunks of 1 tile (many splits) and of everything
        for quantizer, bits in (("kivi", 4), ("oscar", 2)):
            for chunk in (64, 4096):
                self._check(quantizer, bits, sq=13, chunk=chunk, seed=3)

    def test_long_heads(self):
        # Several 4096-token tiles in the PyTorch path; equal lengths as in QuantKVLayer
        self._check("kivi", 4, lens=[9000] * 4, seed=5)
        self._check("oscar", 2, lens=[9000, 8000, 7000, 6000], seed=6)

    def test_lse_without_fp_part(self):
        # lse of the quantized part alone matches the fp32 reference
        kv, k_hat, v_hat = build_case("kivi", 4, self.LENS, 1)
        q, _, _ = fp_part(1, 1, torch.float16, 1)
        scale = 1 / math.sqrt(D)
        _, lse = fused_kv.fused_attention(q, kv, scale)
        for hq in range(H * GROUP):
            h = hq // GROUP
            if self.LENS[h] == 0:
                self.assertEqual(lse[hq, 0].item(), float("-inf"))
                continue
            ref = torch.logsumexp(q[0, hq].double().cpu() @ k_hat[h].double().T * scale, dim=-1)
            self.assertAlmostEqual(lse[hq, 0].item(), ref.item(), delta=1e-3)

    def test_key_mean_bias(self):
        # OSCAR key centering: q . mean is the same for every quantized token, so the quantized part alone is
        # softmax-invariant to it (same output) but its lse shifts by q . mean * scale, which changes the weight of the
        # quantized part against the FP16 part: the bias column is needed once the parts are merged
        lens = [700, 500, 300, 100]
        kv, k_hat, v_hat = build_case("oscar", 4, lens, 2)
        q, k_fp, v_fp = fp_part(1, 50, torch.float16, 2)
        scale = 1 / math.sqrt(D)
        no_bias = fused_kv.FusedKV(kv.bits, kv.kmode, kv.k_codes, kv.k_scale, kv.k_zero, kv.v_codes, kv.v_scale,
                                   kv.v_zero, kv.lens, key_map=torch.cat([kv.key_map[..., :D], torch.zeros_like(
                                       kv.key_map[..., D:])], -1).contiguous(), rot_v=kv.rot_v)
        out_b, lse_b = fused_kv.fused_attention(q, kv, scale)
        out_n, lse_n = fused_kv.fused_attention(q, no_bias, scale)
        self.assertLess(_err(out_n, out_b)[0], 2e-3)
        qmu = torch.einsum("hgd,hd->hg", q[0, :, 0].float().view(H, GROUP, D), kv.key_map[:, :, D]).reshape(-1)
        torch.testing.assert_close(lse_b[:, 0] - lse_n[:, 0], qmu * scale, atol=1e-3, rtol=1e-3)
        merged_b, _ = fused_kv.fused_attention(q, kv, scale, k_fp[None].contiguous(), v_fp[None].contiguous())
        merged_n, _ = fused_kv.fused_attention(q, no_bias, scale, k_fp[None].contiguous(), v_fp[None].contiguous())
        ref = reference(q, k_fp, v_fp, k_hat, v_hat, scale)
        self.assertLess(_err(merged_b.cpu(), ref)[1], RTOL)
        self.assertGreater(_err(merged_n.cpu(), ref)[1], 10 * _err(merged_b.cpu(), ref)[1])

    def test_int32_view_is_kivi_pack(self):
        # KIVI's new_pack.pack_tensor(pack_dim=3): value j of an int32 at bits [j * bits, (j + 1) * bits)
        for bits in (4, 2):
            codes = torch.randint(0, 1 << bits, (3, 5, D), dtype=torch.int32)
            per = 32 // bits
            kivi = torch.zeros(3, 5, D // per, dtype=torch.int64)
            for j in range(per):
                kivi |= codes[..., j::per].long() << (bits * j)
            kivi = torch.where(kivi >= 2 ** 31, kivi - 2 ** 32, kivi).int()
            from quant_kv import pack_codes
            self.assertTrue(torch.equal(fused_kv.as_int32_pack(pack_codes(codes, bits)), kivi))

    def test_vendored_kivi_gemv(self):
        # KIVI's own score GEMV (cuda_bmm_fA_qB_outer) on keys packed along tokens (no eviction)
        ext = fused_kv.load_extension()
        for bits in (4, 2):
            k, _ = _stream(256, 9)
            kc, ksc, kzr = kivi_quantize_keys(k, bits, KIVI_GROUP)
            from quant_kv import unpack_codes
            codes = unpack_codes(kc, bits)  # [H, T, D]
            qB = fused_kv.kivi_token_pack(codes, bits)  # [H, T / per, D]
            q = torch.randn(H * GROUP, 1, D).half()
            # cuda_bmm_fA_qB_outer: codes / scales transposed to [H, OC = T / per, IC = D] and [H, T / 32, D]
            out = ext.gemv_forward_cuda_outer_dim(q.cuda(), qB.cuda().contiguous(), ksc.cuda().contiguous(),
                                                  kzr.cuda().contiguous(), bits, KIVI_GROUP, H * GROUP, H)
            k_hat = kivi_dequantize_keys(kc, ksc.repeat_interleave(KIVI_GROUP, 1), kzr.repeat_interleave(KIVI_GROUP, 1),
                                         bits, torch.float32)
            ref = torch.einsum("hqd,htd->hqt", q.float().view(H, GROUP, D), k_hat).reshape(H * GROUP, 1, -1)
            self.assertLess(_err(out.float().cpu(), ref)[1], 1e-2)


@unittest.skipUnless(CUDA, "needs a CUDA GPU")
class TestFusedLayer(unittest.TestCase):
    """QuantKVLayer.attend with fused_attn on vs off after real compressions"""

    def _cache(self, quantizer, bits, fused, dtype, **extra):
        kw = dict(extra)
        if quantizer == "oscar":
            kw.update(oscar_rot_k=torch.stack([_random_rotation(1), _random_rotation(2)]),
                      oscar_rot_v=torch.stack([_random_rotation(3), _random_rotation(4)]))
        cache = QuantizedKVCache(2, H, D, bits, sys_len=9, quantizer=quantizer, fused_attn=fused,
                                 fp_elem_bytes=torch.finfo(dtype).bits // 8, kivi_residual=24, **kw)
        cache.frame_grid = (4, 6)
        return cache

    def test_attend_matches_pytorch_path(self):
        T = 24
        for quantizer in ("kivi", "oscar", "minmax"):
            for bits in (4, 2):
                for dtype in (torch.float16, torch.bfloat16):
                    outs = []
                    for fused in (False, True):
                        torch.manual_seed(0)
                        cache = self._cache(quantizer, bits, fused, dtype)
                        g = torch.Generator().manual_seed(11)
                        for block in range(4):  # 4 blocks of 40 frames, compressed in between
                            n = (9 if block == 0 else 0) + 40 * T
                            k = (torch.randn(1, H, n, D, generator=g) * 2 + 1).to(dtype).cuda()
                            v = torch.randn(1, H, n, D, generator=g).to(dtype).cuda()
                            for l in range(2):
                                cache.update(k, v, l)
                            target = cache.nbytes() // 2
                            cache.compress(target, T, 2, "infinipot-v", 0.4)
                        res = []
                        for sq in (13, 1, 1):  # question, then two decode steps
                            k = torch.randn(1, H, sq, D, generator=g).to(dtype).cuda()
                            q = torch.randn(1, H * GROUP, sq, D, generator=g).to(dtype).cuda()
                            cache.update(k, k, 0)
                            res.append(cache.layers[0].attend(q, 1 / math.sqrt(D)))
                        outs.append(res)
                        self.assertGreater(cache.layers[0].num_quant(), 0)
                    for a, b in zip(*outs):
                        e = _err(b, a)
                        tag = f"layer {quantizer} INT{bits} {dtype} sq={a.shape[1]}"
                        print(f"FUSED_ERR {tag}: fused-torch abs {e[0]:.2e} rel {e[1]:.2e}", flush=True)
                        tol = BF16_TOL if dtype == torch.bfloat16 else ATOL
                        self.assertLessEqual(e[0], tol, tag)
                        self.assertLessEqual(e[1], tol, tag)

    def test_kivi_g64_and_equal_bytes(self):
        # --kivi_group_size 64 (2 value groups per row, key group shift 6) and the extra FP16 frames that
        # --equal_bytes keeps at the last compression (fill_recent_frames), fused vs the PyTorch path
        T = 24
        for quantizer, bits, extra in (("kivi", 4, dict(kivi_group_size=64)), ("kivi", 2, dict(kivi_group_size=64)),
                                       ("oscar", 2, {}), ("oscar", 4, {})):
            outs, fills = [], []
            for fused in (False, True):
                torch.manual_seed(0)
                cache = self._cache(quantizer, bits, fused, torch.float16, **extra)
                g = torch.Generator().manual_seed(12)
                for block in range(3):
                    n = (9 if block == 0 else 0) + 40 * T
                    k = (torch.randn(1, H, n, D, generator=g) * 2 + 1).half().cuda()
                    v = torch.randn(1, H, n, D, generator=g).half().cuda()
                    for l in range(2):
                        cache.update(k, v, l)
                    if block < 2:
                        cache.compress(cache.nbytes() // 2, T, 2, "infinipot-v", 0.4)
                    else:  # room left: equal bytes keeps frames before the recent ones FP16 (18-25 of 42 here),
                        # the older new frames are quantized without eviction
                        fill = cache.nbytes() * 3 // 4
                        recent = cache.fill_recent_frames(fill, T, 2)
                        fills.append(recent)
                        cache.compress(fill, T, recent, "infinipot-v", 0.4)
                res = []
                for sq in (13, 1, 1):
                    k = torch.randn(1, H, sq, D, generator=g).half().cuda()
                    q = torch.randn(1, H * GROUP, sq, D, generator=g).half().cuda()
                    cache.update(k, k, 0)
                    res.append(cache.layers[0].attend(q, 1 / math.sqrt(D)))
                outs.append((res, cache.nbytes(), cache.layers[0].num_quant(), cache.layers[0].num_fp()))
                self.assertGreater(cache.layers[0].num_quant(), 0)
            tag = f"{quantizer} INT{bits} {extra} recent frames {fills}"
            self.assertGreater(fills[0], 2, tag)  # equal bytes added FP16 frames
            self.assertEqual(fills[0], fills[1], tag)
            self.assertEqual(outs[0][1:], outs[1][1:], tag)  # same bytes, quantized / FP16 tokens
            for a, b in zip(outs[0][0], outs[1][0]):
                e = _err(b, a)
                print(f"FUSED_ERR eqb {tag} sq={a.shape[1]}: fused-torch abs {e[0]:.2e} rel {e[1]:.2e}", flush=True)
                self.assertLessEqual(e[0], ATOL, tag)
                self.assertLessEqual(e[1], ATOL, tag)

    def test_long_calls_keep_tiled_path(self):
        cache = self._cache("kivi", 4, True, torch.float16)
        cache.fused_max_q = 4
        layer = cache.layers[0]
        k = torch.randn(1, H, 9 + 20 * 24, D).half().cuda()
        for l in range(2):
            cache.update(k, k, l)
        cache.compress(cache.nbytes() // 2, 24, 2, "infinipot-v", 0.4)
        import fused_kv as fk
        calls = []
        orig = fk.attend
        fk.attend = lambda *a: calls.append(1) or orig(*a)
        try:
            for sq in (5, 4):
                cache.update(k[:, :, :sq], k[:, :, :sq], 0)
                layer.attend(torch.randn(1, H * GROUP, sq, D).half().cuda(), 0.1)
        finally:
            fk.attend = orig
        self.assertEqual(len(calls), 1)


if __name__ == "__main__":
    unittest.main()
