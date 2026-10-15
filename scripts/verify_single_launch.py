"""
Single-launch fused decode (FUSED_KV_SINGLE / fused_attention(single=True)) vs the default 3-launch path, the
CUDA-graph replay and a float32 PyTorch reference, on synthetic OSCAR-style (kmode 1, key_map + value rotation) and
KIVI-style (kmode 0) INT2 / INT4 layers; then CUDA-event timings incl. FP16 FlashAttention (SDPA) on the same tokens.
    python scripts/verify_single_launch.py --out results/single_launch/verify.json
"""
import argparse, json, math, os, statistics, sys
import torch
import torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import fused_kv  # noqa: E402
from provenance import git_info  # noqa: E402

D, H, HQ = 128, 4, 28


def pack(codes, bits):  # codes [H, N, D] ints -> int32 [H, N, D*bits/32], value j of a word at bits [j*bits, ...)
    per = 32 // bits
    c = codes.to(torch.int64).reshape(*codes.shape[:-1], D // per, per)
    w = torch.zeros(c.shape[:-1], dtype=torch.int64, device=codes.device)
    for j in range(per):
        w |= c[..., j] << (bits * j)
    return ((w + 2**31) % 2**32 - 2**31).to(torch.int32)


def orth(g):
    return torch.linalg.qr(torch.randn(D, D, generator=g, device="cuda"))[0].contiguous()


def make(kmode, bits, n, lf, g, ragged):
    hi = 2 ** bits
    kc, vc = (torch.randint(0, hi, (H, n, D), generator=g, device="cuda") for _ in range(2))
    lens = torch.full((H,), n, dtype=torch.int32, device="cuda")
    if ragged:
        lens = torch.tensor([n, n - 70, n // 2, max(1, n - 333)], dtype=torch.int32, device="cuda")
    VG = 4
    vs = (torch.rand(H, n, VG, generator=g, device="cuda") * 0.1).half()
    vz = (torch.randn(H, n, VG, generator=g, device="cuda") * 0.1).half()
    if kmode == 1:
        KG = 4
        ks = (torch.rand(H, n, KG, generator=g, device="cuda") * 0.1).half()
        kz = (torch.randn(H, n, KG, generator=g, device="cuda") * 0.1).half()
        rk, rv = orth(g), orth(g)
        mean = torch.randn(H, D, 1, generator=g, device="cuda") * 0.1
        key_map = torch.cat([rk.unsqueeze(0).expand(H, D, D), mean], -1).contiguous()
        kv = fused_kv.FusedKV(bits, 1, pack(kc, bits), ks, kz, pack(vc, bits), vs, vz, lens, key_map=key_map, rot_v=rv)
        kh = (ks.float().repeat_interleave(D // KG, -1) * kc + kz.float().repeat_interleave(D // KG, -1))
        k_eff = ("rot", rk, mean)
    else:
        G = n // 32 + 1
        ks = (torch.rand(H, G, D, generator=g, device="cuda") * 0.1).half()
        kz = (torch.randn(H, G, D, generator=g, device="cuda") * 0.1).half()
        pos = (torch.arange(n, device="cuda") + 15).int().unsqueeze(0).expand(H, n).contiguous()
        lut = torch.arange(G, dtype=torch.int32, device="cuda")
        kv = fused_kv.FusedKV(bits, 0, pack(kc, bits), ks, kz, pack(vc, bits), vs, vz, lens, pos=pos, lut=lut,
                              sys_len=15, group_shift=5)
        rows = ((pos.long() - 15) >> 5)
        kh = torch.gather(ks.float(), 1, rows.unsqueeze(-1).expand(H, n, D)) * kc + torch.gather(kz.float(), 1, rows.unsqueeze(-1).expand(H, n, D))
        k_eff = None
    vh = vs.float().repeat_interleave(D // VG, -1) * vc + vz.float().repeat_interleave(D // VG, -1)
    kf = (torch.randn(H, lf, D, generator=g, device="cuda") * 0.5).half()
    vf = torch.randn(H, lf, D, generator=g, device="cuda").half()
    return kv, kh, vh, k_eff, kf, vf, lens


def reference(q, kh, vh, k_eff, kv, kf, vf, lens, scale):
    sq = q.shape[2]
    out = torch.empty(1, sq, HQ, D, device="cuda")
    grp = HQ // H
    for hq in range(HQ):
        h = hq // grp
        n = int(lens[h])
        qq = q[0, hq].float()
        if k_eff is not None:
            _, rk, mean = k_eff
            sq_ = (qq @ rk) @ kh[h, :n].T + (qq @ mean[h]).view(-1, 1)
        else:
            sq_ = qq @ kh[h, :n].T
        sf = qq @ kf[h].float().T
        lf = kf.shape[1]
        mask = torch.arange(lf, device="cuda").view(1, -1) <= (lf - sq + torch.arange(sq, device="cuda")).view(-1, 1)
        sf = sf.masked_fill(~mask, float("-inf"))
        p = torch.softmax(torch.cat([sq_, sf], -1) * scale, -1)
        vq = vh[h, :n]
        if kv.rot_v is not None:
            vq = vq @ kv.rot_v.T
        out[0, :, hq] = p[:, :n] @ vq + p[:, n:] @ vf[h].float()
    return out


def timed(fn, it=50):
    for _ in range(10):
        fn()
    ts = []
    for _ in range(it):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record(); fn(); b.record(); torch.cuda.synchronize(); ts.append(a.elapsed_time(b))
    return statistics.median(ts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--no-graph", action="store_true", help="skip the CUDA-graph prototype checks/timing (not in all_pass)")
    ap.add_argument("--ref-tol", type=float, default=2e-2, help="max abs error vs the float32 reference to pass")
    args = ap.parse_args()
    fused_kv.load_extension()
    g = torch.Generator(device="cuda").manual_seed(0)
    scale = 1 / math.sqrt(D)
    checks, timings, ok = [], [], True
    for kmode, bits in [(1, 2), (1, 4), (0, 2), (0, 4)]:
        for n, sq, ragged in [(2044, 1, False), (16380, 1, False), (24572, 1, False), (4092, 1, True), (2044, 16, False)]:
            kv, kh, vh, k_eff, kf, vf, lens = make(kmode, bits, n, 616, g, ragged)
            q = torch.randn(1, HQ, sq, D, generator=g, device="cuda").half()
            o3, l3 = fused_kv.fused_attention(q, kv, scale, kf[None], vf[None], single=False)
            o1, l1 = fused_kv.fused_attention(q, kv, scale, kf[None], vf[None], single=True)
            o1b, l1b = fused_kv.fused_attention(q, kv, scale, kf[None], vf[None], single=True)  # counters reused
            if not args.no_graph:
                gc = fused_kv.FusedGraphCache()
                og, lg = gc.run("t", q, kv, scale, kf[None], vf[None])
                og2, lg2 = gc.run("t", q, kv, scale, kf[None], vf[None])  # replay
            ref = reference(q, kh, vh, k_eff, kv, kf, vf, lens, scale)
            rec = dict(kmode=kmode, bits=bits, n=n, sq=sq, ragged=ragged,
                       single_bitwise_equal=bool(torch.equal(o1, o3)), single_lse_equal=bool(torch.equal(l1, l3)),
                       single_repeat_equal=bool(torch.equal(o1b, o3)), single_repeat_lse_equal=bool(torch.equal(l1b, l3)),
                       max_abs_single_vs_3launch=(o1.float() - o3.float()).abs().max().item(),
                       max_abs_3launch_vs_ref=(o3.float() - ref).abs().max().item(),
                       max_abs_single_vs_ref=(o1.float() - ref).abs().max().item())
            if not args.no_graph:
                rec.update(graph_equal=bool(torch.equal(og, o3)), graph_replay_equal=bool(torch.equal(og2, o3)),
                           graph_lse_equal=bool(torch.equal(lg, l3)), graph_replay_lse_equal=bool(torch.equal(lg2, l3)))
            rec["ref_ok"] = max(rec["max_abs_3launch_vs_ref"], rec["max_abs_single_vs_ref"]) <= args.ref_tol
            keys = ["single_bitwise_equal", "single_lse_equal", "single_repeat_equal", "single_repeat_lse_equal", "ref_ok"]
            if not args.no_graph:
                keys += ["graph_equal", "graph_replay_equal", "graph_lse_equal", "graph_replay_lse_equal"]
            rec["pass"] = all(rec[k] for k in keys)
            ok &= rec["pass"]
            checks.append(rec); print(json.dumps(rec), flush=True)
            if sq == 1 and not ragged:
                kfa = torch.cat([kh.half(), kf], 1)  # FP16 same tokens (values irrelevant for timing)
                kq = kfa.repeat_interleave(HQ // H, 0)[None]
                vq = kq.clone()
                t = dict(kmode=kmode, bits=bits, n=n,
                         three_launch_ms=timed(lambda: fused_kv.fused_attention(q, kv, scale, kf[None], vf[None], single=False)),
                         single_ms=timed(lambda: fused_kv.fused_attention(q, kv, scale, kf[None], vf[None], single=True)),
                         graph_ms=None if args.no_graph else timed(lambda: gc.run("t", q, kv, scale, kf[None], vf[None])),
                         fa_fp16_same_tokens_ms=timed(lambda: F.scaled_dot_product_attention(q, kq, vq)))
                timings.append(t); print(json.dumps(t), flush=True)
    res = dict(all_pass=bool(ok), ref_tol=args.ref_tol, graph_checked=not args.no_graph, checks=checks, timings=timings, gpu=torch.cuda.get_device_name(),
               provenance=git_info())
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(res, f, indent=1)
    print("ALL_PASS" if ok else "MISMATCH", args.out)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
