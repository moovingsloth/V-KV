"""
Does the attention KL of an INT4 / INT2 KV cache predict wrong answers? Correlation between the per-question error
fields of scripts/analysis/kl_accuracy_corr.py and correctness (0/1), per mode (int4: min-max INT4, int2_oscar: OSCAR INT2;
each mode's kv_quantizer is copied from its records):
  - point-biserial r: Pearson correlation between correct and the error (negative = larger error, more errors)
  - Spearman rho: Pearson correlation of the ranks (average ranks for ties)
each with n and a two-sided p-value from Student's t with n - 2 degrees of freedom (as scipy.stats.pointbiserialr /
spearmanr). Undefined statistics (n < 3, constant error or constant correctness) are null. Writes JSON only.

    python scripts/analysis/analyze_kl_accuracy.py results/kl_accuracy/<run>/shard_*.jsonl --out <run>/kl_accuracy_corr.json
"""

import argparse
import json
import math

ERROR_FIELDS = ("kl", "kl_prompt", "attn_out_err")


def pearson(x, y):
    """Pearson r of two equal-length sequences, None if undefined"""
    n = len(x)
    if n != len(y) or n < 2:
        return None
    mx, my = math.fsum(x) / n, math.fsum(y) / n
    dx = [a - mx for a in x]
    dy = [b - my for b in y]
    sxx, syy = math.fsum(a * a for a in dx), math.fsum(b * b for b in dy)
    if sxx == 0 or syy == 0:
        return None
    r = math.fsum(a * b for a, b in zip(dx, dy)) / math.sqrt(sxx * syy)
    return max(-1.0, min(1.0, r))


def rankdata(x):
    """1-based ranks, ties get the average of their ranks"""
    order = sorted(range(len(x)), key=lambda i: x[i])
    ranks = [0.0] * len(x)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and x[order[j + 1]] == x[order[i]]:
            j += 1
        for k in range(i, j + 1):
            ranks[order[k]] = (i + j) / 2 + 1
        i = j + 1
    return ranks


def _betacf(a, b, x, max_iter=1000, eps=1e-15):
    """Continued fraction of the regularized incomplete beta function (modified Lentz)"""
    tiny = 1e-300
    c, d = 1.0, 1.0 - (a + b) * x / (a + 1)
    d = 1.0 / (d if abs(d) > tiny else tiny)
    h = d
    for m in range(1, max_iter + 1):
        for aa in (m * (b - m) * x / ((a + 2 * m - 1) * (a + 2 * m)),
                   -(a + m) * (a + b + m) * x / ((a + 2 * m) * (a + 2 * m + 1))):
            d = 1.0 + aa * d
            d = 1.0 / (d if abs(d) > tiny else tiny)
            c = 1.0 + aa / c
            c = c if abs(c) > tiny else tiny
            h *= d * c
        if abs(d * c - 1.0) < eps:
            break
    return h


def betainc(a, b, x):
    """Regularized incomplete beta I_x(a, b)"""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    front = math.exp(math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log1p(-x))
    if x < (a + 1) / (a + b + 2):
        return front * _betacf(a, b, x) / a
    return 1.0 - front * _betacf(b, a, 1.0 - x) / b


def correlation_pvalue(r, n):
    """Two-sided p of H0: rho = 0 for a correlation r over n pairs (t = r sqrt((n-2) / (1-r^2)), n-2 df)"""
    if r is None or n < 3:
        return None
    df = n - 2
    if abs(r) >= 1.0:
        return 0.0
    t2 = r * r * df / (1.0 - r * r)
    return betainc(df / 2, 0.5, df / (df + t2))


def correlate(errors, correct):
    """Point-biserial and Spearman correlation of errors (floats) with correct (0/1)"""
    n = len(errors)
    r = pearson(errors, correct)
    rho = pearson(rankdata(errors), rankdata(correct))
    right = [e for e, c in zip(errors, correct) if c]
    wrong = [e for e, c in zip(errors, correct) if not c]
    return {
        "n": n,
        "point_biserial": {"r": r, "p": correlation_pvalue(r, n)},
        "spearman": {"rho": rho, "p": correlation_pvalue(rho, n)},
        "mean_if_correct": math.fsum(right) / len(right) if right else None,
        "mean_if_wrong": math.fsum(wrong) / len(wrong) if wrong else None,
    }


def analyze(rows, modes=None, fields=ERROR_FIELDS):
    """rows: kl_accuracy_corr.py records. The last record of a (question_id, mode) wins."""
    latest = {}
    for row in rows:
        latest[(row["question_id"], row["mode"])] = row
    by_mode = {}
    for (_, mode), row in latest.items():
        by_mode.setdefault(mode, []).append(row)
    modes = modes or sorted(m for m in by_mode if m != "fp16")
    out = {}
    for mode in modes:
        mrows = sorted(by_mode.get(mode, []), key=lambda r: r["question_id"])
        correct = [int(r["correct"]) for r in mrows]
        res = {"n": len(mrows), "accuracy": sum(correct) / len(correct) if correct else None}
        quantizers = {r["kv_quantizer"] for r in mrows if "kv_quantizer" in r}
        if len(quantizers) > 1:
            raise ValueError(f"mode {mode} mixes records of quantizers {sorted(quantizers)}")
        if quantizers:
            res["kv_quantizer"] = quantizers.pop()
        if mrows and "fp16_correct" in mrows[0]:
            res["fp16_accuracy"] = sum(int(r["fp16_correct"]) for r in mrows) / len(mrows)
        for field in fields:
            pairs = [(float(r[field]), c) for r, c in zip(mrows, correct) if r.get(field) is not None]
            res[field] = correlate([e for e, _ in pairs], [c for _, c in pairs])
        out[mode] = res
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("jsonl", nargs="+", help="kl_accuracy_corr.py outputs (shards are concatenated)")
    ap.add_argument("--out", required=True, help="Output JSON")
    ap.add_argument("--modes", nargs="+", default=None, help="Default: every mode in the input except fp16")
    args = ap.parse_args()

    rows = []
    for path in args.jsonl:
        with open(path) as f:
            rows.extend(json.loads(line) for line in f if line.strip())
    result = {
        "inputs": args.jsonl,
        "primary": "kl",
        "definitions": {
            "int4": "vision tokens min-max INT4 (groups of 64, per-channel key normalization), KeptKVQuantizer",
            "int2_oscar": "vision tokens OSCAR INT2 (key centering, per-layer rotation, per-row clip) as "
                          "--kv_quantizer oscar",
            "kl": "mean over layers and query heads of KL(attn_fp16 || attn_quant) (nats) at the last prompt token",
            "kl_prompt": "same, averaged over all prompt tokens after the video",
            "attn_out_err": "mean relative L2 error of the attention output at the last prompt token",
            "point_biserial": "Pearson r between correct (0/1) and the error; two-sided t-test p, n-2 df",
            "spearman": "Pearson r of average ranks; two-sided t-test p, n-2 df",
        },
        "modes": analyze(rows, args.modes),
    }
    with open(args.out, "w") as f:
        json.dump(result, f, indent=2)


if __name__ == "__main__":
    main()
