#!/usr/bin/env bash
#SBATCH -J fused-bench
#SBATCH -p batch_ugrad
#SBATCH --ntasks=1
#SBATCH --gpus-per-task=1
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=6G
#SBATCH -t 03:30:00
#SBATCH -o logs/slurm-%j.out
#
# Fused low-bit KV decode benchmark (scripts/bench_fused_decode.py, docs/fused_kernel.md) on one RTX 3090:
# the GPU tests, the synthetic one-layer microbenchmark, then every end-to-end setting in its own process (so each
# peak-memory number is measured on its own), on 3 long Video-MME videos. Writes results/efficiency/fused/.
#   sbatch scripts/bench_fused_decode.sbatch [setting ...]      (from the repository root; default: all settings)
set -euo pipefail

cd "${SLURM_SUBMIT_DIR:?Submit this script with sbatch}"
[[ -f fused_kv.py ]] || { echo "Submit from the InfiniPot-V repository root." >&2; exit 1; }
source scripts/aurora_env.sh
source scripts/fused_env.sh
nvidia-smi --query-gpu=index,name,compute_cap,driver_version,memory.total --format=csv,noheader

OUT=results/efficiency/fused
mkdir -p "$OUT/e2e" "$OUT/logs"
SETTINGS=("$@")
if ((${#SETTINGS[@]} == 0)); then
    # Main: accuracy-table setup (InfiniPot-V eviction on INT4 KIVI / INT2 OSCAR, 3k and 6k) on dev-subset videos
    SETTINGS=(acc_fp16_6k acc_int4_kivi_6k_fused acc_int4_kivi_6k_torch acc_int2_oscar_6k_fused acc_int2_oscar_6k_torch
              acc_fp16_3k acc_int4_kivi_3k_fused acc_int4_kivi_3k_torch acc_int2_oscar_3k_fused acc_int2_oscar_3k_torch)
    # Appendix (kernel-only comparison): KIVI_ONLY=1 runs the earlier uniform INT4 / INT2 settings instead
    [[ "${KIVI_ONLY:-0}" == 1 ]] && SETTINGS=(fp16_6k int4_kivi_6k_fused int4_kivi_6k_torch int4_kivi_eqbudget_fused int4_kivi_eqbudget_torch
              int2_oscar_eqbudget_fused int2_oscar_eqbudget_torch int2_oscar_6k_fused int2_oscar_6k_torch fp16_17k)
    # Failures are logged, not fatal: the benchmark below still runs
    "$PYTHON_BIN" -m unittest tests.test_fused_kernel -v 2>&1 | tee "$OUT/logs/test_fused_kernel.log" || \
        echo "tests failed" | tee -a "$OUT/logs/failed.txt"
    "$PYTHON_BIN" scripts/bench_fused_decode.py --micro --out "$OUT" 2>&1 | tee "$OUT/logs/micro.log" || \
        echo "micro failed" | tee -a "$OUT/logs/failed.txt"
fi
for s in "${SETTINGS[@]}"; do
    echo "=== $s ==="
    # A failing setting (e.g. a crash other than CUDA OOM, which is recorded) must not stop the others
    "$PYTHON_BIN" scripts/bench_fused_decode.py --setting "$s" --out "$OUT/e2e" \
        ${BENCH_VIDEO_LIST:+--video_list "$BENCH_VIDEO_LIST" --videos "${BENCH_VIDEOS:-6}"} 2>&1 | tee "$OUT/logs/$s.log" || \
        echo "setting $s failed" | tee -a "$OUT/logs/failed.txt"
done
"$PYTHON_BIN" scripts/summarize_fused_bench.py --dir "$OUT"
