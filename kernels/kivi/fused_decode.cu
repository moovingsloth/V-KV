// Fused low-bit KV decode attention for InfiniPot-V's QuantizedKVCache (fused_kv.py, docs/fused_kernel.md).
//
// Derived from KIVI's gemv_cuda.cu (https://github.com/jy-yuan/KIVI, MIT License, Copyright (c) 2024 jiayi yuan;
// see kernels/kivi/LICENSE): the codes are KIVI's int32 packs (32 / bits values per word, value j at bits
// [j * bits, (j + 1) * bits)) and are dequantized in registers as scale * code + zero, as in KIVI's GEMV. Unlike
// KIVI's two GEMVs, one kernel computes the scores, the softmax and the value sum (split-K flash decoding), so the
// scores never go to global memory, and every KV head's tokens are read once for all query heads of its GQA group.
// The FP16 part of the cache (system tokens, recent frames, text) is attended in the same launch as extra splits,
// with FlashAttention's bottom-right causal mask, so a decode step needs no separate FP16 attention call.
//
// decode_partial: grid (split, kv head, row block). Splits [0, Sq_splits) cover the quantized tokens of each head
//   (heads may keep different numbers: len[h]; arrays are padded to Nmax tokens per head and the padding is never
//   read), splits [Sq_splits, S) the FP16 tokens [H, Lf, D]. A block takes RB query rows of one KV head and writes
//   the unnormalized partial output, the running max and the sum of exp2 (log2 domain) of its rows.
// combine: grid (row), D threads. Merges the splits, rotating the sum of the quantized splits by rot_t (OSCAR values:
//   out = o @ R_v^T, rot_t = R_v^T) before adding the FP16 splits, and writes [Sq, Hq, D] in the model dtype.
//
// Key formats (kmode):
//   0 "channel" (KIVI): k_hat[t, d] = ks[row(t), d] * code[t, d] + kz[row(t), d], ks / kz [H, G, D] (one row per
//     live key group of 32 consecutive positions), row(t) = lut[(pos[t] - sys_len) >> gshift].
//   1 "token" (OSCAR, minmax): k_hat[t, d] = ks[t, g] * code[t, d] + kz[t, g] with g = d / (D / KG), ks / kz
//     [H, Nmax, KG]. The query of the quantized splits is transformed on the host (q @ R_k for OSCAR, q * std for
//     minmax) with an additive per-row bias (q . key mean) as column D; the FP16 splits use the raw query.
// Values: v_hat[t, d] = vs[t, g] * code[t, d] + vz[t, g], g = d / (D / VG), vs / vz [H, Nmax, VG].
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <math_constants.h>
#include <cmath>
#include <tuple>

namespace {

constexpr int D = 128;    // head_dim
constexpr int RB = 8;     // query rows per block (= lanes per token in the score phase)
constexpr int TT = 64;    // tokens per tile
constexpr int NT = 128;   // threads per block (= D: one value channel per thread)
constexpr int LPT = 8;    // lanes per token in the score phase
constexpr int CPL = D / LPT;  // channels per lane in the score phase (16)
constexpr int VGMAX = 4;  // value groups per row (group size >= 32)

__device__ __forceinline__ float to_float(float x) { return x; }
__device__ __forceinline__ float to_float(__half x) { return __half2float(x); }
__device__ __forceinline__ float to_float(__nv_bfloat16 x) { return __bfloat162float(x); }

// 16 consecutive values -> fp32 (16-byte aligned)
__device__ __forceinline__ void load16(const float* p, float* o) {
  const float4* v = reinterpret_cast<const float4*>(p);
#pragma unroll
  for (int i = 0; i < 4; i++) {
    float4 x = __ldg(v + i);
    o[4 * i] = x.x; o[4 * i + 1] = x.y; o[4 * i + 2] = x.z; o[4 * i + 3] = x.w;
  }
}
__device__ __forceinline__ void load16(const __half* p, float* o) {
  const uint4* v = reinterpret_cast<const uint4*>(p);
#pragma unroll
  for (int i = 0; i < 2; i++) {
    uint4 x = __ldg(v + i);
    const __half2* h = reinterpret_cast<const __half2*>(&x);
#pragma unroll
    for (int k = 0; k < 4; k++) {
      float2 f = __half22float2(h[k]);
      o[8 * i + 2 * k] = f.x; o[8 * i + 2 * k + 1] = f.y;
    }
  }
}
__device__ __forceinline__ void load16(const __nv_bfloat16* p, float* o) {
  const uint4* v = reinterpret_cast<const uint4*>(p);
#pragma unroll
  for (int i = 0; i < 2; i++) {
    uint4 x = __ldg(v + i);
    const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&x);
#pragma unroll
    for (int k = 0; k < 4; k++) {
      float2 f = __bfloat1622float2(h[k]);
      o[8 * i + 2 * k] = f.x; o[8 * i + 2 * k + 1] = f.y;
    }
  }
}

struct PartialParams {
  const void* qr; long qr_h, qr_s;               // raw query [Hq, Sq, D] in the model dtype (head / query strides)
  const float* qt; long qt_h, qt_r; bool has_bias;  // transformed query [H, R, D (+1)] fp32, or nullptr: use qr
  int Sq, group;
  const uint32_t* kc; const void* ks; const void* kz;
  const int* pos; const int* lut; int sys_len, gshift, n_groups;
  const uint32_t* vc; const void* vs; const void* vz;
  const int* lens;
  const void* kf; const void* vf; int Lf;         // FP16 part [H, Lf, D] contiguous (model dtype), or Lf = 0
  float* o_part; float* m_part; float* l_part;    // [H, R, S, D], [H, R, S]
  int R, Nmax, KG, VG, chunk, S, Sqs;
  float scale_log2;  // softmax scale * log2(e)
  // Single-launch mode (FUSED template flag): query transform in each block, last block of every (head, row block)
  // merges the splits (atomic counter, reset by that block so the buffer can be reused without a memset)
  const float* key_map;  // [H, D, D + 1] fp32 or nullptr
  const float* rot_t;    // [D, D] fp32 (R_v^T) or nullptr
  void* out; float* lse_out;  // [1, Sq, Hq, D] in the model dtype, [Hq, Sq] fp32
  int* counters;         // [H * row blocks] int32, all zero between calls
  int Hq;
};

// Merge the splits of rows row0 .. row0 + nrows - 1 (same arithmetic and order as combine_kernel), D threads
template <typename scalar_t>
__device__ void merge_rows(const PartialParams& p, int h, long row0, int nrows) {
  __shared__ float mo_s[D];
  const int d = threadIdx.x;
  scalar_t* out = reinterpret_cast<scalar_t*>(p.out);
  for (int rr = 0; rr < nrows; rr++) {
    const long row = row0 + rr;
    const int r = row % p.R, g = r / p.Sq, s = r % p.Sq, hq = h * p.group + g;
    float M = -CUDART_INF_F;
    for (int i = 0; i < p.S; i++) M = fmaxf(M, __ldcg(p.m_part + row * p.S + i));
    float L = 0.f, oq = 0.f, of = 0.f;
    if (M != -CUDART_INF_F) {
      for (int i = 0; i < p.S; i++) {
        const float w = exp2f(__ldcg(p.m_part + row * p.S + i) - M);
        L += __ldcg(p.l_part + row * p.S + i) * w;
        const float x = __ldcg(p.o_part + (row * p.S + i) * D + d) * w;
        if (i < p.Sqs) oq += x; else of += x;
      }
    }
    if (p.rot_t != nullptr) {
      mo_s[d] = oq;
      __syncthreads();
      float y = 0.f;
#pragma unroll 8
      for (int k = 0; k < D; k++) y = fmaf(mo_s[k], __ldg(p.rot_t + k * D + d), y);
      oq = y;
      __syncthreads();
    }
    float o = 0.f, lse = -CUDART_INF_F;
    if (L > 0.f) {
      o = (oq + of) / L;
      lse = (M + log2f(L)) * 0.6931471805599453f;
    }
    out[((long)s * p.Hq + hq) * D + d] = static_cast<scalar_t>(o);
    if (p.lse_out != nullptr && d == 0) p.lse_out[(long)hq * p.Sq + s] = lse;
  }
}

// Single-launch tail: count this block in; the last block of its (head, row block) merges the rows
template <typename scalar_t>
__device__ void single_launch_tail(const PartialParams& p, int h, long row0, int nrows) {
  __shared__ int last_s;
  __threadfence();
  __syncthreads();
  if (threadIdx.x == 0) {
    int* ctr = p.counters + (long)h * gridDim.z + blockIdx.z;
    const int prev = atomicAdd(ctr, 1);
    last_s = prev == p.S - 1;
    if (last_s) *ctr = 0;
  }
  __syncthreads();
  if (!last_s) return;
  __threadfence();
  merge_rows<scalar_t>(p, h, row0, nrows);
}

template <typename scalar_t, typename stat_t, int BITS, int KMODE, bool FUSED>
__global__ void __launch_bounds__(NT) decode_partial_kernel(PartialParams p) {
  constexpr int W = D * BITS / 32;          // int32 words per token row (16 for INT4, 8 for INT2)
  constexpr int WPL = CPL * BITS / 32;      // words per lane in the score phase (2 / 1)
  constexpr uint32_t MASK = (1u << BITS) - 1;
  const int split = blockIdx.x, h = blockIdx.y, r0 = blockIdx.z * RB;
  const bool fp_seg = split >= p.Sqs;       // block-uniform: FP16 part or quantized tokens
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int nrows = min(RB, p.R - r0);
  const int t_begin = (fp_seg ? split - p.Sqs : split) * p.chunk;
  const int t_end = min(fp_seg ? p.Lf : p.lens[h], t_begin + p.chunk);
  const long row0 = (long)h * p.R + r0;  // first output row

  if (t_begin >= t_end) {  // nothing in this split for this head (ragged lengths)
    for (int r = 0; r < nrows; r++) p.o_part[((row0 + r) * p.S + split) * D + tid] = 0.f;
    if (tid < nrows) {
      p.m_part[(row0 + tid) * p.S + split] = -CUDART_INF_F;
      p.l_part[(row0 + tid) * p.S + split] = 0.f;
    }
    if (FUSED) single_launch_tail<scalar_t>(p, h, row0, nrows);
    return;
  }

  // q_s[r][i * 8 + j] = q[r][16 j + 4 i .. 16 j + 4 i + 3]: lane j of a token reads float4 i at a bank-free offset
  __shared__ float4 q_s[RB][D / 4];
  __shared__ __align__(16) float s_s[RB][TT];
  __shared__ float bias_s[RB], m_s[RB], l_s[RB], alpha_s[RB];
  // Value tile: INT codes (TT * W words) or FP16 values (TT * D), whichever segment this block reads
  __shared__ __align__(16) unsigned char vbuf[TT * D * sizeof(scalar_t)];
  __shared__ float vs_s[TT][VGMAX], vz_s[TT][VGMAX];
  __shared__ int row_s[TT];  // kmode 0: key group row of each token of the tile
  uint32_t* vc_s = reinterpret_cast<uint32_t*>(vbuf);
  const scalar_t* vf_s = reinterpret_cast<const scalar_t*>(vbuf);

  const bool use_qt = !fp_seg && p.qt != nullptr;
  const scalar_t* qr = reinterpret_cast<const scalar_t*>(p.qr);
  for (int idx = tid; idx < RB * (D / 4); idx += NT) {
    const int r = idx / (D / 4), f = idx % (D / 4), i = f / LPT, j = f % LPT;
    const int c = CPL * j + 4 * i;
    float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
    if (r < nrows) {
      const int row = r0 + r;
      if (use_qt) {
        const float* src = p.qt + h * p.qt_h + (long)row * p.qt_r + c;
        v = make_float4(src[0], src[1], src[2], src[3]);
      } else {  // row = g * Sq + s -> query head h * group + g, query s
        const scalar_t* src = qr + (long)(h * p.group + row / p.Sq) * p.qr_h + (long)(row % p.Sq) * p.qr_s + c;
        v = make_float4(to_float(src[0]), to_float(src[1]), to_float(src[2]), to_float(src[3]));
      }
    }
    q_s[r][f] = v;
  }
  if (tid < RB) {
    bias_s[tid] = (use_qt && p.has_bias && tid < nrows) ? p.qt[h * p.qt_h + (long)(r0 + tid) * p.qt_r + D] : 0.f;
    m_s[tid] = -CUDART_INF_F;
    l_s[tid] = 0.f;
  }
  float acc[RB];
#pragma unroll
  for (int r = 0; r < RB; r++) acc[r] = 0.f;
  __syncthreads();

  if (FUSED && !fp_seg && p.key_map != nullptr) {
    // Same arithmetic and order as qtransform_kernel: y[c] = sum_k q[k] M[k][c] (sequential fma), bias by
    // warp shuffle then the 4 warp sums in order
    __shared__ float qx_s[RB][D];
    __shared__ float red_s[RB][NT / 32];
    for (int idx = tid; idx < RB * D; idx += NT) {
      const int r = idx / D, c = idx % D;
      float v = 0.f;
      if (r < nrows) {
        const int row = r0 + r;
        v = to_float(qr[(long)(h * p.group + row / p.Sq) * p.qr_h + (long)(row % p.Sq) * p.qr_s + c]);
      }
      qx_s[r][c] = v;
    }
    __syncthreads();
    const float* M = p.key_map + (long)h * D * (D + 1);
    float y[RB];
#pragma unroll
    for (int r = 0; r < RB; r++) y[r] = 0.f;
#pragma unroll 8
    for (int k = 0; k < D; k++) {
      const float m = __ldg(M + k * (D + 1) + tid);
#pragma unroll
      for (int r = 0; r < RB; r++) y[r] = fmaf(qx_s[r][k], m, y[r]);
    }
    const float mb = __ldg(M + tid * (D + 1) + D);
#pragma unroll
    for (int r = 0; r < RB; r++) {
      float b = qx_s[r][tid] * mb;
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) b += __shfl_xor_sync(0xffffffffu, b, off);
      if (lane == 0) red_s[r][warp] = b;
    }
    __syncthreads();
#pragma unroll
    for (int r = 0; r < RB; r++) qx_s[r][tid] = r < nrows ? y[r] : 0.f;
    __syncthreads();
    for (int idx = tid; idx < RB * (D / 4); idx += NT) {
      const int r = idx / (D / 4), f = idx % (D / 4), i = f / LPT, j2 = f % LPT;
      const int c = CPL * j2 + 4 * i;
      q_s[r][f] = make_float4(qx_s[r][c], qx_s[r][c + 1], qx_s[r][c + 2], qx_s[r][c + 3]);
    }
    if (tid < RB) bias_s[tid] = tid < nrows ? red_s[tid][0] + red_s[tid][1] + red_s[tid][2] + red_s[tid][3] : 0.f;
    __syncthreads();
  }

  const long head_tok = fp_seg ? (long)h * p.Lf : (long)h * p.Nmax;  // first token row of this head
  const stat_t* ks = reinterpret_cast<const stat_t*>(p.ks);
  const stat_t* kz = reinterpret_cast<const stat_t*>(p.kz);
  const stat_t* vs = reinterpret_cast<const stat_t*>(p.vs);
  const stat_t* vz = reinterpret_cast<const stat_t*>(p.vz);
  const scalar_t* kf = reinterpret_cast<const scalar_t*>(p.kf);
  const scalar_t* vf = reinterpret_cast<const scalar_t*>(p.vf);
  const int tg = tid / LPT, j = tid % LPT;  // token slot and lane within it (score phase)
  const int vgs = D / p.VG;                  // value group size
  const int vg = tid / vgs;                  // value group of this thread's channel
  // Causal limit of the FP16 part for row j of the score phase (bottom-right aligned, like FlashAttention)
  const int fp_limit = p.Lf - p.Sq + ((r0 + j) % p.Sq);

  for (int t0 = t_begin; t0 < t_end; t0 += TT) {
    const int nt = min(TT, t_end - t0);

    // Value tile -> shared, 16-byte loads, zeros past nt (padded slots add 0 * 0)
    if (fp_seg) {
      const uint4* src = reinterpret_cast<const uint4*>(vf + (head_tok + t0) * D);
      uint4* dst = reinterpret_cast<uint4*>(vbuf);
      constexpr int PER_TOK = D * sizeof(scalar_t) / 16;
      for (int i = tid; i < TT * PER_TOK; i += NT)
        dst[i] = i < nt * PER_TOK ? __ldg(src + i) : make_uint4(0u, 0u, 0u, 0u);
    } else {
      const uint4* src = reinterpret_cast<const uint4*>(p.vc + (head_tok + t0) * W);
      uint4* dst = reinterpret_cast<uint4*>(vbuf);
      for (int i = tid; i < TT * W / 4; i += NT)
        dst[i] = i < nt * W / 4 ? __ldg(src + i) : make_uint4(0u, 0u, 0u, 0u);
      for (int i = tid; i < TT * VGMAX; i += NT) {
        const int t = i / VGMAX, g = i % VGMAX;
        const bool ok = t < nt && g < p.VG;
        vs_s[t][g] = ok ? to_float(vs[(head_tok + t0 + t) * p.VG + g]) : 0.f;
        vz_s[t][g] = ok ? to_float(vz[(head_tok + t0 + t) * p.VG + g]) : 0.f;
      }
      if (KMODE == 0 && tid < TT)
        row_s[tid] = tid < nt ? __ldg(p.lut + ((__ldg(p.pos + head_tok + t0 + tid) - p.sys_len) >> p.gshift)) : 0;
    }
    __syncthreads();

    // Scores: LPT lanes per token, CPL channels per lane, all RB rows at once
    for (int tt = tg; tt < TT; tt += NT / LPT) {
      float part[RB];
#pragma unroll
      for (int r = 0; r < RB; r++) part[r] = 0.f;
      if (tt < nt) {
        const long t = head_tok + t0 + tt;
        float k[CPL];
        if (fp_seg) {
          load16(kf + t * D + CPL * j, k);
        } else {
          uint32_t w[WPL];
#pragma unroll
          for (int i = 0; i < WPL; i++) w[i] = __ldg(p.kc + t * W + j * WPL + i);
          if (KMODE == 0) {
            const int row = row_s[tt];
            float s[CPL], z[CPL];
            const long off = ((long)h * p.n_groups + row) * D + CPL * j;
            load16(ks + off, s);
            load16(kz + off, z);
#pragma unroll
            for (int c = 0; c < CPL; c++) {
              const uint32_t code = (w[(c * BITS) / 32] >> ((c * BITS) % 32)) & MASK;
              k[c] = fmaf(s[c], (float)code, z[c]);
            }
          } else {
            const int g = (CPL * j) / (D / p.KG);
            const float s = to_float(ks[t * p.KG + g]), z = to_float(kz[t * p.KG + g]);
#pragma unroll
            for (int c = 0; c < CPL; c++) {
              const uint32_t code = (w[(c * BITS) / 32] >> ((c * BITS) % 32)) & MASK;
              k[c] = fmaf(s, (float)code, z);
            }
          }
        }
#pragma unroll
        for (int r = 0; r < RB; r++) {
          float sum = 0.f;
#pragma unroll
          for (int i = 0; i < 4; i++) {
            const float4 qv = q_s[r][i * LPT + j];
            sum = fmaf(qv.x, k[4 * i], sum);
            sum = fmaf(qv.y, k[4 * i + 1], sum);
            sum = fmaf(qv.z, k[4 * i + 2], sum);
            sum = fmaf(qv.w, k[4 * i + 3], sum);
          }
          part[r] = sum;
        }
      }
#pragma unroll
      for (int r = 0; r < RB; r++) {
#pragma unroll
        for (int off = LPT / 2; off > 0; off >>= 1) part[r] += __shfl_xor_sync(0xffffffffu, part[r], off);
      }
      // Lane j of the token writes row j (RB == LPT)
      float mine = 0.f;
#pragma unroll
      for (int r = 0; r < RB; r++) mine = (r == j) ? part[r] : mine;
      const bool ok = tt < nt && j < nrows && (!fp_seg || t0 + tt <= fp_limit);
      s_s[j][tt] = ok ? (mine + bias_s[j]) * p.scale_log2 : -CUDART_INF_F;
    }
    __syncthreads();

    // Online softmax (log2 domain): each warp updates RB / 4 rows, two tokens per lane
#pragma unroll
    for (int rr = 0; rr < RB / (NT / 32); rr++) {
      const int r = warp * (RB / (NT / 32)) + rr;
      const float x0 = s_s[r][lane], x1 = s_s[r][lane + 32];
      float mx = fmaxf(x0, x1);
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off));
      const float m_old = m_s[r];
      const float m_new = fmaxf(m_old, mx);
      float p0 = 0.f, p1 = 0.f, alpha = 1.f;
      if (m_new != -CUDART_INF_F) {
        p0 = exp2f(x0 - m_new);
        p1 = exp2f(x1 - m_new);
        alpha = exp2f(m_old - m_new);
      }
      float sum = p0 + p1;
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, off);
      s_s[r][lane] = p0;
      s_s[r][lane + 32] = p1;
      if (lane == 0) {
        l_s[r] = l_s[r] * alpha + sum;
        m_s[r] = m_new;
        alpha_s[r] = alpha;
      }
    }
    __syncthreads();

    // Values: thread = channel, all RB rows
#pragma unroll
    for (int r = 0; r < RB; r++) acc[r] *= alpha_s[r];
    const int wi = (tid * BITS) / 32, shift = (tid * BITS) % 32;
    for (int tt = 0; tt < TT; tt += 4) {
      float v[4];
#pragma unroll
      for (int u = 0; u < 4; u++) {
        if (fp_seg) {
          v[u] = to_float(vf_s[(tt + u) * D + tid]);
        } else {
          const uint32_t code = (vc_s[(tt + u) * W + wi] >> shift) & MASK;
          v[u] = fmaf(vs_s[tt + u][vg], (float)code, vz_s[tt + u][vg]);
        }
      }
#pragma unroll
      for (int r = 0; r < RB; r++) {
        const float4 pr = *reinterpret_cast<const float4*>(&s_s[r][tt]);
        acc[r] = fmaf(pr.x, v[0], acc[r]);
        acc[r] = fmaf(pr.y, v[1], acc[r]);
        acc[r] = fmaf(pr.z, v[2], acc[r]);
        acc[r] = fmaf(pr.w, v[3], acc[r]);
      }
    }
    __syncthreads();
  }

  for (int r = 0; r < nrows; r++) p.o_part[((row0 + r) * p.S + split) * D + tid] = acc[r];
  if (tid < nrows) {
    p.m_part[(row0 + tid) * p.S + split] = m_s[tid];
    p.l_part[(row0 + tid) * p.S + split] = l_s[tid];
  }
  if (FUSED) single_launch_tail<scalar_t>(p, h, row0, nrows);
}

// qt[h, r, :] = q_row @ key_map[h] ([D, D + 1] fp32), row r = g * Sq + s of KV head h. Grid (H, R), D threads.
template <typename scalar_t>
__global__ void __launch_bounds__(D) qtransform_kernel(const scalar_t* __restrict__ qr, long qr_h, long qr_s, int Sq,
                                                       int group, const float* __restrict__ key_map,
                                                       float* __restrict__ qt) {
  __shared__ float q_s[D];
  __shared__ float red[D / 32];
  const int h = blockIdx.x, r = blockIdx.y, c = threadIdx.x, R = gridDim.y;
  q_s[c] = to_float(qr[(long)(h * group + r / Sq) * qr_h + (long)(r % Sq) * qr_s + c]);
  __syncthreads();
  const float* M = key_map + (long)h * D * (D + 1);
  float y = 0.f;
#pragma unroll 8
  for (int k = 0; k < D; k++) y = fmaf(q_s[k], __ldg(M + k * (D + 1) + c), y);
  float* out = qt + ((long)h * R + r) * (D + 1);
  out[c] = y;
  float b = q_s[c] * __ldg(M + c * (D + 1) + D);  // bias column
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) b += __shfl_xor_sync(0xffffffffu, b, off);
  if ((c & 31) == 0) red[c >> 5] = b;
  __syncthreads();
  if (c == 0) out[D] = red[0] + red[1] + red[2] + red[3];
}

// One block per output row (KV head h, row r = g * Sq + s -> query head h * group + g, query s), one thread per channel
template <typename scalar_t>
__global__ void __launch_bounds__(D) combine_kernel(
    const float* __restrict__ o_part, const float* __restrict__ m_part, const float* __restrict__ l_part, int S,
    int Sqs, const float* __restrict__ rot_t, scalar_t* __restrict__ out, float* __restrict__ lse_out, int R,
    int group, int Sq, int Hq) {
  __shared__ float o_s[D];
  const long row = blockIdx.x;
  const int d = threadIdx.x;
  const int h = row / R, r = row % R, g = r / Sq, s = r % Sq, hq = h * group + g;
  float M = -CUDART_INF_F;
  for (int i = 0; i < S; i++) M = fmaxf(M, m_part[row * S + i]);
  float L = 0.f, oq = 0.f, of = 0.f;
  if (M != -CUDART_INF_F) {
    for (int i = 0; i < S; i++) {
      const float w = exp2f(m_part[row * S + i] - M);
      L += l_part[row * S + i] * w;
      const float x = o_part[(row * S + i) * D + d] * w;
      if (i < Sqs) oq += x; else of += x;
    }
  }
  if (rot_t != nullptr) {  // quantized part: oq @ R_v^T = sum_k oq[k] rot_t[k][d]
    o_s[d] = oq;
    __syncthreads();
    float y = 0.f;
#pragma unroll 8
    for (int k = 0; k < D; k++) y = fmaf(o_s[k], __ldg(rot_t + k * D + d), y);
    oq = y;
  }
  float o = 0.f, lse = -CUDART_INF_F;  // natural log, like FlashAttention's softmax_lse
  if (L > 0.f) {
    o = (oq + of) / L;
    lse = (M + log2f(L)) * 0.6931471805599453f;
  }
  out[((long)s * Hq + hq) * D + d] = static_cast<scalar_t>(o);
  if (lse_out != nullptr && d == 0) lse_out[(long)hq * Sq + s] = lse;
}

template <typename scalar_t, typename stat_t, int BITS, bool FUSED>
void launch_mode(int kmode, const PartialParams& p, dim3 grid, cudaStream_t stream) {
  if (kmode == 0)
    decode_partial_kernel<scalar_t, stat_t, BITS, 0, FUSED><<<grid, NT, 0, stream>>>(p);
  else
    decode_partial_kernel<scalar_t, stat_t, BITS, 1, FUSED><<<grid, NT, 0, stream>>>(p);
}

template <typename scalar_t, typename stat_t, int BITS>
void launch_bits(int kmode, const PartialParams& p, dim3 grid, cudaStream_t stream) {
  if (p.counters != nullptr)
    launch_mode<scalar_t, stat_t, BITS, true>(kmode, p, grid, stream);
  else
    launch_mode<scalar_t, stat_t, BITS, false>(kmode, p, grid, stream);
}

template <typename scalar_t, typename stat_t>
void launch_stat(int bits, int kmode, const PartialParams& p, dim3 grid, cudaStream_t stream) {
  if (bits == 4)
    launch_bits<scalar_t, stat_t, 4>(kmode, p, grid, stream);
  else
    launch_bits<scalar_t, stat_t, 2>(kmode, p, grid, stream);
}

template <typename scalar_t>
void launch(bool stat_fp16, int bits, int kmode, const PartialParams& p, dim3 grid, cudaStream_t stream) {
  if (stat_fp16)
    launch_stat<scalar_t, __half>(bits, kmode, p, grid, stream);
  else
    launch_stat<scalar_t, float>(bits, kmode, p, grid, stream);
}

}  // namespace

// query [1, Hq, Sq, D] (fp16 / bf16, last dim contiguous); key_map: [H, D, D + 1] fp32 or empty: the quantized
// splits use q @ key_map[h] (column D: additive score bias), computed by qtransform_kernel; kc / vc
// [H, Nmax, D * bits / 32] int32; kmode 0: ks / kz [H, G, D], pos [H, Nmax] int32, lut int32; kmode 1: ks / kz
// [H, Nmax, KG]; vs / vz [H, Nmax, VG] (stats fp16 or fp32, one dtype); lens [H] int32; kf / vf: FP16 part
// [H, Lf, D] contiguous in the query dtype (Lf may be 0), causal bottom-right.
// Returns o_part [H, R, S, D], m_part [H, R, S], l_part [H, R, S] (fp32, log2 domain) and the number of quantized
// splits (the first ones).
static std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, int64_t> partial_impl(
    torch::Tensor query, torch::Tensor key_map, torch::Tensor kc, torch::Tensor ks, torch::Tensor kz, torch::Tensor pos,
    torch::Tensor lut, torch::Tensor vc, torch::Tensor vs, torch::Tensor vz, torch::Tensor lens, torch::Tensor kf,
    torch::Tensor vf, int64_t bits, int64_t kmode, int64_t sys_len, int64_t gshift, int64_t chunk, double scale,
    bool single, const float* rot_p, torch::Tensor* counters, torch::Tensor* out_t, torch::Tensor* lse_t) {
  TORCH_CHECK(bits == 2 || bits == 4, "bits must be 2 or 4");
  TORCH_CHECK(kmode == 0 || kmode == 1, "kmode must be 0 (channel) or 1 (token)");
  TORCH_CHECK(query.is_cuda() && query.dim() == 4 && query.size(0) == 1 && query.size(3) == D && query.stride(3) == 1,
              "query: [1, Hq, Sq, 128], last dim contiguous");
  const auto qdtype = query.scalar_type();
  TORCH_CHECK(qdtype == torch::kFloat16 || qdtype == torch::kBFloat16, "query: fp16 or bf16");
  const int Hq = query.size(1), Sq = query.size(2);
  TORCH_CHECK(kc.dim() == 3, "kc: [H, Nmax, W]");
  const int H = kc.size(0);
  TORCH_CHECK(Hq % H == 0, "query heads must be a multiple of the KV heads");
  const int group = Hq / H, R = group * Sq;
  const int W = D * bits / 32;
  for (auto* t : {&kc, &vc}) {
    TORCH_CHECK(t->scalar_type() == torch::kInt32 && t->is_contiguous() && t->dim() == 3 && t->size(0) == H && t->size(2) == W,
                "codes: contiguous int32 [H, Nmax, D * bits / 32]");
  }
  const int Nmax = kc.size(1);
  TORCH_CHECK(vc.size(1) == Nmax, "K / V codes differ in Nmax");
  const bool has_qt = key_map.numel() > 0;
  if (has_qt) {
    TORCH_CHECK(key_map.scalar_type() == torch::kFloat32 && key_map.is_contiguous() && key_map.dim() == 3 &&
                key_map.size(0) == H && key_map.size(1) == D && key_map.size(2) == D + 1, "key_map: fp32 [H, 128, 129]");
  }
  TORCH_CHECK(ks.scalar_type() == kz.scalar_type() && ks.scalar_type() == vs.scalar_type() && vs.scalar_type() == vz.scalar_type(),
              "all statistics must share one dtype");
  TORCH_CHECK(ks.scalar_type() == torch::kFloat16 || ks.scalar_type() == torch::kFloat32, "statistics: fp16 or fp32");
  for (auto* t : {&ks, &kz, &vs, &vz}) TORCH_CHECK(t->is_contiguous() && t->dim() == 3 && t->size(0) == H, "statistics: contiguous [H, ., .]");
  TORCH_CHECK(vs.size(1) == Nmax && vz.sizes() == vs.sizes(), "vs / vz: [H, Nmax, VG]");
  const int VG = vs.size(2);
  TORCH_CHECK(VG >= 1 && VG <= VGMAX && D % VG == 0, "value groups per row must divide 128 and be <= 4");
  int KG = 1, n_groups = 0;
  if (kmode == 0) {
    TORCH_CHECK(ks.size(2) == D && kz.sizes() == ks.sizes(), "kmode 0: ks / kz [H, G, D]");
    TORCH_CHECK(pos.scalar_type() == torch::kInt32 && pos.is_contiguous() && pos.dim() == 2 && pos.size(0) == H && pos.size(1) == Nmax, "pos: int32 [H, Nmax]");
    TORCH_CHECK(lut.scalar_type() == torch::kInt32 && lut.is_contiguous(), "lut: int32");
    n_groups = ks.size(1);
  } else {
    TORCH_CHECK(ks.size(1) == Nmax && kz.sizes() == ks.sizes(), "kmode 1: ks / kz [H, Nmax, KG]");
    KG = ks.size(2);
    TORCH_CHECK(D % KG == 0 && (D / KG) % CPL == 0, "kmode 1: key group size must be a multiple of 16");
  }
  TORCH_CHECK(lens.scalar_type() == torch::kInt32 && lens.numel() == H && lens.is_contiguous(), "lens: int32 [H]");
  const int Lf = kf.numel() == 0 ? 0 : kf.size(1);
  if (Lf > 0) {
    for (auto* t : {&kf, &vf}) {
      TORCH_CHECK(t->scalar_type() == qdtype && t->is_contiguous() && t->dim() == 3 && t->size(0) == H && t->size(1) == Lf && t->size(2) == D,
                  "kf / vf: contiguous [H, Lf, 128] in the query dtype");
    }
    TORCH_CHECK(Lf >= Sq, "the FP16 part must hold the queries' own tokens (causal)");
  }
  TORCH_CHECK(chunk > 0 && chunk % TT == 0, "chunk must be a positive multiple of 64");
  const int Sqs = std::max<int64_t>(1, (Nmax + chunk - 1) / chunk);
  const int S = Sqs + (Lf + chunk - 1) / chunk;
  const c10::cuda::CUDAGuard guard(query.device());
  auto f32 = query.options().dtype(torch::kFloat32);
  auto o_part = torch::empty({H, R, S, D}, f32);
  auto m_part = torch::empty({H, R, S}, f32);
  auto l_part = torch::empty({H, R, S}, f32);
  auto stream = at::cuda::getCurrentCUDAStream();
  torch::Tensor qt;
  if (has_qt && !single) {
    qt = torch::empty({H, R, D + 1}, f32);
    if (qdtype == torch::kFloat16)
      qtransform_kernel<__half><<<dim3(H, R), D, 0, stream>>>(reinterpret_cast<const __half*>(query.data_ptr()),
          query.stride(1), query.stride(2), Sq, group, key_map.data_ptr<float>(), qt.data_ptr<float>());
    else
      qtransform_kernel<__nv_bfloat16><<<dim3(H, R), D, 0, stream>>>(
          reinterpret_cast<const __nv_bfloat16*>(query.data_ptr()), query.stride(1), query.stride(2), Sq, group,
          key_map.data_ptr<float>(), qt.data_ptr<float>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }

  PartialParams p;
  p.qr = query.data_ptr(); p.qr_h = query.stride(1); p.qr_s = query.stride(2);
  const bool use_qt = has_qt && !single;
  p.qt = use_qt ? qt.data_ptr<float>() : nullptr; p.qt_h = use_qt ? qt.stride(0) : 0; p.qt_r = use_qt ? qt.stride(1) : 0;
  p.has_bias = use_qt;
  p.key_map = (has_qt && single) ? key_map.data_ptr<float>() : nullptr;
  p.rot_t = rot_p; p.Hq = Hq; p.counters = nullptr; p.out = nullptr; p.lse_out = nullptr;
  if (single) {
    const int row_blocks = (R + RB - 1) / RB;
    TORCH_CHECK(counters->scalar_type() == torch::kInt32 && counters->is_contiguous() && counters->is_cuda() &&
                counters->numel() >= (long)H * row_blocks, "counters: zeroed int32 CUDA buffer of >= H * row blocks");
    *out_t = torch::empty({1, Sq, Hq, D}, query.options());
    *lse_t = torch::empty({Hq, Sq}, f32);
    p.counters = counters->data_ptr<int>(); p.out = out_t->data_ptr(); p.lse_out = lse_t->data_ptr<float>();
  }
  p.Sq = Sq; p.group = group;
  p.kc = reinterpret_cast<const uint32_t*>(kc.data_ptr<int>()); p.ks = ks.data_ptr(); p.kz = kz.data_ptr();
  p.pos = kmode == 0 ? pos.data_ptr<int>() : nullptr; p.lut = kmode == 0 ? lut.data_ptr<int>() : nullptr;
  p.sys_len = sys_len; p.gshift = gshift; p.n_groups = n_groups;
  p.vc = reinterpret_cast<const uint32_t*>(vc.data_ptr<int>()); p.vs = vs.data_ptr(); p.vz = vz.data_ptr();
  p.lens = lens.data_ptr<int>();
  p.kf = Lf > 0 ? kf.data_ptr() : nullptr; p.vf = Lf > 0 ? vf.data_ptr() : nullptr; p.Lf = Lf;
  p.o_part = o_part.data_ptr<float>(); p.m_part = m_part.data_ptr<float>(); p.l_part = l_part.data_ptr<float>();
  p.R = R; p.Nmax = Nmax; p.KG = KG; p.VG = VG; p.chunk = chunk; p.S = S; p.Sqs = Sqs;
  p.scale_log2 = static_cast<float>(scale * 1.4426950408889634);
  dim3 grid(S, H, (R + RB - 1) / RB);
  const bool stat16 = ks.scalar_type() == torch::kFloat16;
  if (qdtype == torch::kFloat16)
    launch<__half>(stat16, bits, kmode, p, grid, stream);
  else
    launch<__nv_bfloat16>(stat16, bits, kmode, p, grid, stream);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {o_part, m_part, l_part, Sqs};
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, int64_t> fused_decode_partial(
    torch::Tensor query, torch::Tensor key_map, torch::Tensor kc, torch::Tensor ks, torch::Tensor kz, torch::Tensor pos,
    torch::Tensor lut, torch::Tensor vc, torch::Tensor vs, torch::Tensor vz, torch::Tensor lens, torch::Tensor kf,
    torch::Tensor vf, int64_t bits, int64_t kmode, int64_t sys_len, int64_t gshift, int64_t chunk, double scale) {
  return partial_impl(query, key_map, kc, ks, kz, pos, lut, vc, vs, vz, lens, kf, vf, bits, kmode, sys_len, gshift,
                      chunk, scale, false, nullptr, nullptr, nullptr, nullptr);
}

// Single launch: query transform, split-K partials and the merge (+ OSCAR value rotation) in one kernel.
// counters: int32 CUDA buffer of >= H * ceil(group * Sq / 8) zeros (left zeroed by the kernel). Returns {out, lse}
// exactly like fused_decode_partial + fused_decode_combine.
std::vector<torch::Tensor> fused_decode_single(
    torch::Tensor query, torch::Tensor key_map, torch::Tensor kc, torch::Tensor ks, torch::Tensor kz, torch::Tensor pos,
    torch::Tensor lut, torch::Tensor vc, torch::Tensor vs, torch::Tensor vz, torch::Tensor lens, torch::Tensor kf,
    torch::Tensor vf, int64_t bits, int64_t kmode, int64_t sys_len, int64_t gshift, int64_t chunk, double scale,
    c10::optional<torch::Tensor> rot_t, torch::Tensor counters) {
  const float* rot_p = nullptr;
  if (rot_t.has_value()) {
    TORCH_CHECK(rot_t->scalar_type() == torch::kFloat32 && rot_t->is_contiguous() && rot_t->numel() == D * D, "rot_t: fp32 [128, 128]");
    rot_p = rot_t->data_ptr<float>();
  }
  torch::Tensor out, lse;
  partial_impl(query, key_map, kc, ks, kz, pos, lut, vc, vs, vz, lens, kf, vf, bits, kmode, sys_len, gshift, chunk,
               scale, true, rot_p, &counters, &out, &lse);
  return {out, lse};
}

// Merge the splits -> out [1, Sq, Hq, D] in out_dtype and lse [Hq, Sq] (natural log). rot_t [D, D] fp32 (= R_v^T):
// the quantized splits' sum is rotated (out = o @ R_v^T) before the FP16 splits are added.
std::vector<torch::Tensor> fused_decode_combine(
    torch::Tensor o_part, torch::Tensor m_part, torch::Tensor l_part, int64_t Sqs, c10::optional<torch::Tensor> rot_t,
    int64_t group, int64_t Sq, c10::ScalarType out_dtype) {
  TORCH_CHECK(o_part.is_contiguous() && o_part.dim() == 4 && o_part.size(3) == D, "o_part: [H, R, S, 128]");
  const int H = o_part.size(0), R = o_part.size(1), S = o_part.size(2);
  TORCH_CHECK(R == group * Sq, "R must be group * Sq");
  const int Hq = H * group;
  TORCH_CHECK(out_dtype == torch::kFloat16 || out_dtype == torch::kBFloat16, "out dtype: fp16 or bf16");
  const float* rot_p = nullptr;
  if (rot_t.has_value()) {
    TORCH_CHECK(rot_t->scalar_type() == torch::kFloat32 && rot_t->is_contiguous() && rot_t->numel() == D * D, "rot_t: fp32 [128, 128]");
    rot_p = rot_t->data_ptr<float>();
  }
  const c10::cuda::CUDAGuard guard(o_part.device());
  auto out = torch::empty({1, Sq, Hq, D}, o_part.options().dtype(out_dtype));
  auto lse = torch::empty({Hq, Sq}, o_part.options());
  auto stream = at::cuda::getCurrentCUDAStream();
  const long rows = (long)H * R;
  if (out_dtype == torch::kFloat16) {
    combine_kernel<at::Half><<<rows, D, 0, stream>>>(
        o_part.data_ptr<float>(), m_part.data_ptr<float>(), l_part.data_ptr<float>(), S, Sqs, rot_p,
        out.data_ptr<at::Half>(), lse.data_ptr<float>(), R, group, Sq, Hq);
  } else {
    combine_kernel<at::BFloat16><<<rows, D, 0, stream>>>(
        o_part.data_ptr<float>(), m_part.data_ptr<float>(), l_part.data_ptr<float>(), S, Sqs, rot_p,
        out.data_ptr<at::BFloat16>(), lse.data_ptr<float>(), R, group, Sq, Hq);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {out, lse};
}
