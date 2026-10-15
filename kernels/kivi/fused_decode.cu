// Fused low-bit KV decode attention for InfiniPot-V's QuantizedKVCache (fused_kv.py, docs/fused_kernel.md).
//
// Derived from KIVI's gemv_cuda.cu (https://github.com/jy-yuan/KIVI, MIT License, Copyright (c) 2024 jiayi yuan;
// see kernels/kivi/LICENSE): the codes are KIVI's int32 packs (32 / bits values per word, value j at bits
// [j * bits, (j + 1) * bits)) and are dequantized in registers as scale * code + zero, as in KIVI's GEMV. Unlike
// KIVI's two GEMVs, one kernel computes the scores, the softmax and the value sum (split-K flash decoding), so the
// scores never go to global memory, and every KV head's tokens are read once for all query heads of its GQA group.
//
// decode_partial: grid (split, kv head, row block). A block takes RB query rows of one KV head and the tokens
//   [split * chunk, min(len[h], (split + 1) * chunk)) of that head, and writes the unnormalized partial output, the
//   running max and the sum of exp2 (log2 domain) of its rows. Heads may keep different numbers of tokens (len[h]);
//   the arrays are padded to Nmax tokens per head and the padding is never read.
// combine: grid (row), D threads. Merges the splits, optionally rotates the result (out @ rot^T, OSCAR values),
//   optionally merges an FP16 part given as (out, lse) by log-sum-exp, and writes [Sq, Hq, D] in the model dtype.
//
// Key formats (kmode):
//   0 "channel" (KIVI): k_hat[t, d] = ks[row(t), d] * code[t, d] + kz[row(t), d], ks / kz [H, G, D] (one row per
//     live key group of 32 consecutive positions), row(t) = lut[(pos[t] - sys_len) >> gshift].
//   1 "token" (OSCAR, minmax): k_hat[t, d] = ks[t, g] * code[t, d] + kz[t, g] with g = d / (D / KG), ks / kz
//     [H, Nmax, KG]. The query is transformed on the host (q @ R_k for OSCAR, q * std for minmax) and an additive
//     per-row bias (q . key mean) passed as column D of q.
// Values: v_hat[t, d] = vs[t, g] * code[t, d] + vz[t, g], g = d / (D / VG), vs / vz [H, Nmax, VG].
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <math_constants.h>
#include <cmath>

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

// 16 consecutive statistics -> fp32 (16-byte aligned)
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

struct PartialParams {
  const float* q; long q_hs, q_rs; bool has_bias;  // q [H, R, D (+1 bias column)]
  const uint32_t* kc; const void* ks; const void* kz;
  const int* pos; const int* lut; int sys_len, gshift, n_groups, lut_len;
  const uint32_t* vc; const void* vs; const void* vz;
  const int* lens;
  float* o_part; float* m_part; float* l_part;  // [H, R, S, D], [H, R, S]
  int R, Nmax, KG, VG, chunk, S;
  float scale_log2;  // softmax scale * log2(e)
};

template <typename stat_t, int BITS, int KMODE>
__global__ void __launch_bounds__(NT) decode_partial_kernel(PartialParams p) {
  constexpr int W = D * BITS / 32;          // int32 words per token row (16 for INT4, 8 for INT2)
  constexpr int WPL = CPL * BITS / 32;      // words per lane in the score phase (2 / 1)
  constexpr uint32_t MASK = (1u << BITS) - 1;
  const int split = blockIdx.x, h = blockIdx.y, r0 = blockIdx.z * RB;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int nrows = min(RB, p.R - r0);
  const int t_begin = split * p.chunk;
  const int t_end = min(p.lens[h], t_begin + p.chunk);
  const long row0 = (long)h * p.R + r0;  // first output row

  if (t_begin >= t_end) {  // nothing in this split for this head (ragged lengths)
    for (int r = 0; r < nrows; r++) p.o_part[((row0 + r) * p.S + split) * D + tid] = 0.f;
    if (tid < nrows) {
      p.m_part[(row0 + tid) * p.S + split] = -CUDART_INF_F;
      p.l_part[(row0 + tid) * p.S + split] = 0.f;
    }
    return;
  }

  // q_s[r][i * 8 + j] = q[r][16 j + 4 i .. 16 j + 4 i + 3]: lane j of a token reads float4 i at a bank-free offset
  __shared__ float4 q_s[RB][D / 4];
  __shared__ __align__(16) float s_s[RB][TT];
  __shared__ float bias_s[RB], m_s[RB], l_s[RB], alpha_s[RB];
  __shared__ __align__(16) uint32_t vc_s[TT * W];
  __shared__ float vs_s[TT][VGMAX], vz_s[TT][VGMAX];

  for (int idx = tid; idx < RB * (D / 4); idx += NT) {
    const int r = idx / (D / 4), f = idx % (D / 4), i = f / LPT, j = f % LPT;
    float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
    if (r < nrows) {
      const float* src = p.q + h * p.q_hs + (long)(r0 + r) * p.q_rs + CPL * j + 4 * i;
      v = make_float4(src[0], src[1], src[2], src[3]);
    }
    q_s[r][f] = v;
  }
  if (tid < RB) {
    bias_s[tid] = (p.has_bias && tid < nrows) ? p.q[h * p.q_hs + (long)(r0 + tid) * p.q_rs + D] : 0.f;
    m_s[tid] = -CUDART_INF_F;
    l_s[tid] = 0.f;
  }
  float acc[RB];
#pragma unroll
  for (int r = 0; r < RB; r++) acc[r] = 0.f;
  __syncthreads();

  const long head_tok = (long)h * p.Nmax;  // first token row of this head
  const stat_t* ks = reinterpret_cast<const stat_t*>(p.ks);
  const stat_t* kz = reinterpret_cast<const stat_t*>(p.kz);
  const stat_t* vs = reinterpret_cast<const stat_t*>(p.vs);
  const stat_t* vz = reinterpret_cast<const stat_t*>(p.vz);
  const int tg = tid / LPT, j = tid % LPT;  // token slot and lane within it (score phase)
  const int vgs = D / p.VG;                  // value group size
  const int vg = tid / vgs;                  // value group of this thread's channel

  for (int t0 = t_begin; t0 < t_end; t0 += TT) {
    const int nt = min(TT, t_end - t0);

    // Value codes and statistics of the tile -> shared (zeros past nt so that padded slots add 0 * 0)
    {
      const uint4* src = reinterpret_cast<const uint4*>(p.vc + (head_tok + t0) * W);
      uint4* dst = reinterpret_cast<uint4*>(vc_s);
      for (int i = tid; i < TT * W / 4; i += NT)
        dst[i] = i < nt * W / 4 ? src[i] : make_uint4(0u, 0u, 0u, 0u);
      for (int i = tid; i < TT * VGMAX; i += NT) {
        const int t = i / VGMAX, g = i % VGMAX;
        const bool ok = t < nt && g < p.VG;
        vs_s[t][g] = ok ? to_float(vs[(head_tok + t0 + t) * p.VG + g]) : 0.f;
        vz_s[t][g] = ok ? to_float(vz[(head_tok + t0 + t) * p.VG + g]) : 0.f;
      }
    }

    // Scores: LPT lanes per token, CPL channels per lane, all RB rows at once
    for (int tt = tg; tt < TT; tt += NT / LPT) {
      float part[RB];
#pragma unroll
      for (int r = 0; r < RB; r++) part[r] = 0.f;
      if (tt < nt) {
        const long t = head_tok + t0 + tt;
        uint32_t w[WPL];
#pragma unroll
        for (int i = 0; i < WPL; i++) w[i] = __ldg(p.kc + t * W + j * WPL + i);
        float k[CPL];
        if (KMODE == 0) {
          const int row = __ldg(p.lut + ((__ldg(p.pos + t) - p.sys_len) >> p.gshift));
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
      s_s[j][tt] = (tt < nt && j < nrows) ? (mine + bias_s[j]) * p.scale_log2 : -CUDART_INF_F;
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
      __syncwarp();
      if (lane == 0) {
        l_s[r] = l_s[r] * alpha + sum;
        m_s[r] = m_new;
        alpha_s[r] = alpha;
      }
    }
    __syncthreads();

    // Values: thread = channel, all RB rows
    {
      const int wi = (tid * BITS) / 32, shift = (tid * BITS) % 32;
#pragma unroll
      for (int r = 0; r < RB; r++) acc[r] *= alpha_s[r];
      for (int tt = 0; tt < TT; tt += 4) {
        float v[4];
#pragma unroll
        for (int u = 0; u < 4; u++) {
          const uint32_t code = (vc_s[(tt + u) * W + wi] >> shift) & MASK;
          v[u] = fmaf(vs_s[tt + u][vg], (float)code, vz_s[tt + u][vg]);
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
    }
    __syncthreads();
  }

  for (int r = 0; r < nrows; r++) p.o_part[((row0 + r) * p.S + split) * D + tid] = acc[r];
  if (tid < nrows) {
    p.m_part[(row0 + tid) * p.S + split] = m_s[tid];
    p.l_part[(row0 + tid) * p.S + split] = l_s[tid];
  }
}

// One block per output row (KV head h, row r = g * Sq + s -> query head h * group + g, query s), one thread per channel
template <typename scalar_t>
__global__ void __launch_bounds__(D) combine_kernel(
    const float* __restrict__ o_part, const float* __restrict__ m_part, const float* __restrict__ l_part, int S,
    const float* __restrict__ rot, const scalar_t* __restrict__ o_fp, const float* __restrict__ lse_fp,
    scalar_t* __restrict__ out, float* __restrict__ lse_out, int R, int group, int Sq, int Hq) {
  const long row = blockIdx.x;
  const int d = threadIdx.x;
  const int h = row / R, r = row % R, g = r / Sq, s = r % Sq, hq = h * group + g;
  float M = -CUDART_INF_F;
  for (int i = 0; i < S; i++) M = fmaxf(M, m_part[row * S + i]);
  float L = 0.f, o = 0.f;
  if (M != -CUDART_INF_F) {
    for (int i = 0; i < S; i++) {
      const float w = exp2f(m_part[row * S + i] - M);
      L += l_part[row * S + i] * w;
      o += o_part[(row * S + i) * D + d] * w;
    }
  }
  float lse = -CUDART_INF_F;  // natural log, like FlashAttention's softmax_lse
  if (L > 0.f) {
    o /= L;
    lse = (M + log2f(L)) * 0.6931471805599453f;
  } else {
    o = 0.f;
  }
  if (rot != nullptr) {  // out = o @ rot^T
    __shared__ float o_s[D];
    o_s[d] = o;
    __syncthreads();
    float y = 0.f;
#pragma unroll 8
    for (int k = 0; k < D; k++) y = fmaf(o_s[k], __ldg(rot + d * D + k), y);
    o = y;
  }
  const long out_idx = ((long)s * Hq + hq) * D + d;
  if (o_fp != nullptr) {
    const float lf = lse_fp[(long)hq * Sq + s];
    const float lt = (lse == -CUDART_INF_F) ? lf : (lf == -CUDART_INF_F ? lse : fmaxf(lse, lf) + log1pf(expf(-fabsf(lse - lf))));
    const float wq = (lse == -CUDART_INF_F) ? 0.f : expf(lse - lt);
    const float wf = (lf == -CUDART_INF_F) ? 0.f : expf(lf - lt);
    o = o * wq + static_cast<float>(o_fp[out_idx]) * wf;
    lse = lt;
  }
  out[out_idx] = static_cast<scalar_t>(o);
  if (lse_out != nullptr && d == 0) lse_out[(long)hq * Sq + s] = lse;
}

template <typename stat_t, int BITS>
void launch_partial_bits(int kmode, const PartialParams& p, dim3 grid, cudaStream_t stream) {
  if (kmode == 0)
    decode_partial_kernel<stat_t, BITS, 0><<<grid, NT, 0, stream>>>(p);
  else
    decode_partial_kernel<stat_t, BITS, 1><<<grid, NT, 0, stream>>>(p);
}

template <typename stat_t>
void launch_partial(int bits, int kmode, const PartialParams& p, dim3 grid, cudaStream_t stream) {
  if (bits == 4)
    launch_partial_bits<stat_t, 4>(kmode, p, grid, stream);
  else
    launch_partial_bits<stat_t, 2>(kmode, p, grid, stream);
}

}  // namespace

// q [H, R, D or D + 1] fp32 (column D: additive score bias); kc / vc [H, Nmax, D * bits / 32] int32;
// kmode 0: ks / kz [H, G, D], pos [H, Nmax] int32, lut int32; kmode 1: ks / kz [H, Nmax, KG];
// vs / vz [H, Nmax, VG] (stats fp16 or fp32, all the same dtype); lens [H] int32.
// Returns o_part [H, R, S, D], m_part [H, R, S], l_part [H, R, S] (fp32, log2 domain).
std::vector<torch::Tensor> fused_decode_partial(
    torch::Tensor q, torch::Tensor kc, torch::Tensor ks, torch::Tensor kz, torch::Tensor pos, torch::Tensor lut,
    torch::Tensor vc, torch::Tensor vs, torch::Tensor vz, torch::Tensor lens, int64_t bits, int64_t kmode,
    int64_t sys_len, int64_t gshift, int64_t chunk, double scale) {
  TORCH_CHECK(bits == 2 || bits == 4, "bits must be 2 or 4");
  TORCH_CHECK(kmode == 0 || kmode == 1, "kmode must be 0 (channel) or 1 (token)");
  TORCH_CHECK(q.is_cuda() && q.scalar_type() == torch::kFloat32 && q.dim() == 3 && q.stride(2) == 1, "q: [H, R, D(+1)] fp32");
  TORCH_CHECK(q.size(2) == D || q.size(2) == D + 1, "head_dim must be 128");
  const int H = q.size(0), R = q.size(1);
  const int W = D * bits / 32;
  for (auto* t : {&kc, &vc}) {
    TORCH_CHECK(t->scalar_type() == torch::kInt32 && t->is_contiguous() && t->dim() == 3 && t->size(0) == H && t->size(2) == W,
                "codes: contiguous int32 [H, Nmax, D * bits / 32]");
  }
  const int Nmax = kc.size(1);
  TORCH_CHECK(vc.size(1) == Nmax, "K / V codes differ in Nmax");
  TORCH_CHECK(ks.scalar_type() == kz.scalar_type() && ks.scalar_type() == vs.scalar_type() && vs.scalar_type() == vz.scalar_type(),
              "all statistics must share one dtype");
  TORCH_CHECK(ks.scalar_type() == torch::kFloat16 || ks.scalar_type() == torch::kFloat32, "statistics: fp16 or fp32");
  for (auto* t : {&ks, &kz, &vs, &vz}) TORCH_CHECK(t->is_contiguous() && t->dim() == 3 && t->size(0) == H, "statistics: contiguous [H, ., .]");
  TORCH_CHECK(vs.size(1) == Nmax && vz.sizes() == vs.sizes(), "vs / vz: [H, Nmax, VG]");
  const int VG = vs.size(2);
  TORCH_CHECK(VG >= 1 && VG <= VGMAX && D % VG == 0, "value groups per row must divide 128 and be <= 4");
  int KG = 1, n_groups = 0, lut_len = 0;
  if (kmode == 0) {
    TORCH_CHECK(ks.size(2) == D && kz.sizes() == ks.sizes(), "kmode 0: ks / kz [H, G, D]");
    TORCH_CHECK(pos.scalar_type() == torch::kInt32 && pos.is_contiguous() && pos.size(0) == H && pos.size(1) == Nmax, "pos: int32 [H, Nmax]");
    TORCH_CHECK(lut.scalar_type() == torch::kInt32 && lut.is_contiguous(), "lut: int32");
    n_groups = ks.size(1);
    lut_len = lut.numel();
  } else {
    TORCH_CHECK(ks.size(1) == Nmax && kz.sizes() == ks.sizes(), "kmode 1: ks / kz [H, Nmax, KG]");
    KG = ks.size(2);
    TORCH_CHECK(D % KG == 0 && (D / KG) % CPL == 0, "kmode 1: key group size must be a multiple of 16");
  }
  TORCH_CHECK(lens.scalar_type() == torch::kInt32 && lens.numel() == H && lens.is_contiguous(), "lens: int32 [H]");
  TORCH_CHECK(chunk > 0 && chunk % TT == 0, "chunk must be a positive multiple of 64");
  const int S = std::max<int64_t>(1, (Nmax + chunk - 1) / chunk);
  const c10::cuda::CUDAGuard guard(q.device());
  auto f32 = q.options();
  auto o_part = torch::empty({H, R, S, D}, f32);
  auto m_part = torch::empty({H, R, S}, f32);
  auto l_part = torch::empty({H, R, S}, f32);

  PartialParams p;
  p.q = q.data_ptr<float>(); p.q_hs = q.stride(0); p.q_rs = q.stride(1); p.has_bias = q.size(2) == D + 1;
  p.kc = reinterpret_cast<const uint32_t*>(kc.data_ptr<int>()); p.ks = ks.data_ptr(); p.kz = kz.data_ptr();
  p.pos = kmode == 0 ? pos.data_ptr<int>() : nullptr; p.lut = kmode == 0 ? lut.data_ptr<int>() : nullptr;
  p.sys_len = sys_len; p.gshift = gshift; p.n_groups = n_groups; p.lut_len = lut_len;
  p.vc = reinterpret_cast<const uint32_t*>(vc.data_ptr<int>()); p.vs = vs.data_ptr(); p.vz = vz.data_ptr();
  p.lens = lens.data_ptr<int>();
  p.o_part = o_part.data_ptr<float>(); p.m_part = m_part.data_ptr<float>(); p.l_part = l_part.data_ptr<float>();
  p.R = R; p.Nmax = Nmax; p.KG = KG; p.VG = VG; p.chunk = chunk; p.S = S;
  p.scale_log2 = static_cast<float>(scale * 1.4426950408889634);
  if (Nmax == 0) {  // no tokens: empty partials
    o_part.zero_(); m_part.fill_(-INFINITY); l_part.zero_();
    return {o_part, m_part, l_part};
  }
  dim3 grid(S, H, (R + RB - 1) / RB);
  auto stream = at::cuda::getCurrentCUDAStream();
  if (ks.scalar_type() == torch::kFloat16)
    launch_partial<__half>(bits, kmode, p, grid, stream);
  else
    launch_partial<float>(bits, kmode, p, grid, stream);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {o_part, m_part, l_part};
}

// Merge the splits -> out [1, Sq, Hq, D] in out_dtype and lse [Hq, Sq] (natural log). rot [D, D] fp32: out = o @ rot^T
// before the FP16 merge; o_fp [*, Sq, Hq, D] / lse_fp [*, Hq, Sq]: FP16 part merged by log-sum-exp.
std::vector<torch::Tensor> fused_decode_combine(
    torch::Tensor o_part, torch::Tensor m_part, torch::Tensor l_part, c10::optional<torch::Tensor> rot,
    c10::optional<torch::Tensor> o_fp, c10::optional<torch::Tensor> lse_fp, int64_t group, int64_t Sq,
    c10::ScalarType out_dtype) {
  TORCH_CHECK(o_part.is_contiguous() && o_part.dim() == 4 && o_part.size(3) == D, "o_part: [H, R, S, 128]");
  const int H = o_part.size(0), R = o_part.size(1), S = o_part.size(2);
  TORCH_CHECK(R == group * Sq, "R must be group * Sq");
  const int Hq = H * group;
  TORCH_CHECK(out_dtype == torch::kFloat16 || out_dtype == torch::kBFloat16, "out dtype: fp16 or bf16");
  const float* rot_p = nullptr;
  if (rot.has_value()) {
    TORCH_CHECK(rot->scalar_type() == torch::kFloat32 && rot->is_contiguous() && rot->numel() == D * D, "rot: fp32 [128, 128]");
    rot_p = rot->data_ptr<float>();
  }
  const bool fp = o_fp.has_value();
  if (fp) {
    TORCH_CHECK(lse_fp.has_value(), "o_fp needs lse_fp");
    TORCH_CHECK(o_fp->scalar_type() == out_dtype && o_fp->is_contiguous() && o_fp->numel() == (long)Sq * Hq * D, "o_fp: contiguous [1, Sq, Hq, 128] in out_dtype");
    TORCH_CHECK(lse_fp->scalar_type() == torch::kFloat32 && lse_fp->is_contiguous() && lse_fp->numel() == (long)Hq * Sq, "lse_fp: contiguous fp32 [1, Hq, Sq]");
  }
  const c10::cuda::CUDAGuard guard(o_part.device());
  auto out = torch::empty({1, Sq, Hq, D}, o_part.options().dtype(out_dtype));
  auto lse = torch::empty({Hq, Sq}, o_part.options());
  auto stream = at::cuda::getCurrentCUDAStream();
  const long rows = (long)H * R;
  if (out_dtype == torch::kFloat16) {
    combine_kernel<at::Half><<<rows, D, 0, stream>>>(
        o_part.data_ptr<float>(), m_part.data_ptr<float>(), l_part.data_ptr<float>(), S, rot_p,
        fp ? o_fp->data_ptr<at::Half>() : nullptr, fp ? lse_fp->data_ptr<float>() : nullptr,
        out.data_ptr<at::Half>(), lse.data_ptr<float>(), R, group, Sq, Hq);
  } else {
    combine_kernel<at::BFloat16><<<rows, D, 0, stream>>>(
        o_part.data_ptr<float>(), m_part.data_ptr<float>(), l_part.data_ptr<float>(), S, rot_p,
        fp ? o_fp->data_ptr<at::BFloat16>() : nullptr, fp ? lse_fp->data_ptr<float>() : nullptr,
        out.data_ptr<at::BFloat16>(), lse.data_ptr<float>(), R, group, Sq, Hq);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {out, lse};
}
