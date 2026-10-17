// Bindings of fused_decode.cu (ours) and KIVI's vendored gemv_cuda.cu (MIT, see LICENSE) in one JIT extension.
#include <torch/extension.h>
#include <tuple>
#include "gemv_cuda.h"

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, int64_t> fused_decode_partial(
    torch::Tensor query, torch::Tensor key_map, torch::Tensor kc, torch::Tensor ks, torch::Tensor kz, torch::Tensor pos,
    torch::Tensor lut, torch::Tensor vc, torch::Tensor vs, torch::Tensor vz, torch::Tensor lens, torch::Tensor kf,
    torch::Tensor vf, int64_t bits, int64_t kmode, int64_t sys_len, int64_t gshift, int64_t chunk, double scale);

std::vector<torch::Tensor> fused_decode_combine(
    torch::Tensor o_part, torch::Tensor m_part, torch::Tensor l_part, int64_t Sqs, c10::optional<torch::Tensor> rot_t,
    int64_t group, int64_t Sq, c10::ScalarType out_dtype);

std::vector<torch::Tensor> fused_decode_single(
    torch::Tensor query, torch::Tensor key_map, torch::Tensor kc, torch::Tensor ks, torch::Tensor kz, torch::Tensor pos,
    torch::Tensor lut, torch::Tensor vc, torch::Tensor vs, torch::Tensor vz, torch::Tensor lens, torch::Tensor kf,
    torch::Tensor vf, int64_t bits, int64_t kmode, int64_t sys_len, int64_t gshift, int64_t chunk, double scale,
    c10::optional<torch::Tensor> rot_t, torch::Tensor counters);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("fused_decode_partial", &fused_decode_partial, "Split-K low-bit KV decode attention (partials)");
  m.def("fused_decode_single", &fused_decode_single, "Single-launch decode: query transform + partials + merge");
  m.def("fused_decode_combine", &fused_decode_combine, "Merge splits (+ OSCAR value rotation)");
  m.def("gemv_forward_cuda_outer_dim", &gemv_forward_cuda_outer_dim, "KIVI: batched GEMV, codes packed along OC");
}
