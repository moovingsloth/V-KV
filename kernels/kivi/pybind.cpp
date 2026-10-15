// Bindings of fused_decode.cu (ours) and KIVI's vendored gemv_cuda.cu (MIT, see LICENSE) in one JIT extension.
#include <torch/extension.h>
#include "gemv_cuda.h"

std::vector<torch::Tensor> fused_decode_partial(
    torch::Tensor q, torch::Tensor kc, torch::Tensor ks, torch::Tensor kz, torch::Tensor pos, torch::Tensor lut,
    torch::Tensor vc, torch::Tensor vs, torch::Tensor vz, torch::Tensor lens, int64_t bits, int64_t kmode,
    int64_t sys_len, int64_t gshift, int64_t chunk, double scale);

std::vector<torch::Tensor> fused_decode_combine(
    torch::Tensor o_part, torch::Tensor m_part, torch::Tensor l_part, c10::optional<torch::Tensor> rot,
    c10::optional<torch::Tensor> o_fp, c10::optional<torch::Tensor> lse_fp, int64_t group, int64_t Sq,
    c10::ScalarType out_dtype);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("fused_decode_partial", &fused_decode_partial, "Split-K low-bit KV decode attention (partials)");
  m.def("fused_decode_combine", &fused_decode_combine, "Merge splits (+ rotation, + FP16 part by LSE)");
  m.def("gemv_forward_cuda_outer_dim", &gemv_forward_cuda_outer_dim, "KIVI: batched GEMV, codes packed along OC");
}
