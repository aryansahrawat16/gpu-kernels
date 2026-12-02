#include <torch/extension.h>

torch::Tensor sgemm(torch::Tensor A, torch::Tensor B, int64_t kernel);
torch::Tensor fused_softmax(torch::Tensor x, double scale, bool causal);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("sgemm", &sgemm, "FP32 matmul. kernel: 0 naive, 1 coalesced, 2 smem, 3 regtile, 4 warptile",
        py::arg("A"), py::arg("B"), py::arg("kernel"));
  m.def("fused_softmax", &fused_softmax, "softmax(x * scale) over the last dim, optional causal mask",
        py::arg("x"), py::arg("scale"), py::arg("causal"));
}
