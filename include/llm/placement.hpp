#pragma once

#include "nn/dtype.hpp"

#include <cstddef>
#include <optional>
#include <string>
#include <string_view>

namespace nn {
class Context;
class Transformer;
}  // namespace nn

namespace llm {

// Controls GPU-first, CPU-second layer placement when built against nnCUDA_CPU.
struct PlacementConfig {
  // -1 = automatic GPU-first, CPU-second split using available GPU memory.
  // >= 0 = explicit number of leading trunk layers on CUDA (0 = all CPU).
  int cuda_layers = -1;
  // Optional cap on CUDA memory in MiB (0 = use available GPU memory minus reserve).
  size_t gpu_memory_limit_mb = 0;
  // Optional GPU memory reserve headroom in MiB (0 = nnCUDA_CPU default).
  size_t gpu_memory_reserve_mb = 0;
  // Optional activation dtype override (f32, bf16, fp8-e4m3, fp8-e5m2).
  // Applies on all backends (CPU, CUDA, CUDA+CPU).
  std::optional<nn::DType> activation_dtype;

  bool has_explicit_override() const {
    return cuda_layers >= 0 || gpu_memory_limit_mb > 0 || gpu_memory_reserve_mb > 0;
  }
};

// True when llm was built against nnCUDA_CPU.
bool has_cuda_cpu_split();

// Parses "auto" (-1) or a non-negative integer layer count. Throws std::runtime_error("cuda_layers").
int parse_cuda_layers_arg(std::string_view text);

// Parses a positive MiB limit (or 0 to mean 0 MiB / CPU-only when used with --gpu-memory-mb).
// Throws std::runtime_error("gpu_memory_mb").
size_t parse_gpu_memory_mb_arg(std::string_view text);

// Configures ctx before building or loading models.
// On non-nnCUDA_CPU backends, this is a no-op when cfg has no explicit override, and throws if
// explicit CUDA/CPU split options were requested.
void configure_context(nn::Context& ctx, const PlacementConfig& cfg, bool for_training = false);

// Re-applies placement to an already-constructed Transformer.
void apply_placement(nn::Transformer& model, const PlacementConfig& cfg, bool for_training = false);

// True when any trunk layer or embedding table of model lives on CPU.
bool is_split(const nn::Transformer& model);

// Parses f32|float32|bf16|bfloat16|fp8|fp8-e4m3|e4m3|fp8-e5m2|e5m2.
// Throws std::runtime_error("activation_dtype") on invalid input.
nn::DType parse_activation_dtype_arg(std::string_view text);

// Human-readable name for DType ("f32", "bf16", "fp8-e4m3", "fp8-e5m2").
const char* activation_dtype_name(nn::DType dtype);

// Human-readable summary of GPU/CPU layer placement, or empty on non-nnCUDA_CPU backends.
std::string placement_summary(const nn::Transformer& model);

}  // namespace llm
