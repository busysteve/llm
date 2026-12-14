#include "llm/placement.hpp"

#include "nn/context.hpp"
#include "nn/transformer.hpp"

#include <cctype>
#include <limits>
#include <stdexcept>
#include <string>

#ifdef LLM_NN_CUDA_CPU
#include "nn/place.hpp"
#endif

namespace llm {
namespace {

bool is_auto_text(std::string_view text) {
  if (text.size() != 4) return false;
  return std::tolower(static_cast<unsigned char>(text[0])) == 'a' &&
         std::tolower(static_cast<unsigned char>(text[1])) == 'u' &&
         std::tolower(static_cast<unsigned char>(text[2])) == 't' &&
         std::tolower(static_cast<unsigned char>(text[3])) == 'o';
}

}  // namespace

bool has_cuda_cpu_split() {
#ifdef LLM_NN_CUDA_CPU
  return true;
#else
  return false;
#endif
}

int parse_cuda_layers_arg(std::string_view text) {
  if (text.empty()) throw std::runtime_error("cuda_layers");
  if (is_auto_text(text)) return -1;
  int value = 0;
  for (char ch : text) {
    if (ch < '0' || ch > '9') throw std::runtime_error("cuda_layers");
    const int digit = ch - '0';
    if (value > (std::numeric_limits<int>::max() - digit) / 10) {
      throw std::runtime_error("cuda_layers");
    }
    value = value * 10 + digit;
  }
  return value;
}

size_t parse_gpu_memory_mb_arg(std::string_view text) {
  if (text.empty()) throw std::runtime_error("gpu_memory_mb");
  size_t value = 0;
  for (char ch : text) {
    if (ch < '0' || ch > '9') throw std::runtime_error("gpu_memory_mb");
    const size_t digit = static_cast<size_t>(ch - '0');
    if (value > (std::numeric_limits<size_t>::max() - digit) / 10) {
      throw std::runtime_error("gpu_memory_mb");
    }
    value = value * 10 + digit;
  }
  if (value == 0 || value > (std::numeric_limits<size_t>::max() >> 20)) {
    throw std::runtime_error("gpu_memory_mb");
  }
  return value;
}

void configure_context(nn::Context& ctx, const PlacementConfig& cfg, bool for_training) {
  if (cfg.activation_dtype) {
    ctx.set_activation_dtype(*cfg.activation_dtype);
  }
#ifdef LLM_NN_CUDA_CPU
  ctx.set_training_budget(for_training);
  if (cfg.gpu_memory_reserve_mb > 0) {
    ctx.set_cuda_memory_reserve(cfg.gpu_memory_reserve_mb << 20);
  }
  if (cfg.gpu_memory_limit_mb > 0) {
    ctx.set_cuda_memory_limit(cfg.gpu_memory_limit_mb << 20);
  }
  if (cfg.cuda_layers >= 0) {
    ctx.set_cuda_layers_override(cfg.cuda_layers);
  }
#else
  (void)for_training;
  if (cfg.has_explicit_override()) {
    throw std::runtime_error("cuda_layers/gpu_memory_mb require the cuda_cpu backend");
  }
#endif
}

void apply_placement(nn::Transformer& model, const PlacementConfig& cfg, bool for_training) {
#ifdef LLM_NN_CUDA_CPU
  if (cfg.cuda_layers >= 0) {
    const int total = model.network().layer_count();
    const int clamped = cfg.cuda_layers > total ? total : cfg.cuda_layers;
    model.set_cuda_layers(clamped);
    return;
  }
  model.auto_split(for_training);
#else
  (void)model;
  (void)for_training;
  if (cfg.has_explicit_override()) {
    throw std::runtime_error("cuda_layers/gpu_memory_mb require the cuda_cpu backend");
  }
#endif
}

bool is_split(const nn::Transformer& model) {
#ifdef LLM_NN_CUDA_CPU
  return model.cuda_layers() < model.network().layer_count() ||
         model.embedding_place() == nn::Place::Cpu;
#else
  (void)model;
  return false;
#endif
}

nn::DType parse_activation_dtype_arg(std::string_view text) {
  std::string low;
  low.reserve(text.size());
  for (char ch : text) low.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(ch))));
  if (low == "f32" || low == "fp32" || low == "float32") return nn::DType::Float32;
  if (low == "bf16" || low == "bfloat16") return nn::DType::BFloat16;
  if (low == "fp8" || low == "fp8-e4m3" || low == "fp8_e4m3" || low == "e4m3" || low == "f8_e4m3") {
    return nn::DType::Float8E4M3;
  }
  if (low == "fp8-e5m2" || low == "fp8_e5m2" || low == "e5m2" || low == "f8_e5m2") {
    return nn::DType::Float8E5M2;
  }
  throw std::runtime_error("activation_dtype");
}

const char* activation_dtype_name(nn::DType dtype) {
  switch (dtype) {
    case nn::DType::Float32: return "f32";
    case nn::DType::BFloat16: return "bf16";
    case nn::DType::Float8E4M3: return "fp8-e4m3";
    case nn::DType::Float8E5M2: return "fp8-e5m2";
  }
  return "f32";
}

std::string placement_summary(const nn::Transformer& model) {
#ifdef LLM_NN_CUDA_CPU
  const int total = model.network().layer_count();
  const int on_cuda = model.cuda_layers();
  const int on_cpu = total - on_cuda;
  const char* emb = model.embedding_place() == nn::Place::Cuda ? "CUDA" : "CPU";
  return std::to_string(on_cuda) + "/" + std::to_string(total) + " trunk layers on CUDA, " +
         std::to_string(on_cpu) + " on CPU, embeddings on " + emb;
#else
  (void)model;
  return {};
#endif
}

}  // namespace llm
