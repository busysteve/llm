#pragma once

#include "llm/generate.hpp"
#include "llm/tokenizer.hpp"

#include <cstdint>
#include <filesystem>
#include <memory>
#include <random>
#include <string>
#include <string_view>
#include <vector>

namespace nn {
class Context;
}

namespace llm {
namespace qwen4 {

// Magic and version for Qwen4 checkpoints written by hf import (Q4M1).
constexpr uint32_t kQwen4Magic = 0x314D3451u;  // "Q4M1"
constexpr uint32_t kQwen4Version = 1u;

// True when dir/model.bin starts with Q4M1, or dir/config.json parses with
// model_type qwen4_moe, qwen4_moe_text, qwen4_exp, or qwen4.
bool is_qwen4_directory(const std::filesystem::path& dir);

struct Config {
  int vocab_size = 0;
  int hidden_size = 0;
  int num_hidden_layers = 0;
  int num_attention_heads = 0;
  int num_key_value_heads = 0;
  int head_dim = 0;
  int max_position_embeddings = 0;
  float rms_norm_eps = 1e-6f;
  float rope_theta = 10000000.f;
  float partial_rotary_factor = 0.25f;

  // Hyper-Connections (Gated Residual). hc_count == 1 means standard residual.
  int hc_count = 4;
  int hc_lowrank = 256;

  // Gated DeltaNet (linear_attention layers).
  int linear_conv_kernel_dim = 4;
  int linear_key_head_dim = 128;
  int linear_num_key_heads = 16;
  int linear_num_value_heads = 32;
  int linear_value_head_dim = 128;
  bool linear_output_gate_sigmoid = true;  // output_gate_type == "sigmoid" vs "silu"

  // Qwen Sparse Attention (full_attention layers).
  int indexer_n_heads = 4;
  int indexer_kv_heads = 1;
  int indexer_head_dim = 128;
  int indexer_budget = 2048;
  int indexer_compress_ratio = 4;

  // Mixture of Experts (num_experts == 0 => dense MLP using moe_intermediate_size).
  int num_experts = 256;
  int num_experts_per_tok = 8;
  int moe_intermediate_size = 512;
  int shared_expert_intermediate_size = 512;

  // Per-Layer Embeddings (PLE n-gram table).
  int ngram_size = 3;
  int heads_per_ngram = 8;
  int ple_conv_kernel_size = 4;
  int ple_embed_dim = 2048;
  int split_ngram_parts = 128;
  int32_t eos_token_id = 248044;
  std::vector<int> ple_layer_ids;  // 1-indexed as in config.json (e.g. {2} -> layer index 1)

  // Per-layer kind: 0 = linear_attention, 1 = full_attention.
  std::vector<uint8_t> layer_types;
};

class Model {
 public:
  // Loads from dir/model.bin (Q4M1 written by hf import), or directly from an
  // unimported Hugging Face Qwen4 safetensors directory when model.bin is absent.
  // Tensors are memory-mapped read-only so large MoE + PLE checkpoints load
  // without copying weights into heap RAM.
  static std::unique_ptr<Model> load(nn::Context& ctx, const std::filesystem::path& dir);

  const Config& config() const;
  int vocab_size() const;
  int max_seq_len() const;
  bool is_split() const;
  std::string placement_summary() const;

  struct State;
  struct StateDeleter {
    void operator()(State* p) const;
  };
  using StatePtr = std::unique_ptr<State, StateDeleter>;
  StatePtr create_state() const;

  // Runs causal prefill over prompt_ids and returns logits for the final token
  // (length vocab_size).
  std::vector<float> prefill(const std::vector<int32_t>& prompt_ids, State& state) const;

  // Advances the incremental state by one token and returns logits (length vocab_size).
  std::vector<float> decode_step(int32_t token_id, State& state) const;

  // High-level text generation helpers matching llm::Generator semantics.
  std::string generate(const Tokenizer& tok, std::string_view prompt, GenerateConfig cfg,
                       std::mt19937& rng) const;
  std::string generate_ids(const Tokenizer& tok, const std::vector<int32_t>& prompt_ids,
                           GenerateConfig cfg, std::mt19937& rng) const;

  ~Model();
  Model(const Model&) = delete;
  Model& operator=(const Model&) = delete;

 private:
  struct Impl;
  explicit Model(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> impl_;
};

}  // namespace qwen4
}  // namespace llm
