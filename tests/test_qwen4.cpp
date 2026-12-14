#include "llm/chat_template.hpp"
#include "llm/hf_tokenizer.hpp"
#include "llm/qwen4.hpp"
#include "nn/context.hpp"
#include "nn/dtype.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <string>
#include <vector>

namespace {

#define CHECK(cond)                                                                  \
  do {                                                                               \
    if (!(cond)) {                                                                   \
      std::fprintf(stderr, "CHECK failed: %s:%d: %s\n", __FILE__, __LINE__, #cond); \
      std::exit(1);                                                                  \
    }                                                                                \
  } while (0)

void write_text(const std::filesystem::path& path, const std::string& text) {
  std::filesystem::create_directories(path.parent_path());
  std::ofstream out(path, std::ios::binary);
  CHECK(static_cast<bool>(out));
  out.write(text.data(), static_cast<std::streamsize>(text.size()));
}

struct RawTensor {
  std::string name;
  std::string dtype;
  std::vector<int64_t> shape;
  std::vector<uint8_t> bytes;
};

std::vector<uint8_t> f32_bytes(const std::vector<float>& vals) {
  std::vector<uint8_t> out(vals.size() * 4);
  std::memcpy(out.data(), vals.data(), out.size());
  return out;
}

std::vector<uint8_t> i64_bytes(const std::vector<int64_t>& vals) {
  std::vector<uint8_t> out(vals.size() * 8);
  std::memcpy(out.data(), vals.data(), out.size());
  return out;
}

std::vector<float> make_weights(size_t n, uint32_t seed, float scale = 0.25f) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> dist(-scale, scale);
  std::vector<float> out(n);
  for (float& v : out) v = dist(rng);
  return out;
}

void write_safetensors(const std::filesystem::path& path, const std::vector<RawTensor>& tensors) {
  std::string header = "{";
  std::vector<uint8_t> data;
  for (size_t i = 0; i < tensors.size(); ++i) {
    while (data.size() % 8 != 0) data.push_back(0);
    const uint64_t begin = data.size();
    data.insert(data.end(), tensors[i].bytes.begin(), tensors[i].bytes.end());
    const uint64_t end = data.size();
    if (i) header += ',';
    header += '"' + tensors[i].name + "\":{\"dtype\":\"" + tensors[i].dtype + "\",\"shape\":[";
    for (size_t d = 0; d < tensors[i].shape.size(); ++d) {
      if (d) header += ',';
      header += std::to_string(tensors[i].shape[d]);
    }
    header += "],\"data_offsets\":[" + std::to_string(begin) + ',' + std::to_string(end) + "]}";
  }
  header += '}';
  std::ofstream out(path, std::ios::binary);
  CHECK(static_cast<bool>(out));
  const uint64_t hlen = header.size();
  uint8_t len_b[8];
  for (int i = 0; i < 8; ++i) len_b[i] = static_cast<uint8_t>(hlen >> (8 * i));
  out.write(reinterpret_cast<const char*>(len_b), 8);
  out.write(header.data(), static_cast<std::streamsize>(header.size()));
  out.write(reinterpret_cast<const char*>(data.data()), static_cast<std::streamsize>(data.size()));
}

void write_q4m1_bin(const std::filesystem::path& path, const std::vector<RawTensor>& tensors) {
  std::vector<uint8_t> buf;
  auto u8 = [&](uint8_t v) { buf.push_back(v); };
  auto u32 = [&](uint32_t v) {
    for (int i = 0; i < 4; ++i) buf.push_back(static_cast<uint8_t>(v >> (8 * i)));
  };
  auto i32 = [&](int32_t v) { u32(static_cast<uint32_t>(v)); };
  auto i64 = [&](int64_t v) {
    u32(static_cast<uint32_t>(v));
    u32(static_cast<uint32_t>(static_cast<uint64_t>(v) >> 32));
  };
  auto f32 = [&](float v) {
    uint32_t bits = 0;
    std::memcpy(&bits, &v, 4);
    u32(bits);
  };
  auto pad8 = [&]() {
    while (buf.size() % 8 != 0) buf.push_back(0);
  };

  u32(llm::qwen4::kQwen4Magic);
  u32(llm::qwen4::kQwen4Version);
  i32(12);  // vocab
  i32(8);   // hidden
  i32(2);   // layers
  i32(2);   // heads
  i32(1);   // kv_heads
  i32(4);   // head_dim
  i32(32);  // max_pos
  f32(1e-6f);
  f32(10000000.f);
  f32(0.5f);  // partial_rotary_factor -> rotary_dim = 2
  i32(2);     // hc_count
  i32(4);     // hc_lowrank
  i32(2);     // lin_conv_k
  i32(4);     // lin_kd
  i32(1);     // lin_nk
  i32(2);     // lin_nv
  i32(4);     // lin_vd
  i32(2);     // idx_nh
  i32(1);     // idx_nkv
  i32(4);     // idx_hd
  i32(4);     // idx_budget (triggers sparse selection once seq_len > 4!)
  i32(2);     // idx_compress_ratio
  i32(4);     // num_experts
  i32(2);     // num_experts_per_tok
  i32(4);     // moe_inter
  i32(4);     // shared_inter
  i32(3);     // ngram_size
  i32(2);     // heads_per_ngram
  i32(2);     // ple_conv_k
  i32(8);     // ple_embed_dim
  i32(2);     // split_ngram_parts
  i32(8);     // eos_token_id
  u32(1u);    // num_ple_layers
  i32(1);     // ple_layer_ids = [1] -> layer index 0
  u8(0u);     // layer 0: linear_attention
  u8(1u);     // layer 1: full_attention
  pad8();
  u32(2u);  // flags (not tied, linear_output_gate_sigmoid=true)
  u32(static_cast<uint32_t>(tensors.size()));

  for (const RawTensor& t : tensors) {
    std::string name = t.name;
    const std::string pfx = "model.language_model.";
    if (name.compare(0, pfx.size(), pfx) == 0) name.erase(0, pfx.size());
    u32(static_cast<uint32_t>(name.size()));
    buf.insert(buf.end(), name.begin(), name.end());
    u32(static_cast<uint32_t>(t.shape.size()));
    for (int64_t d : t.shape) i64(d);
    uint32_t dcode = 0u;
    if (t.dtype == "I64") dcode = 4u;
    else if (t.dtype == "F8_E4M3") dcode = 5u;
    else if (t.dtype == "F8_E5M2") dcode = 6u;
    u32(dcode);
    pad8();
    buf.insert(buf.end(), t.bytes.begin(), t.bytes.end());
    pad8();
  }

  std::ofstream out(path, std::ios::binary);
  CHECK(static_cast<bool>(out));
  out.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
}

}  // namespace

void run_qwen4_tests() {
  const std::filesystem::path root = std::filesystem::temp_directory_path() / "llm-qwen4-test";
  std::filesystem::remove_all(root);
  const std::filesystem::path hf_dir = root / "hf";
  const std::filesystem::path bin_dir = root / "bin";
  std::filesystem::create_directories(hf_dir);
  std::filesystem::create_directories(bin_dir);

  const std::string cfg_json =
      "{"
      "\"model_type\":\"qwen4_moe\","
      "\"text_config\":{"
      "\"model_type\":\"qwen4_moe_text\","
      "\"vocab_size\":12,\"hidden_size\":8,\"num_hidden_layers\":2,"
      "\"num_attention_heads\":2,\"num_key_value_heads\":1,\"head_dim\":4,"
      "\"max_position_embeddings\":32,\"rms_norm_eps\":1e-6,"
      "\"rope_parameters\":{\"rope_theta\":10000000,\"partial_rotary_factor\":0.5},"
      "\"hc_count\":2,\"hc_lowrank\":4,"
      "\"layer_types\":[\"linear_attention\",\"full_attention\"],"
      "\"linear_conv_kernel_dim\":2,\"linear_key_head_dim\":4,\"linear_num_key_heads\":1,"
      "\"linear_num_value_heads\":2,\"linear_value_head_dim\":4,\"output_gate_type\":\"sigmoid\","
      "\"indexer_n_heads\":2,\"indexer_kv_heads\":1,\"indexer_head_dim\":4,"
      "\"indexer_budget\":4,\"indexer_compress_ratio\":2,"
      "\"num_experts\":4,\"num_experts_per_tok\":2,\"moe_intermediate_size\":4,"
      "\"shared_expert_intermediate_size\":4,"
      "\"ngram_size\":3,\"heads_per_ngram\":2,\"ple_conv_kernel_size\":2,"
      "\"ple_embed_dim\":8,\"ple_layer_ids\":[1],\"split_ngram_parts\":2,"
      "\"eos_token_id\":8,\"tie_word_embeddings\":false"
      "}}";
  // Mini tiktoken vocab: base64 of 'a'..'h' (ids 0..7) + specials 8..11.
  const std::string tiktoken_txt =
      "YQ== 0\n"  // a
      "Yg== 1\n"  // b
      "Yw== 2\n"  // c
      "ZA== 3\n"  // d
      "ZQ== 4\n"  // e
      "Zg== 5\n"  // f
      "Zw== 6\n"  // g
      "aA== 7\n"; // h
  const std::string tok_cfg =
      "{"
      "\"tokenizer_class\":\"Qwen4Tokenizer\","
      "\"eos_token\":\"<|im_end|>\","
      "\"pad_token\":\"<|endoftext|>\","
      "\"added_tokens_decoder\":{"
      "\"8\":{\"content\":\"<|endoftext|>\",\"special\":true},"
      "\"9\":{\"content\":\"<|im_start|>\",\"special\":true},"
      "\"10\":{\"content\":\"<|im_end|>\",\"special\":true},"
      "\"11\":{\"content\":\"<think>\",\"special\":true}"
      "}"
      "}";
  const std::string gen_cfg = "{\"eos_token_id\":[10,8]}";

  for (const auto& d : {hf_dir, bin_dir}) {
    write_text(d / "config.json", cfg_json);
    write_text(d / "tiktoken.model", tiktoken_txt);
    write_text(d / "tokenizer_config.json", tok_cfg);
    write_text(d / "generation_config.json", gen_cfg);
  }

  std::vector<RawTensor> tensors;
  uint32_t seed = 100;
  auto push_f32 = [&](std::string name, std::vector<int64_t> shape, float scale = 0.25f) {
    int64_t n = 1;
    for (int64_t d : shape) n *= d;
    tensors.push_back(RawTensor{std::move(name), "F32", std::move(shape),
                                f32_bytes(make_weights(static_cast<size_t>(n), seed++, scale))});
  };

  push_f32("model.language_model.embed_tokens.weight", {12, 8});
  push_f32("lm_head.weight", {12, 8});
  push_f32("model.language_model.hyper_connection_mixer.hc_norm.weight", {16});
  push_f32("model.language_model.hyper_connection_mixer.input_mix_weight_down.weight", {4, 16});
  push_f32("model.language_model.hyper_connection_mixer.input_mix_weight_up.weight", {16, 4});

  for (int l = 0; l < 2; ++l) {
    const std::string p = "model.language_model.layers." + std::to_string(l) + ".";
    for (const char* hc : {"attn_hyper_connection.", "mlp_hyper_connection."}) {
      push_f32(p + hc + "hc_norm.weight", {16});
      push_f32(p + hc + "input_mix_weight_down.weight", {4, 16});
      push_f32(p + hc + "input_mix_weight_up.weight", {16, 4});
      push_f32(p + hc + "block_inject_weight.weight", {2, 16});
    }
    if (l == 0) {
      const std::string pp = p + "ple.";
      push_f32(pp + "key_proj.weight", {16, 8});
      push_f32(pp + "value_proj.weight", {8, 8});
      push_f32(pp + "norm_key.weight", {16});
      push_f32(pp + "norm_query.weight", {16});
      push_f32(pp + "norm_conv.weight", {16});
      push_f32(pp + "conv1d.weight", {16, 1, 2});
      tensors.push_back(RawTensor{pp + "ple_embedding.layer_multipliers", "I64", {3}, i64_bytes({101, 211, 307})});
      tensors.push_back(RawTensor{pp + "ple_embedding.ngram_heads_offsets", "I64", {4}, i64_bytes({0, 5, 10, 15})});
      tensors.push_back(RawTensor{pp + "ple_embedding.ngram_heads_vocab_sizes", "I64", {4}, i64_bytes({5, 5, 5, 5})});
      push_f32(pp + "ple_embedding.ngram_embedding.shard_0.weight", {10, 2});
      push_f32(pp + "ple_embedding.ngram_embedding.shard_1.weight", {10, 2});

      const std::string lp = p + "linear_attn.";
      push_f32(lp + "in_proj_qkv.weight", {16, 8});
      push_f32(lp + "in_proj_z.weight", {8, 8});
      push_f32(lp + "in_proj_a.weight", {2, 8});
      push_f32(lp + "in_proj_b.weight", {2, 8});
      push_f32(lp + "conv1d.weight", {16, 1, 2});
      push_f32(lp + "A_log", {2});
      push_f32(lp + "dt_bias", {2});
      push_f32(lp + "norm.weight", {4}, 1.0f);
      push_f32(lp + "out_proj.weight", {8, 8});
    } else {
      const std::string ap = p + "self_attn.";
      push_f32(ap + "q_proj.weight", {16, 8});
      push_f32(ap + "k_proj.weight", {4, 8});
      push_f32(ap + "v_proj.weight", {4, 8});
      push_f32(ap + "o_proj.weight", {8, 8});
      push_f32(ap + "q_norm.weight", {4});
      push_f32(ap + "k_norm.weight", {4});
      push_f32(ap + "indexer.index_qk_proj.weight", {12, 8});
      push_f32(ap + "indexer.q_layernorm.weight", {4});
      push_f32(ap + "indexer.k_layernorm.weight", {4});
    }
    const std::string mp = p + "mlp.";
    push_f32(mp + "gate.weight", {4, 8});
    push_f32(mp + "experts.gate_up_proj", {4, 8, 8});
    push_f32(mp + "experts.down_proj", {4, 8, 4});
    push_f32(mp + "shared_expert.gate_proj.weight", {4, 8});
    push_f32(mp + "shared_expert.up_proj.weight", {4, 8});
    push_f32(mp + "shared_expert.down_proj.weight", {8, 4});
    push_f32(mp + "shared_expert_gate.weight", {1, 8});
  }

  write_safetensors(hf_dir / "model.safetensors", tensors);
  write_q4m1_bin(bin_dir / "model.bin", tensors);

  CHECK(llm::qwen4::is_qwen4_directory(hf_dir));
  CHECK(llm::qwen4::is_qwen4_directory(bin_dir));
  CHECK(!llm::qwen4::is_qwen4_directory(root));

  nn::Context ctx;
  auto m_hf = llm::qwen4::Model::load(ctx, hf_dir);
  auto m_bin = llm::qwen4::Model::load(ctx, bin_dir);
  CHECK(m_hf->vocab_size() == 12);
  CHECK(m_bin->vocab_size() == 12);
  CHECK(m_bin->max_seq_len() == 32);

  // 6 tokens (includes eos_token_id=8 at index 2 to exercise PLE EOS reset AND seq_len > indexer_budget=4!).
  const std::vector<int32_t> full_seq = {0, 1, 8, 2, 3, 4};

  // Prefill all 6 tokens on both safetensors and Q4M1 models.
  auto st_hf = m_hf->create_state();
  const std::vector<float> logits_hf = m_hf->prefill(full_seq, *st_hf);
  auto st_bin = m_bin->create_state();
  const std::vector<float> logits_bin = m_bin->prefill(full_seq, *st_bin);
  CHECK(logits_hf.size() == 12 && logits_bin.size() == 12);
  for (size_t i = 0; i < 12; ++i) {
    CHECK(std::isfinite(logits_hf[i]));
    CHECK(std::fabs(logits_hf[i] - logits_bin[i]) < 1e-6f);
  }

  // Prefill first 3 tokens, then decode_step remaining 3 tokens: must match full prefill!
  auto st_inc = m_bin->create_state();
  (void)m_bin->prefill({0, 1, 8}, *st_inc);
  (void)m_bin->decode_step(2, *st_inc);
  (void)m_bin->decode_step(3, *st_inc);
  const std::vector<float> logits_inc = m_bin->decode_step(4, *st_inc);
  for (size_t i = 0; i < 12; ++i) {
    CHECK(std::fabs(logits_inc[i] - logits_bin[i]) < 1e-6f);
  }

  // High-level generation test using tiktoken HfTokenizer.
  const auto tok = llm::Tokenizer::load_directory(bin_dir);
  llm::GenerateConfig gen;
  gen.max_new_tokens = 4;
  gen.temperature = 0.f;
  std::mt19937 rng1(7);
  std::mt19937 rng2(7);
  const std::string out1 = m_bin->generate(*tok, "ab", gen, rng1);
  const std::string out2 = m_hf->generate(*tok, "ab", gen, rng2);
  CHECK(out1 == out2);

#ifdef LLM_NN_CUDA_CPU
  // Verify GPU-first, CPU-second placement modes (CPU-only, 1-layer split, memory-budgeted split,
  // and full GPU) all produce matching logits and respect cuda_memory_limit.
  {
    nn::Context cpu_ctx;
    cpu_ctx.set_cuda_layers_override(0);
    auto m_cpu = llm::qwen4::Model::load(cpu_ctx, bin_dir);
    CHECK(cpu_ctx.cuda_allocated_bytes() == 0);
    CHECK(m_cpu->is_split());
    auto st_cpu = m_cpu->create_state();
    const std::vector<float> logits_cpu = m_cpu->prefill(full_seq, *st_cpu);
    for (size_t i = 0; i < 12; ++i) {
      CHECK(std::fabs(logits_cpu[i] - logits_bin[i]) < 1e-4f);
    }

    // 1-layer split: layer 0 on CUDA, layer 1 + lm_head on CPU.
    nn::Context split_ctx;
    split_ctx.set_cuda_layers_override(1);
    auto m_split = llm::qwen4::Model::load(split_ctx, bin_dir);
    CHECK(split_ctx.cuda_allocated_bytes() > 0);
    CHECK(m_split->is_split());
    CHECK(m_split->placement_summary().find("1/2 dense") != std::string::npos);
    auto st_split = m_split->create_state();
    const std::vector<float> logits_split = m_split->prefill(full_seq, *st_split);
    for (size_t i = 0; i < 12; ++i) {
      CHECK(std::fabs(logits_split[i] - logits_cpu[i]) < 1e-4f);
    }

    // Full GPU load (all dense + MoE + lm_head fit in VRAM).
    nn::Context full_ctx;
    auto m_full = llm::qwen4::Model::load(full_ctx, bin_dir);
    CHECK(full_ctx.cuda_allocated_bytes() > split_ctx.cuda_allocated_bytes());
    CHECK(!m_full->is_split());
    auto st_full = m_full->create_state();
    const std::vector<float> logits_full = m_full->prefill(full_seq, *st_full);
    for (size_t i = 0; i < 12; ++i) {
      CHECK(std::fabs(logits_full[i] - logits_cpu[i]) < 1e-4f);
    }

    // Memory-budgeted auto-split: give enough VRAM for lm_head + ~1 dense layer, not all layers.
    const size_t tight_limit = split_ctx.cuda_allocated_bytes() + 1024;
    nn::Context tight_ctx;
    tight_ctx.set_cuda_memory_limit(tight_limit);
    auto m_tight = llm::qwen4::Model::load(tight_ctx, bin_dir);
    CHECK(tight_ctx.cuda_allocated_bytes() > 0);
    CHECK(tight_ctx.cuda_allocated_bytes() <= tight_limit);
    CHECK(m_tight->is_split());
    auto st_tight = m_tight->create_state();
    const std::vector<float> logits_tight = m_tight->prefill(full_seq, *st_tight);
    for (size_t i = 0; i < 12; ++i) {
      CHECK(std::fabs(logits_tight[i] - logits_cpu[i]) < 1e-4f);
    }
  }
#endif

  // Verify FP8 tensors (F8_E4M3 with 2D & 3D block weight_scale_inv, and F8_E5M2) in both
  // safetensors and Q4M1 model.bin match the exact dequantized F32 reference.
  {
    const std::filesystem::path fp8_hf_dir = root / "fp8_hf";
    const std::filesystem::path fp8_bin_dir = root / "fp8_bin";
    const std::filesystem::path fp8_ref_dir = root / "fp8_ref";
    for (const auto& d : {fp8_hf_dir, fp8_bin_dir, fp8_ref_dir}) {
      std::filesystem::create_directories(d);
      write_text(d / "config.json", cfg_json);
      write_text(d / "tiktoken.model", tiktoken_txt);
      write_text(d / "tokenizer_config.json", tok_cfg);
      write_text(d / "generation_config.json", gen_cfg);
    }

    std::vector<RawTensor> fp8_tensors;
    std::vector<RawTensor> ref_tensors;
    for (const RawTensor& t : tensors) {
      if (t.name == "model.language_model.layers.1.self_attn.q_proj.weight" ||
          t.name == "model.language_model.layers.0.linear_attn.out_proj.weight") {
        // 2D F8_E4M3 with 2D block weight_scale_inv (block 4x4).
        const int64_t rows = t.shape[0];
        const int64_t cols = t.shape[1];
        const int64_t br = rows / 4;
        const int64_t bc = cols / 4;
        std::vector<float> orig(static_cast<size_t>(rows * cols));
        std::memcpy(orig.data(), t.bytes.data(), t.bytes.size());
        std::vector<float> scales(static_cast<size_t>(br * bc));
        for (size_t i = 0; i < scales.size(); ++i) scales[i] = 0.05f + 0.01f * static_cast<float>(i);
        std::vector<uint8_t> q(static_cast<size_t>(rows * cols));
        std::vector<float> deq(static_cast<size_t>(rows * cols));
        for (int64_t r = 0; r < rows; ++r) {
          for (int64_t c = 0; c < cols; ++c) {
            const float s = scales[static_cast<size_t>((r / 4) * bc + (c / 4))];
            const uint8_t code = nn::f32_to_fp8_e4m3(orig[static_cast<size_t>(r * cols + c)] / s);
            q[static_cast<size_t>(r * cols + c)] = code;
            deq[static_cast<size_t>(r * cols + c)] = nn::fp8_e4m3_to_f32(code) * s;
          }
        }
        fp8_tensors.push_back(RawTensor{t.name, "F8_E4M3", t.shape, std::move(q)});
        fp8_tensors.push_back(RawTensor{t.name + "_scale_inv", "F32", {br, bc}, f32_bytes(scales)});
        ref_tensors.push_back(RawTensor{t.name, "F32", t.shape, f32_bytes(deq)});
      } else if (t.name == "model.language_model.layers.1.mlp.experts.gate_up_proj") {
        // 3D MoE F8_E4M3 with 3D block scale_inv [4, 2, 2].
        const int64_t E = t.shape[0], R = t.shape[1], C = t.shape[2];
        const int64_t br = R / 4, bc = C / 4;
        std::vector<float> orig(static_cast<size_t>(E * R * C));
        std::memcpy(orig.data(), t.bytes.data(), t.bytes.size());
        std::vector<float> scales(static_cast<size_t>(E * br * bc));
        for (size_t i = 0; i < scales.size(); ++i) scales[i] = 0.04f + 0.005f * static_cast<float>(i);
        std::vector<uint8_t> q(static_cast<size_t>(E * R * C));
        std::vector<float> deq(static_cast<size_t>(E * R * C));
        for (int64_t e = 0; e < E; ++e) {
          for (int64_t r = 0; r < R; ++r) {
            for (int64_t c = 0; c < C; ++c) {
              const size_t idx = static_cast<size_t>((e * R + r) * C + c);
              const float s = scales[static_cast<size_t>((e * br + (r / 4)) * bc + (c / 4))];
              const uint8_t code = nn::f32_to_fp8_e4m3(orig[idx] / s);
              q[idx] = code;
              deq[idx] = nn::fp8_e4m3_to_f32(code) * s;
            }
          }
        }
        fp8_tensors.push_back(RawTensor{t.name, "F8_E4M3", t.shape, std::move(q)});
        fp8_tensors.push_back(RawTensor{t.name + "_scale_inv", "F32", {E, br, bc}, f32_bytes(scales)});
        ref_tensors.push_back(RawTensor{t.name, "F32", t.shape, f32_bytes(deq)});
      } else if (t.name == "model.language_model.layers.1.self_attn.o_proj.weight" ||
                 t.name == "lm_head.weight") {
        // Unscaled F8_E5M2 tensors.
        const size_t n = t.bytes.size() / 4;
        std::vector<float> orig(n);
        std::memcpy(orig.data(), t.bytes.data(), t.bytes.size());
        std::vector<uint8_t> q(n);
        std::vector<float> deq(n);
        for (size_t i = 0; i < n; ++i) {
          q[i] = nn::f32_to_fp8_e5m2(orig[i]);
          deq[i] = nn::fp8_e5m2_to_f32(q[i]);
        }
        fp8_tensors.push_back(RawTensor{t.name, "F8_E5M2", t.shape, std::move(q)});
        ref_tensors.push_back(RawTensor{t.name, "F32", t.shape, f32_bytes(deq)});
      } else {
        fp8_tensors.push_back(t);
        ref_tensors.push_back(t);
      }
    }

    write_safetensors(fp8_hf_dir / "model.safetensors", fp8_tensors);
    write_q4m1_bin(fp8_bin_dir / "model.bin", fp8_tensors);
    write_safetensors(fp8_ref_dir / "model.safetensors", ref_tensors);

    auto m_fp8_hf = llm::qwen4::Model::load(ctx, fp8_hf_dir);
    auto m_fp8_bin = llm::qwen4::Model::load(ctx, fp8_bin_dir);
    auto m_fp8_ref = llm::qwen4::Model::load(ctx, fp8_ref_dir);
    auto st_fp8_hf = m_fp8_hf->create_state();
    auto st_fp8_bin = m_fp8_bin->create_state();
    auto st_fp8_ref = m_fp8_ref->create_state();
    const std::vector<float> l_hf = m_fp8_hf->prefill(full_seq, *st_fp8_hf);
    const std::vector<float> l_bin = m_fp8_bin->prefill(full_seq, *st_fp8_bin);
    const std::vector<float> l_ref = m_fp8_ref->prefill(full_seq, *st_fp8_ref);
    for (size_t i = 0; i < 12; ++i) {
      CHECK(std::isfinite(l_hf[i]));
      CHECK(std::fabs(l_hf[i] - l_bin[i]) < 1e-6f);
      CHECK(std::fabs(l_hf[i] - l_ref[i]) < 1e-5f);
    }
  }

  std::filesystem::remove_all(root);
}
