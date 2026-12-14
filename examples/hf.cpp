#include "json.hpp"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <utility>
#include <vector>

namespace {

constexpr uint32_t kCheckpointMagic = 0x314E4E43u;
constexpr uint32_t kWhisperMagic = 0x31505357u;
constexpr uint32_t kWhisperVersion = 1u;
constexpr uint32_t kQwen3TtsMagic = 0x31543351u;  // "Q3T1"
constexpr uint32_t kQwen3TtsVersion = 1u;
constexpr uint32_t kQwen4Magic = 0x314D3451u;     // "Q4M1"
constexpr uint32_t kQwen4Version = 1u;
constexpr uint64_t kMaxHeader = 64ull << 20;

using llm_example::Json;
using llm_example::parse_json;

const Json& need_key(const Json& obj, const char* key) {
  const Json* found = obj.find(key);
  if (!found) throw std::runtime_error("config");
  return *found;
}

int as_i32(const Json& value, const char* reason, int min_value) {
  if (value.kind != Json::Kind::Number || !std::isfinite(value.n) || std::floor(value.n) != value.n) {
    throw std::runtime_error(reason);
  }
  if (value.n < min_value || value.n > 2147483647.0) throw std::runtime_error(reason);
  return static_cast<int>(value.n);
}

float as_f32(const Json& value, const char* reason) {
  if (value.kind != Json::Kind::Number || !std::isfinite(value.n)) throw std::runtime_error(reason);
  return static_cast<float>(value.n);
}

std::string read_text(const std::filesystem::path& path) {
  const int fd = ::open(path.c_str(), O_RDONLY);
  if (fd < 0) throw std::runtime_error("read");
  std::string out;
  char buf[1 << 15];
  while (true) {
    const ssize_t n = ::read(fd, buf, sizeof(buf));
    if (n < 0) {
      if (errno == EINTR) continue;
      ::close(fd);
      throw std::runtime_error("read");
    }
    if (n == 0) break;
    out.append(buf, static_cast<size_t>(n));
  }
  ::close(fd);
  return out;
}

std::vector<uint8_t> pread_exact(int fd, uint64_t offset, size_t n) {
  std::vector<uint8_t> buf(n);
  size_t got = 0;
  while (got < n) {
    const ssize_t r = ::pread(fd, buf.data() + got, n - got, static_cast<off_t>(offset + got));
    if (r < 0) {
      if (errno == EINTR) continue;
      throw std::runtime_error("read");
    }
    if (r == 0) throw std::runtime_error("read");
    got += static_cast<size_t>(r);
  }
  return buf;
}

float f16_to_f32(uint16_t bits) {
  const uint32_t sign = static_cast<uint32_t>(bits & 0x8000u) << 16;
  const uint32_t exp = (bits >> 10) & 0x1fu;
  const uint32_t mant = bits & 0x3ffu;
  uint32_t out = 0;
  if (exp == 0) {
    if (mant == 0) {
      out = sign;
    } else {
      uint32_t value = mant;
      uint32_t exp32 = 127 - 15 + 1;
      while ((value & 0x400u) == 0) {
        value <<= 1;
        --exp32;
      }
      value &= 0x3ffu;
      out = sign | (exp32 << 23) | (value << 13);
    }
  } else if (exp == 31) {
    out = sign | 0x7f800000u | (mant << 13);
  } else {
    out = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
  }
  float value = 0.f;
  std::memcpy(&value, &out, sizeof(value));
  return value;
}

float bf16_to_f32(uint16_t bits) {
  const uint32_t out = static_cast<uint32_t>(bits) << 16;
  float value = 0.f;
  std::memcpy(&value, &out, sizeof(value));
  return value;
}

float fp8_e4m3_to_f32(uint8_t bits) {
  const uint32_t sign = static_cast<uint32_t>(bits & 0x80u) << 24;
  const uint32_t exp = (bits >> 3) & 0x0fu;
  const uint32_t mant = bits & 0x07u;
  uint32_t out = 0;
  if (exp == 0u) {
    if (mant == 0u) {
      out = sign;
    } else {
      uint32_t m = mant;
      int e = 127 - 6;
      while ((m & 0x08u) == 0u) {
        m <<= 1;
        --e;
      }
      out = sign | (static_cast<uint32_t>(e) << 23) | ((m & 0x07u) << 20);
    }
  } else if (exp == 15u && mant == 7u) {
    out = sign | 0x7fc00000u;
  } else {
    out = sign | ((exp + (127u - 7u)) << 23) | (mant << 20);
  }
  float value = 0.f;
  std::memcpy(&value, &out, sizeof(value));
  return value;
}

float fp8_e5m2_to_f32(uint8_t bits) {
  const uint32_t sign = static_cast<uint32_t>(bits & 0x80u) << 24;
  const uint32_t exp = (bits >> 2) & 0x1fu;
  const uint32_t mant = bits & 0x03u;
  uint32_t out = 0;
  if (exp == 0u) {
    if (mant == 0u) {
      out = sign;
    } else {
      uint32_t m = mant;
      int e = 127 - 14;
      while ((m & 0x04u) == 0u) {
        m <<= 1;
        --e;
      }
      out = sign | (static_cast<uint32_t>(e) << 23) | ((m & 0x03u) << 21);
    }
  } else if (exp == 31u) {
    out = sign | 0x7f800000u | (mant != 0u ? (0x00400000u | (mant << 21)) : 0u);
  } else {
    out = sign | ((exp + (127u - 15u)) << 23) | (mant << 21);
  }
  float value = 0.f;
  std::memcpy(&value, &out, sizeof(value));
  return value;
}

bool is_fp8_dtype_str(const std::string& dt) { return dt == "F8_E4M3" || dt == "F8_E5M2"; }

struct StTensor {
  std::string dtype;
  std::vector<int64_t> shape;
  uint64_t begin = 0;
  uint64_t end = 0;
  int fd = -1;
  uint64_t data_off = 0;
};

bool qkv_proj_bias(const std::string& name) {
  const std::string prefix = "model.layers.";
  const std::string marker = ".self_attn.";
  if (name.compare(0, prefix.size(), prefix) != 0) return false;
  const size_t mark = name.rfind(marker);
  if (mark == std::string::npos || mark <= prefix.size()) return false;
  for (size_t i = prefix.size(); i < mark; ++i) {
    if (name[i] < '0' || name[i] > '9') return false;
  }
  const std::string tail = name.substr(mark + marker.size());
  return tail == "q_proj.bias" || tail == "k_proj.bias" || tail == "v_proj.bias";
}

bool moe_name(const std::string& name) {
  return name.find(".experts") != std::string::npos || name.find("block_sparse_moe") != std::string::npos ||
         name.find(".shared_expert") != std::string::npos || name.find(".router") != std::string::npos ||
         name.find(".mlp.gate.weight") != std::string::npos;
}

bool ignored_name(const std::string& name) {
  const std::string suffix = "inv_freq";
  return name.size() >= suffix.size() && name.compare(name.size() - suffix.size(), suffix.size(), suffix) == 0;
}

int64_t shape_product(const std::vector<int64_t>& shape) {
  int64_t n = 1;
  for (int64_t dim : shape) {
    if (dim < 1 || n > INT64_MAX / dim) throw std::runtime_error("tensor");
    n *= dim;
  }
  return n;
}

class Bundle {
 public:
  explicit Bundle(const std::filesystem::path& dir, bool allow_rank3 = false, bool allow_qwen4 = false)
      : allow_rank3_(allow_rank3), allow_qwen4_(allow_qwen4) {
    const auto index_path = dir / "model.safetensors.index.json";
    if (std::filesystem::is_regular_file(index_path)) {
      const Json index = parse_json(read_text(index_path));
      const Json& map = need_key(index, "weight_map");
      if (map.kind != Json::Kind::Object || map.o.empty()) throw std::runtime_error("tensor");
      std::map<std::string, int> seen;
      for (const auto& entry : map.o) {
        if (entry.second.kind != Json::Kind::String) throw std::runtime_error("json");
        seen.emplace(entry.second.s, 0);
      }
      for (const auto& entry : seen) load_shard(dir / entry.first);
    } else if (std::filesystem::is_regular_file(dir / "model.safetensors")) {
      load_shard(dir / "model.safetensors");
    } else {
      throw std::runtime_error("read");
    }
  }

  ~Bundle() {
    for (int fd : fds_) {
      if (fd >= 0) ::close(fd);
    }
  }

  Bundle(const Bundle&) = delete;
  Bundle& operator=(const Bundle&) = delete;

  std::vector<float> take(const std::string& name, const std::vector<int64_t>& want) {
    const auto it = tensors_.find(name);
    if (it == tensors_.end() || it->second.used || it->second.tensor.shape != want) throw std::runtime_error("tensor");
    it->second.used = true;
    return read_tensor_dequant(name, it->second.tensor);
  }

  bool contains(const std::string& name) const { return tensors_.find(name) != tensors_.end(); }

  bool contains_whisper(const std::string& name) const {
    return contains(name) || contains("model." + name);
  }

  std::vector<float> take_whisper(const std::string& name, const std::vector<int64_t>& want) {
    auto it = tensors_.find(name);
    if (it == tensors_.end()) it = tensors_.find("model." + name);
    if (it == tensors_.end() || it->second.used || it->second.tensor.shape != want) throw std::runtime_error("tensor");
    it->second.used = true;
    std::vector<float> out = read_tensor_dequant(it->first, it->second.tensor);
    for (float value : out) {
      if (!std::isfinite(value)) throw std::runtime_error("tensor");
    }
    return out;
  }

  void reject_bias(bool allow_qkv) const {
    for (const auto& entry : tensors_) {
      const std::string& name = entry.first;
      if (name.size() < 5 || name.compare(name.size() - 5, 5, ".bias") != 0) continue;
      if (allow_qkv && qkv_proj_bias(name)) continue;
      throw std::runtime_error("bias");
    }
  }

  void finish() const {
    for (const auto& entry : tensors_) {
      if (entry.second.used || ignored_name(entry.first)) continue;
      throw std::runtime_error("tensor");
    }
  }

  void finish_qwen3_tts() const {
    for (const auto& entry : tensors_) {
      if (entry.second.used || ignored_name(entry.first)) continue;
      if (entry.first.compare(0, 16, "speaker_encoder.") == 0) continue;
      throw std::runtime_error("tensor");
    }
  }

  void finish_qwen4() const {
    for (const auto& entry : tensors_) {
      if (entry.second.used || ignored_name(entry.first)) continue;
      throw std::runtime_error("tensor");
    }
  }

  const StTensor& take_raw(const std::string& name, const std::vector<int64_t>& want) {
    const auto it = tensors_.find(name);
    if (it == tensors_.end() || it->second.used) throw std::runtime_error("tensor");
    if (!want.empty() && it->second.tensor.shape != want) throw std::runtime_error("tensor");
    it->second.used = true;
    return it->second.tensor;
  }

  const StTensor* try_take_raw(const std::string& name, const std::vector<int64_t>& want) {
    const auto it = tensors_.find(name);
    if (it == tensors_.end() || it->second.used) return nullptr;
    if (!want.empty() && it->second.tensor.shape != want) throw std::runtime_error("tensor");
    it->second.used = true;
    return &it->second.tensor;
  }

 private:
  struct Stored {
    StTensor tensor;
    bool used = false;
  };

  std::map<std::string, Stored> tensors_;
  std::vector<int> fds_;
  bool allow_rank3_ = false;
  bool allow_qwen4_ = false;

  void load_shard(const std::filesystem::path& path) {
    const int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) throw std::runtime_error("read");
    fds_.push_back(fd);
    const std::vector<uint8_t> len_bytes = pread_exact(fd, 0, 8);
    uint64_t header_len = 0;
    for (int i = 0; i < 8; ++i) header_len |= static_cast<uint64_t>(len_bytes[static_cast<size_t>(i)]) << (8 * i);
    if (header_len == 0 || header_len > kMaxHeader) throw std::runtime_error("read");
    const std::vector<uint8_t> header_bytes = pread_exact(fd, 8, static_cast<size_t>(header_len));
    const std::string header(reinterpret_cast<const char*>(header_bytes.data()), header_bytes.size());
    const Json root = parse_json(header);
    if (root.kind != Json::Kind::Object) throw std::runtime_error("json");
    for (const auto& entry : root.o) {
      if (entry.first == "__metadata__") continue;
      if (allow_qwen4_) {
        if (entry.first.compare(0, 13, "model.visual.") == 0 || entry.first.compare(0, 4, "mtp.") == 0) continue;
      } else {
        if (moe_name(entry.first)) throw std::runtime_error("moe");
      }
      if (entry.second.kind != Json::Kind::Object) throw std::runtime_error("json");
      const Json& dtype = need_key(entry.second, "dtype");
      if (dtype.kind != Json::Kind::String) throw std::runtime_error("json");
      const bool ok_dtype = dtype.s == "F32" || dtype.s == "F16" || dtype.s == "BF16" ||
                            dtype.s == "F8_E4M3" || dtype.s == "F8_E5M2" ||
                            (allow_qwen4_ && dtype.s == "I64");
      if (!ok_dtype) throw std::runtime_error("dtype");
      const Json& shape = need_key(entry.second, "shape");
      const Json& offsets = need_key(entry.second, "data_offsets");
      if (shape.kind != Json::Kind::Array || offsets.kind != Json::Kind::Array || offsets.a.size() != 2) {
        throw std::runtime_error("tensor");
      }
      StTensor tensor;
      tensor.dtype = dtype.s;
      tensor.fd = fd;
      tensor.data_off = 8 + header_len;
      for (const Json& dim : shape.a) {
        const int dim_i = as_i32(dim, "tensor", 1);
        tensor.shape.push_back(dim_i);
      }
      if (tensor.shape.size() != 1 && tensor.shape.size() != 2 &&
          !((allow_rank3_ || allow_qwen4_) && tensor.shape.size() == 3)) {
        throw std::runtime_error("tensor");
      }
      const double begin = offsets.a[0].kind == Json::Kind::Number ? offsets.a[0].n : -1;
      const double end = offsets.a[1].kind == Json::Kind::Number ? offsets.a[1].n : -1;
      if (std::floor(begin) != begin || std::floor(end) != end || begin < 0 || end < begin) {
        throw std::runtime_error("tensor");
      }
      tensor.begin = static_cast<uint64_t>(begin);
      tensor.end = static_cast<uint64_t>(end);
      const int64_t numel = shape_product(tensor.shape);
      const uint64_t width = tensor.dtype == "I64"
                                 ? 8u
                                 : (tensor.dtype == "F32" ? 4u : (is_fp8_dtype_str(tensor.dtype) ? 1u : 2u));
      if (tensor.end - tensor.begin != static_cast<uint64_t>(numel) * width) throw std::runtime_error("tensor");
      if (!tensors_.emplace(entry.first, Stored{std::move(tensor), false}).second) throw std::runtime_error("tensor");
    }
  }

  static std::vector<float> read_tensor(const StTensor& tensor) {
    const int64_t numel = shape_product(tensor.shape);
    if (numel > 0xffffffffll) throw std::runtime_error("tensor");
    const std::vector<uint8_t> raw = pread_exact(tensor.fd, tensor.data_off + tensor.begin,
                                                 static_cast<size_t>(tensor.end - tensor.begin));
    std::vector<float> out(static_cast<size_t>(numel));
    if (tensor.dtype == "F32") {
      for (int64_t i = 0; i < numel; ++i) {
        float value = 0.f;
        std::memcpy(&value, raw.data() + static_cast<size_t>(i) * 4, 4);
        out[static_cast<size_t>(i)] = value;
      }
    } else if (tensor.dtype == "F16") {
      for (int64_t i = 0; i < numel; ++i) {
        uint16_t bits = 0;
        std::memcpy(&bits, raw.data() + static_cast<size_t>(i) * 2, 2);
        out[static_cast<size_t>(i)] = f16_to_f32(bits);
      }
    } else if (tensor.dtype == "F8_E4M3") {
      for (int64_t i = 0; i < numel; ++i) out[static_cast<size_t>(i)] = fp8_e4m3_to_f32(raw[static_cast<size_t>(i)]);
    } else if (tensor.dtype == "F8_E5M2") {
      for (int64_t i = 0; i < numel; ++i) out[static_cast<size_t>(i)] = fp8_e5m2_to_f32(raw[static_cast<size_t>(i)]);
    } else {
      for (int64_t i = 0; i < numel; ++i) {
        uint16_t bits = 0;
        std::memcpy(&bits, raw.data() + static_cast<size_t>(i) * 2, 2);
        out[static_cast<size_t>(i)] = bf16_to_f32(bits);
      }
    }
    return out;
  }

  std::vector<float> read_tensor_dequant(const std::string& name, const StTensor& tensor) {
    std::vector<float> out = read_tensor(tensor);
    if (!is_fp8_dtype_str(tensor.dtype)) return out;
    std::vector<std::string> cands = {name + "_scale_inv", name + "_scale"};
    if (name.size() > 7 && name.compare(name.size() - 7, 7, ".weight") == 0) {
      const std::string stem = name.substr(0, name.size() - 7);
      cands.push_back(stem + ".weight_scale_inv");
      cands.push_back(stem + ".weight_scale");
    }
    for (const std::string& cand : cands) {
      auto sit = tensors_.find(cand);
      if (sit == tensors_.end() || sit->second.used) continue;
      sit->second.used = true;
      const StTensor& sc = sit->second.tensor;
      const std::vector<float> scale = read_tensor(sc);
      if (scale.size() == 1) {
        for (float& v : out) v *= scale[0];
      } else if (tensor.shape.size() == 2) {
        const int64_t R = tensor.shape[0];
        const int64_t C = tensor.shape[1];
        if ((sc.shape.size() == 1 && sc.shape[0] == R) ||
            (sc.shape.size() == 2 && sc.shape[0] == R && sc.shape[1] == 1)) {
          for (int64_t r = 0; r < R; ++r) {
            const float s = scale[static_cast<size_t>(r)];
            for (int64_t c = 0; c < C; ++c) out[static_cast<size_t>(r * C + c)] *= s;
          }
        } else if (sc.shape.size() == 2) {
          const int64_t sr = sc.shape[0];
          const int64_t sc_cols = sc.shape[1];
          const int64_t br = (R + sr - 1) / sr;
          const int64_t bc = (C + sc_cols - 1) / sc_cols;
          for (int64_t r = 0; r < R; ++r) {
            const float* srow = scale.data() + static_cast<size_t>((r / br) * sc_cols);
            for (int64_t c = 0; c < C; ++c) out[static_cast<size_t>(r * C + c)] *= srow[c / bc];
          }
        } else {
          throw std::runtime_error("tensor");
        }
      } else {
        throw std::runtime_error("tensor");
      }
      break;
    }
    return out;
  }
};

// Hugging Face rotate-half layout is (head, 2, head_dim/2, hidden).
// Adjacent-pair RoPE reads (head, head_dim/2, 2, hidden).
std::vector<float> interleave_heads(const std::vector<float>& src, int n_heads, int head_dim, int hidden) {
  const int half = head_dim / 2;
  std::vector<float> dst(src.size());
  for (int head = 0; head < n_heads; ++head) {
    for (int part = 0; part < 2; ++part) {
      for (int pair = 0; pair < half; ++pair) {
        const size_t src_row = (static_cast<size_t>(head) * 2 + static_cast<size_t>(part)) * static_cast<size_t>(half) +
                               static_cast<size_t>(pair);
        const size_t dst_row = (static_cast<size_t>(head) * static_cast<size_t>(half) + static_cast<size_t>(pair)) * 2 +
                               static_cast<size_t>(part);
        std::memcpy(dst.data() + dst_row * static_cast<size_t>(hidden),
                    src.data() + src_row * static_cast<size_t>(hidden),
                    static_cast<size_t>(hidden) * sizeof(float));
      }
    }
  }
  return dst;
}

struct ModelConfig {
  int vocab = 0;
  int d_model = 0;
  int heads = 0;
  int layers = 0;
  int d_ff = 0;
  int max_seq = 0;
  int head_dim = 0;
  int kv_heads = 0;
  int resolved_head = 0;
  int resolved_kv = 0;
  bool qk_norm = false;
  float rope_theta = 10000.f;
  float rms_eps = 1e-5f;
  bool tie = false;
  bool qwen3 = false;
  bool qwen2 = false;
  bool qkv_bias = false;
};

bool extended_config(const ModelConfig& config) {
  const bool wide = config.head_dim > 0 &&
                    (config.d_model % config.heads != 0 || config.head_dim != config.d_model / config.heads);
  const bool grouped = config.kv_heads > 0 && config.kv_heads != config.heads;
  return wide || grouped || config.qk_norm || config.rope_theta != 10000.f || config.rms_eps != 1e-5f;
}

void reject_optional_object(const Json& cfg, const char* key, const char* reason) {
  const Json* value = cfg.find(key);
  if (value && value->kind != Json::Kind::Null) throw std::runtime_error(reason);
}

ModelConfig read_config(const Json& cfg, std::optional<int> context) {
  const Json& model_type = need_key(cfg, "model_type");
  if (model_type.kind != Json::Kind::String) throw std::runtime_error("architecture");
  ModelConfig config;
  if (model_type.s == "qwen3") config.qwen3 = true;
  else if (model_type.s == "qwen2") config.qwen2 = true;
  else if (model_type.s != "llama") throw std::runtime_error("architecture");

  const Json* act = cfg.find("hidden_act");
  if (act && act->kind != Json::Kind::Null) {
    if (act->kind != Json::Kind::String || act->s != "silu") throw std::runtime_error("activation");
  }
  reject_optional_object(cfg, "rope_scaling", "rope");
  const Json* partial = cfg.find("partial_rotary_factor");
  if (partial && partial->kind != Json::Kind::Null && as_f32(*partial, "rope") != 1.f) {
    throw std::runtime_error("rope");
  }
  const Json* attention_bias = cfg.find("attention_bias");
  if (attention_bias && attention_bias->kind != Json::Kind::Null) {
    if (attention_bias->kind != Json::Kind::Bool) throw std::runtime_error("bias");
    if (attention_bias->b && !config.qwen2) throw std::runtime_error("bias");
    config.qkv_bias = attention_bias->b;
  }
  bool window_off = false;
  const Json* use_window = cfg.find("use_sliding_window");
  if (use_window && use_window->kind != Json::Kind::Null) {
    if (use_window->kind != Json::Kind::Bool) throw std::runtime_error("window");
    if (use_window->b) throw std::runtime_error("window");
    window_off = true;
  }
  if (!window_off) {
    const Json* window = cfg.find("sliding_window");
    if (window && window->kind != Json::Kind::Null && as_i32(*window, "window", 0) > 0) {
      throw std::runtime_error("window");
    }
  }

  config.vocab = as_i32(need_key(cfg, "vocab_size"), "config", 1);
  config.d_model = as_i32(need_key(cfg, "hidden_size"), "config", 1);
  config.heads = as_i32(need_key(cfg, "num_attention_heads"), "config", 1);
  config.layers = as_i32(need_key(cfg, "num_hidden_layers"), "config", 1);
  config.d_ff = as_i32(need_key(cfg, "intermediate_size"), "config", 1);
  config.max_seq = context ? *context : as_i32(need_key(cfg, "max_position_embeddings"), "config", 1);
  if (config.layers > 100000 || config.d_ff > 2147483647 / 2) throw std::runtime_error("config");

  const Json* head = cfg.find("head_dim");
  int resolved = 0;
  if (head && head->kind != Json::Kind::Null) {
    resolved = as_i32(*head, "head_dim", 1);
  } else {
    if (config.d_model % config.heads != 0) throw std::runtime_error("head_dim");
    resolved = config.d_model / config.heads;
  }
  if (resolved % 2 != 0) throw std::runtime_error("rope");
  config.resolved_head = resolved;
  config.head_dim = (config.d_model % config.heads == 0 && resolved == config.d_model / config.heads) ? 0 : resolved;

  const Json* kv = cfg.find("num_key_value_heads");
  const int kv_count = kv && kv->kind != Json::Kind::Null ? as_i32(*kv, "head_count_kv", 1) : config.heads;
  if (kv_count > config.heads || config.heads % kv_count != 0) throw std::runtime_error("head_count_kv");
  config.resolved_kv = kv_count;
  config.kv_heads = kv_count == config.heads ? 0 : kv_count;

  const Json* theta = cfg.find("rope_theta");
  if (theta && theta->kind != Json::Kind::Null) config.rope_theta = as_f32(*theta, "rope");
  const Json* eps = cfg.find("rms_norm_eps");
  if (eps && eps->kind != Json::Kind::Null) config.rms_eps = as_f32(*eps, "config");
  if (!(config.rope_theta > 0.f) || !std::isfinite(config.rope_theta)) throw std::runtime_error("rope");
  if (!(config.rms_eps > 0.f) || !std::isfinite(config.rms_eps)) throw std::runtime_error("config");
  config.qk_norm = config.qwen3;

  const Json* tie = cfg.find("tie_word_embeddings");
  if (tie && tie->kind != Json::Kind::Null) {
    if (tie->kind != Json::Kind::Bool) throw std::runtime_error("config");
    config.tie = tie->b;
  }
  if (resolved > 2147483647 / config.heads || resolved > 2147483647 / config.resolved_kv) {
    throw std::runtime_error("head_dim");
  }
  return config;
}

class OutFile {
 public:
  explicit OutFile(std::filesystem::path dest)
      : dest_(std::move(dest)), tmp_(dest_.string() + ".tmp") {
    fd_ = ::open(tmp_.c_str(), O_CREAT | O_TRUNC | O_WRONLY, 0644);
    if (fd_ < 0) throw std::runtime_error("write");
  }

  ~OutFile() {
    if (fd_ >= 0) ::close(fd_);
    if (!committed_) ::unlink(tmp_.c_str());
  }

  OutFile(const OutFile&) = delete;
  OutFile& operator=(const OutFile&) = delete;

  void u8(uint8_t value) { raw(&value, 1); }
  void u32(uint32_t value) {
    uint8_t bytes[4] = {static_cast<uint8_t>(value), static_cast<uint8_t>(value >> 8),
                        static_cast<uint8_t>(value >> 16), static_cast<uint8_t>(value >> 24)};
    raw(bytes, 4);
  }
  void u64(uint64_t value) {
    u32(static_cast<uint32_t>(value));
    u32(static_cast<uint32_t>(value >> 32));
  }
  void i32(int value) { u32(static_cast<uint32_t>(value)); }
  void i64(int64_t value) { u64(static_cast<uint64_t>(value)); }
  void copy_fd_range(int src_fd, uint64_t offset, uint64_t nbytes) {
    constexpr size_t kChunk = 16u << 20;
    std::vector<uint8_t> chunk(static_cast<size_t>(std::min<uint64_t>(nbytes, kChunk)));
    uint64_t done = 0;
    while (done < nbytes) {
      const size_t want = static_cast<size_t>(std::min<uint64_t>(nbytes - done, chunk.size()));
      size_t got = 0;
      while (got < want) {
        const ssize_t r = ::pread(src_fd, chunk.data() + got, want - got, static_cast<off_t>(offset + done + got));
        if (r < 0) {
          if (errno == EINTR) continue;
          throw std::runtime_error("read");
        }
        if (r == 0) throw std::runtime_error("read");
        got += static_cast<size_t>(r);
      }
      raw(chunk.data(), want);
      done += want;
    }
  }
  void f32(float value) {
    uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    u32(bits);
  }
  void raw(const uint8_t* data, size_t n) {
    if (n >= (1u << 20)) {
      flush();
      size_t off = 0;
      while (off < n) {
        const ssize_t wrote = ::write(fd_, data + off, n - off);
        if (wrote < 0) {
          if (errno == EINTR) continue;
          throw std::runtime_error("write");
        }
        if (wrote == 0) throw std::runtime_error("write");
        off += static_cast<size_t>(wrote);
      }
      written_ += n;
      return;
    }
    buf_.insert(buf_.end(), data, data + n);
    if (buf_.size() >= (1u << 20)) flush();
  }
  void f32s(const std::vector<float>& values) {
    raw(reinterpret_cast<const uint8_t*>(values.data()), values.size() * sizeof(float));
  }
  void bf16s(const std::vector<float>& values) {
    std::vector<uint16_t> packed(values.size());
    for (size_t i = 0; i < values.size(); ++i) {
      uint32_t bits = 0;
      std::memcpy(&bits, &values[i], 4);
      // Round-to-nearest-even to BF16 (exact no-op for values already widened from BF16).
      const uint32_t lsb = (bits >> 16) & 1u;
      bits += 0x7fffu + lsb;
      packed[i] = static_cast<uint16_t>(bits >> 16);
    }
    raw(reinterpret_cast<const uint8_t*>(packed.data()), packed.size() * sizeof(uint16_t));
  }
  void str(const std::string& value) {
    if (value.size() > 256) throw std::runtime_error("tensor");
    u32(static_cast<uint32_t>(value.size()));
    raw(reinterpret_cast<const uint8_t*>(value.data()), value.size());
    pad8();
  }
  void pad8() {
    while (pos() % 8 != 0) {
      const uint8_t zero = 0;
      raw(&zero, 1);
    }
  }
  void tensor(const std::string& name, const std::vector<int>& shape, const std::vector<float>& values) {
    int64_t numel = 1;
    for (int dim : shape) {
      if (dim < 1 || numel > 0xffffffffll / dim) throw std::runtime_error("tensor");
      numel *= dim;
    }
    if (static_cast<size_t>(numel) != values.size()) throw std::runtime_error("tensor");
    str(name);
    u32(static_cast<uint32_t>(shape.size()));
    for (int dim : shape) i32(dim);
    pad8();
    u32(1);
    u32(static_cast<uint32_t>(numel));
    f32s(values);
    pad8();
  }
  void commit() {
    flush();
    if (::fsync(fd_) != 0) throw std::runtime_error("write");
    if (::close(fd_) != 0) {
      fd_ = -1;
      throw std::runtime_error("write");
    }
    fd_ = -1;
    if (::rename(tmp_.c_str(), dest_.c_str()) != 0) throw std::runtime_error("write");
    committed_ = true;
  }

 private:
  uint64_t pos() const { return written_ + buf_.size(); }
  void flush() {
    size_t off = 0;
    while (off < buf_.size()) {
      const ssize_t n = ::write(fd_, buf_.data() + off, buf_.size() - off);
      if (n < 0) {
        if (errno == EINTR) continue;
        throw std::runtime_error("write");
      }
      if (n == 0) throw std::runtime_error("write");
      off += static_cast<size_t>(n);
    }
    written_ += buf_.size();
    buf_.clear();
  }

  std::filesystem::path dest_;
  std::filesystem::path tmp_;
  int fd_ = -1;
  bool committed_ = false;
  uint64_t written_ = 0;
  std::vector<uint8_t> buf_;
};

void copy_beside(const std::filesystem::path& from, const std::filesystem::path& to) {
  if (!std::filesystem::is_regular_file(from)) return;
  if (std::filesystem::exists(to)) {
    std::error_code same;
    if (std::filesystem::equivalent(from, to, same) && !same) return;
  }
  std::error_code error;
  std::filesystem::copy_file(from, to, std::filesystem::copy_options::overwrite_existing, error);
  if (error) throw std::runtime_error("write");
}

void check_whisper_prep_int(const Json& obj, const char* key, int want) {
  const Json* value = obj.find(key);
  if (!value || value->kind == Json::Kind::Null) return;
  if (as_i32(*value, "config", 1) != want) throw std::runtime_error("config");
}

void import_whisper(const std::filesystem::path& model_dir, const std::filesystem::path& out_dir,
                    const Json& cfg, std::optional<int> context) {
  if (context) throw std::runtime_error("context");
  const Json* act = cfg.find("activation_function");
  if (act && act->kind != Json::Kind::Null) {
    if (act->kind != Json::Kind::String || act->s != "gelu") throw std::runtime_error("activation");
  }
  const int width = as_i32(need_key(cfg, "d_model"), "config", 1);
  const int enc_layers = as_i32(need_key(cfg, "encoder_layers"), "config", 1);
  const int dec_layers = as_i32(need_key(cfg, "decoder_layers"), "config", 1);
  const int enc_heads = as_i32(need_key(cfg, "encoder_attention_heads"), "config", 1);
  const int dec_heads = as_i32(need_key(cfg, "decoder_attention_heads"), "config", 1);
  const int enc_ff = as_i32(need_key(cfg, "encoder_ffn_dim"), "config", 1);
  const int dec_ff = as_i32(need_key(cfg, "decoder_ffn_dim"), "config", 1);
  const int n_mels = as_i32(need_key(cfg, "num_mel_bins"), "config", 1);
  const int max_source = as_i32(need_key(cfg, "max_source_positions"), "config", 1);
  const int max_target = as_i32(need_key(cfg, "max_target_positions"), "config", 1);
  const int vocab = as_i32(need_key(cfg, "vocab_size"), "config", 1);
  if (n_mels > 512 || width % enc_heads != 0 || width % dec_heads != 0) throw std::runtime_error("architecture");
  if (enc_layers > 100000 || dec_layers > 100000 || max_source > 2147483647 / 320) {
    throw std::runtime_error("config");
  }
  float eps = 1e-5f;
  if (const Json* v = cfg.find("layer_norm_eps"); v && v->kind != Json::Kind::Null) {
    eps = as_f32(*v, "config");
    if (!(eps > 0.f) || !std::isfinite(eps)) throw std::runtime_error("config");
  }
  bool scale = false;
  if (const Json* v = cfg.find("scale_embedding"); v && v->kind != Json::Kind::Null) {
    if (v->kind != Json::Kind::Bool) throw std::runtime_error("config");
    scale = v->b;
  }
  if (std::filesystem::is_regular_file(model_dir / "preprocessor_config.json")) {
    const Json prep = parse_json(read_text(model_dir / "preprocessor_config.json"));
    if (prep.kind != Json::Kind::Object) throw std::runtime_error("json");
    check_whisper_prep_int(prep, "n_fft", 400);
    check_whisper_prep_int(prep, "hop_length", 160);
    check_whisper_prep_int(prep, "sampling_rate", 16000);
    check_whisper_prep_int(prep, "feature_size", n_mels);
    const int window = 320 * max_source;
    check_whisper_prep_int(prep, "n_samples", window);
    if (const Json* chunk = prep.find("chunk_length"); chunk && chunk->kind != Json::Kind::Null) {
      const int seconds = as_i32(*chunk, "config", 1);
      if (seconds > 2147483647 / 16000 || seconds * 16000 != window) throw std::runtime_error("config");
    }
  }
  if (!std::filesystem::is_regular_file(model_dir / "tokenizer.json")) throw std::runtime_error("tokenizer");

  Bundle bundle(model_dir, /*allow_rank3=*/true);

  struct Slot {
    std::string name;
    std::vector<int> shape;
  };
  std::vector<Slot> slots;
  auto add = [&](std::string name, std::vector<int> shape) {
    slots.push_back(Slot{std::move(name), std::move(shape)});
  };
  auto add_opt = [&](std::string name, std::vector<int> shape) {
    if (bundle.contains_whisper(name)) add(std::move(name), std::move(shape));
  };

  add("encoder.conv1.weight", {width, n_mels, 3});
  add("encoder.conv1.bias", {width});
  add("encoder.conv2.weight", {width, width, 3});
  add("encoder.conv2.bias", {width});
  add("encoder.embed_positions.weight", {max_source, width});
  for (int layer = 0; layer < enc_layers; ++layer) {
    const std::string p = "encoder.layers." + std::to_string(layer);
    add(p + ".self_attn.q_proj.weight", {width, width});
    add(p + ".self_attn.q_proj.bias", {width});
    add(p + ".self_attn.k_proj.weight", {width, width});
    add_opt(p + ".self_attn.k_proj.bias", {width});
    add(p + ".self_attn.v_proj.weight", {width, width});
    add(p + ".self_attn.v_proj.bias", {width});
    add(p + ".self_attn.out_proj.weight", {width, width});
    add(p + ".self_attn.out_proj.bias", {width});
    add(p + ".self_attn_layer_norm.weight", {width});
    add(p + ".self_attn_layer_norm.bias", {width});
    add(p + ".fc1.weight", {enc_ff, width});
    add(p + ".fc1.bias", {enc_ff});
    add(p + ".fc2.weight", {width, enc_ff});
    add(p + ".fc2.bias", {width});
    add(p + ".final_layer_norm.weight", {width});
    add(p + ".final_layer_norm.bias", {width});
  }
  add("encoder.layer_norm.weight", {width});
  add("encoder.layer_norm.bias", {width});
  add("decoder.embed_tokens.weight", {vocab, width});
  add("decoder.embed_positions.weight", {max_target, width});
  for (int layer = 0; layer < dec_layers; ++layer) {
    const std::string p = "decoder.layers." + std::to_string(layer);
    add(p + ".self_attn.q_proj.weight", {width, width});
    add(p + ".self_attn.q_proj.bias", {width});
    add(p + ".self_attn.k_proj.weight", {width, width});
    add_opt(p + ".self_attn.k_proj.bias", {width});
    add(p + ".self_attn.v_proj.weight", {width, width});
    add(p + ".self_attn.v_proj.bias", {width});
    add(p + ".self_attn.out_proj.weight", {width, width});
    add(p + ".self_attn.out_proj.bias", {width});
    add(p + ".self_attn_layer_norm.weight", {width});
    add(p + ".self_attn_layer_norm.bias", {width});
    add(p + ".encoder_attn.q_proj.weight", {width, width});
    add(p + ".encoder_attn.q_proj.bias", {width});
    add(p + ".encoder_attn.k_proj.weight", {width, width});
    add_opt(p + ".encoder_attn.k_proj.bias", {width});
    add(p + ".encoder_attn.v_proj.weight", {width, width});
    add(p + ".encoder_attn.v_proj.bias", {width});
    add(p + ".encoder_attn.out_proj.weight", {width, width});
    add(p + ".encoder_attn.out_proj.bias", {width});
    add(p + ".encoder_attn_layer_norm.weight", {width});
    add(p + ".encoder_attn_layer_norm.bias", {width});
    add(p + ".fc1.weight", {dec_ff, width});
    add(p + ".fc1.bias", {dec_ff});
    add(p + ".fc2.weight", {width, dec_ff});
    add(p + ".fc2.bias", {width});
    add(p + ".final_layer_norm.weight", {width});
    add(p + ".final_layer_norm.bias", {width});
  }
  add("decoder.layer_norm.weight", {width});
  add("decoder.layer_norm.bias", {width});
  const bool has_proj_out = bundle.contains_whisper("proj_out.weight");
  if (has_proj_out) add("proj_out.weight", {vocab, width});

  std::error_code mkdir_error;
  std::filesystem::create_directories(out_dir, mkdir_error);
  if (mkdir_error) throw std::runtime_error("write");

  OutFile out(out_dir / "model.bin");
  out.u32(kWhisperMagic);
  out.u32(kWhisperVersion);
  out.i32(width);
  out.i32(enc_layers);
  out.i32(dec_layers);
  out.i32(enc_heads);
  out.i32(dec_heads);
  out.i32(enc_ff);
  out.i32(dec_ff);
  out.i32(n_mels);
  out.i32(max_source);
  out.i32(max_target);
  out.i32(vocab);
  out.f32(eps);
  const uint32_t flags = (scale ? 1u : 0u) | (has_proj_out ? 2u : 0u);
  out.u32(flags);
  out.u32(static_cast<uint32_t>(slots.size()));

  for (const Slot& slot : slots) {
    std::vector<int64_t> shape64(slot.shape.begin(), slot.shape.end());
    const std::vector<float> values = bundle.take_whisper(slot.name, shape64);
    out.u32(static_cast<uint32_t>(slot.name.size()));
    out.raw(reinterpret_cast<const uint8_t*>(slot.name.data()), slot.name.size());
    out.u32(static_cast<uint32_t>(slot.shape.size()));
    for (int dim : slot.shape) out.i32(dim);
    out.u32(0u);  // F32
    out.f32s(values);
  }
  bundle.finish();
  out.commit();

  for (const char* name : {"config.json", "preprocessor_config.json", "generation_config.json", "tokenizer.json",
                           "tokenizer_config.json", "special_tokens_map.json", "normalizer.json", "vocab.json",
                           "merges.txt", "added_tokens.json"}) {
    copy_beside(model_dir / name, out_dir / name);
  }
  std::printf("hf: wrote %s (whisper v%u)\n", (out_dir / "model.bin").string().c_str(), kWhisperVersion);
}

std::string json_escape(const std::string& text) {
  std::string out;
  out.reserve(text.size() + 2);
  out.push_back('"');
  for (unsigned char c : text) {
    if (c == '"') out += "\\\"";
    else if (c == '\\') out += "\\\\";
    else if (c == '\b') out += "\\b";
    else if (c == '\f') out += "\\f";
    else if (c == '\n') out += "\\n";
    else if (c == '\r') out += "\\r";
    else if (c == '\t') out += "\\t";
    else if (c < 0x20) {
      char buf[8];
      std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(c));
      out += buf;
    } else {
      out.push_back(static_cast<char>(c));
    }
  }
  out.push_back('"');
  return out;
}

void write_qwen2_tokenizer_json(const std::filesystem::path& model_dir, const std::filesystem::path& dest) {
  const std::string vocab_raw = read_text(model_dir / "vocab.json");
  // Validate vocab.json parses as a JSON object.
  if (parse_json(vocab_raw).kind != Json::Kind::Object) throw std::runtime_error("tokenizer");
  const std::string merges_raw = read_text(model_dir / "merges.txt");

  std::string out;
  out.reserve(vocab_raw.size() + merges_raw.size() + 4096);
  out += "{\n  \"version\": \"1.0\",\n";
  out += "  \"normalizer\": {\"type\": \"NFC\"},\n";
  out += "  \"pre_tokenizer\": {\"type\": \"Sequence\", \"pretokenizers\": [";
  out += "{\"type\": \"Split\", \"pattern\": {\"Regex\": \"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\\\r\\\\n\\\\p{L}\\\\p{N}]?\\\\p{L}+|\\\\p{N}| ?[^\\\\s\\\\p{L}\\\\p{N}]+[\\\\r\\\\n]*|\\\\s*[\\\\r\\\\n]+|\\\\s+(?!\\\\S)|\\\\s+\"}, \"behavior\": \"Isolated\", \"invert\": false}, ";
  out += "{\"type\": \"ByteLevel\", \"add_prefix_space\": false, \"use_regex\": false}]},\n";
  out += "  \"decoder\": {\"type\": \"ByteLevel\", \"add_prefix_space\": false},\n";

  // Added tokens from tokenizer_config.json if present.
  out += "  \"added_tokens\": [";
  bool first_added = true;
  if (std::filesystem::is_regular_file(model_dir / "tokenizer_config.json")) {
    const Json tc = parse_json(read_text(model_dir / "tokenizer_config.json"));
    const Json* dec = tc.find("added_tokens_decoder");
    if (dec && dec->kind == Json::Kind::Object) {
      for (const auto& entry : dec->o) {
        if (entry.second.kind != Json::Kind::Object) continue;
        const Json* content = entry.second.find("content");
        if (!content || content->kind != Json::Kind::String || content->s.empty()) continue;
        int id = 0;
        try {
          id = std::stoi(entry.first);
        } catch (...) {
          continue;
        }
        auto flag = [&](const char* key) {
          const Json* v = entry.second.find(key);
          return v && v->kind == Json::Kind::Bool && v->b;
        };
        if (!first_added) out += ",";
        first_added = false;
        out += "{\"id\":" + std::to_string(id) + ",\"content\":" + json_escape(content->s) +
               ",\"lstrip\":" + (flag("lstrip") ? "true" : "false") +
               ",\"rstrip\":" + (flag("rstrip") ? "true" : "false") +
               ",\"single_word\":" + (flag("single_word") ? "true" : "false") + "}";
      }
    }
  }
  out += "],\n";

  out += "  \"model\": {\"type\": \"BPE\", \"dropout\": null, \"unk_token\": null, "
         "\"continuing_subword_prefix\": \"\", \"end_of_word_suffix\": \"\", \"byte_fallback\": false, \"vocab\": ";
  out += vocab_raw;
  out += ", \"merges\": [";
  bool first_merge = true;
  size_t pos = 0;
  while (pos < merges_raw.size()) {
    size_t nl = merges_raw.find('\n', pos);
    if (nl == std::string::npos) nl = merges_raw.size();
    std::string line = merges_raw.substr(pos, nl - pos);
    if (!line.empty() && line.back() == '\r') line.pop_back();
    pos = nl + 1;
    if (line.empty()) continue;
    if (first_merge && line.compare(0, 9, "#version:") == 0) continue;
    if (!first_merge) out += ",";
    first_merge = false;
    out += json_escape(line);
  }
  out += "]}\n}\n";

  OutFile f(dest);
  f.raw(reinterpret_cast<const uint8_t*>(out.data()), out.size());
  f.commit();
}

void import_qwen3_tts(const std::filesystem::path& model_dir, const std::filesystem::path& out_dir,
                      const Json& cfg, std::optional<int> context) {
  if (context) throw std::runtime_error("context");
  const Json& talker = need_key(cfg, "talker_config");
  if (talker.kind != Json::Kind::Object) throw std::runtime_error("config");
  const Json& cp = need_key(talker, "code_predictor_config");
  if (cp.kind != Json::Kind::Object) throw std::runtime_error("config");

  const auto check_silu = [](const Json& obj) {
    const Json* act = obj.find("hidden_act");
    if (act && act->kind != Json::Kind::Null) {
      if (act->kind != Json::Kind::String || act->s != "silu") throw std::runtime_error("activation");
    }
  };
  check_silu(talker);
  check_silu(cp);
  const auto check_no_bias = [](const Json& obj) {
    const Json* ab = obj.find("attention_bias");
    if (ab && ab->kind == Json::Kind::Bool && ab->b) throw std::runtime_error("bias");
  };
  check_no_bias(talker);
  check_no_bias(cp);

  const int t_hidden = as_i32(need_key(talker, "hidden_size"), "config", 1);
  const int t_layers = as_i32(need_key(talker, "num_hidden_layers"), "config", 1);
  const int t_heads = as_i32(need_key(talker, "num_attention_heads"), "config", 1);
  const int t_kv = as_i32(need_key(talker, "num_key_value_heads"), "config", 1);
  const int t_hd = as_i32(need_key(talker, "head_dim"), "config", 2);
  const int t_ff = as_i32(need_key(talker, "intermediate_size"), "config", 1);
  const int t_vocab = as_i32(need_key(talker, "vocab_size"), "config", 1);
  const int text_vocab = as_i32(need_key(talker, "text_vocab_size"), "config", 1);
  const int text_hidden = as_i32(need_key(talker, "text_hidden_size"), "config", 1);
  const int num_groups = as_i32(need_key(talker, "num_code_groups"), "config", 2);
  const float t_eps = as_f32(need_key(talker, "rms_norm_eps"), "config");
  const float t_theta = as_f32(need_key(talker, "rope_theta"), "rope");
  if (t_hd % 2 != 0 || t_heads % t_kv != 0) throw std::runtime_error("architecture");

  const int cp_hidden = as_i32(need_key(cp, "hidden_size"), "config", 1);
  const int cp_layers = as_i32(need_key(cp, "num_hidden_layers"), "config", 1);
  const int cp_heads = as_i32(need_key(cp, "num_attention_heads"), "config", 1);
  const int cp_kv = as_i32(need_key(cp, "num_key_value_heads"), "config", 1);
  const int cp_hd = as_i32(need_key(cp, "head_dim"), "config", 2);
  const int cp_ff = as_i32(need_key(cp, "intermediate_size"), "config", 1);
  const int cp_vocab = as_i32(need_key(cp, "vocab_size"), "config", 1);
  const float cp_eps = as_f32(need_key(cp, "rms_norm_eps"), "config");
  const float cp_theta = as_f32(need_key(cp, "rope_theta"), "rope");
  if (cp_hd % 2 != 0 || cp_heads % cp_kv != 0) throw std::runtime_error("architecture");

  const std::filesystem::path st_dir = model_dir / "speech_tokenizer";
  if (!std::filesystem::is_regular_file(st_dir / "config.json")) throw std::runtime_error("config");
  const Json st_cfg = parse_json(read_text(st_dir / "config.json"));
  if (st_cfg.kind != Json::Kind::Object) throw std::runtime_error("json");
  const Json& st_type = need_key(st_cfg, "model_type");
  if (st_type.kind != Json::Kind::String || st_type.s != "qwen3_tts_tokenizer_12hz") {
    throw std::runtime_error("architecture");
  }
  const int sample_rate = as_i32(need_key(st_cfg, "output_sample_rate"), "config", 1);
  const int upsample_rate = as_i32(need_key(st_cfg, "decode_upsample_rate"), "config", 1);
  const Json& dec = need_key(st_cfg, "decoder_config");
  if (dec.kind != Json::Kind::Object) throw std::runtime_error("config");
  const int dec_latent = as_i32(need_key(dec, "latent_dim"), "config", 1);
  const int dec_cb_dim = as_i32(need_key(dec, "codebook_dim"), "config", 2);
  const int dec_cb_size = as_i32(need_key(dec, "codebook_size"), "config", 1);
  const int dec_dim = as_i32(need_key(dec, "decoder_dim"), "config", 1);
  const int dec_hidden = as_i32(need_key(dec, "hidden_size"), "config", 1);
  const int dec_ff = as_i32(need_key(dec, "intermediate_size"), "config", 1);
  const int dec_layers = as_i32(need_key(dec, "num_hidden_layers"), "config", 1);
  const int dec_heads = as_i32(need_key(dec, "num_attention_heads"), "config", 1);
  const int dec_kv = as_i32(need_key(dec, "num_key_value_heads"), "config", 1);
  const int dec_hd = as_i32(need_key(dec, "head_dim"), "config", 2);
  const int dec_num_q = as_i32(need_key(dec, "num_quantizers"), "config", 2);
  const int dec_sem_q = as_i32(need_key(dec, "num_semantic_quantizers"), "config", 1);
  const int dec_window = as_i32(need_key(dec, "sliding_window"), "config", 1);
  const float dec_eps = as_f32(need_key(dec, "rms_norm_eps"), "config");
  const float dec_theta = as_f32(need_key(dec, "rope_theta"), "rope");
  if (dec_num_q != num_groups || dec_sem_q != 1 || dec_cb_dim % 2 != 0) throw std::runtime_error("architecture");

  const Json& up_rates_j = need_key(dec, "upsample_rates");
  const Json& up_ratios_j = need_key(dec, "upsampling_ratios");
  if (up_rates_j.kind != Json::Kind::Array || up_rates_j.a.empty() ||
      up_ratios_j.kind != Json::Kind::Array || up_ratios_j.a.empty()) {
    throw std::runtime_error("config");
  }
  std::vector<int> up_rates;
  for (const Json& v : up_rates_j.a) up_rates.push_back(as_i32(v, "config", 1));
  std::vector<int> up_ratios;
  for (const Json& v : up_ratios_j.a) up_ratios.push_back(as_i32(v, "config", 1));

  const bool has_tok_json = std::filesystem::is_regular_file(model_dir / "tokenizer.json");
  const bool has_vocab_merges = std::filesystem::is_regular_file(model_dir / "vocab.json") &&
                                std::filesystem::is_regular_file(model_dir / "merges.txt");
  if (!has_tok_json && !has_vocab_merges) throw std::runtime_error("tokenizer");

  Bundle main_bundle(model_dir, /*allow_rank3=*/false);
  Bundle st_bundle(st_dir, /*allow_rank3=*/true);

  const bool has_mtp_proj = cp_hidden != t_hidden;
  const int t_q_dim = t_heads * t_hd;
  const int t_kv_dim = t_kv * t_hd;
  const int cp_q_dim = cp_heads * cp_hd;
  const int cp_kv_dim = cp_kv * cp_hd;
  const int dec_q_dim = dec_heads * dec_hd;
  const int dec_kv_dim = dec_kv * dec_hd;
  const int rvq_dim = dec_cb_dim / 2;

  // Count exact number of output tensors.
  uint32_t tensor_count = 0;
  tensor_count += 8u;  // text_emb, text_proj fc1/fc2 w+b, codec_emb, norm, codec_head
  tensor_count += static_cast<uint32_t>(t_layers) * 10u;
  tensor_count += has_mtp_proj ? 2u : 0u;
  tensor_count += static_cast<uint32_t>(num_groups - 1) * 2u;  // cp codec_emb + lm_head
  tensor_count += static_cast<uint32_t>(cp_layers) * 10u;
  tensor_count += 1u;  // cp.norm
  // SpeechTokenizer decoder tensors:
  tensor_count += 2u + static_cast<uint32_t>(dec_num_q);  // rvq_first/rest output_proj + 16 embeddings
  tensor_count += 2u;                                     // pre_conv w+b
  tensor_count += 5u + static_cast<uint32_t>(dec_layers) * 11u;  // pre_transformer
  tensor_count += static_cast<uint32_t>(up_ratios.size()) * 11u;  // upsample blocks
  tensor_count += 2u;                                              // decoder.0 w+b
  tensor_count += static_cast<uint32_t>(up_rates.size()) * 28u;   // 4 stages * (2 + 2 + 3*8)
  tensor_count += 4u;                                              // final SnakeBeta + final conv

  std::error_code mkdir_error;
  std::filesystem::create_directories(out_dir / "speech_tokenizer", mkdir_error);
  if (mkdir_error) throw std::runtime_error("write");

  OutFile out(out_dir / "model.bin");
  out.u32(kQwen3TtsMagic);
  out.u32(kQwen3TtsVersion);
  out.i32(t_hidden);
  out.i32(t_layers);
  out.i32(t_heads);
  out.i32(t_kv);
  out.i32(t_hd);
  out.i32(t_ff);
  out.i32(t_vocab);
  out.i32(text_vocab);
  out.i32(text_hidden);
  out.i32(num_groups);
  out.f32(t_eps);
  out.f32(t_theta);
  out.i32(cp_hidden);
  out.i32(cp_layers);
  out.i32(cp_heads);
  out.i32(cp_kv);
  out.i32(cp_hd);
  out.i32(cp_ff);
  out.i32(cp_vocab);
  out.f32(cp_eps);
  out.f32(cp_theta);
  out.i32(sample_rate);
  out.i32(upsample_rate);
  out.i32(dec_latent);
  out.i32(dec_cb_dim);
  out.i32(dec_cb_size);
  out.i32(dec_dim);
  out.i32(dec_hidden);
  out.i32(dec_ff);
  out.i32(dec_layers);
  out.i32(dec_heads);
  out.i32(dec_kv);
  out.i32(dec_hd);
  out.i32(dec_num_q);
  out.i32(dec_sem_q);
  out.i32(dec_window);
  out.f32(dec_eps);
  out.f32(dec_theta);
  out.u32(has_mtp_proj ? 1u : 0u);
  out.u32(tensor_count);

  uint32_t written_count = 0;
  auto emit = [&](const std::string& name, const std::vector<int>& shape, const std::vector<float>& vals,
                  bool as_bf16) {
    int64_t expected = 1;
    for (int d : shape) expected *= d;
    if (static_cast<int64_t>(vals.size()) != expected) throw std::runtime_error("tensor");
    for (float v : vals) {
      if (!std::isfinite(v)) throw std::runtime_error("tensor");
    }
    out.u32(static_cast<uint32_t>(name.size()));
    out.raw(reinterpret_cast<const uint8_t*>(name.data()), name.size());
    out.u32(static_cast<uint32_t>(shape.size()));
    for (int d : shape) out.i32(d);
    if (as_bf16) {
      out.u32(2u);
      out.bf16s(vals);
    } else {
      out.u32(0u);
      out.f32s(vals);
    }
    ++written_count;
  };

  // --- Talker ---
  emit("talker.text_emb.weight", {text_vocab, text_hidden},
       main_bundle.take("talker.model.text_embedding.weight", {text_vocab, text_hidden}), true);
  emit("talker.text_proj.fc1.weight", {text_hidden, text_hidden},
       main_bundle.take("talker.text_projection.linear_fc1.weight", {text_hidden, text_hidden}), true);
  emit("talker.text_proj.fc1.bias", {text_hidden},
       main_bundle.take("talker.text_projection.linear_fc1.bias", {text_hidden}), true);
  emit("talker.text_proj.fc2.weight", {t_hidden, text_hidden},
       main_bundle.take("talker.text_projection.linear_fc2.weight", {t_hidden, text_hidden}), true);
  emit("talker.text_proj.fc2.bias", {t_hidden},
       main_bundle.take("talker.text_projection.linear_fc2.bias", {t_hidden}), true);
  emit("talker.codec_emb.weight", {t_vocab, t_hidden},
       main_bundle.take("talker.model.codec_embedding.weight", {t_vocab, t_hidden}), true);

  for (int l = 0; l < t_layers; ++l) {
    const std::string src = "talker.model.layers." + std::to_string(l) + ".";
    const std::string dst = "talker.layers." + std::to_string(l) + ".";
    emit(dst + "ln1.weight", {t_hidden}, main_bundle.take(src + "input_layernorm.weight", {t_hidden}), true);
    emit(dst + "attn.q.weight", {t_q_dim, t_hidden},
         interleave_heads(main_bundle.take(src + "self_attn.q_proj.weight", {t_q_dim, t_hidden}), t_heads, t_hd,
                          t_hidden),
         true);
    emit(dst + "attn.k.weight", {t_kv_dim, t_hidden},
         interleave_heads(main_bundle.take(src + "self_attn.k_proj.weight", {t_kv_dim, t_hidden}), t_kv, t_hd,
                          t_hidden),
         true);
    emit(dst + "attn.v.weight", {t_kv_dim, t_hidden},
         main_bundle.take(src + "self_attn.v_proj.weight", {t_kv_dim, t_hidden}), true);
    emit(dst + "attn.out.weight", {t_hidden, t_q_dim},
         main_bundle.take(src + "self_attn.o_proj.weight", {t_hidden, t_q_dim}), true);
    emit(dst + "attn.q_norm.weight", {t_hd},
         interleave_heads(main_bundle.take(src + "self_attn.q_norm.weight", {t_hd}), 1, t_hd, 1), true);
    emit(dst + "attn.k_norm.weight", {t_hd},
         interleave_heads(main_bundle.take(src + "self_attn.k_norm.weight", {t_hd}), 1, t_hd, 1), true);
    emit(dst + "ln2.weight", {t_hidden}, main_bundle.take(src + "post_attention_layernorm.weight", {t_hidden}), true);
    std::vector<float> fc1 = main_bundle.take(src + "mlp.gate_proj.weight", {t_ff, t_hidden});
    const std::vector<float> up = main_bundle.take(src + "mlp.up_proj.weight", {t_ff, t_hidden});
    fc1.insert(fc1.end(), up.begin(), up.end());
    emit(dst + "fc1.weight", {t_ff * 2, t_hidden}, fc1, true);
    emit(dst + "fc2.weight", {t_hidden, t_ff}, main_bundle.take(src + "mlp.down_proj.weight", {t_hidden, t_ff}), true);
  }
  emit("talker.norm.weight", {t_hidden}, main_bundle.take("talker.model.norm.weight", {t_hidden}), true);
  emit("talker.codec_head.weight", {t_vocab, t_hidden},
       main_bundle.take("talker.codec_head.weight", {t_vocab, t_hidden}), true);

  // --- CodePredictor ---
  if (has_mtp_proj) {
    emit("cp.mtp_proj.weight", {cp_hidden, t_hidden},
         main_bundle.take("talker.code_predictor.small_to_mtp_projection.weight", {cp_hidden, t_hidden}), true);
    emit("cp.mtp_proj.bias", {cp_hidden},
         main_bundle.take("talker.code_predictor.small_to_mtp_projection.bias", {cp_hidden}), true);
  }
  for (int g = 0; g < num_groups - 1; ++g) {
    const std::string gs = std::to_string(g);
    emit("cp.codec_emb." + gs + ".weight", {cp_vocab, t_hidden},
         main_bundle.take("talker.code_predictor.model.codec_embedding." + gs + ".weight", {cp_vocab, t_hidden}),
         true);
    emit("cp.lm_head." + gs + ".weight", {cp_vocab, cp_hidden},
         main_bundle.take("talker.code_predictor.lm_head." + gs + ".weight", {cp_vocab, cp_hidden}), true);
  }
  for (int l = 0; l < cp_layers; ++l) {
    const std::string src = "talker.code_predictor.model.layers." + std::to_string(l) + ".";
    const std::string dst = "cp.layers." + std::to_string(l) + ".";
    emit(dst + "ln1.weight", {cp_hidden}, main_bundle.take(src + "input_layernorm.weight", {cp_hidden}), true);
    emit(dst + "attn.q.weight", {cp_q_dim, cp_hidden},
         interleave_heads(main_bundle.take(src + "self_attn.q_proj.weight", {cp_q_dim, cp_hidden}), cp_heads, cp_hd,
                          cp_hidden),
         true);
    emit(dst + "attn.k.weight", {cp_kv_dim, cp_hidden},
         interleave_heads(main_bundle.take(src + "self_attn.k_proj.weight", {cp_kv_dim, cp_hidden}), cp_kv, cp_hd,
                          cp_hidden),
         true);
    emit(dst + "attn.v.weight", {cp_kv_dim, cp_hidden},
         main_bundle.take(src + "self_attn.v_proj.weight", {cp_kv_dim, cp_hidden}), true);
    emit(dst + "attn.out.weight", {cp_hidden, cp_q_dim},
         main_bundle.take(src + "self_attn.o_proj.weight", {cp_hidden, cp_q_dim}), true);
    emit(dst + "attn.q_norm.weight", {cp_hd},
         interleave_heads(main_bundle.take(src + "self_attn.q_norm.weight", {cp_hd}), 1, cp_hd, 1), true);
    emit(dst + "attn.k_norm.weight", {cp_hd},
         interleave_heads(main_bundle.take(src + "self_attn.k_norm.weight", {cp_hd}), 1, cp_hd, 1), true);
    emit(dst + "ln2.weight", {cp_hidden}, main_bundle.take(src + "post_attention_layernorm.weight", {cp_hidden}), true);
    std::vector<float> fc1 = main_bundle.take(src + "mlp.gate_proj.weight", {cp_ff, cp_hidden});
    const std::vector<float> up = main_bundle.take(src + "mlp.up_proj.weight", {cp_ff, cp_hidden});
    fc1.insert(fc1.end(), up.begin(), up.end());
    emit(dst + "fc1.weight", {cp_ff * 2, cp_hidden}, fc1, true);
    emit(dst + "fc2.weight", {cp_hidden, cp_ff}, main_bundle.take(src + "mlp.down_proj.weight", {cp_hidden, cp_ff}),
         true);
  }
  emit("cp.norm.weight", {cp_hidden}, main_bundle.take("talker.code_predictor.model.norm.weight", {cp_hidden}), true);
  main_bundle.finish_qwen3_tts();

  // --- SpeechTokenizer 12Hz Decoder (F32) ---
  auto compute_cb = [&](const std::string& base) {
    const std::vector<float> usage = st_bundle.take(base + "._codebook.cluster_usage", {dec_cb_size});
    std::vector<float> emb = st_bundle.take(base + "._codebook.embedding_sum", {dec_cb_size, rvq_dim});
    for (int i = 0; i < dec_cb_size; ++i) {
      const float denom = std::max(usage[static_cast<size_t>(i)], 1e-5f);
      for (int d = 0; d < rvq_dim; ++d) emb[static_cast<size_t>(i) * rvq_dim + d] /= denom;
    }
    return emb;
  };
  emit("decoder.quantizer.rvq_first.output_proj.weight", {dec_cb_dim, rvq_dim, 1},
       st_bundle.take("decoder.quantizer.rvq_first.output_proj.weight", {dec_cb_dim, rvq_dim, 1}), false);
  emit("decoder.quantizer.rvq_first.vq.layers.0.embedding", {dec_cb_size, rvq_dim},
       compute_cb("decoder.quantizer.rvq_first.vq.layers.0"), false);
  emit("decoder.quantizer.rvq_rest.output_proj.weight", {dec_cb_dim, rvq_dim, 1},
       st_bundle.take("decoder.quantizer.rvq_rest.output_proj.weight", {dec_cb_dim, rvq_dim, 1}), false);
  for (int q = 0; q < dec_num_q - dec_sem_q; ++q) {
    const std::string qs = std::to_string(q);
    emit("decoder.quantizer.rvq_rest.vq.layers." + qs + ".embedding", {dec_cb_size, rvq_dim},
         compute_cb("decoder.quantizer.rvq_rest.vq.layers." + qs), false);
  }

  emit("decoder.pre_conv.conv.weight", {dec_latent, dec_cb_dim, 3},
       st_bundle.take("decoder.pre_conv.conv.weight", {dec_latent, dec_cb_dim, 3}), false);
  emit("decoder.pre_conv.conv.bias", {dec_latent},
       st_bundle.take("decoder.pre_conv.conv.bias", {dec_latent}), false);

  emit("decoder.pre_transformer.input_proj.weight", {dec_hidden, dec_latent},
       st_bundle.take("decoder.pre_transformer.input_proj.weight", {dec_hidden, dec_latent}), false);
  emit("decoder.pre_transformer.input_proj.bias", {dec_hidden},
       st_bundle.take("decoder.pre_transformer.input_proj.bias", {dec_hidden}), false);
  for (int l = 0; l < dec_layers; ++l) {
    const std::string p = "decoder.pre_transformer.layers." + std::to_string(l) + ".";
    emit(p + "input_layernorm.weight", {dec_hidden}, st_bundle.take(p + "input_layernorm.weight", {dec_hidden}), false);
    emit(p + "self_attn.q_proj.weight", {dec_q_dim, dec_hidden},
         st_bundle.take(p + "self_attn.q_proj.weight", {dec_q_dim, dec_hidden}), false);
    emit(p + "self_attn.k_proj.weight", {dec_kv_dim, dec_hidden},
         st_bundle.take(p + "self_attn.k_proj.weight", {dec_kv_dim, dec_hidden}), false);
    emit(p + "self_attn.v_proj.weight", {dec_kv_dim, dec_hidden},
         st_bundle.take(p + "self_attn.v_proj.weight", {dec_kv_dim, dec_hidden}), false);
    emit(p + "self_attn.o_proj.weight", {dec_hidden, dec_q_dim},
         st_bundle.take(p + "self_attn.o_proj.weight", {dec_hidden, dec_q_dim}), false);
    emit(p + "self_attn_layer_scale.scale", {dec_hidden},
         st_bundle.take(p + "self_attn_layer_scale.scale", {dec_hidden}), false);
    emit(p + "post_attention_layernorm.weight", {dec_hidden},
         st_bundle.take(p + "post_attention_layernorm.weight", {dec_hidden}), false);
    emit(p + "mlp.gate_proj.weight", {dec_ff, dec_hidden},
         st_bundle.take(p + "mlp.gate_proj.weight", {dec_ff, dec_hidden}), false);
    emit(p + "mlp.up_proj.weight", {dec_ff, dec_hidden},
         st_bundle.take(p + "mlp.up_proj.weight", {dec_ff, dec_hidden}), false);
    emit(p + "mlp.down_proj.weight", {dec_hidden, dec_ff},
         st_bundle.take(p + "mlp.down_proj.weight", {dec_hidden, dec_ff}), false);
    emit(p + "mlp_layer_scale.scale", {dec_hidden}, st_bundle.take(p + "mlp_layer_scale.scale", {dec_hidden}), false);
  }
  emit("decoder.pre_transformer.norm.weight", {dec_hidden},
       st_bundle.take("decoder.pre_transformer.norm.weight", {dec_hidden}), false);
  emit("decoder.pre_transformer.output_proj.weight", {dec_latent, dec_hidden},
       st_bundle.take("decoder.pre_transformer.output_proj.weight", {dec_latent, dec_hidden}), false);
  emit("decoder.pre_transformer.output_proj.bias", {dec_latent},
       st_bundle.take("decoder.pre_transformer.output_proj.bias", {dec_latent}), false);

  for (size_t u = 0; u < up_ratios.size(); ++u) {
    const int k = up_ratios[u];
    const std::string p = "decoder.upsample." + std::to_string(u) + ".";
    emit(p + "0.conv.weight", {dec_latent, dec_latent, k},
         st_bundle.take(p + "0.conv.weight", {dec_latent, dec_latent, k}), false);
    emit(p + "0.conv.bias", {dec_latent}, st_bundle.take(p + "0.conv.bias", {dec_latent}), false);
    emit(p + "1.dwconv.conv.weight", {dec_latent, 1, 7},
         st_bundle.take(p + "1.dwconv.conv.weight", {dec_latent, 1, 7}), false);
    emit(p + "1.dwconv.conv.bias", {dec_latent}, st_bundle.take(p + "1.dwconv.conv.bias", {dec_latent}), false);
    emit(p + "1.norm.weight", {dec_latent}, st_bundle.take(p + "1.norm.weight", {dec_latent}), false);
    emit(p + "1.norm.bias", {dec_latent}, st_bundle.take(p + "1.norm.bias", {dec_latent}), false);
    emit(p + "1.pwconv1.weight", {4 * dec_latent, dec_latent},
         st_bundle.take(p + "1.pwconv1.weight", {4 * dec_latent, dec_latent}), false);
    emit(p + "1.pwconv1.bias", {4 * dec_latent}, st_bundle.take(p + "1.pwconv1.bias", {4 * dec_latent}), false);
    emit(p + "1.pwconv2.weight", {dec_latent, 4 * dec_latent},
         st_bundle.take(p + "1.pwconv2.weight", {dec_latent, 4 * dec_latent}), false);
    emit(p + "1.pwconv2.bias", {dec_latent}, st_bundle.take(p + "1.pwconv2.bias", {dec_latent}), false);
    emit(p + "1.gamma", {dec_latent}, st_bundle.take(p + "1.gamma", {dec_latent}), false);
  }

  emit("decoder.decoder.0.conv.weight", {dec_dim, dec_latent, 7},
       st_bundle.take("decoder.decoder.0.conv.weight", {dec_dim, dec_latent, 7}), false);
  emit("decoder.decoder.0.conv.bias", {dec_dim}, st_bundle.take("decoder.decoder.0.conv.bias", {dec_dim}), false);
  int cur_dim = dec_dim;
  for (size_t b = 0; b < up_rates.size(); ++b) {
    const int in_d = cur_dim;
    const int out_d = cur_dim / 2;
    const int k = 2 * up_rates[b];
    const std::string p = "decoder.decoder." + std::to_string(b + 1) + ".block.";
    emit(p + "0.alpha", {in_d}, st_bundle.take(p + "0.alpha", {in_d}), false);
    emit(p + "0.beta", {in_d}, st_bundle.take(p + "0.beta", {in_d}), false);
    emit(p + "1.conv.weight", {in_d, out_d, k}, st_bundle.take(p + "1.conv.weight", {in_d, out_d, k}), false);
    emit(p + "1.conv.bias", {out_d}, st_bundle.take(p + "1.conv.bias", {out_d}), false);
    for (int r = 2; r <= 4; ++r) {
      const std::string rp = p + std::to_string(r) + ".";
      emit(rp + "act1.alpha", {out_d}, st_bundle.take(rp + "act1.alpha", {out_d}), false);
      emit(rp + "act1.beta", {out_d}, st_bundle.take(rp + "act1.beta", {out_d}), false);
      emit(rp + "conv1.conv.weight", {out_d, out_d, 7}, st_bundle.take(rp + "conv1.conv.weight", {out_d, out_d, 7}),
           false);
      emit(rp + "conv1.conv.bias", {out_d}, st_bundle.take(rp + "conv1.conv.bias", {out_d}), false);
      emit(rp + "act2.alpha", {out_d}, st_bundle.take(rp + "act2.alpha", {out_d}), false);
      emit(rp + "act2.beta", {out_d}, st_bundle.take(rp + "act2.beta", {out_d}), false);
      emit(rp + "conv2.conv.weight", {out_d, out_d, 1}, st_bundle.take(rp + "conv2.conv.weight", {out_d, out_d, 1}),
           false);
      emit(rp + "conv2.conv.bias", {out_d}, st_bundle.take(rp + "conv2.conv.bias", {out_d}), false);
    }
    cur_dim = out_d;
  }
  const std::string last_act = "decoder.decoder." + std::to_string(up_rates.size() + 1) + ".";
  const std::string last_conv = "decoder.decoder." + std::to_string(up_rates.size() + 2) + ".";
  emit(last_act + "alpha", {cur_dim}, st_bundle.take(last_act + "alpha", {cur_dim}), false);
  emit(last_act + "beta", {cur_dim}, st_bundle.take(last_act + "beta", {cur_dim}), false);
  emit(last_conv + "conv.weight", {1, cur_dim, 7}, st_bundle.take(last_conv + "conv.weight", {1, cur_dim, 7}), false);
  emit(last_conv + "conv.bias", {1}, st_bundle.take(last_conv + "conv.bias", {1}), false);

  if (written_count != tensor_count) throw std::runtime_error("tensor");
  out.commit();

  if (has_tok_json) {
    copy_beside(model_dir / "tokenizer.json", out_dir / "tokenizer.json");
  } else {
    write_qwen2_tokenizer_json(model_dir, out_dir / "tokenizer.json");
  }
  for (const char* name : {"config.json", "generation_config.json", "tokenizer_config.json", "preprocessor_config.json",
                           "vocab.json", "merges.txt"}) {
    copy_beside(model_dir / name, out_dir / name);
  }
  copy_beside(st_dir / "config.json", out_dir / "speech_tokenizer" / "config.json");
  std::printf("hf: wrote %s (qwen3_tts v%u)\n", (out_dir / "model.bin").string().c_str(), kQwen3TtsVersion);
}

bool is_qwen4_type(const std::string& mt) {
  return mt == "qwen4_moe" || mt == "qwen4_moe_text" || mt == "qwen4_exp" || mt == "qwen4";
}

int opt_i32(const Json& obj, const char* key, int fallback, int min_v = 0) {
  const Json* v = obj.find(key);
  if (!v || v->kind == Json::Kind::Null) return fallback;
  return as_i32(*v, "config", min_v);
}

float opt_f32(const Json& obj, const char* key, float fallback) {
  const Json* v = obj.find(key);
  if (!v || v->kind == Json::Kind::Null) return fallback;
  return as_f32(*v, "config");
}

uint32_t qwen4_dtype_code(const std::string& dt) {
  if (dt == "F32") return 0u;
  if (dt == "F16") return 1u;
  if (dt == "BF16") return 2u;
  if (dt == "I64") return 4u;
  if (dt == "F8_E4M3") return 5u;
  if (dt == "F8_E5M2") return 6u;
  throw std::runtime_error("dtype");
}

void import_qwen4(const std::filesystem::path& model_dir, const std::filesystem::path& out_dir,
                  const Json& root, std::optional<int> context) {
  const Json* tc = root.find("text_config");
  const Json& cfg = (tc && tc->kind == Json::Kind::Object) ? *tc : root;

  const Json* act = cfg.find("hidden_act");
  if (act && act->kind != Json::Kind::Null) {
    if (act->kind != Json::Kind::String || act->s != "silu") throw std::runtime_error("activation");
  }
  const Json* attn_bias = cfg.find("attention_bias");
  if (attn_bias && attn_bias->kind == Json::Kind::Bool && attn_bias->b) throw std::runtime_error("bias");

  const int vocab = as_i32(need_key(cfg, "vocab_size"), "config", 1);
  const int hidden = as_i32(need_key(cfg, "hidden_size"), "config", 1);
  const int layers = as_i32(need_key(cfg, "num_hidden_layers"), "config", 1);
  const int heads = as_i32(need_key(cfg, "num_attention_heads"), "config", 1);
  const int kv_heads = opt_i32(cfg, "num_key_value_heads", heads, 1);
  const int head_dim = opt_i32(cfg, "head_dim", hidden / heads, 2);
  const int max_seq = context ? *context : opt_i32(cfg, "max_position_embeddings", 32768, 1);
  const float rms_eps = opt_f32(cfg, "rms_norm_eps", 1e-6f);
  float rope_theta = opt_f32(cfg, "rope_theta", 10000000.f);
  float partial_rotary = opt_f32(cfg, "partial_rotary_factor", 0.25f);
  if (const Json* rp = cfg.find("rope_parameters"); rp && rp->kind == Json::Kind::Object) {
    rope_theta = opt_f32(*rp, "rope_theta", rope_theta);
    partial_rotary = opt_f32(*rp, "partial_rotary_factor", partial_rotary);
  }
  const int hc_count = opt_i32(cfg, "hc_count", 4, 1);
  const int hc_lowrank = opt_i32(cfg, "hc_lowrank", 256, 1);
  const int lin_conv_k = opt_i32(cfg, "linear_conv_kernel_dim", 4, 1);
  const int lin_kd = opt_i32(cfg, "linear_key_head_dim", 128, 1);
  const int lin_nk = opt_i32(cfg, "linear_num_key_heads", 16, 1);
  const int lin_nv = opt_i32(cfg, "linear_num_value_heads", 32, 1);
  const int lin_vd = opt_i32(cfg, "linear_value_head_dim", 128, 1);
  const int idx_nh = opt_i32(cfg, "indexer_n_heads", 4, 0);
  const int idx_nkv = opt_i32(cfg, "indexer_kv_heads", 1, 0);
  const int idx_hd = opt_i32(cfg, "indexer_head_dim", 128, 1);
  const int idx_budget = opt_i32(cfg, "indexer_budget", 2048, 1);
  const int idx_cr = opt_i32(cfg, "indexer_compress_ratio", 4, 1);
  const int num_experts = opt_i32(cfg, "num_experts", 0, 0);
  const int num_experts_per_tok = opt_i32(cfg, "num_experts_per_tok", num_experts > 0 ? 8 : 0, 0);
  const int moe_inter = opt_i32(cfg, "moe_intermediate_size", opt_i32(cfg, "intermediate_size", 512, 1), 1);
  const int shared_inter = opt_i32(cfg, "shared_expert_intermediate_size", 0, 0);
  const int ngram_size = opt_i32(cfg, "ngram_size", 3, 2);
  const int heads_per_ngram = opt_i32(cfg, "heads_per_ngram", 8, 1);
  const int ple_conv_k = opt_i32(cfg, "ple_conv_kernel_size", 4, 1);
  const int ple_embed_dim = opt_i32(cfg, "ple_embed_dim", hidden, 1);
  const int split_ngram_parts = opt_i32(cfg, "split_ngram_parts", 1, 1);

  int eos_token_id = 248044;
  if (const Json* eos = cfg.find("eos_token_id"); eos && eos->kind != Json::Kind::Null) {
    if (eos->kind == Json::Kind::Number) eos_token_id = as_i32(*eos, "config", 0);
    else if (eos->kind == Json::Kind::Array && !eos->a.empty()) eos_token_id = as_i32(eos->a[0], "config", 0);
  }
  bool tie = false;
  if (const Json* tv = cfg.find("tie_word_embeddings"); tv && tv->kind == Json::Kind::Bool) tie = tv->b;
  bool lin_gate_sigmoid = false;
  if (const Json* ogt = cfg.find("output_gate_type"); ogt && ogt->kind == Json::Kind::String) {
    if (ogt->s == "sigmoid") lin_gate_sigmoid = true;
    else if (ogt->s == "silu") lin_gate_sigmoid = false;
    else throw std::runtime_error("config");
  }

  if (layers > 100000 || heads % kv_heads != 0 || head_dim % 2 != 0 || !(rms_eps > 0.f) || !(rope_theta > 0.f)) {
    throw std::runtime_error("config");
  }

  std::vector<int> ple_layer_ids;
  if (const Json* pl = cfg.find("ple_layer_ids"); pl && pl->kind == Json::Kind::Array) {
    for (const Json& v : pl->a) ple_layer_ids.push_back(as_i32(v, "config", 1));
  }

  std::vector<uint8_t> layer_types(static_cast<size_t>(layers), 1u);
  if (const Json* lt = cfg.find("layer_types"); lt && lt->kind == Json::Kind::Array) {
    if (static_cast<int>(lt->a.size()) != layers) throw std::runtime_error("config");
    for (int l = 0; l < layers; ++l) {
      if (lt->a[static_cast<size_t>(l)].kind != Json::Kind::String) throw std::runtime_error("config");
      const std::string& s = lt->a[static_cast<size_t>(l)].s;
      if (s == "linear_attention") layer_types[static_cast<size_t>(l)] = 0u;
      else if (s == "full_attention") layer_types[static_cast<size_t>(l)] = 1u;
      else throw std::runtime_error("architecture");
    }
  } else {
    const int interval = opt_i32(cfg, "full_attention_interval", 4, 1);
    for (int l = 0; l < layers; ++l) layer_types[static_cast<size_t>(l)] = ((l + 1) % interval == 0) ? 1u : 0u;
  }

  const bool has_tiktoken = std::filesystem::is_regular_file(model_dir / "tiktoken.model");
  const bool has_tok_json = std::filesystem::is_regular_file(model_dir / "tokenizer.json");
  const bool has_compat_json = std::filesystem::is_regular_file(model_dir / "tokenizer-compat" / "tokenizer.json");
  if (!has_tiktoken && !has_tok_json && !has_compat_json) throw std::runtime_error("tokenizer");

  Bundle bundle(model_dir, /*allow_rank3=*/true, /*allow_qwen4=*/true);

  const std::string pfx = bundle.contains("model.language_model.embed_tokens.weight") ? "model.language_model."
                                                                                      : "model.";

  struct Slot {
    std::string dst_name;
    const StTensor* src = nullptr;
  };
  std::vector<Slot> slots;
  auto add = [&](const std::string& dst, const std::string& src, const std::vector<int64_t>& shape) {
    const StTensor& main_t = bundle.take_raw(src, shape);
    slots.push_back(Slot{dst, &main_t});
    if (is_fp8_dtype_str(main_t.dtype)) {
      const std::string suffixes[2] = {"_scale_inv", "_scale"};
      for (const std::string& suf : suffixes) {
        if (const StTensor* sc = bundle.try_take_raw(src + suf, {})) {
          slots.push_back(Slot{dst + suf, sc});
          break;
        }
      }
    }
  };
  auto add_hc = [&](const std::string& dst_p, const std::string& src_p, bool use_combine) {
    const int hc_hidden = hc_count * hidden;
    add(dst_p + "hc_norm.weight", src_p + "hc_norm.weight", {hc_hidden});
    add(dst_p + "input_mix_weight_down.weight", src_p + "input_mix_weight_down.weight", {hc_lowrank, hc_hidden});
    add(dst_p + "input_mix_weight_up.weight", src_p + "input_mix_weight_up.weight", {hc_hidden, hc_lowrank});
    if (use_combine) {
      add(dst_p + "block_inject_weight.weight", src_p + "block_inject_weight.weight", {hc_count, hc_hidden});
    }
  };

  add("embed_tokens.weight", pfx + "embed_tokens.weight", {vocab, hidden});
  if (bundle.contains("lm_head.weight")) {
    add("lm_head.weight", "lm_head.weight", {vocab, hidden});
  } else if (!tie) {
    throw std::runtime_error("tensor");
  }
  add_hc("hyper_connection_mixer.", pfx + "hyper_connection_mixer.", false);

  const int hc_hidden = hc_count * hidden;
  const int key_dim = lin_nk * lin_kd;
  const int val_dim = lin_nv * lin_vd;
  const int conv_dim = 2 * key_dim + val_dim;
  const int q_dim = heads * head_dim;
  const int kv_dim = kv_heads * head_dim;
  const int ngram_heads = (ngram_size - 1) * heads_per_ngram;

  for (int l = 0; l < layers; ++l) {
    const std::string dp = "layers." + std::to_string(l) + ".";
    const std::string sp = pfx + dp;
    add_hc(dp + "attn_hyper_connection.", sp + "attn_hyper_connection.", true);
    add_hc(dp + "mlp_hyper_connection.", sp + "mlp_hyper_connection.", true);

    const bool has_ple = std::find(ple_layer_ids.begin(), ple_layer_ids.end(), l + 1) != ple_layer_ids.end();
    if (has_ple) {
      if (ngram_heads < 1 || ple_embed_dim % ngram_heads != 0) throw std::runtime_error("config");
      const int ple_hd = ple_embed_dim / ngram_heads;
      const std::string dpp = dp + "ple.";
      const std::string spp = sp + "ple.";
      add(dpp + "key_proj.weight", spp + "key_proj.weight", {hc_hidden, ple_embed_dim});
      add(dpp + "value_proj.weight", spp + "value_proj.weight", {hidden, ple_embed_dim});
      add(dpp + "norm_key.weight", spp + "norm_key.weight", {hc_hidden});
      add(dpp + "norm_query.weight", spp + "norm_query.weight", {hc_hidden});
      add(dpp + "norm_conv.weight", spp + "norm_conv.weight", {hc_hidden});
      add(dpp + "conv1d.weight", spp + "conv1d.weight", {hc_hidden, 1, ple_conv_k});
      add(dpp + "ple_embedding.layer_multipliers", spp + "ple_embedding.layer_multipliers", {ngram_size});
      add(dpp + "ple_embedding.ngram_heads_offsets", spp + "ple_embedding.ngram_heads_offsets", {ngram_heads});
      add(dpp + "ple_embedding.ngram_heads_vocab_sizes", spp + "ple_embedding.ngram_heads_vocab_sizes", {ngram_heads});
      if (bundle.contains(spp + "ple_embedding.ngram_embedding.weight")) {
        const StTensor& t = bundle.take_raw(spp + "ple_embedding.ngram_embedding.weight", {});
        if (t.shape.size() != 2 || t.shape[1] != ple_hd) throw std::runtime_error("tensor");
        slots.push_back(Slot{dpp + "ple_embedding.ngram_embedding.weight", &t});
      } else {
        for (int s = 0; s < split_ngram_parts; ++s) {
          const std::string suf = "ple_embedding.ngram_embedding.shard_" + std::to_string(s) + ".weight";
          const StTensor& t = bundle.take_raw(spp + suf, {});
          if (t.shape.size() != 2 || t.shape[1] != ple_hd) throw std::runtime_error("tensor");
          slots.push_back(Slot{dpp + suf, &t});
        }
      }
    }

    if (layer_types[static_cast<size_t>(l)] == 0u) {
      add(dp + "linear_attn.in_proj_qkv.weight", sp + "linear_attn.in_proj_qkv.weight", {conv_dim, hidden});
      add(dp + "linear_attn.in_proj_z.weight", sp + "linear_attn.in_proj_z.weight", {val_dim, hidden});
      add(dp + "linear_attn.in_proj_a.weight", sp + "linear_attn.in_proj_a.weight", {lin_nv, hidden});
      add(dp + "linear_attn.in_proj_b.weight", sp + "linear_attn.in_proj_b.weight", {lin_nv, hidden});
      add(dp + "linear_attn.conv1d.weight", sp + "linear_attn.conv1d.weight", {conv_dim, 1, lin_conv_k});
      add(dp + "linear_attn.A_log", sp + "linear_attn.A_log", {lin_nv});
      add(dp + "linear_attn.dt_bias", sp + "linear_attn.dt_bias", {lin_nv});
      add(dp + "linear_attn.norm.weight", sp + "linear_attn.norm.weight", {lin_vd});
      add(dp + "linear_attn.out_proj.weight", sp + "linear_attn.out_proj.weight", {hidden, val_dim});
    } else {
      add(dp + "self_attn.q_proj.weight", sp + "self_attn.q_proj.weight", {q_dim * 2, hidden});
      add(dp + "self_attn.k_proj.weight", sp + "self_attn.k_proj.weight", {kv_dim, hidden});
      add(dp + "self_attn.v_proj.weight", sp + "self_attn.v_proj.weight", {kv_dim, hidden});
      add(dp + "self_attn.o_proj.weight", sp + "self_attn.o_proj.weight", {hidden, q_dim});
      add(dp + "self_attn.q_norm.weight", sp + "self_attn.q_norm.weight", {head_dim});
      add(dp + "self_attn.k_norm.weight", sp + "self_attn.k_norm.weight", {head_dim});
      if (idx_nh > 0 && bundle.contains(sp + "self_attn.indexer.index_qk_proj.weight")) {
        const int idx_total = (idx_nh + idx_nkv) * idx_hd;
        add(dp + "self_attn.indexer.index_qk_proj.weight", sp + "self_attn.indexer.index_qk_proj.weight",
            {idx_total, hidden});
        add(dp + "self_attn.indexer.q_layernorm.weight", sp + "self_attn.indexer.q_layernorm.weight", {idx_hd});
        add(dp + "self_attn.indexer.k_layernorm.weight", sp + "self_attn.indexer.k_layernorm.weight", {idx_hd});
      }
    }

    if (num_experts > 0) {
      add(dp + "mlp.gate.weight", sp + "mlp.gate.weight", {num_experts, hidden});
      add(dp + "mlp.experts.gate_up_proj", sp + "mlp.experts.gate_up_proj", {num_experts, 2 * moe_inter, hidden});
      add(dp + "mlp.experts.down_proj", sp + "mlp.experts.down_proj", {num_experts, hidden, moe_inter});
      if (shared_inter > 0) {
        add(dp + "mlp.shared_expert.gate_proj.weight", sp + "mlp.shared_expert.gate_proj.weight", {shared_inter, hidden});
        add(dp + "mlp.shared_expert.up_proj.weight", sp + "mlp.shared_expert.up_proj.weight", {shared_inter, hidden});
        add(dp + "mlp.shared_expert.down_proj.weight", sp + "mlp.shared_expert.down_proj.weight", {hidden, shared_inter});
        add(dp + "mlp.shared_expert_gate.weight", sp + "mlp.shared_expert_gate.weight", {1, hidden});
      }
    } else {
      add(dp + "mlp.gate_proj.weight", sp + "mlp.gate_proj.weight", {moe_inter, hidden});
      add(dp + "mlp.up_proj.weight", sp + "mlp.up_proj.weight", {moe_inter, hidden});
      add(dp + "mlp.down_proj.weight", sp + "mlp.down_proj.weight", {hidden, moe_inter});
    }
  }
  bundle.finish_qwen4();

  std::error_code mkdir_error;
  std::filesystem::create_directories(out_dir, mkdir_error);
  if (mkdir_error) throw std::runtime_error("write");

  OutFile out(out_dir / "model.bin");
  out.u32(kQwen4Magic);
  out.u32(kQwen4Version);
  out.i32(vocab);
  out.i32(hidden);
  out.i32(layers);
  out.i32(heads);
  out.i32(kv_heads);
  out.i32(head_dim);
  out.i32(max_seq);
  out.f32(rms_eps);
  out.f32(rope_theta);
  out.f32(partial_rotary);
  out.i32(hc_count);
  out.i32(hc_lowrank);
  out.i32(lin_conv_k);
  out.i32(lin_kd);
  out.i32(lin_nk);
  out.i32(lin_nv);
  out.i32(lin_vd);
  out.i32(idx_nh);
  out.i32(idx_nkv);
  out.i32(idx_hd);
  out.i32(idx_budget);
  out.i32(idx_cr);
  out.i32(num_experts);
  out.i32(num_experts_per_tok);
  out.i32(moe_inter);
  out.i32(shared_inter);
  out.i32(ngram_size);
  out.i32(heads_per_ngram);
  out.i32(ple_conv_k);
  out.i32(ple_embed_dim);
  out.i32(split_ngram_parts);
  out.i32(eos_token_id);
  out.u32(static_cast<uint32_t>(ple_layer_ids.size()));
  for (int pid : ple_layer_ids) out.i32(pid);
  for (uint8_t kind : layer_types) out.u8(kind);
  out.pad8();
  out.u32((tie ? 1u : 0u) | (lin_gate_sigmoid ? 2u : 0u));
  out.u32(static_cast<uint32_t>(slots.size()));

  for (const Slot& slot : slots) {
    const StTensor& t = *slot.src;
    out.u32(static_cast<uint32_t>(slot.dst_name.size()));
    out.raw(reinterpret_cast<const uint8_t*>(slot.dst_name.data()), slot.dst_name.size());
    out.u32(static_cast<uint32_t>(t.shape.size()));
    for (int64_t dim : t.shape) out.i64(dim);
    out.u32(qwen4_dtype_code(t.dtype));
    out.pad8();
    out.copy_fd_range(t.fd, t.data_off + t.begin, t.end - t.begin);
    out.pad8();
  }
  out.commit();

  for (const char* name : {"config.json", "generation_config.json", "tokenizer_config.json", "tiktoken.model",
                           "tokenizer.json", "special_tokens_map.json", "chat_template.jinja"}) {
    copy_beside(model_dir / name, out_dir / name);
  }
  if (!has_tiktoken && !has_tok_json && has_compat_json) {
    copy_beside(model_dir / "tokenizer-compat" / "tokenizer.json", out_dir / "tokenizer.json");
    copy_beside(model_dir / "tokenizer-compat" / "tokenizer_config.json", out_dir / "tokenizer_config.json");
    copy_beside(model_dir / "tokenizer-compat" / "chat_template.jinja", out_dir / "chat_template.jinja");
  } else if (std::filesystem::is_regular_file(model_dir / "tokenizer-compat" / "chat_template.jinja") &&
             !std::filesystem::is_regular_file(out_dir / "chat_template.jinja")) {
    copy_beside(model_dir / "tokenizer-compat" / "chat_template.jinja", out_dir / "chat_template.jinja");
  }
  std::printf("hf: wrote %s (qwen4 v%u)\n", (out_dir / "model.bin").string().c_str(), kQwen4Version);
}

void import_snapshot(const std::filesystem::path& model_dir, const std::filesystem::path& out_dir,
                     std::optional<int> context) {
  const Json cfg = parse_json(read_text(model_dir / "config.json"));
  if (cfg.kind != Json::Kind::Object) throw std::runtime_error("json");
  const Json& model_type = need_key(cfg, "model_type");
  if (model_type.kind == Json::Kind::String && model_type.s == "whisper") {
    import_whisper(model_dir, out_dir, cfg, context);
    return;
  }
  if (model_type.kind == Json::Kind::String && model_type.s == "qwen3_tts") {
    import_qwen3_tts(model_dir, out_dir, cfg, context);
    return;
  }
  if (model_type.kind == Json::Kind::String && is_qwen4_type(model_type.s)) {
    import_qwen4(model_dir, out_dir, cfg, context);
    return;
  }
  ModelConfig config = read_config(cfg, context);
  const bool has_tokenizer = (config.qwen3 || config.qwen2)
                                 ? std::filesystem::is_regular_file(model_dir / "tokenizer.json")
                                 : (std::filesystem::is_regular_file(model_dir / "tokenizer.json") ||
                                    std::filesystem::is_regular_file(model_dir / "tokenizer.model"));
  if (!has_tokenizer) throw std::runtime_error("tokenizer");

  Bundle bundle(model_dir);
  const Json* attention_bias = cfg.find("attention_bias");
  if (config.qwen2 && (!attention_bias || attention_bias->kind == Json::Kind::Null)) {
    config.qkv_bias = bundle.contains("model.layers.0.self_attn.q_proj.bias") ||
                      bundle.contains("model.layers.0.self_attn.k_proj.bias") ||
                      bundle.contains("model.layers.0.self_attn.v_proj.bias");
  }
  bundle.reject_bias(config.qkv_bias);
  const int q_dim = config.heads * config.resolved_head;
  const int kv_dim = config.resolved_kv * config.resolved_head;
  if (q_dim < 1 || kv_dim < 1) throw std::runtime_error("head_dim");

  std::vector<std::pair<std::string, std::vector<int>>> slots;
  auto add = [&](std::string name, std::vector<int> shape) {
    slots.push_back({std::move(name), std::move(shape)});
  };
  add("tok_emb.weight", {config.vocab, config.d_model});
  for (int layer = 0; layer < config.layers; ++layer) {
    const std::string prefix = "blocks." + std::to_string(layer) + ".";
    add(prefix + "ln1.weight", {config.d_model});
    add(prefix + "attn.q.weight", {q_dim, config.d_model});
    if (config.qkv_bias) add(prefix + "attn.q.bias", {q_dim});
    add(prefix + "attn.k.weight", {kv_dim, config.d_model});
    if (config.qkv_bias) add(prefix + "attn.k.bias", {kv_dim});
    add(prefix + "attn.v.weight", {kv_dim, config.d_model});
    if (config.qkv_bias) add(prefix + "attn.v.bias", {kv_dim});
    add(prefix + "attn.out.weight", {config.d_model, q_dim});
    if (config.qk_norm) {
      add(prefix + "attn.q_norm.weight", {config.resolved_head});
      add(prefix + "attn.k_norm.weight", {config.resolved_head});
    }
    add(prefix + "ln2.weight", {config.d_model});
    add(prefix + "fc1.weight", {config.d_ff * 2, config.d_model});
    add(prefix + "fc2.weight", {config.d_model, config.d_ff});
  }
  add("final_ln.weight", {config.d_model});
  add("lm_head.weight", {config.vocab, config.d_model});

  std::error_code mkdir_error;
  std::filesystem::create_directories(out_dir, mkdir_error);
  if (mkdir_error) throw std::runtime_error("write");

  OutFile out(out_dir / "model.bin");
  const bool ext = extended_config(config);
  const uint32_t version = config.qkv_bias ? 7u : (ext ? 3u : 1u);
  out.u32(kCheckpointMagic);
  out.u32(version);
  out.u32(6);
  out.u32(0);
  out.u64(0);
  out.u32(0);
  out.u32(0);
  out.i32(config.vocab);
  out.i32(config.d_model);
  out.i32(config.heads);
  out.i32(config.layers);
  out.i32(config.d_ff);
  out.i32(config.max_seq);
  out.f32(0.f);
  out.u32(0);
  out.u32(0);
  out.u32(2);
  out.u32(2);
  if (version >= 7) {
    out.i32(config.head_dim);
    out.i32(config.kv_heads);
    out.u32(config.qk_norm ? 1u : 0u);
    out.f32(config.rope_theta);
    out.f32(config.rms_eps);
    out.u32(1);
    out.i32(0);
    out.u32(config.qkv_bias ? 1u : 0u);
    out.u32(0);
    out.u32(0);
    out.u32(0);
    out.u32(0);
    out.i32(0);
    out.i32(0);
    out.u32(0);
    out.f32(0.f);
    out.f32(0.f);
    out.f32(0.f);
    out.i32(0);
    out.u32(0);
    out.u32(0);
    out.f32(1e-5f);
    out.u32(1);
    out.u32(0);
  } else if (ext) {
    out.i32(config.head_dim);
    out.i32(config.kv_heads);
    out.u32(config.qk_norm ? 1u : 0u);
    out.f32(config.rope_theta);
    out.f32(config.rms_eps);
  }
  out.pad8();
  out.u32(static_cast<uint32_t>(slots.size()));
  out.u32(0);

  std::vector<float> tied;
  for (const auto& slot : slots) {
    std::vector<float> values;
    if (slot.first == "tok_emb.weight") {
      values = bundle.take("model.embed_tokens.weight",
                           {static_cast<int64_t>(config.vocab), static_cast<int64_t>(config.d_model)});
      if (!bundle.contains("lm_head.weight")) {
        if (!config.tie) throw std::runtime_error("tensor");
        tied = values;
      }
    } else if (slot.first == "lm_head.weight") {
      if (bundle.contains("lm_head.weight")) {
        values = bundle.take("lm_head.weight",
                             {static_cast<int64_t>(config.vocab), static_cast<int64_t>(config.d_model)});
      } else {
        values = tied;
        tied.clear();
      }
    } else if (slot.first == "final_ln.weight") {
      values = bundle.take("model.norm.weight", {static_cast<int64_t>(config.d_model)});
    } else {
      const size_t dot = slot.first.find('.', 7);
      if (dot == std::string::npos) throw std::runtime_error("tensor");
      const int layer = std::stoi(slot.first.substr(7, dot - 7));
      const std::string rest = slot.first.substr(dot + 1);
      const std::string base = "model.layers." + std::to_string(layer) + ".";
      auto take2 = [&](const std::string& name, std::initializer_list<int64_t> shape) {
        return bundle.take(base + name, std::vector<int64_t>(shape));
      };
      if (rest == "ln1.weight") {
        values = take2("input_layernorm.weight", {config.d_model});
      } else if (rest == "ln2.weight") {
        values = take2("post_attention_layernorm.weight", {config.d_model});
      } else if (rest == "attn.q.weight") {
        values = interleave_heads(take2("self_attn.q_proj.weight", {q_dim, config.d_model}), config.heads,
                                  config.resolved_head, config.d_model);
      } else if (rest == "attn.k.weight") {
        values = interleave_heads(take2("self_attn.k_proj.weight", {kv_dim, config.d_model}), config.resolved_kv,
                                  config.resolved_head, config.d_model);
      } else if (rest == "attn.v.weight") {
        values = take2("self_attn.v_proj.weight", {kv_dim, config.d_model});
      } else if (rest == "attn.q.bias") {
        values = interleave_heads(take2("self_attn.q_proj.bias", {q_dim}), config.heads, config.resolved_head, 1);
      } else if (rest == "attn.k.bias") {
        values = interleave_heads(take2("self_attn.k_proj.bias", {kv_dim}), config.resolved_kv, config.resolved_head, 1);
      } else if (rest == "attn.v.bias") {
        values = take2("self_attn.v_proj.bias", {kv_dim});
      } else if (rest == "attn.out.weight") {
        values = take2("self_attn.o_proj.weight", {config.d_model, q_dim});
      } else if (rest == "attn.q_norm.weight") {
        values = interleave_heads(take2("self_attn.q_norm.weight", {config.resolved_head}),
                                  1, config.resolved_head, 1);
      } else if (rest == "attn.k_norm.weight") {
        values = interleave_heads(take2("self_attn.k_norm.weight", {config.resolved_head}),
                                  1, config.resolved_head, 1);
      } else if (rest == "fc1.weight") {
        values = take2("mlp.gate_proj.weight", {config.d_ff, config.d_model});
        std::vector<float> up = take2("mlp.up_proj.weight", {config.d_ff, config.d_model});
        values.insert(values.end(), up.begin(), up.end());
      } else if (rest == "fc2.weight") {
        values = take2("mlp.down_proj.weight", {config.d_model, config.d_ff});
      } else {
        throw std::runtime_error("tensor");
      }
    }
    if (static_cast<int64_t>(values.size()) != [&] {
          int64_t n = 1;
          for (int dim : slot.second) n *= dim;
          return n;
        }()) {
      throw std::runtime_error("tensor");
    }
    out.tensor(slot.first, slot.second, values);
  }
  bundle.finish();
  out.u32(0);
  out.u32(0);
  out.commit();

  for (const char* name : {"tokenizer.json", "tokenizer_config.json", "tokenizer.model", "generation_config.json",
                           "special_tokens_map.json", "vocab.txt", "chat_template.jinja"}) {
    copy_beside(model_dir / name, out_dir / name);
  }
  std::printf("hf: wrote %s (version %u)\n", (out_dir / "model.bin").string().c_str(), version);
}

struct Loaded {
  uint32_t version = 0;
  int vocab = 0;
  int d_model = 0;
  int heads = 0;
  int layers = 0;
  int d_ff = 0;
  int max_seq = 0;
  int head_dim = 0;
  int kv_heads = 0;
  bool qk_norm = false;
  float rope_theta = 10000.f;
  float rms_eps = 1e-5f;
  bool qkv_bias = false;
  bool attn_out_bias = false;
  bool mlp_bias = false;
  bool lm_head_bias = false;
  int sliding_window = 0;
  std::map<std::string, std::vector<float>> tensors;
};

class MemReader {
 public:
  explicit MemReader(std::vector<uint8_t> bytes) : bytes_(std::move(bytes)) {}
  uint32_t u32() {
    if (pos_ + 4 > bytes_.size()) throw std::runtime_error("read");
    uint32_t value = static_cast<uint32_t>(bytes_[pos_]) | (static_cast<uint32_t>(bytes_[pos_ + 1]) << 8) |
                     (static_cast<uint32_t>(bytes_[pos_ + 2]) << 16) | (static_cast<uint32_t>(bytes_[pos_ + 3]) << 24);
    pos_ += 4;
    return value;
  }
  uint64_t u64() {
    const uint64_t low = u32();
    return low | (static_cast<uint64_t>(u32()) << 32);
  }
  int i32() { return static_cast<int>(u32()); }
  float f32() {
    const uint32_t bits = u32();
    float value = 0.f;
    std::memcpy(&value, &bits, sizeof(value));
    return value;
  }
  void pad8() {
    while (pos_ % 8 != 0) {
      if (pos_ >= bytes_.size()) throw std::runtime_error("read");
      ++pos_;
    }
  }
  std::string str() {
    const uint32_t len = u32();
    if (len > 256 || pos_ + len > bytes_.size()) throw std::runtime_error("read");
    std::string value(reinterpret_cast<const char*>(bytes_.data() + pos_), len);
    pos_ += len;
    pad8();
    return value;
  }

 private:
  std::vector<uint8_t> bytes_;
  size_t pos_ = 0;
};

Loaded read_written(const std::filesystem::path& path) {
  const std::string text = read_text(path);
  MemReader in(std::vector<uint8_t>(text.begin(), text.end()));
  if (in.u32() != kCheckpointMagic) throw std::runtime_error("magic");
  Loaded loaded;
  loaded.version = in.u32();
  if (in.u32() != 6 || in.u32() != 0 || in.u64() != 0 || in.u32() != 0 || in.u32() != 0) {
    throw std::runtime_error("header");
  }
  loaded.vocab = in.i32();
  loaded.d_model = in.i32();
  loaded.heads = in.i32();
  loaded.layers = in.i32();
  loaded.d_ff = in.i32();
  loaded.max_seq = in.i32();
  in.f32();
  if (in.u32() != 0 || in.u32() != 0 || in.u32() != 2 || in.u32() != 2) throw std::runtime_error("header");
  if (loaded.version == 3 || loaded.version == 7) {
    loaded.head_dim = in.i32();
    loaded.kv_heads = in.i32();
    loaded.qk_norm = in.u32() != 0;
    loaded.rope_theta = in.f32();
    loaded.rms_eps = in.f32();
    if (loaded.version == 7) {
      if (in.u32() != 1) throw std::runtime_error("header");
      in.i32();
      loaded.qkv_bias = in.u32() != 0;
      loaded.attn_out_bias = in.u32() != 0;
      loaded.mlp_bias = in.u32() != 0;
      loaded.lm_head_bias = in.u32() != 0;
      in.u32();
      in.i32();
      loaded.sliding_window = in.i32();
      in.u32();
      in.f32();
      in.f32();
      in.f32();
      in.i32();
      in.u32();
      in.u32();
      in.f32();
      in.u32();
      in.u32();
    }
  } else if (loaded.version != 1) {
    throw std::runtime_error("version");
  }
  in.pad8();
  const uint32_t count = in.u32();
  if (in.u32() != 0) throw std::runtime_error("header");
  for (uint32_t i = 0; i < count; ++i) {
    const std::string name = in.str();
    const uint32_t rank = in.u32();
    int64_t numel = 1;
    for (uint32_t d = 0; d < rank; ++d) numel *= in.i32();
    in.pad8();
    if (in.u32() != 1) throw std::runtime_error("dtype");
    const uint32_t n = in.u32();
    if (static_cast<int64_t>(n) != numel) throw std::runtime_error("tensor");
    std::vector<float> values(n);
    for (uint32_t k = 0; k < n; ++k) values[k] = in.f32();
    in.pad8();
    loaded.tensors.emplace(name, std::move(values));
  }
  return loaded;
}

void write_text(const std::filesystem::path& path, const std::string& text) {
  const int fd = ::open(path.c_str(), O_CREAT | O_TRUNC | O_WRONLY, 0644);
  if (fd < 0) throw std::runtime_error("write");
  size_t off = 0;
  while (off < text.size()) {
    const ssize_t n = ::write(fd, text.data() + off, text.size() - off);
    if (n < 0) {
      if (errno == EINTR) continue;
      ::close(fd);
      throw std::runtime_error("write");
    }
    off += static_cast<size_t>(n);
  }
  ::close(fd);
}

std::vector<uint8_t> f32_bytes(const std::vector<float>& values) {
  std::vector<uint8_t> out(values.size() * 4);
  std::memcpy(out.data(), values.data(), out.size());
  return out;
}

std::vector<uint8_t> bf16_bytes(const std::vector<float>& values) {
  std::vector<uint8_t> out(values.size() * 2);
  for (size_t i = 0; i < values.size(); ++i) {
    uint32_t bits = 0;
    std::memcpy(&bits, &values[i], 4);
    const uint16_t half = static_cast<uint16_t>(bits >> 16);
    std::memcpy(out.data() + i * 2, &half, 2);
  }
  return out;
}

std::vector<uint8_t> f16_bytes(const std::vector<float>& values) {
  std::vector<uint8_t> out(values.size() * 2);
  for (size_t i = 0; i < values.size(); ++i) {
    uint32_t bits = 0;
    std::memcpy(&bits, &values[i], 4);
    const uint16_t sign = static_cast<uint16_t>((bits >> 16) & 0x8000u);
    const int exp = static_cast<int>((bits >> 23) & 0xffu) - 127 + 15;
    const uint32_t mant = bits & 0x7fffffu;
    uint16_t half = sign;
    if (exp > 0 && exp < 31) {
      half = static_cast<uint16_t>(sign | (static_cast<uint16_t>(exp) << 10) | static_cast<uint16_t>(mant >> 13));
    }
    std::memcpy(out.data() + i * 2, &half, 2);
  }
  return out;
}

struct RawTensor {
  std::string name;
  std::string dtype;
  std::vector<int64_t> shape;
  std::vector<uint8_t> bytes;
};

void write_safetensors(const std::filesystem::path& path, const std::vector<RawTensor>& tensors) {
  std::string header = "{";
  std::vector<uint8_t> data;
  for (size_t t = 0; t < tensors.size(); ++t) {
    while (data.size() % 8 != 0) data.push_back(0);
    const uint64_t begin = data.size();
    data.insert(data.end(), tensors[t].bytes.begin(), tensors[t].bytes.end());
    const uint64_t end = data.size();
    if (t) header += ',';
    header += '"' + tensors[t].name + "\":{\"dtype\":\"" + tensors[t].dtype + "\",\"shape\":[";
    for (size_t d = 0; d < tensors[t].shape.size(); ++d) {
      if (d) header += ',';
      header += std::to_string(tensors[t].shape[d]);
    }
    header += "],\"data_offsets\":[" + std::to_string(begin) + ',' + std::to_string(end) + "]}";
  }
  header += '}';
  std::vector<uint8_t> file(8 + header.size() + data.size());
  for (int i = 0; i < 8; ++i) file[static_cast<size_t>(i)] = static_cast<uint8_t>(header.size() >> (8 * i));
  std::memcpy(file.data() + 8, header.data(), header.size());
  std::memcpy(file.data() + 8 + header.size(), data.data(), data.size());
  const int fd = ::open(path.c_str(), O_CREAT | O_TRUNC | O_WRONLY, 0644);
  if (fd < 0) throw std::runtime_error("write");
  size_t off = 0;
  while (off < file.size()) {
    const ssize_t n = ::write(fd, file.data() + off, file.size() - off);
    if (n < 0) {
      if (errno == EINTR) continue;
      ::close(fd);
      throw std::runtime_error("write");
    }
    off += static_cast<size_t>(n);
  }
  ::close(fd);
}

void expect(bool cond, const char* what) {
  if (!cond) throw std::runtime_error(what);
}

void expect_reason(const std::filesystem::path& dir, const char* reason) {
  try {
    import_snapshot(dir, dir / "out", std::nullopt);
  } catch (const std::runtime_error& error) {
    if (std::string(error.what()) == reason) return;
    throw std::runtime_error(std::string("self-test reason ") + error.what());
  }
  throw std::runtime_error(std::string("self-test missed ") + reason);
}

int self_test() {
  const std::filesystem::path root = std::filesystem::temp_directory_path() / "hf-self-test";
  std::filesystem::remove_all(root);
  std::filesystem::create_directories(root);

  const std::filesystem::path qwen = root / "qwen";
  std::filesystem::create_directories(qwen);
  write_text(qwen / "config.json",
             "{"
             "\"model_type\":\"qwen3\","
             "\"hidden_act\":\"silu\","
             "\"hidden_size\":8,"
             "\"intermediate_size\":4,"
             "\"num_hidden_layers\":1,"
             "\"num_attention_heads\":4,"
             "\"num_key_value_heads\":2,"
             "\"head_dim\":4,"
             "\"vocab_size\":6,"
             "\"max_position_embeddings\":4,"
             "\"rms_norm_eps\":1e-6,"
             "\"rope_theta\":1000000,"
             "\"attention_bias\":false,"
             "\"use_sliding_window\":false,"
             "\"sliding_window\":32,"
             "\"rope_scaling\":null,"
             "\"tie_word_embeddings\":true"
             "}");
  write_text(qwen / "tokenizer.json", "{}");
  std::vector<float> embed(6 * 8, 3.f);
  std::vector<float> q(16 * 8, 0.f);
  for (int row = 0; row < 16; ++row) q[static_cast<size_t>(row) * 8] = static_cast<float>(row);
  std::vector<float> k(8 * 8, 0.f);
  for (int row = 0; row < 8; ++row) k[static_cast<size_t>(row) * 8] = 100.f + static_cast<float>(row);
  std::vector<float> ln = {1.f, 1.5f, 1.f, 1.5f, 1.f, 1.5f, 1.f, 1.5f};
  std::vector<float> gate(4 * 8, 1.f);
  std::vector<float> up(4 * 8, 2.f);
  std::vector<RawTensor> shard_a = {
      {"model.embed_tokens.weight", "F32", {6, 8}, f32_bytes(embed)},
  };
  std::vector<RawTensor> shard_b = {
      {"model.layers.0.input_layernorm.weight", "BF16", {8}, bf16_bytes(ln)},
      {"model.layers.0.self_attn.q_proj.weight", "F32", {16, 8}, f32_bytes(q)},
      {"model.layers.0.self_attn.k_proj.weight", "F32", {8, 8}, f32_bytes(k)},
      {"model.layers.0.self_attn.v_proj.weight", "F32", {8, 8}, f32_bytes(std::vector<float>(64, 0.f))},
      {"model.layers.0.self_attn.o_proj.weight", "F32", {8, 16}, f32_bytes(std::vector<float>(128, 0.f))},
      {"model.layers.0.self_attn.q_norm.weight", "F32", {4}, f32_bytes({1.f, 2.f, 3.f, 4.f})},
      {"model.layers.0.self_attn.k_norm.weight", "F32", {4}, f32_bytes({5.f, 6.f, 7.f, 8.f})},
      {"model.layers.0.post_attention_layernorm.weight", "F32", {8}, f32_bytes(std::vector<float>(8, 0.f))},
      {"model.layers.0.mlp.gate_proj.weight", "F32", {4, 8}, f32_bytes(gate)},
      {"model.layers.0.mlp.up_proj.weight", "F32", {4, 8}, f32_bytes(up)},
      {"model.layers.0.mlp.down_proj.weight", "F32", {8, 4}, f32_bytes(std::vector<float>(32, 0.f))},
      {"model.norm.weight", "F32", {8}, f32_bytes(std::vector<float>(8, 0.f))},
  };
  write_safetensors(qwen / "model-00001-of-00002.safetensors", shard_a);
  write_safetensors(qwen / "model-00002-of-00002.safetensors", shard_b);
  std::string index = "{\"weight_map\":{";
  bool first = true;
  auto add_index = [&](const std::vector<RawTensor>& tensors, const char* file) {
    for (const RawTensor& tensor : tensors) {
      if (!first) index += ',';
      first = false;
      index += '"' + tensor.name + "\":\"" + file + '"';
    }
  };
  add_index(shard_a, "model-00001-of-00002.safetensors");
  add_index(shard_b, "model-00002-of-00002.safetensors");
  index += "}}";
  write_text(qwen / "model.safetensors.index.json", index);

  const std::filesystem::path qwen_out = root / "qwen-out";
  import_snapshot(qwen, qwen_out, std::nullopt);
  const Loaded qwen_loaded = read_written(qwen_out / "model.bin");
  expect(qwen_loaded.version == 3, "self-test qwen version");
  expect(qwen_loaded.qk_norm, "self-test qwen qk");
  expect(qwen_loaded.head_dim == 4, "self-test qwen head");
  expect(qwen_loaded.kv_heads == 2, "self-test qwen kv");
  expect(qwen_loaded.rope_theta == 1000000.f, "self-test qwen rope");
  expect(qwen_loaded.rms_eps == 1e-6f, "self-test qwen eps");
  expect(qwen_loaded.tensors.count("lm_head.weight") == 1, "self-test qwen tied");
  expect(qwen_loaded.tensors.at("lm_head.weight") == embed, "self-test qwen tied values");
  expect(qwen_loaded.tensors.at("tok_emb.weight") == embed, "self-test qwen embed");
  const std::vector<float>& q_out = qwen_loaded.tensors.at("blocks.0.attn.q.weight");
  expect(q_out.size() == 128, "self-test qwen q size");
  expect(q_out[0] == 0.f && q_out[8] == 2.f && q_out[16] == 1.f && q_out[24] == 3.f, "self-test qwen q permute");
  expect(q_out[32] == 4.f && q_out[40] == 6.f && q_out[48] == 5.f && q_out[56] == 7.f, "self-test qwen q head1");
  const std::vector<float>& k_out = qwen_loaded.tensors.at("blocks.0.attn.k.weight");
  expect(k_out[0] == 100.f && k_out[8] == 102.f && k_out[16] == 101.f && k_out[24] == 103.f, "self-test qwen k permute");
  expect(qwen_loaded.tensors.at("blocks.0.attn.q_norm.weight") == std::vector<float>{1.f, 3.f, 2.f, 4.f},
         "self-test qwen q norm permute");
  expect(qwen_loaded.tensors.at("blocks.0.attn.k_norm.weight") == std::vector<float>{5.f, 7.f, 6.f, 8.f},
         "self-test qwen k norm permute");
  const std::vector<float>& fc1 = qwen_loaded.tensors.at("blocks.0.fc1.weight");
  expect(fc1.size() == 64, "self-test qwen fc1");
  expect(fc1.front() == 1.f && fc1[31] == 1.f && fc1[32] == 2.f && fc1.back() == 2.f, "self-test qwen pack");
  const std::vector<float>& ln_out = qwen_loaded.tensors.at("blocks.0.ln1.weight");
  expect(ln_out == ln, "self-test qwen bf16");
  expect(std::filesystem::is_regular_file(qwen_out / "tokenizer.json"), "self-test qwen tokenizer");

  const std::filesystem::path llama = root / "llama";
  std::filesystem::create_directories(llama);
  write_text(llama / "config.json",
             "{"
             "\"model_type\":\"llama\","
             "\"hidden_size\":8,"
             "\"intermediate_size\":4,"
             "\"num_hidden_layers\":1,"
             "\"num_attention_heads\":2,"
             "\"num_key_value_heads\":2,"
             "\"vocab_size\":6,"
             "\"max_position_embeddings\":4,"
             "\"tie_word_embeddings\":false"
             "}");
  write_text(llama / "tokenizer.model", "dummy");
  std::vector<float> lq(8 * 8, 0.f);
  for (int row = 0; row < 8; ++row) lq[static_cast<size_t>(row) * 8] = static_cast<float>(row);
  std::vector<float> lm(6 * 8, 4.f);
  write_safetensors(llama / "model.safetensors",
                    {{"model.embed_tokens.weight", "F32", {6, 8}, f32_bytes(std::vector<float>(48, 1.f))},
                     {"model.layers.0.input_layernorm.weight", "F32", {8}, f32_bytes(std::vector<float>(8, 1.f))},
                     {"model.layers.0.self_attn.q_proj.weight", "F32", {8, 8}, f32_bytes(lq)},
                     {"model.layers.0.self_attn.k_proj.weight", "F32", {8, 8}, f32_bytes(std::vector<float>(64, 0.f))},
                     {"model.layers.0.self_attn.v_proj.weight", "F32", {8, 8}, f32_bytes(std::vector<float>(64, 0.f))},
                     {"model.layers.0.self_attn.o_proj.weight", "F32", {8, 8}, f32_bytes(std::vector<float>(64, 0.f))},
                     {"model.layers.0.post_attention_layernorm.weight", "F32", {8}, f32_bytes(std::vector<float>(8, 1.f))},
                     {"model.layers.0.mlp.gate_proj.weight", "F32", {4, 8}, f32_bytes(std::vector<float>(32, 0.f))},
                     {"model.layers.0.mlp.up_proj.weight", "F32", {4, 8}, f32_bytes(std::vector<float>(32, 0.f))},
                     {"model.layers.0.mlp.down_proj.weight", "F32", {8, 4}, f32_bytes(std::vector<float>(32, 0.f))},
                     {"model.norm.weight", "F16", {8}, [] {
                        std::vector<uint8_t> bytes(16);
                        for (int i = 0; i < 8; ++i) {
                          bytes[static_cast<size_t>(i) * 2] = 0x00;
                          bytes[static_cast<size_t>(i) * 2 + 1] = 0x3c;
                        }
                        return bytes;
                      }()},
                     {"lm_head.weight", "F32", {6, 8}, f32_bytes(lm)}});
  const std::filesystem::path llama_out = root / "llama-out";
  import_snapshot(llama, llama_out, 9);
  const Loaded llama_loaded = read_written(llama_out / "model.bin");
  expect(llama_loaded.version == 1, "self-test llama version");
  expect(llama_loaded.max_seq == 9, "self-test llama context");
  expect(!llama_loaded.qk_norm && llama_loaded.head_dim == 0 && llama_loaded.kv_heads == 0, "self-test llama classic");
  const std::vector<float>& llama_q = llama_loaded.tensors.at("blocks.0.attn.q.weight");
  expect(llama_q[0] == 0.f && llama_q[8] == 2.f && llama_q[16] == 1.f && llama_q[24] == 3.f, "self-test llama q");
  expect(llama_loaded.tensors.at("lm_head.weight") == lm, "self-test llama head");
  expect(llama_loaded.tensors.at("final_ln.weight") == std::vector<float>(8, 1.f), "self-test llama f16");
  expect(std::filesystem::is_regular_file(llama_out / "tokenizer.model"), "self-test llama tokenizer");

  // Llama 3 snapshots ship tokenizer.json without tokenizer.model.
  std::filesystem::remove(llama / "tokenizer.model");
  write_text(llama / "tokenizer.json", "{}");
  const std::filesystem::path llama3_out = root / "llama3-out";
  import_snapshot(llama, llama3_out, std::nullopt);
  expect(std::filesystem::is_regular_file(llama3_out / "tokenizer.json"), "self-test llama3 tokenizer");
  expect(!std::filesystem::exists(llama3_out / "tokenizer.model"), "self-test llama3 no spm");

  const std::filesystem::path qwen2 = root / "qwen2";
  std::filesystem::create_directories(qwen2);
  write_text(qwen2 / "config.json",
             "{"
             "\"model_type\":\"qwen2\","
             "\"hidden_act\":\"silu\","
             "\"hidden_size\":8,"
             "\"intermediate_size\":4,"
             "\"num_hidden_layers\":1,"
             "\"num_attention_heads\":2,"
             "\"num_key_value_heads\":2,"
             "\"vocab_size\":6,"
             "\"max_position_embeddings\":4,"
             "\"rms_norm_eps\":1e-6,"
             "\"rope_theta\":1000000,"
             "\"use_sliding_window\":false,"
             "\"sliding_window\":32,"
             "\"tie_word_embeddings\":false"
             "}");
  write_text(qwen2 / "tokenizer.json", "{}");
  std::vector<float> q_bias(8);
  std::vector<float> k_bias(8);
  std::vector<float> v_bias(8);
  for (int i = 0; i < 8; ++i) {
    q_bias[static_cast<size_t>(i)] = static_cast<float>(i);
    k_bias[static_cast<size_t>(i)] = 100.f + static_cast<float>(i);
    v_bias[static_cast<size_t>(i)] = 10.f + static_cast<float>(i);
  }
  write_safetensors(qwen2 / "model.safetensors",
                    {{"model.embed_tokens.weight", "F32", {6, 8}, f32_bytes(std::vector<float>(48, 1.f))},
                     {"model.layers.0.input_layernorm.weight", "F32", {8}, f32_bytes(std::vector<float>(8, 1.f))},
                     {"model.layers.0.self_attn.q_proj.weight", "F32", {8, 8}, f32_bytes(std::vector<float>(64, 0.f))},
                     {"model.layers.0.self_attn.q_proj.bias", "F32", {8}, f32_bytes(q_bias)},
                     {"model.layers.0.self_attn.k_proj.weight", "F32", {8, 8}, f32_bytes(std::vector<float>(64, 0.f))},
                     {"model.layers.0.self_attn.k_proj.bias", "F32", {8}, f32_bytes(k_bias)},
                     {"model.layers.0.self_attn.v_proj.weight", "F32", {8, 8}, f32_bytes(std::vector<float>(64, 0.f))},
                     {"model.layers.0.self_attn.v_proj.bias", "F32", {8}, f32_bytes(v_bias)},
                     {"model.layers.0.self_attn.o_proj.weight", "F32", {8, 8}, f32_bytes(std::vector<float>(64, 0.f))},
                     {"model.layers.0.post_attention_layernorm.weight", "F32", {8}, f32_bytes(std::vector<float>(8, 1.f))},
                     {"model.layers.0.mlp.gate_proj.weight", "F32", {4, 8}, f32_bytes(std::vector<float>(32, 0.f))},
                     {"model.layers.0.mlp.up_proj.weight", "F32", {4, 8}, f32_bytes(std::vector<float>(32, 0.f))},
                     {"model.layers.0.mlp.down_proj.weight", "F32", {8, 4}, f32_bytes(std::vector<float>(32, 0.f))},
                     {"model.norm.weight", "F32", {8}, f32_bytes(std::vector<float>(8, 1.f))},
                     {"lm_head.weight", "F32", {6, 8}, f32_bytes(std::vector<float>(48, 2.f))}});
  const std::filesystem::path qwen2_out = root / "qwen2-out";
  import_snapshot(qwen2, qwen2_out, std::nullopt);
  const Loaded qwen2_loaded = read_written(qwen2_out / "model.bin");
  expect(qwen2_loaded.version == 7, "self-test qwen2 version");
  expect(qwen2_loaded.qkv_bias && !qwen2_loaded.attn_out_bias && !qwen2_loaded.mlp_bias && !qwen2_loaded.lm_head_bias,
         "self-test qwen2 flags");
  expect(!qwen2_loaded.qk_norm && qwen2_loaded.head_dim == 0 && qwen2_loaded.kv_heads == 0, "self-test qwen2 shape");
  expect(qwen2_loaded.rope_theta == 1000000.f && qwen2_loaded.rms_eps == 1e-6f, "self-test qwen2 rope");
  expect(qwen2_loaded.sliding_window == 0, "self-test qwen2 window");
  expect(qwen2_loaded.tensors.at("blocks.0.attn.q.bias") == std::vector<float>({0, 2, 1, 3, 4, 6, 5, 7}),
         "self-test qwen2 q bias");
  expect(qwen2_loaded.tensors.at("blocks.0.attn.k.bias") ==
             std::vector<float>({100, 102, 101, 103, 104, 106, 105, 107}),
         "self-test qwen2 k bias");
  expect(qwen2_loaded.tensors.at("blocks.0.attn.v.bias") == v_bias, "self-test qwen2 v bias");
  expect(qwen2_loaded.tensors.count("blocks.0.attn.out.bias") == 0, "self-test qwen2 out");
  expect(qwen2_loaded.tensors.count("blocks.0.fc1.bias") == 0 && qwen2_loaded.tensors.count("blocks.0.fc2.bias") == 0 &&
             qwen2_loaded.tensors.count("lm_head.bias") == 0,
         "self-test qwen2 other bias");

  const std::filesystem::path whisper_dir = root / "whisper";
  std::filesystem::create_directories(whisper_dir);
  write_text(whisper_dir / "config.json",
             "{"
             "\"model_type\":\"whisper\",\"activation_function\":\"gelu\",\"d_model\":4,"
             "\"encoder_layers\":1,\"decoder_layers\":1,\"encoder_attention_heads\":2,"
             "\"decoder_attention_heads\":2,\"encoder_ffn_dim\":8,\"decoder_ffn_dim\":8,"
             "\"num_mel_bins\":4,\"max_source_positions\":2,\"max_target_positions\":8,"
             "\"vocab_size\":8,\"scale_embedding\":false"
             "}");
  write_text(whisper_dir / "preprocessor_config.json",
             "{\"feature_size\":4,\"sampling_rate\":16000,\"hop_length\":160,\"n_fft\":400,\"n_samples\":640}");
  write_text(whisper_dir / "tokenizer.json", "{}");
  write_text(whisper_dir / "generation_config.json", "{\"suppress_tokens\":[1],\"begin_suppress_tokens\":[0]}");
  {
    std::vector<RawTensor> wt;
    auto push_f16 = [&](std::string name, std::vector<int64_t> shape, float value) {
      int64_t n = 1;
      for (int64_t d : shape) n *= d;
      wt.push_back(RawTensor{std::move(name), "F16", std::move(shape), f16_bytes(std::vector<float>(static_cast<size_t>(n), value))});
    };
    push_f16("model.encoder.conv1.weight", {4, 4, 3}, 0.5f);
    push_f16("model.encoder.conv1.bias", {4}, 0.f);
    push_f16("model.encoder.conv2.weight", {4, 4, 3}, 0.25f);
    push_f16("model.encoder.conv2.bias", {4}, 0.f);
    push_f16("model.encoder.embed_positions.weight", {2, 4}, 0.f);
    for (const char* p : {"q_proj", "k_proj", "v_proj", "out_proj"}) {
      push_f16(std::string("model.encoder.layers.0.self_attn.") + p + ".weight", {4, 4}, 0.f);
      if (std::strcmp(p, "k_proj") != 0) {
        push_f16(std::string("model.encoder.layers.0.self_attn.") + p + ".bias", {4}, 0.f);
      }
    }
    push_f16("model.encoder.layers.0.self_attn_layer_norm.weight", {4}, 1.f);
    push_f16("model.encoder.layers.0.self_attn_layer_norm.bias", {4}, 0.f);
    push_f16("model.encoder.layers.0.fc1.weight", {8, 4}, 0.f);
    push_f16("model.encoder.layers.0.fc1.bias", {8}, 0.f);
    push_f16("model.encoder.layers.0.fc2.weight", {4, 8}, 0.f);
    push_f16("model.encoder.layers.0.fc2.bias", {4}, 0.f);
    push_f16("model.encoder.layers.0.final_layer_norm.weight", {4}, 1.f);
    push_f16("model.encoder.layers.0.final_layer_norm.bias", {4}, 0.f);
    push_f16("model.encoder.layer_norm.weight", {4}, 1.f);
    push_f16("model.encoder.layer_norm.bias", {4}, 0.f);
    push_f16("model.decoder.embed_tokens.weight", {8, 4}, 1.f);
    push_f16("model.decoder.embed_positions.weight", {8, 4}, 0.f);
    for (const char* p : {"q_proj", "k_proj", "v_proj", "out_proj"}) {
      push_f16(std::string("model.decoder.layers.0.self_attn.") + p + ".weight", {4, 4}, 0.f);
      if (std::strcmp(p, "k_proj") != 0) {
        push_f16(std::string("model.decoder.layers.0.self_attn.") + p + ".bias", {4}, 0.f);
      }
      push_f16(std::string("model.decoder.layers.0.encoder_attn.") + p + ".weight", {4, 4}, 0.f);
      if (std::strcmp(p, "k_proj") != 0) {
        push_f16(std::string("model.decoder.layers.0.encoder_attn.") + p + ".bias", {4}, 0.f);
      }
    }
    push_f16("model.decoder.layers.0.self_attn_layer_norm.weight", {4}, 1.f);
    push_f16("model.decoder.layers.0.self_attn_layer_norm.bias", {4}, 0.f);
    push_f16("model.decoder.layers.0.encoder_attn_layer_norm.weight", {4}, 1.f);
    push_f16("model.decoder.layers.0.encoder_attn_layer_norm.bias", {4}, 0.f);
    push_f16("model.decoder.layers.0.fc1.weight", {8, 4}, 0.f);
    push_f16("model.decoder.layers.0.fc1.bias", {8}, 0.f);
    push_f16("model.decoder.layers.0.fc2.weight", {4, 8}, 0.f);
    push_f16("model.decoder.layers.0.fc2.bias", {4}, 0.f);
    push_f16("model.decoder.layers.0.final_layer_norm.weight", {4}, 1.f);
    push_f16("model.decoder.layers.0.final_layer_norm.bias", {4}, 0.f);
    push_f16("model.decoder.layer_norm.weight", {4}, 1.f);
    push_f16("model.decoder.layer_norm.bias", {4}, 0.f);
    write_safetensors(whisper_dir / "model.safetensors", wt);
  }
  const std::filesystem::path whisper_out = root / "whisper-out";
  import_snapshot(whisper_dir, whisper_out, std::nullopt);
  expect(std::filesystem::is_regular_file(whisper_out / "model.bin"), "self-test whisper bin");
  expect(std::filesystem::is_regular_file(whisper_out / "config.json"), "self-test whisper config");
  expect(std::filesystem::is_regular_file(whisper_out / "tokenizer.json"), "self-test whisper tokenizer");
  expect(std::filesystem::is_regular_file(whisper_out / "generation_config.json"), "self-test whisper gen");
  {
    const std::string raw_bin = read_text(whisper_out / "model.bin");
    MemReader r(std::vector<uint8_t>(raw_bin.begin(), raw_bin.end()));
    expect(r.u32() == kWhisperMagic && r.u32() == kWhisperVersion, "self-test whisper magic");
    expect(r.i32() == 4 && r.i32() == 1 && r.i32() == 1, "self-test whisper dims");
    expect(r.i32() == 2 && r.i32() == 2 && r.i32() == 8 && r.i32() == 8, "self-test whisper heads");
    expect(r.i32() == 4 && r.i32() == 2 && r.i32() == 8 && r.i32() == 8, "self-test whisper pos");
    expect(std::fabs(r.f32() - 1e-5f) < 1e-9f, "self-test whisper eps");
    expect(r.u32() == 0u, "self-test whisper flags");
    const uint32_t count = r.u32();
    expect(count == 50u, "self-test whisper count");
  }
  {
    bool saw_ctx = false;
    try {
      import_snapshot(whisper_dir, root / "whisper-bad-ctx", 16);
    } catch (const std::exception& error) {
      saw_ctx = std::string(error.what()) == "context";
    }
    expect(saw_ctx, "self-test whisper context reject");
  }

  {
    const std::filesystem::path q4_dir = root / "qwen4";
    std::filesystem::create_directories(q4_dir);
    write_text(q4_dir / "config.json",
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
               "\"linear_num_value_heads\":2,\"linear_value_head_dim\":4,"
               "\"indexer_n_heads\":2,\"indexer_kv_heads\":1,\"indexer_head_dim\":4,"
               "\"indexer_budget\":8,\"indexer_compress_ratio\":2,"
               "\"num_experts\":4,\"num_experts_per_tok\":2,\"moe_intermediate_size\":4,"
               "\"shared_expert_intermediate_size\":4,"
               "\"ngram_size\":3,\"heads_per_ngram\":2,\"ple_conv_kernel_size\":2,"
               "\"ple_embed_dim\":8,\"ple_layer_ids\":[1],\"split_ngram_parts\":2,"
               "\"eos_token_id\":10,\"tie_word_embeddings\":false"
               "}}");
    write_text(q4_dir / "tiktoken.model", "YQ== 0\n");
    write_text(q4_dir / "tokenizer_config.json", "{\"tokenizer_class\":\"Qwen4Tokenizer\"}");
    auto i64_bytes = [](const std::vector<int64_t>& vals) {
      std::vector<uint8_t> out(vals.size() * 8);
      std::memcpy(out.data(), vals.data(), out.size());
      return out;
    };
    std::vector<RawTensor> qt;
    auto push_bf16 = [&](std::string name, std::vector<int64_t> shape, float val) {
      int64_t n = 1;
      for (int64_t d : shape) n *= d;
      qt.push_back(RawTensor{std::move(name), "BF16", std::move(shape),
                             bf16_bytes(std::vector<float>(static_cast<size_t>(n), val))});
    };
    push_bf16("model.language_model.embed_tokens.weight", {12, 8}, 0.25f);
    push_bf16("lm_head.weight", {12, 8}, 0.5f);
    push_bf16("model.language_model.hyper_connection_mixer.hc_norm.weight", {16}, 0.f);
    push_bf16("model.language_model.hyper_connection_mixer.input_mix_weight_down.weight", {4, 16}, 0.f);
    push_bf16("model.language_model.hyper_connection_mixer.input_mix_weight_up.weight", {16, 4}, 0.f);
    // Unused visual and mtp tensors must be ignored.
    push_bf16("model.visual.dummy.weight", {2, 2}, 0.f);
    push_bf16("mtp.dummy.weight", {2, 2}, 0.f);
    for (int l = 0; l < 2; ++l) {
      const std::string p = "model.language_model.layers." + std::to_string(l) + ".";
      for (const char* hc : {"attn_hyper_connection.", "mlp_hyper_connection."}) {
        push_bf16(p + hc + "hc_norm.weight", {16}, 0.f);
        push_bf16(p + hc + "input_mix_weight_down.weight", {4, 16}, 0.f);
        push_bf16(p + hc + "input_mix_weight_up.weight", {16, 4}, 0.f);
        push_bf16(p + hc + "block_inject_weight.weight", {2, 16}, 0.f);
      }
      if (l == 0) {
        const std::string pp = p + "ple.";
        push_bf16(pp + "key_proj.weight", {16, 8}, 0.f);
        push_bf16(pp + "value_proj.weight", {8, 8}, 0.f);
        push_bf16(pp + "norm_key.weight", {16}, 0.f);
        push_bf16(pp + "norm_query.weight", {16}, 0.f);
        push_bf16(pp + "norm_conv.weight", {16}, 0.f);
        push_bf16(pp + "conv1d.weight", {16, 1, 2}, 0.f);
        qt.push_back(RawTensor{pp + "ple_embedding.layer_multipliers", "I64", {3}, i64_bytes({3, 5, 7})});
        qt.push_back(RawTensor{pp + "ple_embedding.ngram_heads_offsets", "I64", {4}, i64_bytes({0, 5, 10, 15})});
        qt.push_back(RawTensor{pp + "ple_embedding.ngram_heads_vocab_sizes", "I64", {4}, i64_bytes({5, 5, 5, 5})});
        push_bf16(pp + "ple_embedding.ngram_embedding.shard_0.weight", {10, 2}, 0.125f);
        push_bf16(pp + "ple_embedding.ngram_embedding.shard_1.weight", {10, 2}, 0.125f);

        const std::string lp = p + "linear_attn.";
        push_bf16(lp + "in_proj_qkv.weight", {16, 8}, 0.f);
        push_bf16(lp + "in_proj_z.weight", {8, 8}, 0.f);
        push_bf16(lp + "in_proj_a.weight", {2, 8}, 0.f);
        push_bf16(lp + "in_proj_b.weight", {2, 8}, 0.f);
        push_bf16(lp + "conv1d.weight", {16, 1, 2}, 0.f);
        push_bf16(lp + "A_log", {2}, 0.f);
        push_bf16(lp + "dt_bias", {2}, 0.f);
        push_bf16(lp + "norm.weight", {4}, 1.f);
        push_bf16(lp + "out_proj.weight", {8, 8}, 0.f);
      } else {
        const std::string ap = p + "self_attn.";
        push_bf16(ap + "q_proj.weight", {16, 8}, 0.f);
        push_bf16(ap + "k_proj.weight", {4, 8}, 0.f);
        push_bf16(ap + "v_proj.weight", {4, 8}, 0.f);
        push_bf16(ap + "o_proj.weight", {8, 8}, 0.f);
        push_bf16(ap + "q_norm.weight", {4}, 0.f);
        push_bf16(ap + "k_norm.weight", {4}, 0.f);
        push_bf16(ap + "indexer.index_qk_proj.weight", {12, 8}, 0.f);
        push_bf16(ap + "indexer.q_layernorm.weight", {4}, 0.f);
        push_bf16(ap + "indexer.k_layernorm.weight", {4}, 0.f);
      }
      const std::string mp = p + "mlp.";
      push_bf16(mp + "gate.weight", {4, 8}, 0.f);
      push_bf16(mp + "experts.gate_up_proj", {4, 8, 8}, 0.f);
      push_bf16(mp + "experts.down_proj", {4, 8, 4}, 0.f);
      push_bf16(mp + "shared_expert.gate_proj.weight", {4, 8}, 0.f);
      push_bf16(mp + "shared_expert.up_proj.weight", {4, 8}, 0.f);
      push_bf16(mp + "shared_expert.down_proj.weight", {8, 4}, 0.f);
      push_bf16(mp + "shared_expert_gate.weight", {1, 8}, 0.f);
    }
    write_safetensors(q4_dir / "model.safetensors", qt);
    const std::filesystem::path q4_out = root / "qwen4-out";
    import_snapshot(q4_dir, q4_out, 24);
    expect(std::filesystem::is_regular_file(q4_out / "model.bin"), "self-test qwen4 bin");
    expect(std::filesystem::is_regular_file(q4_out / "tiktoken.model"), "self-test qwen4 tiktoken");
    expect(std::filesystem::is_regular_file(q4_out / "config.json"), "self-test qwen4 config");
    const std::string raw_q4 = read_text(q4_out / "model.bin");
    MemReader r(std::vector<uint8_t>(raw_q4.begin(), raw_q4.end()));
    expect(r.u32() == kQwen4Magic && r.u32() == kQwen4Version, "self-test qwen4 magic");
    expect(r.i32() == 12 && r.i32() == 8 && r.i32() == 2, "self-test qwen4 dims");
    expect(r.i32() == 2 && r.i32() == 1 && r.i32() == 4 && r.i32() == 24, "self-test qwen4 ctx");
  }

  const std::filesystem::path bad = root / "bad";
  std::filesystem::create_directories(bad);
  write_text(bad / "config.json", "{\"model_type\":\"mixtral\"}");
  expect_reason(bad, "architecture");
  write_text(bad / "config.json",
             "{\"model_type\":\"llama\",\"hidden_size\":8,\"intermediate_size\":4,\"num_hidden_layers\":1,"
             "\"num_attention_heads\":2,\"vocab_size\":6,\"max_position_embeddings\":4,"
             "\"rope_scaling\":{\"rope_type\":\"llama3\",\"factor\":8}}");
  expect_reason(bad, "rope");
  write_text(bad / "config.json",
             "{\"model_type\":\"llama\",\"hidden_size\":8,\"intermediate_size\":4,\"num_hidden_layers\":1,"
             "\"num_attention_heads\":2,\"vocab_size\":6,\"max_position_embeddings\":4,\"attention_bias\":true}");
  expect_reason(bad, "bias");
  write_text(bad / "config.json",
             "{\"model_type\":\"qwen3\",\"hidden_act\":\"silu\",\"hidden_size\":8,\"intermediate_size\":4,"
             "\"num_hidden_layers\":1,\"num_attention_heads\":2,\"vocab_size\":6,\"max_position_embeddings\":4,"
             "\"attention_bias\":true}");
  expect_reason(bad, "bias");
  write_text(bad / "config.json",
             "{\"model_type\":\"qwen3\",\"hidden_act\":\"silu\",\"hidden_size\":8,\"intermediate_size\":4,"
             "\"num_hidden_layers\":1,\"num_attention_heads\":2,\"vocab_size\":6,\"max_position_embeddings\":4,"
             "\"use_sliding_window\":true}");
  expect_reason(bad, "window");
  write_text(bad / "config.json",
             "{\"model_type\":\"llama\",\"hidden_size\":8,\"intermediate_size\":4,\"num_hidden_layers\":1,"
             "\"num_attention_heads\":2,\"vocab_size\":6,\"max_position_embeddings\":4}");
  expect_reason(bad, "tokenizer");
  write_text(bad / "tokenizer.model", "dummy");
  write_safetensors(bad / "model.safetensors", {{"bad", "I8", {1}, std::vector<uint8_t>{0}}});
  expect_reason(bad, "dtype");
  write_safetensors(bad / "model.safetensors",
                    {{"model.layers.0.mlp.experts.0.weight", "F32", {1, 1}, f32_bytes(std::vector<float>{0.f})}});
  expect_reason(bad, "moe");
  write_text(bad / "config.json",
             "{\"model_type\":\"qwen2\",\"hidden_act\":\"silu\",\"hidden_size\":8,\"intermediate_size\":4,"
             "\"num_hidden_layers\":1,\"num_attention_heads\":2,\"vocab_size\":6,\"max_position_embeddings\":4,"
             "\"attention_bias\":true}");
  write_text(bad / "tokenizer.json", "{}");
  write_safetensors(bad / "model.safetensors",
                    {{"model.layers.0.self_attn.o_proj.bias", "F32", {8}, f32_bytes(std::vector<float>(8, 0.f))}});
  expect_reason(bad, "bias");
  write_safetensors(bad / "model.safetensors",
                    {{"model.embed_tokens.weight", "F32", {6, 8}, f32_bytes(std::vector<float>(48, 0.f))},
                     {"model.layers.0.input_layernorm.weight", "F32", {8}, f32_bytes(std::vector<float>(8, 0.f))},
                     {"model.layers.0.self_attn.q_proj.weight", "F32", {8, 8}, f32_bytes(std::vector<float>(64, 0.f))},
                     {"model.layers.0.self_attn.k_proj.weight", "F32", {8, 8}, f32_bytes(std::vector<float>(64, 0.f))},
                     {"model.layers.0.self_attn.v_proj.weight", "F32", {8, 8}, f32_bytes(std::vector<float>(64, 0.f))},
                     {"model.layers.0.self_attn.o_proj.weight", "F32", {8, 8}, f32_bytes(std::vector<float>(64, 0.f))},
                     {"model.layers.0.post_attention_layernorm.weight", "F32", {8}, f32_bytes(std::vector<float>(8, 0.f))},
                     {"model.layers.0.mlp.gate_proj.weight", "F32", {4, 8}, f32_bytes(std::vector<float>(32, 0.f))},
                     {"model.layers.0.mlp.up_proj.weight", "F32", {4, 8}, f32_bytes(std::vector<float>(32, 0.f))},
                     {"model.layers.0.mlp.down_proj.weight", "F32", {8, 4}, f32_bytes(std::vector<float>(32, 0.f))},
                     {"model.norm.weight", "F32", {8}, f32_bytes(std::vector<float>(8, 0.f))},
                     {"lm_head.weight", "F32", {6, 8}, f32_bytes(std::vector<float>(48, 0.f))}});
  expect_reason(bad, "tensor");

  // FP8 Qwen3 test: F8_E4M3 with 2D block weight_scale_inv + F8_E5M2 unscaled.
  {
    const std::filesystem::path fp8_in = root / "qwen3-fp8";
    const std::filesystem::path fp8_out = root / "qwen3-fp8-out";
    std::filesystem::create_directories(fp8_in);
    write_text(fp8_in / "config.json",
               "{\"model_type\":\"qwen3\",\"hidden_act\":\"silu\",\"hidden_size\":8,\"intermediate_size\":4,"
               "\"num_hidden_layers\":1,\"num_attention_heads\":2,\"num_key_value_heads\":2,\"head_dim\":4,"
               "\"vocab_size\":6,\"max_position_embeddings\":4,\"tie_word_embeddings\":true,"
               "\"quantization_config\":{\"quant_method\":\"fp8\",\"fmt\":\"e4m3\",\"weight_block_size\":[2,4]}}");
    write_text(fp8_in / "tokenizer.json", "{}");
    // 0x38 = 1.0 in F8_E4M3; 0x3c = 1.0 in F8_E5M2; 0x40 = 2.0 in F8_E4M3.
    std::vector<uint8_t> q_fp8(64, 0x38);  // [8, 8] all 1.0
    std::vector<float> q_scale = {2.f, 3.f, 4.f, 5.f, 6.f, 7.f, 8.f, 9.f};  // [4, 2] blocks of [2, 4]
    std::vector<uint8_t> v_fp8(64, 0x3c);  // [8, 8] all 1.0 in E5M2
    write_safetensors(
        fp8_in / "model.safetensors",
        {{"model.embed_tokens.weight", "F32", {6, 8}, f32_bytes(std::vector<float>(48, 0.5f))},
         {"model.layers.0.input_layernorm.weight", "F32", {8}, f32_bytes(std::vector<float>(8, 1.f))},
         {"model.layers.0.self_attn.q_proj.weight", "F8_E4M3", {8, 8}, q_fp8},
         {"model.layers.0.self_attn.q_proj.weight_scale_inv", "F32", {4, 2}, f32_bytes(q_scale)},
         {"model.layers.0.self_attn.k_proj.weight", "F8_E4M3", {8, 8}, std::vector<uint8_t>(64, 0x40)},
         {"model.layers.0.self_attn.v_proj.weight", "F8_E5M2", {8, 8}, v_fp8},
         {"model.layers.0.self_attn.o_proj.weight", "F32", {8, 8}, f32_bytes(std::vector<float>(64, 0.f))},
         {"model.layers.0.self_attn.q_norm.weight", "F32", {4}, f32_bytes(std::vector<float>(4, 1.f))},
         {"model.layers.0.self_attn.k_norm.weight", "F32", {4}, f32_bytes(std::vector<float>(4, 1.f))},
         {"model.layers.0.post_attention_layernorm.weight", "F32", {8}, f32_bytes(std::vector<float>(8, 1.f))},
         {"model.layers.0.mlp.gate_proj.weight", "F32", {4, 8}, f32_bytes(std::vector<float>(32, 0.f))},
         {"model.layers.0.mlp.up_proj.weight", "F32", {4, 8}, f32_bytes(std::vector<float>(32, 0.f))},
         {"model.layers.0.mlp.down_proj.weight", "F32", {8, 4}, f32_bytes(std::vector<float>(32, 0.f))},
         {"model.norm.weight", "F32", {8}, f32_bytes(std::vector<float>(8, 1.f))}});
    import_snapshot(fp8_in, fp8_out, std::nullopt);
    expect(std::filesystem::is_regular_file(fp8_out / "model.bin"), "self-test fp8 output");
  }

  std::filesystem::remove_all(root);
  std::printf("self-test ok\n");
  return 0;
}

void usage() {
  std::fputs(
      "usage: hf import MODEL_DIR OUT_DIR [--context N]\n"
      "       hf self-test\n"
      "\n"
      "import reads config.json and model.safetensors (or a sharded index)\n"
      "and writes model.bin. model_type qwen4_moe, qwen4_moe_text, qwen4_exp,\n"
      "qwen4, qwen3, qwen2, llama (with no rope_scaling and no sliding window),\n"
      "whisper, and qwen3_tts are accepted.\n"
      "qwen4 writes a Q4M1 model.bin preserving BF16/F32/FP8/I64 tensors (hyper-\n"
      "connections, PLE n-gram tables, Gated DeltaNet, Qwen Sparse Attention,\n"
      "and sparse MoE) and copies tiktoken.model / tokenizer files for chat and\n"
      "pipe text; vision and MTP tensors are skipped.\n"
      "qwen3 and llama reject attention bias. qwen2 with QKV bias writes version 7\n"
      "and the three Q, K, and V biases. Q and K, weights and biases, are\n"
      "interleaved per head so adjacent-pair RoPE matches rotate-half weights.\n"
      "V bias is copied straight. SwiGLU gate and up are packed into fc1.\n"
      "F16, BF16, and FP8 (F8_E4M3 / F8_E5M2 with optional *_scale_inv / *_scale)\n"
      "widen to float32 for dense checkpoints. A tied token table is\n"
      "copied onto lm_head. The checkpoint records tie_embeddings as false.\n"
      "whisper writes a WSP1 float32 model.bin and copies config, preprocessor,\n"
      "generation, and tokenizer files for whisper and pipe stt. qwen3_tts writes\n"
      "a Q3T1 model.bin (talker, code predictor, and 12 Hz decoder) and\n"
      "tokenizer.json for speech and pipe tts.\n"
      "\n"
      "qwen4 requires tiktoken.model, tokenizer.json, or tokenizer-compat/tokenizer.json.\n"
      "qwen3, qwen2, and whisper require tokenizer.json. llama requires\n"
      "tokenizer.json or tokenizer.model. Those files are copied. chat loads\n"
      "tiktoken.model or tokenizer.json when tokenizer.bpe is not in the output\n"
      "directory.\n"
      "--context N sets max_seq_len for decoder models. The default is\n"
      "max_position_embeddings.\n"
      "\n"
      "Llama 3 rope scaling, Mistral, GPT-2, BERT, non-Qwen4 MoE, and any other\n"
      "dtype are rejected. A qwen2 file stores only the QKV biases.\n",
      stderr);
}

int parse_context(const std::string& text) {
  if (text.empty() || text.size() > 9) throw std::runtime_error("context");
  int value = 0;
  for (char c : text) {
    if (c < '0' || c > '9') throw std::runtime_error("context");
    value = value * 10 + (c - '0');
  }
  if (value < 1) throw std::runtime_error("context");
  return value;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc < 2) {
      usage();
      return 2;
    }
    const std::string cmd = argv[1];
    if (cmd == "self-test") {
      if (argc != 2) {
        usage();
        return 2;
      }
      return self_test();
    }
    if (cmd == "import") {
      if (argc != 4 && argc != 6) {
        usage();
        return 2;
      }
      std::optional<int> context;
      if (argc == 6) {
        if (std::string(argv[4]) != "--context") {
          usage();
          return 2;
        }
        context = parse_context(argv[5]);
      }
      import_snapshot(argv[2], argv[3], context);
      return 0;
    }
    usage();
    return 2;
  } catch (const std::exception& error) {
    std::fprintf(stderr, "hf: %s\n", error.what());
    return 1;
  }
}
