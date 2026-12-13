#include "llm/qwen3_tts.hpp"

#include "llm/generate.hpp"
#include "llm/hf_tokenizer.hpp"

#include "nn/context.hpp"
#include "nn/dtype.hpp"
#include "nn/layers/gelu.hpp"
#include "nn/layers/layer_norm.hpp"
#include "nn/layers/linear.hpp"
#include "nn/layers/multi_head_attention.hpp"
#include "nn/layers/rms_norm.hpp"
#include "nn/layers/swiglu.hpp"
#include "nn/tensor.hpp"
#ifdef LLM_NN_CUDA_CPU
#include "nn/place.hpp"
#endif

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <map>
#include <optional>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace llm {
namespace qwen3_tts {
namespace {

constexpr uint32_t kQwen3TtsMagic = 0x31543351u;  // "Q3T1"
constexpr uint32_t kQwen3TtsVersion = 1u;
constexpr uint64_t kResidentTalkerBudgetBytes = 4400ull << 20;  // ~4.4 GB VRAM for resident Talker blocks

[[noreturn]] void fail(const char* reason) { throw std::runtime_error(reason); }

// Minimal strict JSON parser for config.json and speech_tokenizer/config.json.
struct Json {
  enum class Type { Null, Bool, Number, String, Array, Object };
  Type type = Type::Null;
  bool b = false;
  std::string text;
  std::vector<Json> arr;
  std::vector<std::pair<std::string, Json>> obj;
};

class Parser {
 public:
  explicit Parser(std::string_view in) : in_(in) {}
  Json parse() {
    skip();
    Json v = read(0);
    skip();
    if (i_ != in_.size()) fail("json");
    return v;
  }

 private:
  std::string_view in_;
  size_t i_ = 0;

  void skip() {
    while (i_ < in_.size()) {
      const char c = in_[i_];
      if (c != ' ' && c != '\t' && c != '\n' && c != '\r') break;
      ++i_;
    }
  }
  char peek() {
    skip();
    if (i_ >= in_.size()) fail("json");
    return in_[i_];
  }
  char get() {
    const char c = peek();
    ++i_;
    return c;
  }
  Json read(int depth) {
    if (depth > 64) fail("json");
    const char c = peek();
    if (c == 'n') return word("null", Json::Type::Null);
    if (c == 't') {
      Json v = word("true", Json::Type::Bool);
      v.b = true;
      return v;
    }
    if (c == 'f') return word("false", Json::Type::Bool);
    if (c == '"') return string();
    if (c == '[') return array(depth);
    if (c == '{') return object(depth);
    if (c == '-' || (c >= '0' && c <= '9')) return number();
    fail("json");
  }
  Json word(const char* lit, Json::Type type) {
    for (const char* p = lit; *p; ++p) {
      if (get() != *p) fail("json");
    }
    Json v;
    v.type = type;
    return v;
  }
  void append_utf8(std::string& out, uint32_t cp) {
    if (cp > 0x10FFFF || (cp >= 0xD800 && cp <= 0xDFFF)) fail("json");
    if (cp < 0x80) out.push_back(static_cast<char>(cp));
    else if (cp < 0x800) {
      out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
      out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else if (cp < 0x10000) {
      out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
      out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
      out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else {
      out.push_back(static_cast<char>(0xF0 | (cp >> 18)));
      out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
      out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
      out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    }
  }
  uint32_t u4() {
    uint32_t cp = 0;
    for (int k = 0; k < 4; ++k) {
      if (i_ >= in_.size()) fail("json");
      const char c = in_[i_++];
      cp <<= 4;
      if (c >= '0' && c <= '9') cp |= static_cast<uint32_t>(c - '0');
      else if (c >= 'a' && c <= 'f') cp |= static_cast<uint32_t>(c - 'a' + 10);
      else if (c >= 'A' && c <= 'F') cp |= static_cast<uint32_t>(c - 'A' + 10);
      else fail("json");
    }
    return cp;
  }
  Json string() {
    if (get() != '"') fail("json");
    Json v;
    v.type = Json::Type::String;
    while (i_ < in_.size()) {
      const char c = in_[i_++];
      if (c == '"') return v;
      if (c == '\\') {
        if (i_ >= in_.size()) fail("json");
        const char e = in_[i_++];
        if (e == '"' || e == '\\' || e == '/') v.text.push_back(e);
        else if (e == 'b') v.text.push_back('\b');
        else if (e == 'f') v.text.push_back('\f');
        else if (e == 'n') v.text.push_back('\n');
        else if (e == 'r') v.text.push_back('\r');
        else if (e == 't') v.text.push_back('\t');
        else if (e == 'u') {
          uint32_t cp = u4();
          if (cp >= 0xD800 && cp <= 0xDBFF) {
            if (i_ + 1 < in_.size() && in_[i_] == '\\' && in_[i_ + 1] == 'u') {
              i_ += 2;
              const uint32_t lo = u4();
              if (lo < 0xDC00 || lo > 0xDFFF) fail("json");
              cp = 0x10000 + (((cp - 0xD800) << 10) | (lo - 0xDC00));
            } else {
              fail("json");
            }
          }
          append_utf8(v.text, cp);
        } else {
          fail("json");
        }
      } else if (static_cast<unsigned char>(c) < 0x20) {
        fail("json");
      } else {
        v.text.push_back(c);
      }
    }
    fail("json");
  }
  Json number() {
    const size_t begin = i_;
    if (peek() == '-') ++i_;
    if (i_ >= in_.size() || in_[i_] < '0' || in_[i_] > '9') fail("json");
    if (in_[i_] == '0') ++i_;
    else while (i_ < in_.size() && in_[i_] >= '0' && in_[i_] <= '9') ++i_;
    if (i_ < in_.size() && in_[i_] == '.') {
      ++i_;
      if (i_ >= in_.size() || in_[i_] < '0' || in_[i_] > '9') fail("json");
      while (i_ < in_.size() && in_[i_] >= '0' && in_[i_] <= '9') ++i_;
    }
    if (i_ < in_.size() && (in_[i_] == 'e' || in_[i_] == 'E')) {
      ++i_;
      if (i_ < in_.size() && (in_[i_] == '+' || in_[i_] == '-')) ++i_;
      if (i_ >= in_.size() || in_[i_] < '0' || in_[i_] > '9') fail("json");
      while (i_ < in_.size() && in_[i_] >= '0' && in_[i_] <= '9') ++i_;
    }
    Json v;
    v.type = Json::Type::Number;
    v.text = std::string(in_.substr(begin, i_ - begin));
    return v;
  }
  Json array(int depth) {
    if (get() != '[') fail("json");
    Json v;
    v.type = Json::Type::Array;
    skip();
    if (peek() == ']') {
      ++i_;
      return v;
    }
    for (;;) {
      v.arr.push_back(read(depth + 1));
      const char c = get();
      if (c == ']') return v;
      if (c != ',') fail("json");
    }
  }
  Json object(int depth) {
    if (get() != '{') fail("json");
    Json v;
    v.type = Json::Type::Object;
    skip();
    if (peek() == '}') {
      ++i_;
      return v;
    }
    for (;;) {
      Json key = read(depth + 1);
      if (key.type != Json::Type::String) fail("json");
      if (get() != ':') fail("json");
      v.obj.emplace_back(std::move(key.text), read(depth + 1));
      const char c = get();
      if (c == '}') return v;
      if (c != ',') fail("json");
    }
  }
};

std::string read_text(const std::filesystem::path& path) {
  std::ifstream in(path);
  if (!in) fail("model");
  std::ostringstream ss;
  ss << in.rdbuf();
  if (!in && !in.eof()) fail("model");
  return ss.str();
}

Json read_json(const std::filesystem::path& path) { return Parser(read_text(path)).parse(); }

const Json* find_key(const Json& obj, const std::string& key) {
  if (obj.type != Json::Type::Object) return nullptr;
  for (const auto& f : obj.obj) {
    if (f.first == key) return &f.second;
  }
  return nullptr;
}

const Json& need_key(const Json& obj, const char* key, const char* reason) {
  const Json* v = find_key(obj, key);
  if (!v) fail(reason);
  return *v;
}

int as_i32(const Json& v, const char* reason) {
  if (v.type != Json::Type::Number) fail(reason);
  errno = 0;
  char* end = nullptr;
  const long long n = std::strtoll(v.text.c_str(), &end, 10);
  if (end == v.text.c_str() || (end && *end != '\0') || errno != 0 ||
      n < std::numeric_limits<int>::min() || n > std::numeric_limits<int>::max()) {
    fail(reason);
  }
  return static_cast<int>(n);
}

std::string to_lower(std::string s) {
  for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  return s;
}

uint32_t read_u32(std::ifstream& in) {
  unsigned char b[4];
  in.read(reinterpret_cast<char*>(b), 4);
  if (!in) fail("model");
  return static_cast<uint32_t>(b[0]) | (static_cast<uint32_t>(b[1]) << 8) |
         (static_cast<uint32_t>(b[2]) << 16) | (static_cast<uint32_t>(b[3]) << 24);
}

int32_t read_i32(std::ifstream& in) {
  const uint32_t u = read_u32(in);
  int32_t v = 0;
  std::memcpy(&v, &u, 4);
  return v;
}

float read_f32(std::ifstream& in) {
  const uint32_t u = read_u32(in);
  float v = 0.f;
  std::memcpy(&v, &u, 4);
  return v;
}

inline float bf16_to_f32(uint16_t bits) {
  const uint32_t u = static_cast<uint32_t>(bits) << 16;
  float v = 0.f;
  std::memcpy(&v, &u, 4);
  return v;
}

int64_t shape_product(const std::vector<int>& shape) {
  if (shape.empty()) fail("tensor");
  int64_t n = 1;
  for (int d : shape) {
    if (d < 1 || n > std::numeric_limits<int64_t>::max() / d) fail("tensor");
    n *= d;
  }
  return n;
}

struct Entry {
  std::filesystem::path path;
  uint64_t offset = 0;
  uint64_t nbytes = 0;
  uint32_t dtype = 0;  // 0=F32, 2=BF16
  std::vector<int> shape;
};

std::vector<float> read_f32_tensor(const std::map<std::string, Entry>& map, const std::string& name,
                                   const std::vector<int>& shape) {
  const auto it = map.find(name);
  if (it == map.end() || it->second.shape != shape) fail("tensor");
  const Entry& e = it->second;
  const int64_t numel = shape_product(e.shape);
  std::ifstream in(e.path, std::ios::binary);
  if (!in) fail("model");
  in.seekg(static_cast<std::streamoff>(e.offset));
  std::vector<float> out(static_cast<size_t>(numel));
  if (e.dtype == 0u) {
    in.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(e.nbytes));
    if (!in) fail("model");
  } else if (e.dtype == 2u) {
    std::vector<uint16_t> raw(static_cast<size_t>(numel));
    in.read(reinterpret_cast<char*>(raw.data()), static_cast<std::streamsize>(e.nbytes));
    if (!in) fail("model");
    for (int64_t i = 0; i < numel; ++i) out[static_cast<size_t>(i)] = bf16_to_f32(raw[static_cast<size_t>(i)]);
  } else {
    fail("dtype");
  }
  return out;
}

// Compact BF16 storage for large host-side tables and streamed Talker layers.
struct Bf16Tensor {
  std::vector<uint16_t> bits;

  void load(const std::map<std::string, Entry>& map, const std::string& name, const std::vector<int>& shape) {
    const auto it = map.find(name);
    if (it == map.end() || it->second.shape != shape) fail("tensor");
    const Entry& e = it->second;
    const int64_t numel = shape_product(e.shape);
    std::ifstream in(e.path, std::ios::binary);
    if (!in) fail("model");
    in.seekg(static_cast<std::streamoff>(e.offset));
    bits.resize(static_cast<size_t>(numel));
    if (e.dtype == 2u) {
      in.read(reinterpret_cast<char*>(bits.data()), static_cast<std::streamsize>(e.nbytes));
      if (!in) fail("model");
    } else if (e.dtype == 0u) {
      std::vector<float> f32(static_cast<size_t>(numel));
      in.read(reinterpret_cast<char*>(f32.data()), static_cast<std::streamsize>(e.nbytes));
      if (!in) fail("model");
      for (int64_t i = 0; i < numel; ++i) {
        uint32_t u = 0;
        std::memcpy(&u, &f32[static_cast<size_t>(i)], 4);
        u += 0x7fffu + ((u >> 16) & 1u);
        bits[static_cast<size_t>(i)] = static_cast<uint16_t>(u >> 16);
      }
    } else {
      fail("dtype");
    }
  }

  void widen_into(std::vector<float>& dst) const {
    dst.resize(bits.size());
    for (size_t i = 0; i < bits.size(); ++i) dst[i] = bf16_to_f32(bits[i]);
  }

  std::vector<float> row(int index, int cols) const {
    const size_t off = static_cast<size_t>(index) * static_cast<size_t>(cols);
    if (off + static_cast<size_t>(cols) > bits.size()) fail("tensor");
    std::vector<float> out(static_cast<size_t>(cols));
    for (int c = 0; c < cols; ++c) out[static_cast<size_t>(c)] = bf16_to_f32(bits[off + static_cast<size_t>(c)]);
    return out;
  }
};

nn::Tensor upload(nn::Context& ctx, const std::vector<int>& shape, const std::vector<float>& data) {
  nn::Tensor t(ctx, shape, ctx.activation_dtype());
  if (t.numel() != static_cast<int64_t>(data.size())) fail("tensor");
  t.copy_from_host(data);
  ctx.synchronize();
  return t;
}

void store_param_nosync(nn::Layer& layer, const std::string& name, const std::vector<float>& data) {
  for (nn::NamedParam p : layer.parameters()) {
    if (p.name != name) continue;
    if (!p.value || p.value->numel() != static_cast<int64_t>(data.size())) fail("tensor");
    p.value->copy_from_host(data);
    return;
  }
  fail("tensor");
}

void store_param(nn::Layer& layer, const std::string& name, const std::vector<float>& data, nn::Context& ctx) {
  store_param_nosync(layer, name, data);
  ctx.synchronize();
}

void add_vec(std::vector<float>& dst, const std::vector<float>& src) {
  if (dst.size() != src.size()) fail("tensor");
  for (size_t i = 0; i < dst.size(); ++i) dst[i] += src[i];
}

void add_tensor_into(std::vector<float>& dst, const nn::Tensor& t) {
  const std::vector<float> h = t.to_host();
  add_vec(dst, h);
}

inline float silu(float x) { return x / (1.f + std::exp(-x)); }

std::vector<float> linear_cpu(const std::vector<float>& x, const std::vector<float>& w,
                              const std::vector<float>* b, int out_f, int in_f) {
  std::vector<float> y(static_cast<size_t>(out_f));
  for (int o = 0; o < out_f; ++o) {
    const float* row = w.data() + static_cast<size_t>(o) * static_cast<size_t>(in_f);
    double sum = b ? static_cast<double>((*b)[static_cast<size_t>(o)]) : 0.0;
    for (int i = 0; i < in_f; ++i) sum += static_cast<double>(row[i]) * x[static_cast<size_t>(i)];
    y[static_cast<size_t>(o)] = static_cast<float>(sum);
  }
  return y;
}

std::vector<float> linear_bf16_cpu(const std::vector<float>& x, const Bf16Tensor& w, int out_f, int in_f) {
  std::vector<float> y(static_cast<size_t>(out_f));
  for (int o = 0; o < out_f; ++o) {
    const uint16_t* row = w.bits.data() + static_cast<size_t>(o) * static_cast<size_t>(in_f);
    double sum = 0.0;
    for (int i = 0; i < in_f; ++i) sum += static_cast<double>(bf16_to_f32(row[i])) * x[static_cast<size_t>(i)];
    y[static_cast<size_t>(o)] = static_cast<float>(sum);
  }
  return y;
}

// Qwen3 transformer block (RMSNorm, QK-norm GQA with RoPE, SwiGLU MLP).
struct Qwen3BlockWeights {
  std::vector<float> ln1;
  std::vector<float> q;
  std::vector<float> k;
  std::vector<float> v;
  std::vector<float> o;
  std::vector<float> q_norm;
  std::vector<float> k_norm;
  std::vector<float> ln2;
  std::vector<float> fc1;
  std::vector<float> fc2;

  void load(const std::map<std::string, Entry>& map, const std::string& p, int d, int q_dim, int kv_dim, int hd,
            int ff) {
    ln1 = read_f32_tensor(map, p + "ln1.weight", {d});
    q = read_f32_tensor(map, p + "attn.q.weight", {q_dim, d});
    k = read_f32_tensor(map, p + "attn.k.weight", {kv_dim, d});
    v = read_f32_tensor(map, p + "attn.v.weight", {kv_dim, d});
    o = read_f32_tensor(map, p + "attn.out.weight", {d, q_dim});
    q_norm = read_f32_tensor(map, p + "attn.q_norm.weight", {hd});
    k_norm = read_f32_tensor(map, p + "attn.k_norm.weight", {hd});
    ln2 = read_f32_tensor(map, p + "ln2.weight", {d});
    fc1 = read_f32_tensor(map, p + "fc1.weight", {2 * ff, d});
    fc2 = read_f32_tensor(map, p + "fc2.weight", {d, ff});
  }
};

struct Qwen3Block {
  nn::RMSNorm ln1;
  nn::MultiHeadAttention attn;
  nn::RMSNorm ln2;
  nn::Linear fc1;
  nn::SwiGLU swiglu;
  nn::Linear fc2;

  Qwen3Block(nn::Context& ctx, int d, int heads, int kv_heads, int hd, int ff, float eps, float theta,
             std::mt19937& rng)
      : ln1(ctx, d, eps),
        attn(ctx, d, heads, /*causal=*/true, /*use_bias=*/false, /*use_rope=*/true, rng, hd, kv_heads,
             /*qk_norm=*/true, theta, eps),
        ln2(ctx, d, eps),
        fc1(ctx, d, 2 * ff, false, rng),
        swiglu(ctx),
        fc2(ctx, ff, d, false, rng) {
    ln1.set_training(false);
    attn.set_training(false);
    ln2.set_training(false);
    fc1.set_training(false);
    swiglu.set_training(false);
    fc2.set_training(false);
  }

  void load_from(const Qwen3BlockWeights& w, nn::Context& ctx) {
    store_param_nosync(ln1, "weight", w.ln1);
    store_param_nosync(attn, "q.weight", w.q);
    store_param_nosync(attn, "k.weight", w.k);
    store_param_nosync(attn, "v.weight", w.v);
    store_param_nosync(attn, "out.weight", w.o);
    store_param_nosync(attn, "q_norm.weight", w.q_norm);
    store_param_nosync(attn, "k_norm.weight", w.k_norm);
    store_param_nosync(ln2, "weight", w.ln2);
    store_param_nosync(fc1, "weight", w.fc1);
    store_param_nosync(fc2, "weight", w.fc2);
    ctx.synchronize();
  }

  void step_one(std::vector<float>& hidden, nn::MultiHeadAttention::Cache& cache, nn::Context& ctx) {
#ifdef LLM_NN_CUDA_CPU
    nn::ScopedPlace place_guard(ln1.place());
#endif
    const int d = static_cast<int>(hidden.size());
    nn::Tensor x = upload(ctx, {1, 1, d}, hidden);
    add_tensor_into(hidden, attn.forward_cached(ln1.forward(x), cache));
    x = upload(ctx, {1, 1, d}, hidden);
    add_tensor_into(hidden, fc2.forward(swiglu.forward(fc1.forward(ln2.forward(x)))));
  }
};

// --- SpeechTokenizer 12Hz Decoder weights & ops ---
struct PreTransformerLayer {
  std::vector<float> ln1;
  std::vector<float> q_w;
  std::vector<float> k_w;
  std::vector<float> v_w;
  std::vector<float> o_w;
  std::vector<float> attn_scale;
  std::vector<float> ln2;
  std::vector<float> gate_w;
  std::vector<float> up_w;
  std::vector<float> down_w;
  std::vector<float> mlp_scale;
};

struct Conv1dWeights {
  int out_c = 0;
  int in_c = 0;
  int k = 0;
  // Permuted to [out_c, k, in_c] for time-major im2col + nn::Linear.
  std::vector<float> w_perm;
  std::vector<float> b;

  void load(const std::map<std::string, Entry>& map, const std::string& p, int oc, int ic, int kernel) {
    out_c = oc;
    in_c = ic;
    k = kernel;
    const std::vector<float> raw = read_f32_tensor(map, p + ".weight", {oc, ic, kernel});
    b = read_f32_tensor(map, p + ".bias", {oc});
    w_perm.resize(raw.size());
    for (int o = 0; o < oc; ++o) {
      for (int j = 0; j < kernel; ++j) {
        for (int i = 0; i < ic; ++i) {
          w_perm[(static_cast<size_t>(o) * kernel + j) * ic + i] = raw[(static_cast<size_t>(o) * ic + i) * kernel + j];
        }
      }
    }
  }
};

struct TransConv1dWeights {
  int in_c = 0;
  int out_c = 0;
  int k = 0;
  int stride = 0;
  // PyTorch ConvTranspose1d weight is [in_c, out_c, k].
  // Permuted to [k * out_c, in_c] so nn::Linear(in_c, k * out_c) outputs [T, k, out_c].
  std::vector<float> w_perm;
  std::vector<float> b;

  void load(const std::map<std::string, Entry>& map, const std::string& p, int ic, int oc, int kernel, int s) {
    in_c = ic;
    out_c = oc;
    k = kernel;
    stride = s;
    const std::vector<float> raw = read_f32_tensor(map, p + ".weight", {ic, oc, kernel});
    b = read_f32_tensor(map, p + ".bias", {oc});
    w_perm.resize(raw.size());
    for (int j = 0; j < kernel; ++j) {
      for (int o = 0; o < oc; ++o) {
        for (int i = 0; i < ic; ++i) {
          w_perm[(static_cast<size_t>(j) * oc + o) * ic + i] = raw[(static_cast<size_t>(i) * oc + o) * kernel + j];
        }
      }
    }
  }
};

struct SnakeBetaWeights {
  std::vector<float> exp_alpha;
  std::vector<float> inv_exp_beta;

  void load(const std::map<std::string, Entry>& map, const std::string& p, int c) {
    const std::vector<float> a = read_f32_tensor(map, p + ".alpha", {c});
    const std::vector<float> b = read_f32_tensor(map, p + ".beta", {c});
    exp_alpha.resize(static_cast<size_t>(c));
    inv_exp_beta.resize(static_cast<size_t>(c));
    for (int i = 0; i < c; ++i) {
      exp_alpha[static_cast<size_t>(i)] = std::exp(a[static_cast<size_t>(i)]);
      inv_exp_beta[static_cast<size_t>(i)] = 1.f / (std::exp(b[static_cast<size_t>(i)]) + 1e-9f);
    }
  }
};

struct UpsampleStage {
  TransConv1dWeights trans_conv;
  // ConvNeXtBlock: depthwise causal conv1d [C, 1, 7], LN, pwconv1, GELU, pwconv2, gamma
  std::vector<float> dw_w;
  std::vector<float> dw_b;
  std::vector<float> ln_w;
  std::vector<float> ln_b;
  std::vector<float> pw1_w;
  std::vector<float> pw1_b;
  std::vector<float> pw2_w;
  std::vector<float> pw2_b;
  std::vector<float> gamma;
};

struct ResidualUnit {
  int dilation = 1;
  SnakeBetaWeights act1;
  Conv1dWeights conv1;
  SnakeBetaWeights act2;
  Conv1dWeights conv2;
};

struct DecoderStage {
  SnakeBetaWeights act;
  TransConv1dWeights trans_conv;
  ResidualUnit units[3];
};

// GPU-accelerated chunked linear matmul: [T, in_f] -> [T, out_f] (time-major).
std::vector<float> linear_gpu_batched(nn::Context& ctx, const float* x, int T, int in_f, int out_f,
                                      const std::vector<float>& w, const std::vector<float>* b) {
  std::mt19937 rng(1);
  nn::Linear lin(ctx, in_f, out_f, b != nullptr, rng);
  store_param_nosync(lin, "weight", w);
  if (b) store_param_nosync(lin, "bias", *b);
  ctx.synchronize();
  lin.set_training(false);

  std::vector<float> out(static_cast<size_t>(T) * static_cast<size_t>(out_f));
  // Cap chunk size so activations stay small in VRAM.
  const int max_feat = std::max(in_f, out_f);
  const int chunk_t = std::max(64, std::min(T, (16 * 1024 * 1024) / std::max(1, max_feat)));
  for (int t0 = 0; t0 < T; t0 += chunk_t) {
    const int n = std::min(chunk_t, T - t0);
    std::vector<float> slice(x + static_cast<size_t>(t0) * static_cast<size_t>(in_f),
                             x + static_cast<size_t>(t0 + n) * static_cast<size_t>(in_f));
    const std::vector<float> y = lin.forward(upload(ctx, {1, n, in_f}, slice)).to_host();
    std::memcpy(out.data() + static_cast<size_t>(t0) * static_cast<size_t>(out_f), y.data(),
                y.size() * sizeof(float));
  }
  return out;
}

// GPU-accelerated causal Conv1d (stride=1, left_pad=(k-1)*dilation): [T, in_c] -> [T, out_c].
std::vector<float> causal_conv1d_gpu(nn::Context& ctx, const std::vector<float>& x, int T, const Conv1dWeights& cw,
                                     int dilation) {
  if (cw.k == 1) {
    return linear_gpu_batched(ctx, x.data(), T, cw.in_c, cw.out_c, cw.w_perm, &cw.b);
  }
  const int col_w = cw.k * cw.in_c;
  std::mt19937 rng(1);
  nn::Linear lin(ctx, col_w, cw.out_c, true, rng);
  store_param_nosync(lin, "weight", cw.w_perm);
  store_param_nosync(lin, "bias", cw.b);
  ctx.synchronize();
  lin.set_training(false);

  std::vector<float> out(static_cast<size_t>(T) * static_cast<size_t>(cw.out_c));
  const int max_feat = std::max(col_w, cw.out_c);
  const int chunk_t = std::max(64, std::min(T, (12 * 1024 * 1024) / std::max(1, max_feat)));
  std::vector<float> cols;
  for (int t0 = 0; t0 < T; t0 += chunk_t) {
    const int n = std::min(chunk_t, T - t0);
    cols.assign(static_cast<size_t>(n) * static_cast<size_t>(col_w), 0.f);
    for (int i = 0; i < n; ++i) {
      const int t = t0 + i;
      float* dst = cols.data() + static_cast<size_t>(i) * static_cast<size_t>(col_w);
      for (int m = 0; m < cw.k; ++m) {
        const int src_t = t - (cw.k - 1 - m) * dilation;
        if (src_t < 0 || src_t >= T) continue;
        std::memcpy(dst + static_cast<size_t>(m) * static_cast<size_t>(cw.in_c),
                    x.data() + static_cast<size_t>(src_t) * static_cast<size_t>(cw.in_c),
                    static_cast<size_t>(cw.in_c) * sizeof(float));
      }
    }
    const std::vector<float> y = lin.forward(upload(ctx, {1, n, col_w}, cols)).to_host();
    std::memcpy(out.data() + static_cast<size_t>(t0) * static_cast<size_t>(cw.out_c), y.data(),
                y.size() * sizeof(float));
  }
  return out;
}

// GPU-accelerated causal ConvTranspose1d (trims right_pad = k - stride): [T, in_c] -> [T * stride, out_c].
std::vector<float> causal_trans_conv1d_gpu(nn::Context& ctx, const std::vector<float>& x, int T,
                                           const TransConv1dWeights& tw) {
  const int out_t = T * tw.stride;
  const int proj_w = tw.k * tw.out_c;
  std::mt19937 rng(1);
  nn::Linear lin(ctx, tw.in_c, proj_w, false, rng);
  store_param(lin, "weight", tw.w_perm, ctx);
  lin.set_training(false);

  std::vector<float> out(static_cast<size_t>(out_t) * static_cast<size_t>(tw.out_c), 0.f);
  const int max_feat = std::max(tw.in_c, proj_w);
  const int chunk_t = std::max(64, std::min(T, (12 * 1024 * 1024) / std::max(1, max_feat)));
  for (int t0 = 0; t0 < T; t0 += chunk_t) {
    const int n = std::min(chunk_t, T - t0);
    std::vector<float> slice(x.data() + static_cast<size_t>(t0) * static_cast<size_t>(tw.in_c),
                             x.data() + static_cast<size_t>(t0 + n) * static_cast<size_t>(tw.in_c));
    const std::vector<float> blocks = lin.forward(upload(ctx, {1, n, tw.in_c}, slice)).to_host();
    for (int i = 0; i < n; ++i) {
      const int tin = t0 + i;
      const float* blk = blocks.data() + static_cast<size_t>(i) * static_cast<size_t>(proj_w);
      for (int j = 0; j < tw.k; ++j) {
        const int to = tin * tw.stride + j;
        if (to >= out_t) break;
        float* dst = out.data() + static_cast<size_t>(to) * static_cast<size_t>(tw.out_c);
        const float* src = blk + static_cast<size_t>(j) * static_cast<size_t>(tw.out_c);
        for (int c = 0; c < tw.out_c; ++c) dst[c] += src[c];
      }
    }
  }
  for (int to = 0; to < out_t; ++to) {
    float* dst = out.data() + static_cast<size_t>(to) * static_cast<size_t>(tw.out_c);
    for (int c = 0; c < tw.out_c; ++c) dst[c] += tw.b[static_cast<size_t>(c)];
  }
  return out;
}

void snake_beta_inplace(std::vector<float>& x, int T, int C, const SnakeBetaWeights& sb) {
  for (int t = 0; t < T; ++t) {
    float* row = x.data() + static_cast<size_t>(t) * static_cast<size_t>(C);
    for (int c = 0; c < C; ++c) {
      const float s = std::sin(row[c] * sb.exp_alpha[static_cast<size_t>(c)]);
      row[c] += sb.inv_exp_beta[static_cast<size_t>(c)] * s * s;
    }
  }
}

void rms_norm_rows(const std::vector<float>& x, int T, int C, const std::vector<float>& w, float eps,
                   std::vector<float>& out) {
  out.resize(x.size());
  for (int t = 0; t < T; ++t) {
    const float* src = x.data() + static_cast<size_t>(t) * static_cast<size_t>(C);
    float* dst = out.data() + static_cast<size_t>(t) * static_cast<size_t>(C);
    double sum_sq = 0.0;
    for (int c = 0; c < C; ++c) sum_sq += static_cast<double>(src[c]) * src[c];
    const float inv = 1.f / std::sqrt(static_cast<float>(sum_sq / static_cast<double>(C)) + eps);
    for (int c = 0; c < C; ++c) dst[c] = src[c] * inv * w[static_cast<size_t>(c)];
  }
}

void layer_norm_rows(std::vector<float>& x, int T, int C, const std::vector<float>& w, const std::vector<float>& b,
                     float eps) {
  for (int t = 0; t < T; ++t) {
    float* row = x.data() + static_cast<size_t>(t) * static_cast<size_t>(C);
    double mean = 0.0;
    for (int c = 0; c < C; ++c) mean += row[c];
    mean /= static_cast<double>(C);
    double var = 0.0;
    for (int c = 0; c < C; ++c) {
      const double d = row[c] - mean;
      var += d * d;
    }
    const float inv = 1.f / std::sqrt(static_cast<float>(var / static_cast<double>(C)) + eps);
    for (int c = 0; c < C; ++c) {
      row[c] = static_cast<float>((row[c] - mean) * inv) * w[static_cast<size_t>(c)] + b[static_cast<size_t>(c)];
    }
  }
}

void gelu_erf_inplace(std::vector<float>& x) {
  constexpr float kInvSqrt2 = 0.7071067811865476f;
  for (float& v : x) v = 0.5f * v * (1.f + std::erf(v * kInvSqrt2));
}

void apply_rope_rotate_half(std::vector<float>& x, int T, int heads, int hd, float theta) {
  const int half = hd / 2;
  std::vector<double> inv_freq(static_cast<size_t>(half));
  for (int i = 0; i < half; ++i) {
    inv_freq[static_cast<size_t>(i)] =
        std::exp(-std::log(static_cast<double>(theta)) * (2.0 * i / static_cast<double>(hd)));
  }
  for (int t = 0; t < T; ++t) {
    for (int h = 0; h < heads; ++h) {
      float* vec = x.data() + (static_cast<size_t>(t) * heads + h) * hd;
      for (int i = 0; i < half; ++i) {
        const double ang = static_cast<double>(t) * inv_freq[static_cast<size_t>(i)];
        const double cs = std::cos(ang);
        const double sn = std::sin(ang);
        const double x1 = vec[i];
        const double x2 = vec[i + half];
        vec[i] = static_cast<float>(x1 * cs - x2 * sn);
        vec[i + half] = static_cast<float>(x2 * cs + x1 * sn);
      }
    }
  }
}

}  // namespace

bool is_qwen3_tts_directory(const std::filesystem::path& dir) {
  try {
    if (!std::filesystem::is_regular_file(dir / "config.json")) return false;
    const Json root = read_json(dir / "config.json");
    const Json* kind = find_key(root, "model_type");
    return kind && kind->type == Json::Type::String && kind->text == "qwen3_tts";
  } catch (const std::exception&) {
    return false;
  }
}

struct Model::Impl {
  nn::Context* ctx = nullptr;

  // High-level config / special IDs
  std::string tts_model_type;
  int tts_bos_id = 151672;
  int tts_eos_id = 151673;
  int tts_pad_id = 151671;
  int codec_bos_id = 2149;
  int codec_eos_id = 2150;
  int codec_think_id = 2154;
  int codec_nothink_id = 2155;
  int codec_pad_id = 2148;
  int codec_think_bos_id = 2156;
  int codec_think_eos_id = 2157;
  std::map<std::string, int> language_ids;
  std::map<std::string, int> speaker_ids;
  std::map<std::string, std::string> speaker_dialects;

  // Talker dims
  int t_hidden = 0;
  int t_layers = 0;
  int t_heads = 0;
  int t_kv = 0;
  int t_hd = 0;
  int t_ff = 0;
  int t_vocab = 0;
  int text_vocab = 0;
  int text_hidden = 0;
  int num_groups = 0;
  float t_eps = 1e-6f;
  float t_theta = 1000000.f;

  // CodePredictor dims
  int cp_hidden = 0;
  int cp_layers = 0;
  int cp_heads = 0;
  int cp_kv = 0;
  int cp_hd = 0;
  int cp_ff = 0;
  int cp_vocab = 0;
  float cp_eps = 1e-6f;
  float cp_theta = 1000000.f;
  bool has_mtp_proj = false;

  // SpeechTokenizer 12Hz decoder dims
  int sample_rate = 24000;
  int upsample_rate = 1920;
  int dec_latent = 1024;
  int dec_cb_dim = 512;
  int dec_cb_size = 2048;
  int dec_dim = 1536;
  int dec_hidden = 512;
  int dec_ff = 1024;
  int dec_layers = 8;
  int dec_heads = 16;
  int dec_kv = 16;
  int dec_hd = 64;
  int dec_num_q = 16;
  int dec_sem_q = 1;
  int dec_window = 72;
  float dec_eps = 1e-5f;
  float dec_theta = 10000.f;
  std::vector<int> up_rates;
  std::vector<int> up_ratios;

  // Tokenizer
  std::unique_ptr<HfTokenizer> tok;

  // Talker weights & device blocks
  Bf16Tensor text_emb;
  std::vector<float> text_proj_w1;
  std::vector<float> text_proj_b1;
  std::vector<float> text_proj_w2;
  std::vector<float> text_proj_b2;
  Bf16Tensor talker_codec_emb;
  std::vector<std::unique_ptr<Qwen3Block>> talker_resident;
  std::vector<Qwen3BlockWeights> talker_streamed;
  std::unique_ptr<Qwen3Block> talker_scratch;
  std::vector<float> talker_norm_w;
  std::unique_ptr<nn::Linear> codec_head;

  // CodePredictor weights & resident device blocks
  std::vector<float> mtp_w;
  std::vector<float> mtp_b;
  std::vector<Bf16Tensor> cp_codec_emb;
  std::vector<Bf16Tensor> cp_lm_head;
  std::vector<std::unique_ptr<Qwen3Block>> cp_blocks;
  std::vector<float> cp_norm_w;

  // SpeechTokenizer 12Hz Decoder weights (host F32, GPU-accelerated during decode)
  std::vector<float> rvq_first_proj;   // [512, 256]
  std::vector<float> rvq_first_emb;    // [2048, 256]
  std::vector<float> rvq_rest_proj;    // [512, 256]
  std::vector<std::vector<float>> rvq_rest_embs;  // 15 * [2048, 256]
  Conv1dWeights pre_conv;
  std::vector<float> pt_in_w;
  std::vector<float> pt_in_b;
  std::vector<PreTransformerLayer> pt_layers;
  std::vector<float> pt_norm_w;
  std::vector<float> pt_out_w;
  std::vector<float> pt_out_b;
  std::vector<UpsampleStage> upsample_stages;
  Conv1dWeights dec_in_conv;
  std::vector<DecoderStage> dec_stages;
  SnakeBetaWeights dec_out_act;
  Conv1dWeights dec_out_conv;

  std::vector<float> project_text_id(int32_t id) const {
    if (id < 0 || id >= text_vocab) fail("tokenizer");
    const std::vector<float> e = text_emb.row(id, text_hidden);
    std::vector<float> h = linear_cpu(e, text_proj_w1, &text_proj_b1, text_hidden, text_hidden);
    for (float& v : h) v = silu(v);
    return linear_cpu(h, text_proj_w2, &text_proj_b2, t_hidden, text_hidden);
  }

  std::vector<float> project_mtp(const std::vector<float>& x) const {
    if (!has_mtp_proj) return x;
    return linear_cpu(x, mtp_w, &mtp_b, cp_hidden, t_hidden);
  }

  std::vector<float> apply_rms_norm_cpu(const std::vector<float>& x, const std::vector<float>& w, float eps) const {
    std::vector<float> out(x.size());
    double sum_sq = 0.0;
    for (float v : x) sum_sq += static_cast<double>(v) * v;
    const float inv = 1.f / std::sqrt(static_cast<float>(sum_sq / static_cast<double>(x.size())) + eps);
    for (size_t i = 0; i < x.size(); ++i) out[i] = x[i] * inv * w[i];
    return out;
  }

  std::vector<float> decode_codes_chunk(const std::vector<std::vector<int32_t>>& codes, int start, int end) {
    const int T = end - start;
    const int rvq_dim = dec_cb_dim / 2;

    // 1. RVQ decode -> [T, dec_cb_dim]
    std::vector<float> first_q(static_cast<size_t>(T) * static_cast<size_t>(rvq_dim), 0.f);
    std::vector<float> rest_q(static_cast<size_t>(T) * static_cast<size_t>(rvq_dim), 0.f);
    for (int i = 0; i < T; ++i) {
      const auto& frame = codes[static_cast<size_t>(start + i)];
      const int c0 = std::max(0, std::min(dec_cb_size - 1, frame[0]));
      std::memcpy(first_q.data() + static_cast<size_t>(i) * rvq_dim,
                  rvq_first_emb.data() + static_cast<size_t>(c0) * rvq_dim,
                  static_cast<size_t>(rvq_dim) * sizeof(float));
      float* rdst = rest_q.data() + static_cast<size_t>(i) * rvq_dim;
      for (int g = 0; g < dec_num_q - dec_sem_q; ++g) {
        const int cg = std::max(0, std::min(dec_cb_size - 1, frame[static_cast<size_t>(1 + g)]));
        const float* src = rvq_rest_embs[static_cast<size_t>(g)].data() + static_cast<size_t>(cg) * rvq_dim;
        for (int d = 0; d < rvq_dim; ++d) rdst[d] += src[d];
      }
    }
    std::vector<float> hidden = linear_gpu_batched(*ctx, first_q.data(), T, rvq_dim, dec_cb_dim, rvq_first_proj, nullptr);
    const std::vector<float> rest_proj =
        linear_gpu_batched(*ctx, rest_q.data(), T, rvq_dim, dec_cb_dim, rvq_rest_proj, nullptr);
    add_vec(hidden, rest_proj);

    // 2. pre_conv: [T, 512] -> [T, 1024]
    hidden = causal_conv1d_gpu(*ctx, hidden, T, pre_conv, 1);

    // 3. pre_transformer: [T, 1024] -> [T, 512] -> 8 sliding-window layers -> [T, 1024]
    {
      std::vector<float> h = linear_gpu_batched(*ctx, hidden.data(), T, dec_latent, dec_hidden, pt_in_w, &pt_in_b);
      const int q_dim = dec_heads * dec_hd;
      const int kv_dim = dec_kv * dec_hd;
      const int group = dec_heads / dec_kv;
      const double scale = 1.0 / std::sqrt(static_cast<double>(dec_hd));
      std::vector<float> normed;
      std::vector<double> scores(static_cast<size_t>(T));

      for (const PreTransformerLayer& layer : pt_layers) {
        rms_norm_rows(h, T, dec_hidden, layer.ln1, dec_eps, normed);
        std::vector<float> q = linear_gpu_batched(*ctx, normed.data(), T, dec_hidden, q_dim, layer.q_w, nullptr);
        std::vector<float> k = linear_gpu_batched(*ctx, normed.data(), T, dec_hidden, kv_dim, layer.k_w, nullptr);
        const std::vector<float> v = linear_gpu_batched(*ctx, normed.data(), T, dec_hidden, kv_dim, layer.v_w, nullptr);
        apply_rope_rotate_half(q, T, dec_heads, dec_hd, dec_theta);
        apply_rope_rotate_half(k, T, dec_kv, dec_hd, dec_theta);

        std::vector<float> ctx_out(static_cast<size_t>(T) * static_cast<size_t>(q_dim), 0.f);
        for (int i = 0; i < T; ++i) {
          const int j0 = std::max(0, i - dec_window + 1);
          for (int head = 0; head < dec_heads; ++head) {
            const int kvh = head / group;
            const float* qv = q.data() + (static_cast<size_t>(i) * dec_heads + head) * dec_hd;
            double peak = -1e300;
            for (int j = j0; j <= i; ++j) {
              const float* kv = k.data() + (static_cast<size_t>(j) * dec_kv + kvh) * dec_hd;
              double dot = 0.0;
              for (int d = 0; d < dec_hd; ++d) dot += static_cast<double>(qv[d]) * kv[d];
              scores[static_cast<size_t>(j)] = dot * scale;
              if (scores[static_cast<size_t>(j)] > peak) peak = scores[static_cast<size_t>(j)];
            }
            double sum = 0.0;
            for (int j = j0; j <= i; ++j) {
              scores[static_cast<size_t>(j)] = std::exp(scores[static_cast<size_t>(j)] - peak);
              sum += scores[static_cast<size_t>(j)];
            }
            float* dst = ctx_out.data() + (static_cast<size_t>(i) * dec_heads + head) * dec_hd;
            for (int j = j0; j <= i; ++j) {
              const float w = static_cast<float>(scores[static_cast<size_t>(j)] / sum);
              const float* vv = v.data() + (static_cast<size_t>(j) * dec_kv + kvh) * dec_hd;
              for (int d = 0; d < dec_hd; ++d) dst[d] += w * vv[d];
            }
          }
        }
        const std::vector<float> attn_o =
            linear_gpu_batched(*ctx, ctx_out.data(), T, q_dim, dec_hidden, layer.o_w, nullptr);
        for (int t = 0; t < T; ++t) {
          for (int c = 0; c < dec_hidden; ++c) {
            const size_t idx = static_cast<size_t>(t) * dec_hidden + c;
            h[idx] += attn_o[idx] * layer.attn_scale[static_cast<size_t>(c)];
          }
        }

        rms_norm_rows(h, T, dec_hidden, layer.ln2, dec_eps, normed);
        std::vector<float> gate = linear_gpu_batched(*ctx, normed.data(), T, dec_hidden, dec_ff, layer.gate_w, nullptr);
        const std::vector<float> up =
            linear_gpu_batched(*ctx, normed.data(), T, dec_hidden, dec_ff, layer.up_w, nullptr);
        for (size_t idx = 0; idx < gate.size(); ++idx) gate[idx] = silu(gate[idx]) * up[idx];
        const std::vector<float> mlp_o =
            linear_gpu_batched(*ctx, gate.data(), T, dec_ff, dec_hidden, layer.down_w, nullptr);
        for (int t = 0; t < T; ++t) {
          for (int c = 0; c < dec_hidden; ++c) {
            const size_t idx = static_cast<size_t>(t) * dec_hidden + c;
            h[idx] += mlp_o[idx] * layer.mlp_scale[static_cast<size_t>(c)];
          }
        }
      }
      rms_norm_rows(h, T, dec_hidden, pt_norm_w, dec_eps, normed);
      hidden = linear_gpu_batched(*ctx, normed.data(), T, dec_hidden, dec_latent, pt_out_w, &pt_out_b);
    }

    // 4. upsample stages: TransConv1d + ConvNeXtBlock
    int cur_t = T;
    for (const UpsampleStage& st : upsample_stages) {
      hidden = causal_trans_conv1d_gpu(*ctx, hidden, cur_t, st.trans_conv);
      cur_t *= st.trans_conv.stride;
      // Depthwise causal Conv1d (k=7, groups=dec_latent)
      std::vector<float> dw(hidden.size(), 0.f);
      for (int t = 0; t < cur_t; ++t) {
        float* dst = dw.data() + static_cast<size_t>(t) * dec_latent;
        for (int c = 0; c < dec_latent; ++c) dst[c] = st.dw_b[static_cast<size_t>(c)];
        for (int m = 0; m < 7; ++m) {
          const int st_t = t - (6 - m);
          if (st_t < 0) continue;
          const float* src = hidden.data() + static_cast<size_t>(st_t) * dec_latent;
          for (int c = 0; c < dec_latent; ++c) {
            dst[c] += src[c] * st.dw_w[static_cast<size_t>(c) * 7 + m];
          }
        }
      }
      layer_norm_rows(dw, cur_t, dec_latent, st.ln_w, st.ln_b, 1e-6f);
      std::vector<float> pw = linear_gpu_batched(*ctx, dw.data(), cur_t, dec_latent, 4 * dec_latent, st.pw1_w, &st.pw1_b);
      gelu_erf_inplace(pw);
      pw = linear_gpu_batched(*ctx, pw.data(), cur_t, 4 * dec_latent, dec_latent, st.pw2_w, &st.pw2_b);
      for (int t = 0; t < cur_t; ++t) {
        for (int c = 0; c < dec_latent; ++c) {
          const size_t idx = static_cast<size_t>(t) * dec_latent + c;
          hidden[idx] += pw[idx] * st.gamma[static_cast<size_t>(c)];
        }
      }
    }

    // 5. BigVGAN causal decoder
    hidden = causal_conv1d_gpu(*ctx, hidden, cur_t, dec_in_conv, 1);
    int cur_c = dec_dim;
    for (const DecoderStage& st : dec_stages) {
      snake_beta_inplace(hidden, cur_t, cur_c, st.act);
      hidden = causal_trans_conv1d_gpu(*ctx, hidden, cur_t, st.trans_conv);
      cur_t *= st.trans_conv.stride;
      cur_c = st.trans_conv.out_c;
      for (int u = 0; u < 3; ++u) {
        const ResidualUnit& unit = st.units[u];
        std::vector<float> h = hidden;
        snake_beta_inplace(h, cur_t, cur_c, unit.act1);
        h = causal_conv1d_gpu(*ctx, h, cur_t, unit.conv1, unit.dilation);
        snake_beta_inplace(h, cur_t, cur_c, unit.act2);
        h = causal_conv1d_gpu(*ctx, h, cur_t, unit.conv2, 1);
        add_vec(hidden, h);
      }
    }
    snake_beta_inplace(hidden, cur_t, cur_c, dec_out_act);
    std::vector<float> wav = causal_conv1d_gpu(*ctx, hidden, cur_t, dec_out_conv, 1);
    for (float& v : wav) {
      if (v > 1.f) v = 1.f;
      else if (v < -1.f) v = -1.f;
    }
    return wav;
  }

  speech::Wave decode_codes(const std::vector<std::vector<int32_t>>& codes) {
    speech::Wave wave;
    wave.sample_rate = sample_rate;
    if (codes.empty()) return wave;
    constexpr int kChunk = 300;
    constexpr int kLeftCtx = 25;
    const int total = static_cast<int>(codes.size());
    for (int start = 0; start < total; start += kChunk) {
      const int end = std::min(start + kChunk, total);
      const int left = start > kLeftCtx ? kLeftCtx : start;
      const std::vector<float> chunk = decode_codes_chunk(codes, start - left, end);
      const size_t skip = static_cast<size_t>(left) * static_cast<size_t>(upsample_rate);
      if (skip < chunk.size()) {
        wave.samples.insert(wave.samples.end(), chunk.begin() + static_cast<std::ptrdiff_t>(skip), chunk.end());
      }
    }
    return wave;
  }

  speech::Wave synthesize(std::string_view text, const Config& cfg, std::mt19937& rng) {
    if (cfg.max_new_tokens < 1) throw std::invalid_argument("max_new_tokens");
    if (!std::isfinite(cfg.temperature) || cfg.temperature < 0.f) throw std::invalid_argument("temperature");
    if (cfg.top_k < 0) throw std::invalid_argument("top_k");
    if (!(cfg.top_p > 0.f && cfg.top_p <= 1.f)) throw std::invalid_argument("top_p");
    if (!std::isfinite(cfg.repetition_penalty) || cfg.repetition_penalty <= 0.f) {
      throw std::invalid_argument("repetition_penalty");
    }
    if (!std::isfinite(cfg.subtalker_temperature) || cfg.subtalker_temperature < 0.f) {
      throw std::invalid_argument("subtalker_temperature");
    }

    // Resolve speaker.
    std::string spk_key = to_lower(cfg.speaker);
    if (spk_key.empty() && tts_model_type == "custom_voice" && !speaker_ids.empty()) {
      spk_key = speaker_ids.count("ryan") ? "ryan" : speaker_ids.begin()->first;
    }
    std::optional<int> spk_token;
    if (!spk_key.empty()) {
      const auto it = speaker_ids.find(spk_key);
      if (it == speaker_ids.end()) throw std::invalid_argument("speaker");
      spk_token = it->second;
    }

    // Resolve language (including dialect override for Chinese/auto speakers).
    std::string lang_key = to_lower(cfg.language);
    if (lang_key.empty()) lang_key = "auto";
    std::optional<int> lang_token;
    if (lang_key != "auto") {
      const auto it = language_ids.find(lang_key);
      if (it == language_ids.end()) throw std::invalid_argument("language");
      lang_token = it->second;
    }
    if ((lang_key == "chinese" || lang_key == "auto") && !spk_key.empty()) {
      const auto dit = speaker_dialects.find(spk_key);
      if (dit != speaker_dialects.end() && !dit->second.empty()) {
        const auto lit = language_ids.find(dit->second);
        if (lit != language_ids.end()) lang_token = lit->second;
      }
    }

    // Tokenize wrapped text: "<|im_start|>assistant\n{text}<|im_end|>\n<|im_start|>assistant\n"
    const std::string wrapped = "<|im_start|>assistant\n" + std::string(text) + "<|im_end|>\n<|im_start|>assistant\n";
    const std::vector<int32_t> input_ids = tok->encode(wrapped, EncodeOptions{false, false});
    if (input_ids.size() < 8) throw std::invalid_argument("text");

    const std::vector<float> tts_bos_emb = project_text_id(tts_bos_id);
    const std::vector<float> tts_eos_emb = project_text_id(tts_eos_id);
    const std::vector<float> tts_pad_emb = project_text_id(tts_pad_id);
    const std::vector<float> codec_pad_emb = talker_codec_emb.row(codec_pad_id, t_hidden);
    const std::vector<float> codec_bos_emb = talker_codec_emb.row(codec_bos_id, t_hidden);

    // Build prefill sequence (non_streaming_mode = true, matching official Qwen3TTSModel.generate_custom_voice).
    std::vector<std::vector<float>> prefill;
    if (!cfg.instruct.empty()) {
      const std::string inst = "<|im_start|>user\n" + cfg.instruct + "<|im_end|>\n";
      const std::vector<int32_t> inst_ids = tok->encode(inst, EncodeOptions{false, false});
      for (int32_t id : inst_ids) prefill.push_back(project_text_id(id));
    }
    // Role prefix: <|im_start|>assistant\n (3 tokens, text-only)
    for (size_t i = 0; i < 3; ++i) prefill.push_back(project_text_id(input_ids[i]));

    // Codec tag + optional speaker + codec_pad
    std::vector<int> codec_prefix;
    if (!lang_token) {
      codec_prefix = {codec_nothink_id, codec_think_bos_id, codec_think_eos_id};
    } else {
      codec_prefix = {codec_think_id, codec_think_bos_id, *lang_token, codec_think_eos_id};
    }
    if (spk_token) codec_prefix.push_back(*spk_token);
    codec_prefix.push_back(codec_pad_id);
    for (size_t i = 0; i < codec_prefix.size(); ++i) {
      std::vector<float> v = (i + 1 == codec_prefix.size()) ? tts_bos_emb : tts_pad_emb;
      add_vec(v, talker_codec_emb.row(codec_prefix[i], t_hidden));
      prefill.push_back(std::move(v));
    }

    // All text tokens + tts_eos paired with codec_pad
    for (size_t i = 3; i + 5 < input_ids.size(); ++i) {
      std::vector<float> v = project_text_id(input_ids[i]);
      add_vec(v, codec_pad_emb);
      prefill.push_back(std::move(v));
    }
    {
      std::vector<float> v = tts_eos_emb;
      add_vec(v, codec_pad_emb);
      prefill.push_back(std::move(v));
    }
    // Final prefill token: tts_pad + codec_bos
    {
      std::vector<float> v = tts_pad_emb;
      add_vec(v, codec_bos_emb);
      prefill.push_back(std::move(v));
    }

    const int prefill_len = static_cast<int>(prefill.size());
    const int max_seq = prefill_len + cfg.max_new_tokens + 4;

    // Allocate Talker KV caches.
    std::vector<nn::MultiHeadAttention::Cache> t_caches;
    t_caches.reserve(static_cast<size_t>(t_layers));
    const int n_res_init = static_cast<int>(talker_resident.size());
    for (int l = 0; l < t_layers; ++l) {
      Qwen3Block& blk_for_cache = l < n_res_init ? *talker_resident[static_cast<size_t>(l)] : *talker_scratch;
#ifdef LLM_NN_CUDA_CPU
      nn::ScopedPlace place_guard(blk_for_cache.attn.place());
#endif
      nn::MultiHeadAttention::Cache cache{nn::Tensor(*ctx, {1, 1, 1, 1}), nn::Tensor(*ctx, {1, 1, 1, 1}), 0};
      blk_for_cache.attn.reset_cache(cache, 1, max_seq);
      t_caches.push_back(std::move(cache));
    }

    // Allocate CodePredictor KV caches (tiny: max length num_groups + 2).
    std::vector<nn::MultiHeadAttention::Cache> cp_caches;
    cp_caches.reserve(static_cast<size_t>(cp_layers));
    for (int l = 0; l < cp_layers; ++l) {
#ifdef LLM_NN_CUDA_CPU
      nn::ScopedPlace place_guard(cp_blocks[static_cast<size_t>(l)]->attn.place());
#endif
      nn::MultiHeadAttention::Cache cache{nn::Tensor(*ctx, {1, 1, 1, 1}), nn::Tensor(*ctx, {1, 1, 1, 1}), 0};
      cp_blocks[static_cast<size_t>(l)]->attn.reset_cache(cache, 1, num_groups + 2);
      cp_caches.push_back(std::move(cache));
    }

    // Layer-major prefill so streamed Talker layers are uploaded only ONCE for the whole prompt!
    const int n_res = static_cast<int>(talker_resident.size());
    for (int l = 0; l < t_layers; ++l) {
      Qwen3Block* blk = nullptr;
      if (l < n_res) {
        blk = talker_resident[static_cast<size_t>(l)].get();
      } else {
        talker_scratch->load_from(talker_streamed[static_cast<size_t>(l - n_res)], *ctx);
        blk = talker_scratch.get();
      }
      for (int p = 0; p < prefill_len; ++p) {
        blk->step_one(prefill[static_cast<size_t>(p)], t_caches[static_cast<size_t>(l)], *ctx);
      }
    }

    // Build Talker suppressed token mask: [t_vocab - 1024, t_vocab) except codec_eos_id.
    std::vector<int32_t> suppress;
    for (int id = std::max(0, t_vocab - 1024); id < t_vocab; ++id) {
      if (id != codec_eos_id) suppress.push_back(id);
    }
    std::vector<int32_t> suppress_with_eos = suppress;
    suppress_with_eos.push_back(codec_eos_id);

    GenerateConfig talker_gen;
    talker_gen.temperature = cfg.temperature;
    talker_gen.top_k = cfg.top_k;
    talker_gen.top_p = cfg.top_p;
    talker_gen.repetition_penalty = cfg.repetition_penalty;

    GenerateConfig cp_gen;
    cp_gen.temperature = cfg.subtalker_temperature;
    cp_gen.top_k = cfg.subtalker_top_k;
    cp_gen.top_p = cfg.subtalker_top_p;
    cp_gen.repetition_penalty = 1.f;

    std::vector<float> last_hidden = apply_rms_norm_cpu(prefill.back(), talker_norm_w, t_eps);
    std::vector<int32_t> seen_code0;
    std::vector<std::vector<int32_t>> frames;
    frames.reserve(256);

    for (int step = 0; step < cfg.max_new_tokens; ++step) {
      std::vector<float> logits;
      {
#ifdef LLM_NN_CUDA_CPU
        nn::ScopedPlace place_guard(codec_head->place());
#endif
        logits = codec_head->forward(upload(*ctx, {1, 1, t_hidden}, last_hidden)).to_host();
      }
      const auto& banned = (step < 2) ? suppress_with_eos : suppress;
      const int32_t code0 =
          sample_token(std::move(logits), talker_gen, rng, seen_code0.data(), seen_code0.size(), banned);
      if (code0 == codec_eos_id) break;
      seen_code0.push_back(code0);

      // Run CodePredictor to sample code[1 .. num_groups - 1].
      std::vector<int32_t> frame(static_cast<size_t>(num_groups), 0);
      frame[0] = code0;
      for (auto& c : cp_caches) c.t = 0;

      const std::vector<float> code0_emb = talker_codec_emb.row(code0, t_hidden);
      auto run_cp_step = [&](const std::vector<float>& emb_t_dim) {
        std::vector<float> h = project_mtp(emb_t_dim);
        for (int l = 0; l < cp_layers; ++l) {
          cp_blocks[static_cast<size_t>(l)]->step_one(h, cp_caches[static_cast<size_t>(l)], *ctx);
        }
        return h;
      };

      // Prefill step 0: past_hidden
      static_cast<void>(run_cp_step(last_hidden));
      // Prefill step 1: code0_emb -> predicts code[1] via lm_head[0]
      std::vector<float> cp_h = apply_rms_norm_cpu(run_cp_step(code0_emb), cp_norm_w, cp_eps);
      for (int g = 0; g < num_groups - 1; ++g) {
        std::vector<float> cp_logits = linear_bf16_cpu(cp_h, cp_lm_head[static_cast<size_t>(g)], cp_vocab, cp_hidden);
        const int32_t cg = sample_token(std::move(cp_logits), cp_gen, rng);
        frame[static_cast<size_t>(1 + g)] = cg;
        if (g + 1 < num_groups - 1) {
          const std::vector<float> cg_emb = cp_codec_emb[static_cast<size_t>(g)].row(cg, t_hidden);
          cp_h = apply_rms_norm_cpu(run_cp_step(cg_emb), cp_norm_w, cp_eps);
        }
      }
      frames.push_back(frame);

      if (step + 1 == cfg.max_new_tokens) break;

      // Build next Talker input embedding: sum(all 16 codec embeddings) + tts_pad_emb.
      std::vector<float> next_in = code0_emb;
      for (int g = 0; g < num_groups - 1; ++g) {
        add_vec(next_in, cp_codec_emb[static_cast<size_t>(g)].row(frame[static_cast<size_t>(1 + g)], t_hidden));
      }
      add_vec(next_in, tts_pad_emb);

      // Step Talker 1 token forward.
      for (int l = 0; l < t_layers; ++l) {
        if (l < n_res) {
          talker_resident[static_cast<size_t>(l)]->step_one(next_in, t_caches[static_cast<size_t>(l)], *ctx);
        } else {
          talker_scratch->load_from(talker_streamed[static_cast<size_t>(l - n_res)], *ctx);
          talker_scratch->step_one(next_in, t_caches[static_cast<size_t>(l)], *ctx);
        }
      }
      last_hidden = apply_rms_norm_cpu(next_in, talker_norm_w, t_eps);
    }

    return decode_codes(frames);
  }
};

Model::Model(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
Model::~Model() = default;

std::vector<std::string> Model::speakers() const {
  std::vector<std::string> out;
  for (const auto& kv : impl_->speaker_ids) out.push_back(kv.first);
  return out;
}

std::vector<std::string> Model::languages() const {
  std::vector<std::string> out;
  for (const auto& kv : impl_->language_ids) out.push_back(kv.first);
  return out;
}

int Model::sample_rate() const { return impl_->sample_rate; }

speech::Wave Model::synthesize(std::string_view text, const Config& cfg, std::mt19937& rng) {
  return impl_->synthesize(text, cfg, rng);
}

std::unique_ptr<Model> Model::load(nn::Context& ctx, const std::filesystem::path& dir) {
  if (!std::filesystem::is_directory(dir)) fail("model");
  const Json cfg = read_json(dir / "config.json");
  if (cfg.type != Json::Type::Object) fail("json");
  const Json& kind = need_key(cfg, "model_type", "architecture");
  if (kind.type != Json::Type::String || kind.text != "qwen3_tts") fail("architecture");

  const std::filesystem::path bin_path = dir / "model.bin";
  if (!std::filesystem::is_regular_file(bin_path)) fail("model");

  auto impl = std::make_unique<Impl>();
  impl->ctx = &ctx;

  if (const Json* v = find_key(cfg, "tts_model_type"); v && v->type == Json::Type::String) {
    impl->tts_model_type = v->text;
  }
  if (const Json* v = find_key(cfg, "tts_bos_token_id"); v && v->type == Json::Type::Number) {
    impl->tts_bos_id = as_i32(*v, "config");
  }
  if (const Json* v = find_key(cfg, "tts_eos_token_id"); v && v->type == Json::Type::Number) {
    impl->tts_eos_id = as_i32(*v, "config");
  }
  if (const Json* v = find_key(cfg, "tts_pad_token_id"); v && v->type == Json::Type::Number) {
    impl->tts_pad_id = as_i32(*v, "config");
  }

  const Json& talker_j = need_key(cfg, "talker_config", "config");
  if (const Json* v = find_key(talker_j, "codec_bos_id"); v && v->type == Json::Type::Number) {
    impl->codec_bos_id = as_i32(*v, "config");
  }
  if (const Json* v = find_key(talker_j, "codec_eos_token_id"); v && v->type == Json::Type::Number) {
    impl->codec_eos_id = as_i32(*v, "config");
  }
  if (const Json* v = find_key(talker_j, "codec_think_id"); v && v->type == Json::Type::Number) {
    impl->codec_think_id = as_i32(*v, "config");
  }
  if (const Json* v = find_key(talker_j, "codec_nothink_id"); v && v->type == Json::Type::Number) {
    impl->codec_nothink_id = as_i32(*v, "config");
  }
  if (const Json* v = find_key(talker_j, "codec_pad_id"); v && v->type == Json::Type::Number) {
    impl->codec_pad_id = as_i32(*v, "config");
  }
  if (const Json* v = find_key(talker_j, "codec_think_bos_id"); v && v->type == Json::Type::Number) {
    impl->codec_think_bos_id = as_i32(*v, "config");
  }
  if (const Json* v = find_key(talker_j, "codec_think_eos_id"); v && v->type == Json::Type::Number) {
    impl->codec_think_eos_id = as_i32(*v, "config");
  }
  if (const Json* langs = find_key(talker_j, "codec_language_id"); langs && langs->type == Json::Type::Object) {
    for (const auto& f : langs->obj) impl->language_ids[to_lower(f.first)] = as_i32(f.second, "config");
  }
  if (const Json* spks = find_key(talker_j, "spk_id"); spks && spks->type == Json::Type::Object) {
    for (const auto& f : spks->obj) impl->speaker_ids[to_lower(f.first)] = as_i32(f.second, "config");
  }
  if (const Json* dials = find_key(talker_j, "spk_is_dialect"); dials && dials->type == Json::Type::Object) {
    for (const auto& f : dials->obj) {
      if (f.second.type == Json::Type::String) impl->speaker_dialects[to_lower(f.first)] = to_lower(f.second.text);
    }
  }

  const Json st_cfg = read_json(dir / "speech_tokenizer" / "config.json");
  const Json& dec_j = need_key(st_cfg, "decoder_config", "config");
  const Json& up_rates_j = need_key(dec_j, "upsample_rates", "config");
  const Json& up_ratios_j = need_key(dec_j, "upsampling_ratios", "config");
  if (up_rates_j.type != Json::Type::Array || up_ratios_j.type != Json::Type::Array) fail("config");
  for (const Json& v : up_rates_j.arr) impl->up_rates.push_back(as_i32(v, "config"));
  for (const Json& v : up_ratios_j.arr) impl->up_ratios.push_back(as_i32(v, "config"));

  // Load tokenizer.
  try {
    impl->tok = HfTokenizer::load(dir);
  } catch (const std::exception&) {
    fail("tokenizer");
  }

  // Parse Q3T1 model.bin header & tensor index.
  std::map<std::string, Entry> tensors;
  {
    std::ifstream in(bin_path, std::ios::binary);
    if (!in) fail("model");
    in.seekg(0, std::ios::end);
    const std::streamoff total_size = in.tellg();
    if (total_size < 0) fail("model");
    in.seekg(0, std::ios::beg);
    if (read_u32(in) != kQwen3TtsMagic || read_u32(in) != kQwen3TtsVersion) fail("model");
    impl->t_hidden = read_i32(in);
    impl->t_layers = read_i32(in);
    impl->t_heads = read_i32(in);
    impl->t_kv = read_i32(in);
    impl->t_hd = read_i32(in);
    impl->t_ff = read_i32(in);
    impl->t_vocab = read_i32(in);
    impl->text_vocab = read_i32(in);
    impl->text_hidden = read_i32(in);
    impl->num_groups = read_i32(in);
    impl->t_eps = read_f32(in);
    impl->t_theta = read_f32(in);
    impl->cp_hidden = read_i32(in);
    impl->cp_layers = read_i32(in);
    impl->cp_heads = read_i32(in);
    impl->cp_kv = read_i32(in);
    impl->cp_hd = read_i32(in);
    impl->cp_ff = read_i32(in);
    impl->cp_vocab = read_i32(in);
    impl->cp_eps = read_f32(in);
    impl->cp_theta = read_f32(in);
    impl->sample_rate = read_i32(in);
    impl->upsample_rate = read_i32(in);
    impl->dec_latent = read_i32(in);
    impl->dec_cb_dim = read_i32(in);
    impl->dec_cb_size = read_i32(in);
    impl->dec_dim = read_i32(in);
    impl->dec_hidden = read_i32(in);
    impl->dec_ff = read_i32(in);
    impl->dec_layers = read_i32(in);
    impl->dec_heads = read_i32(in);
    impl->dec_kv = read_i32(in);
    impl->dec_hd = read_i32(in);
    impl->dec_num_q = read_i32(in);
    impl->dec_sem_q = read_i32(in);
    impl->dec_window = read_i32(in);
    impl->dec_eps = read_f32(in);
    impl->dec_theta = read_f32(in);
    const uint32_t flags = read_u32(in);
    impl->has_mtp_proj = (flags & 1u) != 0;
    const uint32_t count = read_u32(in);
    if (count == 0 || count > 1000000u) fail("model");
    for (uint32_t i = 0; i < count; ++i) {
      const uint32_t name_len = read_u32(in);
      if (name_len == 0 || name_len > 4096u) fail("tensor");
      std::string name(name_len, '\0');
      in.read(name.data(), static_cast<std::streamsize>(name_len));
      if (!in) fail("model");
      const uint32_t rank = read_u32(in);
      if (rank == 0 || rank > 4u) fail("tensor");
      std::vector<int> shape(rank);
      for (uint32_t d = 0; d < rank; ++d) {
        shape[d] = read_i32(in);
        if (shape[d] < 1) fail("tensor");
      }
      const uint32_t dtype = read_u32(in);
      const uint64_t width = dtype == 0u ? 4u : (dtype == 2u ? 2u : 0u);
      if (width == 0) fail("dtype");
      const uint64_t nbytes = static_cast<uint64_t>(shape_product(shape)) * width;
      const std::streamoff pos = in.tellg();
      if (pos < 0 || static_cast<uint64_t>(total_size) - static_cast<uint64_t>(pos) < nbytes) fail("tensor");
      tensors.emplace(std::move(name), Entry{bin_path, static_cast<uint64_t>(pos), nbytes, dtype, std::move(shape)});
      in.seekg(static_cast<std::streamoff>(static_cast<uint64_t>(pos) + nbytes));
      if (!in) fail("model");
    }
  }

  std::mt19937 rng(1);
  // Load Talker weights.
  impl->text_emb.load(tensors, "talker.text_emb.weight", {impl->text_vocab, impl->text_hidden});
  impl->text_proj_w1 = read_f32_tensor(tensors, "talker.text_proj.fc1.weight", {impl->text_hidden, impl->text_hidden});
  impl->text_proj_b1 = read_f32_tensor(tensors, "talker.text_proj.fc1.bias", {impl->text_hidden});
  impl->text_proj_w2 = read_f32_tensor(tensors, "talker.text_proj.fc2.weight", {impl->t_hidden, impl->text_hidden});
  impl->text_proj_b2 = read_f32_tensor(tensors, "talker.text_proj.fc2.bias", {impl->t_hidden});
  impl->talker_codec_emb.load(tensors, "talker.codec_emb.weight", {impl->t_vocab, impl->t_hidden});

  const int t_q_dim = impl->t_heads * impl->t_hd;
  const int t_kv_dim = impl->t_kv * impl->t_hd;
  const uint64_t block_params =
      static_cast<uint64_t>(t_q_dim) * impl->t_hidden * 2ull +
      static_cast<uint64_t>(t_kv_dim) * impl->t_hidden * 2ull +
      static_cast<uint64_t>(impl->t_ff) * impl->t_hidden * 3ull;
#ifdef LLM_NN_CUDA_CPU
  const uint64_t block_vram = block_params * 4ull;  // weights only (grads are lazy-zero)
  const uint64_t head_vram = static_cast<uint64_t>(impl->t_vocab) * impl->t_hidden * 4ull;
  const uint64_t arena_vram =
      ctx.activation_dtype() == nn::DType::BFloat16
          ? static_cast<uint64_t>(std::max<int64_t>(
                static_cast<int64_t>(impl->t_ff) * 2ll * impl->t_hidden,
                static_cast<int64_t>(impl->t_vocab) * impl->t_hidden)) * 2ull
          : 0ull;
  int n_cuda_talker = impl->t_layers;
  if (ctx.cuda_layers_override() >= 0) {
    n_cuda_talker = std::min(ctx.cuda_layers_override(), impl->t_layers);
  } else if (ctx.auto_split()) {
    const uint64_t budget = ctx.available_cuda_bytes();
    const uint64_t usable = budget > arena_vram ? (budget - arena_vram) : 0ull;
    n_cuda_talker = static_cast<int>(std::min<uint64_t>(
        static_cast<uint64_t>(impl->t_layers), block_vram > 0 ? usable / block_vram : static_cast<uint64_t>(impl->t_layers)));
  }
  impl->talker_resident.reserve(static_cast<size_t>(impl->t_layers));
  for (int l = 0; l < impl->t_layers; ++l) {
    nn::ScopedPlace place_guard(l < n_cuda_talker ? nn::Place::Cuda : nn::Place::Cpu);
    auto blk = std::make_unique<Qwen3Block>(ctx, impl->t_hidden, impl->t_heads, impl->t_kv, impl->t_hd, impl->t_ff,
                                            impl->t_eps, impl->t_theta, rng);
    Qwen3BlockWeights bw;
    bw.load(tensors, "talker.layers." + std::to_string(l) + ".", impl->t_hidden, t_q_dim, t_kv_dim, impl->t_hd,
            impl->t_ff);
    blk->load_from(bw, ctx);
    impl->talker_resident.push_back(std::move(blk));
  }
  impl->talker_norm_w = read_f32_tensor(tensors, "talker.norm.weight", {impl->t_hidden});
  {
    const bool head_cuda = ctx.cuda_layers_override() != 0 &&
                           (!ctx.auto_split() || ctx.available_cuda_bytes() >= head_vram + arena_vram);
    nn::ScopedPlace place_guard(head_cuda ? nn::Place::Cuda : nn::Place::Cpu);
    impl->codec_head = std::make_unique<nn::Linear>(ctx, impl->t_hidden, impl->t_vocab, false, rng);
    store_param(*impl->codec_head, "weight",
                read_f32_tensor(tensors, "talker.codec_head.weight", {impl->t_vocab, impl->t_hidden}), ctx);
    impl->codec_head->set_training(false);
  }
#else
  const uint64_t block_vram = block_params * 8ull;  // weight + grad_weight
  const int n_res = static_cast<int>(std::min<uint64_t>(
      static_cast<uint64_t>(impl->t_layers),
      block_vram > 0 ? kResidentTalkerBudgetBytes / block_vram : static_cast<uint64_t>(impl->t_layers)));

  impl->talker_resident.reserve(static_cast<size_t>(n_res));
  for (int l = 0; l < n_res; ++l) {
    auto blk = std::make_unique<Qwen3Block>(ctx, impl->t_hidden, impl->t_heads, impl->t_kv, impl->t_hd, impl->t_ff,
                                            impl->t_eps, impl->t_theta, rng);
    Qwen3BlockWeights bw;
    bw.load(tensors, "talker.layers." + std::to_string(l) + ".", impl->t_hidden, t_q_dim, t_kv_dim, impl->t_hd,
            impl->t_ff);
    blk->load_from(bw, ctx);
    impl->talker_resident.push_back(std::move(blk));
  }
  if (n_res < impl->t_layers) {
    impl->talker_streamed.resize(static_cast<size_t>(impl->t_layers - n_res));
    for (int l = n_res; l < impl->t_layers; ++l) {
      impl->talker_streamed[static_cast<size_t>(l - n_res)].load(
          tensors, "talker.layers." + std::to_string(l) + ".", impl->t_hidden, t_q_dim, t_kv_dim, impl->t_hd,
          impl->t_ff);
    }
    impl->talker_scratch = std::make_unique<Qwen3Block>(ctx, impl->t_hidden, impl->t_heads, impl->t_kv, impl->t_hd,
                                                        impl->t_ff, impl->t_eps, impl->t_theta, rng);
  }
  impl->talker_norm_w = read_f32_tensor(tensors, "talker.norm.weight", {impl->t_hidden});
  impl->codec_head = std::make_unique<nn::Linear>(ctx, impl->t_hidden, impl->t_vocab, false, rng);
  store_param(*impl->codec_head, "weight",
              read_f32_tensor(tensors, "talker.codec_head.weight", {impl->t_vocab, impl->t_hidden}), ctx);
  impl->codec_head->set_training(false);
#endif

  // Load CodePredictor weights (all resident on device).
  if (impl->has_mtp_proj) {
    impl->mtp_w = read_f32_tensor(tensors, "cp.mtp_proj.weight", {impl->cp_hidden, impl->t_hidden});
    impl->mtp_b = read_f32_tensor(tensors, "cp.mtp_proj.bias", {impl->cp_hidden});
  }
  impl->cp_codec_emb.resize(static_cast<size_t>(impl->num_groups - 1));
  impl->cp_lm_head.resize(static_cast<size_t>(impl->num_groups - 1));
  for (int g = 0; g < impl->num_groups - 1; ++g) {
    const std::string gs = std::to_string(g);
    impl->cp_codec_emb[static_cast<size_t>(g)].load(tensors, "cp.codec_emb." + gs + ".weight",
                                                    {impl->cp_vocab, impl->t_hidden});
    impl->cp_lm_head[static_cast<size_t>(g)].load(tensors, "cp.lm_head." + gs + ".weight",
                                                  {impl->cp_vocab, impl->cp_hidden});
  }
  const int cp_q_dim = impl->cp_heads * impl->cp_hd;
  const int cp_kv_dim = impl->cp_kv * impl->cp_hd;
  impl->cp_blocks.reserve(static_cast<size_t>(impl->cp_layers));
#ifdef LLM_NN_CUDA_CPU
  const uint64_t cp_block_vram =
      (static_cast<uint64_t>(cp_q_dim) * impl->cp_hidden * 2ull +
       static_cast<uint64_t>(cp_kv_dim) * impl->cp_hidden * 2ull +
       static_cast<uint64_t>(impl->cp_ff) * impl->cp_hidden * 3ull) * 4ull;
#endif
  for (int l = 0; l < impl->cp_layers; ++l) {
#ifdef LLM_NN_CUDA_CPU
    const bool cp_cuda = ctx.cuda_layers_override() != 0 &&
                         (!ctx.auto_split() || ctx.available_cuda_bytes() >= cp_block_vram);
    nn::ScopedPlace place_guard(cp_cuda ? nn::Place::Cuda : nn::Place::Cpu);
#endif
    auto blk = std::make_unique<Qwen3Block>(ctx, impl->cp_hidden, impl->cp_heads, impl->cp_kv, impl->cp_hd, impl->cp_ff,
                                            impl->cp_eps, impl->cp_theta, rng);
    Qwen3BlockWeights bw;
    bw.load(tensors, "cp.layers." + std::to_string(l) + ".", impl->cp_hidden, cp_q_dim, cp_kv_dim, impl->cp_hd,
            impl->cp_ff);
    blk->load_from(bw, ctx);
    impl->cp_blocks.push_back(std::move(blk));
  }
  impl->cp_norm_w = read_f32_tensor(tensors, "cp.norm.weight", {impl->cp_hidden});

  // Load SpeechTokenizer 12Hz decoder weights.
  const int rvq_dim = impl->dec_cb_dim / 2;
  impl->rvq_first_proj =
      read_f32_tensor(tensors, "decoder.quantizer.rvq_first.output_proj.weight", {impl->dec_cb_dim, rvq_dim, 1});
  impl->rvq_first_emb =
      read_f32_tensor(tensors, "decoder.quantizer.rvq_first.vq.layers.0.embedding", {impl->dec_cb_size, rvq_dim});
  impl->rvq_rest_proj =
      read_f32_tensor(tensors, "decoder.quantizer.rvq_rest.output_proj.weight", {impl->dec_cb_dim, rvq_dim, 1});
  impl->rvq_rest_embs.resize(static_cast<size_t>(impl->dec_num_q - impl->dec_sem_q));
  for (int q = 0; q < impl->dec_num_q - impl->dec_sem_q; ++q) {
    impl->rvq_rest_embs[static_cast<size_t>(q)] = read_f32_tensor(
        tensors, "decoder.quantizer.rvq_rest.vq.layers." + std::to_string(q) + ".embedding", {impl->dec_cb_size, rvq_dim});
  }

  impl->pre_conv.load(tensors, "decoder.pre_conv.conv", impl->dec_latent, impl->dec_cb_dim, 3);
  impl->pt_in_w = read_f32_tensor(tensors, "decoder.pre_transformer.input_proj.weight", {impl->dec_hidden, impl->dec_latent});
  impl->pt_in_b = read_f32_tensor(tensors, "decoder.pre_transformer.input_proj.bias", {impl->dec_hidden});
  const int dec_q_dim = impl->dec_heads * impl->dec_hd;
  const int dec_kv_dim = impl->dec_kv * impl->dec_hd;
  impl->pt_layers.resize(static_cast<size_t>(impl->dec_layers));
  for (int l = 0; l < impl->dec_layers; ++l) {
    const std::string p = "decoder.pre_transformer.layers." + std::to_string(l) + ".";
    PreTransformerLayer& layer = impl->pt_layers[static_cast<size_t>(l)];
    layer.ln1 = read_f32_tensor(tensors, p + "input_layernorm.weight", {impl->dec_hidden});
    layer.q_w = read_f32_tensor(tensors, p + "self_attn.q_proj.weight", {dec_q_dim, impl->dec_hidden});
    layer.k_w = read_f32_tensor(tensors, p + "self_attn.k_proj.weight", {dec_kv_dim, impl->dec_hidden});
    layer.v_w = read_f32_tensor(tensors, p + "self_attn.v_proj.weight", {dec_kv_dim, impl->dec_hidden});
    layer.o_w = read_f32_tensor(tensors, p + "self_attn.o_proj.weight", {impl->dec_hidden, dec_q_dim});
    layer.attn_scale = read_f32_tensor(tensors, p + "self_attn_layer_scale.scale", {impl->dec_hidden});
    layer.ln2 = read_f32_tensor(tensors, p + "post_attention_layernorm.weight", {impl->dec_hidden});
    layer.gate_w = read_f32_tensor(tensors, p + "mlp.gate_proj.weight", {impl->dec_ff, impl->dec_hidden});
    layer.up_w = read_f32_tensor(tensors, p + "mlp.up_proj.weight", {impl->dec_ff, impl->dec_hidden});
    layer.down_w = read_f32_tensor(tensors, p + "mlp.down_proj.weight", {impl->dec_hidden, impl->dec_ff});
    layer.mlp_scale = read_f32_tensor(tensors, p + "mlp_layer_scale.scale", {impl->dec_hidden});
  }
  impl->pt_norm_w = read_f32_tensor(tensors, "decoder.pre_transformer.norm.weight", {impl->dec_hidden});
  impl->pt_out_w = read_f32_tensor(tensors, "decoder.pre_transformer.output_proj.weight", {impl->dec_latent, impl->dec_hidden});
  impl->pt_out_b = read_f32_tensor(tensors, "decoder.pre_transformer.output_proj.bias", {impl->dec_latent});

  impl->upsample_stages.resize(impl->up_ratios.size());
  for (size_t u = 0; u < impl->up_ratios.size(); ++u) {
    const int k = impl->up_ratios[u];
    const std::string p = "decoder.upsample." + std::to_string(u) + ".";
    UpsampleStage& st = impl->upsample_stages[u];
    st.trans_conv.load(tensors, p + "0.conv", impl->dec_latent, impl->dec_latent, k, k);
    st.dw_w = read_f32_tensor(tensors, p + "1.dwconv.conv.weight", {impl->dec_latent, 1, 7});
    st.dw_b = read_f32_tensor(tensors, p + "1.dwconv.conv.bias", {impl->dec_latent});
    st.ln_w = read_f32_tensor(tensors, p + "1.norm.weight", {impl->dec_latent});
    st.ln_b = read_f32_tensor(tensors, p + "1.norm.bias", {impl->dec_latent});
    st.pw1_w = read_f32_tensor(tensors, p + "1.pwconv1.weight", {4 * impl->dec_latent, impl->dec_latent});
    st.pw1_b = read_f32_tensor(tensors, p + "1.pwconv1.bias", {4 * impl->dec_latent});
    st.pw2_w = read_f32_tensor(tensors, p + "1.pwconv2.weight", {impl->dec_latent, 4 * impl->dec_latent});
    st.pw2_b = read_f32_tensor(tensors, p + "1.pwconv2.bias", {impl->dec_latent});
    st.gamma = read_f32_tensor(tensors, p + "1.gamma", {impl->dec_latent});
  }

  impl->dec_in_conv.load(tensors, "decoder.decoder.0.conv", impl->dec_dim, impl->dec_latent, 7);
  impl->dec_stages.resize(impl->up_rates.size());
  int cur_dim = impl->dec_dim;
  const int dilations[3] = {1, 3, 9};
  for (size_t b = 0; b < impl->up_rates.size(); ++b) {
    const int in_d = cur_dim;
    const int out_d = cur_dim / 2;
    const int s = impl->up_rates[b];
    const std::string p = "decoder.decoder." + std::to_string(b + 1) + ".block.";
    DecoderStage& st = impl->dec_stages[b];
    st.act.load(tensors, p + "0", in_d);
    st.trans_conv.load(tensors, p + "1.conv", in_d, out_d, 2 * s, s);
    for (int u = 0; u < 3; ++u) {
      const std::string rp = p + std::to_string(u + 2) + ".";
      st.units[u].dilation = dilations[u];
      st.units[u].act1.load(tensors, rp + "act1", out_d);
      st.units[u].conv1.load(tensors, rp + "conv1.conv", out_d, out_d, 7);
      st.units[u].act2.load(tensors, rp + "act2", out_d);
      st.units[u].conv2.load(tensors, rp + "conv2.conv", out_d, out_d, 1);
    }
    cur_dim = out_d;
  }
  const std::string last_act = "decoder.decoder." + std::to_string(impl->up_rates.size() + 1);
  const std::string last_conv = "decoder.decoder." + std::to_string(impl->up_rates.size() + 2) + ".conv";
  impl->dec_out_act.load(tensors, last_act, cur_dim);
  impl->dec_out_conv.load(tensors, last_conv, 1, cur_dim, 7);

  return std::unique_ptr<Model>(new Model(std::move(impl)));
}

}  // namespace qwen3_tts
}  // namespace llm
