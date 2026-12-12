#include "llm/whisper.hpp"

#include "llm/hf_tokenizer.hpp"

#include "nn/context.hpp"
#include "nn/dtype.hpp"
#include "nn/layers/embedding.hpp"
#include "nn/layers/gelu.hpp"
#include "nn/layers/layer_norm.hpp"
#include "nn/layers/linear.hpp"
#include "nn/layers/multi_head_attention.hpp"
#include "nn/tensor.hpp"

#include <algorithm>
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
#include <utility>
#include <vector>

namespace llm {
namespace whisper {
namespace {

constexpr double kPi = 3.14159265358979323846;
constexpr int kMaxMels = 512;
constexpr uint64_t kMaxHeader = 64ull << 20;

[[noreturn]] void fail(const char* reason) { throw std::runtime_error(reason); }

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
    Json value = read(0);
    skip();
    if (i_ != in_.size()) fail("json");
    return value;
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
    if (cp < 0x80) {
      out.push_back(static_cast<char>(cp));
    } else if (cp < 0x800) {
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
    if (in_[i_] == '0') {
      ++i_;
    } else {
      while (i_ < in_.size() && in_[i_] >= '0' && in_[i_] <= '9') ++i_;
    }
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
      for (const auto& field : v.obj) {
        if (field.first == key.text) fail("json");
      }
      v.obj.emplace_back(key.text, read(depth + 1));
      const char c = get();
      if (c == '}') return v;
      if (c != ',') fail("json");
    }
  }
};

Json parse_json(std::string_view text) { return Parser(text).parse(); }

const Json* find_key(const Json& obj, const std::string& key) {
  if (obj.type != Json::Type::Object) return nullptr;
  for (const auto& field : obj.obj) {
    if (field.first == key) return &field.second;
  }
  return nullptr;
}

const Json& need_key(const Json& obj, const char* key, const char* reason) {
  const Json* value = find_key(obj, key);
  if (!value) fail(reason);
  return *value;
}

long long as_i64(const Json& value, const char* reason) {
  if (value.type != Json::Type::Number) fail(reason);
  errno = 0;
  char* end = nullptr;
  const long long n = std::strtoll(value.text.c_str(), &end, 10);
  if (end == value.text.c_str() || (end && *end != '\0') || errno != 0) fail(reason);
  return n;
}

int as_i32(const Json& value, const char* reason) {
  const long long n = as_i64(value, reason);
  if (n < static_cast<long long>(std::numeric_limits<int>::min()) ||
      n > static_cast<long long>(std::numeric_limits<int>::max())) {
    fail(reason);
  }
  return static_cast<int>(n);
}

double as_f64(const Json& value, const char* reason) {
  if (value.type != Json::Type::Number) fail(reason);
  errno = 0;
  char* end = nullptr;
  const double n = std::strtod(value.text.c_str(), &end);
  if (end == value.text.c_str() || (end && *end != '\0') || errno != 0) fail(reason);
  return n;
}

std::string read_text(const std::filesystem::path& path) {
  std::ifstream in(path);
  if (!in) fail("model");
  std::ostringstream buffer;
  buffer << in.rdbuf();
  if (!in && !in.eof()) fail("model");
  return buffer.str();
}

Json read_json(const std::filesystem::path& path) { return parse_json(read_text(path)); }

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

int64_t shape_product(const std::vector<int>& shape) {
  if (shape.empty()) fail("tensor");
  int64_t n = 1;
  for (int dim : shape) {
    if (dim < 1 || n > std::numeric_limits<int64_t>::max() / dim) fail("tensor");
    n *= dim;
  }
  return n;
}

struct Entry {
  std::filesystem::path path;
  uint64_t offset = 0;
  uint64_t nbytes = 0;
  std::string dtype;
  std::vector<int> shape;
};

std::vector<float> read_entry(const Entry& entry) {
  const int64_t numel = shape_product(entry.shape);
  const uint64_t width = entry.dtype == "F32" ? 4u : 2u;
  if (entry.nbytes != static_cast<uint64_t>(numel) * width) fail("tensor");
  std::ifstream in(entry.path, std::ios::binary);
  if (!in) fail("model");
  in.seekg(0, std::ios::end);
  const std::streamoff size = in.tellg();
  if (size < 0 || static_cast<uint64_t>(size) < entry.offset ||
      static_cast<uint64_t>(size) - entry.offset < entry.nbytes) {
    fail("tensor");
  }
  in.seekg(static_cast<std::streamoff>(entry.offset));
  std::vector<unsigned char> raw(static_cast<size_t>(entry.nbytes));
  in.read(reinterpret_cast<char*>(raw.data()), static_cast<std::streamsize>(raw.size()));
  if (!in) fail("model");
  std::vector<float> out(static_cast<size_t>(numel));
  for (int64_t i = 0; i < numel; ++i) {
    float value = 0.f;
    if (entry.dtype == "F32") {
      std::memcpy(&value, raw.data() + static_cast<size_t>(i) * 4, 4);
    } else if (entry.dtype == "F16") {
      uint16_t bits = 0;
      std::memcpy(&bits, raw.data() + static_cast<size_t>(i) * 2, 2);
      value = f16_to_f32(bits);
    } else if (entry.dtype == "BF16") {
      uint16_t bits = 0;
      std::memcpy(&bits, raw.data() + static_cast<size_t>(i) * 2, 2);
      value = bf16_to_f32(bits);
    } else {
      fail("dtype");
    }
    if (!std::isfinite(value)) fail("tensor");
    out[static_cast<size_t>(i)] = value;
  }
  return out;
}

void load_shard(std::map<std::string, Entry>& tensors, const std::filesystem::path& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) fail("model");
  unsigned char len_bytes[8];
  in.read(reinterpret_cast<char*>(len_bytes), 8);
  if (!in) fail("model");
  uint64_t header_len = 0;
  for (int i = 0; i < 8; ++i) header_len |= static_cast<uint64_t>(len_bytes[i]) << (8 * i);
  if (header_len == 0 || header_len > kMaxHeader) fail("model");
  std::string header(static_cast<size_t>(header_len), '\0');
  in.read(header.data(), static_cast<std::streamsize>(header.size()));
  if (!in) fail("model");
  const Json root = parse_json(header);
  if (root.type != Json::Type::Object) fail("json");
  const uint64_t data_off = 8 + header_len;
  for (const auto& field : root.obj) {
    if (field.first == "__metadata__") continue;
    if (field.second.type != Json::Type::Object) fail("json");
    const Json& dtype = need_key(field.second, "dtype", "json");
    if (dtype.type != Json::Type::String) fail("json");
    if (dtype.text != "F32" && dtype.text != "F16" && dtype.text != "BF16") fail("dtype");
    const Json& shape = need_key(field.second, "shape", "tensor");
    const Json& offsets = need_key(field.second, "data_offsets", "tensor");
    if (shape.type != Json::Type::Array || offsets.type != Json::Type::Array || offsets.arr.size() != 2) {
      fail("tensor");
    }
    Entry entry;
    entry.path = path;
    entry.dtype = dtype.text;
    for (const Json& dim : shape.arr) entry.shape.push_back(as_i32(dim, "tensor"));
    const long long begin = as_i64(offsets.arr[0], "tensor");
    const long long end = as_i64(offsets.arr[1], "tensor");
    if (begin < 0 || end < begin) fail("tensor");
    if (data_off > std::numeric_limits<uint64_t>::max() - static_cast<uint64_t>(begin)) fail("tensor");
    entry.offset = data_off + static_cast<uint64_t>(begin);
    entry.nbytes = static_cast<uint64_t>(end - begin);
    const uint64_t width = entry.dtype == "F32" ? 4u : 2u;
    if (entry.nbytes != static_cast<uint64_t>(shape_product(entry.shape)) * width) fail("tensor");
    if (!tensors.emplace(field.first, std::move(entry)).second) fail("tensor");
  }
}

const Entry* find_tensor(const std::map<std::string, Entry>& tensors, const std::string& name) {
  auto it = tensors.find(name);
  if (it != tensors.end()) return &it->second;
  it = tensors.find("model." + name);
  if (it != tensors.end()) return &it->second;
  if (name.compare(0, 6, "model.") == 0) {
    it = tensors.find(name.substr(6));
    if (it != tensors.end()) return &it->second;
  }
  return nullptr;
}

std::vector<float> take_tensor(const std::map<std::string, Entry>& tensors, const std::string& name,
                               const std::vector<int>& shape) {
  const Entry* entry = find_tensor(tensors, name);
  if (!entry || entry->shape != shape) fail("tensor");
  return read_entry(*entry);
}

bool has_tensor(const std::map<std::string, Entry>& tensors, const std::string& name) {
  return find_tensor(tensors, name) != nullptr;
}

std::map<std::string, Entry> load_weights(const std::filesystem::path& dir) {
  std::map<std::string, Entry> tensors;
  const auto index_path = dir / "model.safetensors.index.json";
  if (std::filesystem::is_regular_file(index_path)) {
    const Json index = read_json(index_path);
    const Json& map = need_key(index, "weight_map", "model");
    if (map.type != Json::Type::Object || map.obj.empty()) fail("model");
    std::vector<std::string> shards;
    for (const auto& field : map.obj) {
      if (field.second.type != Json::Type::String || field.second.text.empty()) fail("json");
      const std::string& file = field.second.text;
      if (file.find('/') != std::string::npos || file.find('\\') != std::string::npos || file == "." ||
          file == "..") {
        fail("model");
      }
      if (std::find(shards.begin(), shards.end(), file) == shards.end()) shards.push_back(file);
    }
    for (const std::string& file : shards) load_shard(tensors, dir / file);
  } else if (std::filesystem::is_regular_file(dir / "model.safetensors")) {
    load_shard(tensors, dir / "model.safetensors");
  } else {
    fail("model");
  }
  return tensors;
}

int positive(const Json& cfg, const char* key) {
  const int value = as_i32(need_key(cfg, key, "config"), "config");
  if (value < 1) fail("config");
  return value;
}

std::vector<int> int_list(const Json* node) {
  std::vector<int> out;
  if (!node || node->type == Json::Type::Null) return out;
  if (node->type != Json::Type::Array) fail("config");
  for (const Json& item : node->arr) {
    const int value = as_i32(item, "config");
    if (value >= 0) out.push_back(value);
  }
  return out;
}

void check_optional_int(const Json& obj, const char* key, int want) {
  const Json* value = find_key(obj, key);
  if (!value || value->type == Json::Type::Null) return;
  if (as_i32(*value, "mel") != want) fail("mel");
}

float reflect_at(const std::vector<float>& samples, int index) {
  const int n = static_cast<int>(samples.size());
  if (n <= 0) throw std::invalid_argument("wav");
  if (n == 1) return samples[0];
  for (int spin = 0; spin < 64 && (index < 0 || index >= n); ++spin) {
    if (index < 0) index = -index;
    else index = 2 * n - 2 - index;
  }
  if (index < 0 || index >= n) throw std::invalid_argument("mel");
  return samples[static_cast<size_t>(index)];
}

double hz_to_mel(double hz) {
  constexpr double kMinLogHz = 1000.0;
  constexpr double kMinLogMel = 15.0;
  const double logstep = 27.0 / std::log(6.4);
  if (hz < kMinLogHz) return 3.0 * hz / 200.0;
  return kMinLogMel + std::log(hz / kMinLogHz) * logstep;
}

double mel_to_hz(double mel) {
  constexpr double kMinLogHz = 1000.0;
  constexpr double kMinLogMel = 15.0;
  const double logstep = std::log(6.4) / 27.0;
  if (mel < kMinLogMel) return 200.0 * mel / 3.0;
  return kMinLogHz * std::exp(logstep * (mel - kMinLogMel));
}

std::vector<double> mel_filters(int n_mels) {
  constexpr int kFreqs = kNfft / 2 + 1;
  std::vector<double> fft_freq(kFreqs);
  for (int bin = 0; bin < kFreqs; ++bin) {
    fft_freq[static_cast<size_t>(bin)] = static_cast<double>(bin) * (kSampleRate / 2.0) / (kFreqs - 1);
  }
  const double mel_min = hz_to_mel(0.0);
  const double mel_max = hz_to_mel(kSampleRate / 2.0);
  std::vector<double> edge(static_cast<size_t>(n_mels) + 2);
  for (int i = 0; i < n_mels + 2; ++i) {
    const double mel = mel_min + (mel_max - mel_min) * static_cast<double>(i) / static_cast<double>(n_mels + 1);
    edge[static_cast<size_t>(i)] = mel_to_hz(mel);
  }
  std::vector<double> filters(static_cast<size_t>(n_mels) * kFreqs, 0.0);
  for (int mel = 0; mel < n_mels; ++mel) {
    const double lower = edge[static_cast<size_t>(mel)];
    const double center = edge[static_cast<size_t>(mel) + 1];
    const double upper = edge[static_cast<size_t>(mel) + 2];
    const double enorm = 2.0 / (upper - lower);
    for (int bin = 0; bin < kFreqs; ++bin) {
      const double freq = fft_freq[static_cast<size_t>(bin)];
      const double down = (freq - lower) / (center - lower);
      const double up = (upper - freq) / (upper - center);
      const double weight = std::max(0.0, std::min(down, up));
      filters[static_cast<size_t>(mel) * kFreqs + static_cast<size_t>(bin)] = weight * enorm;
    }
  }
  return filters;
}

void conv1d(const float* input, int in_channels, int in_time, const float* weight, const float* bias,
            int out_channels, int kernel, int stride, int pad, std::vector<float>& output, int& out_time) {
  if (in_time < 1 || kernel < 1 || stride < 1) fail("mel");
  out_time = (in_time + 2 * pad - kernel) / stride + 1;
  if (out_time < 1) fail("mel");
  output.assign(static_cast<size_t>(out_channels) * static_cast<size_t>(out_time), 0.f);
  for (int oc = 0; oc < out_channels; ++oc) {
    for (int t = 0; t < out_time; ++t) {
      double sum = bias[oc];
      const int origin = t * stride - pad;
      for (int ic = 0; ic < in_channels; ++ic) {
        const float* w = weight + (static_cast<size_t>(oc) * in_channels + ic) * kernel;
        for (int k = 0; k < kernel; ++k) {
          const int ti = origin + k;
          if (ti < 0 || ti >= in_time) continue;
          sum += static_cast<double>(w[k]) * input[static_cast<size_t>(ic) * in_time + ti];
        }
      }
      output[static_cast<size_t>(oc) * out_time + t] = static_cast<float>(sum);
    }
  }
}

void gelu_inplace(std::vector<float>& values) {
  constexpr float kInvSqrt2 = 0.7071067811865476f;
  for (float& value : values) {
    value = 0.5f * value * (1.f + std::erf(value * kInvSqrt2));
  }
}

nn::Tensor upload(nn::Context& ctx, const std::vector<int>& shape, const std::vector<float>& data) {
  nn::Tensor tensor(ctx, shape, ctx.activation_dtype());
  if (tensor.numel() != static_cast<int64_t>(data.size())) fail("tensor");
  tensor.copy_from_host(data);
  ctx.synchronize();
  return tensor;
}

void add_into(std::vector<float>& acc, const nn::Tensor& delta) {
  const std::vector<float> extra = delta.to_host();
  if (extra.size() != acc.size()) fail("tensor");
  for (size_t i = 0; i < acc.size(); ++i) acc[i] += extra[i];
}

void store_param(nn::Layer& layer, const std::string& name, const std::vector<float>& data, nn::Context& ctx) {
  for (nn::NamedParam param : layer.parameters()) {
    if (param.name != name) continue;
    if (!param.value || param.value->numel() != static_cast<int64_t>(data.size())) fail("tensor");
    param.value->copy_from_host(data);
    ctx.synchronize();
    return;
  }
  fail("tensor");
}

void load_linear(nn::Linear& layer, const std::map<std::string, Entry>& weights, const std::string& prefix,
                 int out_features, int in_features, bool bias, nn::Context& ctx) {
  store_param(layer, "weight", take_tensor(weights, prefix + ".weight", {out_features, in_features}), ctx);
  if (bias) store_param(layer, "bias", take_tensor(weights, prefix + ".bias", {out_features}), ctx);
}

void load_norm(nn::LayerNorm& layer, const std::map<std::string, Entry>& weights, const std::string& prefix,
               int width, nn::Context& ctx) {
  store_param(layer, "weight", take_tensor(weights, prefix + ".weight", {width}), ctx);
  store_param(layer, "bias", take_tensor(weights, prefix + ".bias", {width}), ctx);
}

void load_mha(nn::MultiHeadAttention& attn, const std::map<std::string, Entry>& weights,
              const std::string& prefix, int width, nn::Context& ctx) {
  const char* pairs[4][2] = {{"q_proj", "q"}, {"k_proj", "k"}, {"v_proj", "v"}, {"out_proj", "out"}};
  for (const auto& pair : pairs) {
    store_param(attn, std::string(pair[1]) + ".weight",
                take_tensor(weights, prefix + "." + pair[0] + ".weight", {width, width}), ctx);
    store_param(attn, std::string(pair[1]) + ".bias",
                take_tensor(weights, prefix + "." + pair[0] + ".bias", {width}), ctx);
  }
}

struct EncLayer {
  nn::LayerNorm attn_ln;
  nn::MultiHeadAttention attn;
  nn::LayerNorm mlp_ln;
  nn::Linear fc1;
  nn::GELU gelu;
  nn::Linear fc2;

  EncLayer(nn::Context& ctx, int width, int heads, int feed, float eps, std::mt19937& rng)
      : attn_ln(ctx, width, eps),
        attn(ctx, width, heads, false, true, false, rng),
        mlp_ln(ctx, width, eps),
        fc1(ctx, width, feed, true, rng),
        gelu(ctx),
        fc2(ctx, feed, width, true, rng) {}
};

struct DecLayer {
  nn::LayerNorm self_ln;
  nn::MultiHeadAttention self_attn;
  nn::LayerNorm cross_ln;
  nn::Linear cq;
  nn::Linear ck;
  nn::Linear cv;
  nn::Linear co;
  nn::LayerNorm mlp_ln;
  nn::Linear fc1;
  nn::GELU gelu;
  nn::Linear fc2;
  std::vector<float> k_host;
  std::vector<float> v_host;

  DecLayer(nn::Context& ctx, int width, int heads, int feed, float eps, std::mt19937& rng)
      : self_ln(ctx, width, eps),
        self_attn(ctx, width, heads, true, true, false, rng),
        cross_ln(ctx, width, eps),
        cq(ctx, width, width, true, rng),
        ck(ctx, width, width, true, rng),
        cv(ctx, width, width, true, rng),
        co(ctx, width, width, true, rng),
        mlp_ln(ctx, width, eps),
        fc1(ctx, width, feed, true, rng),
        gelu(ctx),
        fc2(ctx, feed, width, true, rng) {}
};

void attend(const float* query, const float* key, const float* value, int heads, int dh, int time,
            float* out) {
  if (heads < 1 || dh < 1 || time < 1) fail("tensor");
  const double scale = 1.0 / std::sqrt(static_cast<double>(dh));
  std::vector<double> scores(static_cast<size_t>(time));
  for (int head = 0; head < heads; ++head) {
    const float* q = query + static_cast<size_t>(head) * dh;
    double peak = -1e300;
    for (int t = 0; t < time; ++t) {
      const float* k = key + (static_cast<size_t>(t) * heads + head) * dh;
      double dot = 0.0;
      for (int i = 0; i < dh; ++i) dot += static_cast<double>(q[i]) * k[i];
      scores[static_cast<size_t>(t)] = dot * scale;
      peak = std::max(peak, scores[static_cast<size_t>(t)]);
    }
    double sum = 0.0;
    for (int t = 0; t < time; ++t) {
      scores[static_cast<size_t>(t)] = std::exp(scores[static_cast<size_t>(t)] - peak);
      sum += scores[static_cast<size_t>(t)];
    }
    if (!(sum > 0.0) || !std::isfinite(sum)) fail("logits");
    float* dest = out + static_cast<size_t>(head) * dh;
    for (int i = 0; i < dh; ++i) dest[i] = 0.f;
    for (int t = 0; t < time; ++t) {
      const float weight = static_cast<float>(scores[static_cast<size_t>(t)] / sum);
      const float* v = value + (static_cast<size_t>(t) * heads + head) * dh;
      for (int i = 0; i < dh; ++i) dest[i] += weight * v[i];
    }
  }
}

std::vector<float> resample(const std::vector<float>& in, int src, int dst) {
  if (src <= 0 || dst <= 0) throw std::invalid_argument("sample_rate");
  if (src == dst) return in;
  if (in.empty()) return {};
  const double out_n_d = static_cast<double>(in.size()) * static_cast<double>(dst) / static_cast<double>(src);
  if (!(out_n_d >= 1.0) || out_n_d > static_cast<double>(std::numeric_limits<int>::max())) {
    throw std::invalid_argument("wave");
  }
  const size_t out_n = static_cast<size_t>(std::llround(out_n_d));
  std::vector<float> out(out_n);
  const size_t last = in.size() - 1;
  for (size_t i = 0; i < out_n; ++i) {
    const double pos = static_cast<double>(i) * static_cast<double>(src) / static_cast<double>(dst);
    size_t i0 = static_cast<size_t>(pos);
    if (i0 > last) i0 = last;
    const size_t i1 = std::min(i0 + 1, last);
    const double frac = pos - static_cast<double>(i0);
    out[i] = static_cast<float>((1.0 - frac) * in[i0] + frac * in[i1]);
  }
  return out;
}

int32_t one_id(const HfTokenizer& tok, const std::string& text) {
  std::vector<int32_t> ids;
  try {
    ids = tok.encode(text);
  } catch (const std::runtime_error&) {
    fail("tokenizer");
  }
  if (ids.size() != 1) fail("tokenizer");
  if (tok.decode(ids) != text) fail("tokenizer");
  return ids[0];
}

std::optional<int32_t> maybe_id(const HfTokenizer& tok, const std::string& text) {
  try {
    const std::vector<int32_t> ids = tok.encode(text);
    if (ids.size() == 1 && tok.decode(ids) == text) return ids[0];
  } catch (const std::exception&) {
  }
  return std::nullopt;
}

bool special_text(const std::string& text) {
  return text.size() >= 4 && text[0] == '<' && text[1] == '|' && text[text.size() - 2] == '|' &&
         text.back() == '>';
}

void write_bytes(const std::filesystem::path& path, const std::string& bytes) {
  std::ofstream out(path, std::ios::binary);
  if (!out) fail("model");
  out.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
  if (!out) fail("model");
}

struct NamedWeight {
  std::string name;
  std::vector<int> shape;
  std::vector<float> data;
};

void add_weight(std::vector<NamedWeight>& weights, const std::string& name, const std::vector<int>& shape,
                float fill) {
  const int64_t n = shape_product(shape);
  weights.push_back(NamedWeight{name, shape, std::vector<float>(static_cast<size_t>(n), fill)});
}

NamedWeight& find_weight(std::vector<NamedWeight>& weights, const std::string& name) {
  for (NamedWeight& weight : weights) {
    if (weight.name == name) return weight;
  }
  fail("tensor");
}

void write_safetensors(const std::filesystem::path& path, const std::vector<NamedWeight>& weights) {
  std::ostringstream header;
  header << '{';
  uint64_t cursor = 0;
  for (size_t i = 0; i < weights.size(); ++i) {
    if (i) header << ',';
    const uint64_t nbytes = static_cast<uint64_t>(weights[i].data.size()) * 4u;
    header << '"' << weights[i].name << "\":{\"dtype\":\"F32\",\"shape\":[";
    for (size_t dim = 0; dim < weights[i].shape.size(); ++dim) {
      if (dim) header << ',';
      header << weights[i].shape[dim];
    }
    header << "],\"data_offsets\":[" << cursor << ',' << (cursor + nbytes) << "]}";
    cursor += nbytes;
  }
  header << '}';
  const std::string text = header.str();
  std::ofstream out(path, std::ios::binary);
  if (!out) fail("model");
  unsigned char len_bytes[8] = {};
  const uint64_t header_len = text.size();
  for (int i = 0; i < 8; ++i) len_bytes[i] = static_cast<unsigned char>((header_len >> (8 * i)) & 0xffu);
  out.write(reinterpret_cast<char*>(len_bytes), 8);
  out.write(text.data(), static_cast<std::streamsize>(text.size()));
  for (const NamedWeight& weight : weights) {
    out.write(reinterpret_cast<const char*>(weight.data.data()),
              static_cast<std::streamsize>(weight.data.size() * sizeof(float)));
  }
  if (!out) fail("model");
}

}  // namespace

Mel log_mel(const std::vector<float>& samples, int n_mels) {
  if (n_mels < 1 || n_mels > kMaxMels) throw std::invalid_argument("mel");
  if (samples.empty()) throw std::invalid_argument("wav");
  for (float sample : samples) {
    if (!std::isfinite(sample)) throw std::invalid_argument("wave");
  }
  if (samples.size() / static_cast<size_t>(kHop) > static_cast<size_t>(std::numeric_limits<int>::max())) {
    throw std::invalid_argument("mel");
  }
  // Centered STFT, then drop the last frame. A multiple of kHop keeps kHop-many samples per frame.
  const int frames = static_cast<int>(samples.size() / static_cast<size_t>(kHop));
  if (frames < 1) throw std::invalid_argument("mel");
  constexpr int kFreqs = kNfft / 2 + 1;
  std::vector<double> window(kNfft);
  for (int i = 0; i < kNfft; ++i) {
    window[static_cast<size_t>(i)] = 0.5 - 0.5 * std::cos(2.0 * kPi * static_cast<double>(i) / kNfft);
  }
  std::vector<double> cos_table(static_cast<size_t>(kFreqs) * kNfft);
  std::vector<double> sin_table(static_cast<size_t>(kFreqs) * kNfft);
  for (int bin = 0; bin < kFreqs; ++bin) {
    for (int t = 0; t < kNfft; ++t) {
      const double angle = -2.0 * kPi * bin * t / static_cast<double>(kNfft);
      cos_table[static_cast<size_t>(bin) * kNfft + t] = std::cos(angle);
      sin_table[static_cast<size_t>(bin) * kNfft + t] = std::sin(angle);
    }
  }
  const std::vector<double> filters = mel_filters(n_mels);
  Mel mel;
  mel.n_mels = n_mels;
  mel.frames = frames;
  mel.value.assign(static_cast<size_t>(n_mels) * static_cast<size_t>(frames), 0.f);
  std::vector<double> power(kFreqs);
  std::vector<double> column(static_cast<size_t>(n_mels));
  double peak = -1e300;
  for (int frame = 0; frame < frames; ++frame) {
    const int origin = frame * kHop - kNfft / 2;
    for (int bin = 0; bin < kFreqs; ++bin) {
      double real = 0.0;
      double imag = 0.0;
      const double* cos_row = cos_table.data() + static_cast<size_t>(bin) * kNfft;
      const double* sin_row = sin_table.data() + static_cast<size_t>(bin) * kNfft;
      for (int t = 0; t < kNfft; ++t) {
        const double x = static_cast<double>(reflect_at(samples, origin + t)) * window[static_cast<size_t>(t)];
        real += x * cos_row[t];
        imag += x * sin_row[t];
      }
      power[static_cast<size_t>(bin)] = real * real + imag * imag;
    }
    for (int band = 0; band < n_mels; ++band) {
      double sum = 0.0;
      const double* filter = filters.data() + static_cast<size_t>(band) * kFreqs;
      for (int bin = 0; bin < kFreqs; ++bin) sum += filter[bin] * power[static_cast<size_t>(bin)];
      const double value = std::log10(std::max(sum, 1e-10));
      column[static_cast<size_t>(band)] = value;
      peak = std::max(peak, value);
    }
    for (int band = 0; band < n_mels; ++band) {
      mel.value[static_cast<size_t>(band) * frames + frame] = static_cast<float>(column[static_cast<size_t>(band)]);
    }
  }
  const double floor = peak - 8.0;
  for (float& value : mel.value) {
    const double scaled = (std::max(static_cast<double>(value), floor) + 4.0) / 4.0;
    value = static_cast<float>(scaled);
  }
  return mel;
}

int conv_frames(int mel_frames) {
  if (mel_frames < 1) throw std::invalid_argument("mel");
  return (mel_frames - 1) / 2 + 1;
}

bool is_whisper_directory(const std::filesystem::path& dir) {
  try {
    if (!std::filesystem::is_regular_file(dir / "config.json")) return false;
    const Json root = read_json(dir / "config.json");
    const Json* kind = find_key(root, "model_type");
    return kind && kind->type == Json::Type::String && kind->text == "whisper";
  } catch (const std::exception&) {
    return false;
  }
}

struct Model::Impl {
  nn::Context* ctx = nullptr;
  int width = 0;
  int enc_heads = 0;
  int dec_heads = 0;
  int dec_dh = 0;
  int n_mels = 0;
  int max_source = 0;
  int max_target = 0;
  int vocab = 0;
  int chunk_samples = 0;
  bool scale = false;
  int eos = -1;
  int sot = -1;
  int notime = -1;
  int translate = -1;
  std::unique_ptr<HfTokenizer> tok;
  std::vector<float> conv1_w;
  std::vector<float> conv1_b;
  std::vector<float> conv2_w;
  std::vector<float> conv2_b;
  std::vector<float> enc_pos;
  std::vector<float> dec_pos;
  std::vector<std::unique_ptr<EncLayer>> encoder;
  std::unique_ptr<nn::LayerNorm> enc_ln;
  std::unique_ptr<nn::Embedding> tokens;
  std::vector<std::unique_ptr<DecLayer>> decoder;
  std::unique_ptr<nn::LayerNorm> dec_ln;
  std::unique_ptr<nn::Linear> proj;
  std::vector<char> ban;
  std::vector<int> begin_ban;

  std::vector<float> embed_id(int32_t id) const {
    if (id < 0 || id >= vocab) throw std::invalid_argument("prompt");
    nn::IndexTensor index(*ctx, {1, 1});
    const int64_t value = id;
    index.copy_from_host(&value, 1);
    const std::vector<float> row = tokens->forward_indices(index).to_host();
    if (row.size() != static_cast<size_t>(width)) fail("tensor");
    return row;
  }

  nn::Tensor encode(const std::vector<float>& samples) {
    const Mel mel = log_mel(samples, n_mels);
    std::vector<float> hidden;
    int time = 0;
    conv1d(mel.value.data(), n_mels, mel.frames, conv1_w.data(), conv1_b.data(), width, 3, 1, 1, hidden, time);
    gelu_inplace(hidden);
    std::vector<float> strided;
    int out_time = 0;
    conv1d(hidden.data(), width, time, conv2_w.data(), conv2_b.data(), width, 3, 2, 1, strided, out_time);
    gelu_inplace(strided);
    if (out_time != max_source) fail("mel");
    std::vector<float> sequence(static_cast<size_t>(out_time) * static_cast<size_t>(width));
    for (int t = 0; t < out_time; ++t) {
      for (int c = 0; c < width; ++c) {
        sequence[static_cast<size_t>(t) * width + c] =
            strided[static_cast<size_t>(c) * out_time + t] + enc_pos[static_cast<size_t>(t) * width + c];
      }
    }
    nn::Tensor x = upload(*ctx, {1, out_time, width}, sequence);
    for (const std::unique_ptr<EncLayer>& layer : encoder) {
      std::vector<float> residual = x.to_host();
      add_into(residual, layer->attn.forward(layer->attn_ln.forward(x)));
      x = upload(*ctx, x.shape(), residual);
      residual = x.to_host();
      add_into(residual, layer->fc2.forward(layer->gelu.forward(layer->fc1.forward(layer->mlp_ln.forward(x)))));
      x = upload(*ctx, x.shape(), residual);
    }
    return upload(*ctx, {1, out_time, width}, enc_ln->forward(x).to_host());
  }

  std::vector<float> step(int32_t id, std::vector<nn::MultiHeadAttention::Cache>& caches, int enc_time,
                          bool want_logits) {
    if (caches.empty() || caches[0].t < 0 || caches[0].t >= max_target) fail("model");
    const int pos = caches[0].t;
    std::vector<float> hidden = embed_id(id);
    if (scale) {
      const float factor = std::sqrt(static_cast<float>(width));
      for (float& value : hidden) value *= factor;
    }
    for (int c = 0; c < width; ++c) hidden[static_cast<size_t>(c)] += dec_pos[static_cast<size_t>(pos) * width + c];
    nn::Tensor x = upload(*ctx, {1, 1, width}, hidden);
    for (size_t layer_i = 0; layer_i < decoder.size(); ++layer_i) {
      DecLayer& layer = *decoder[layer_i];
      std::vector<float> residual = x.to_host();
      add_into(residual, layer.self_attn.forward_cached(layer.self_ln.forward(x), caches[layer_i]));
      x = upload(*ctx, {1, 1, width}, residual);

      residual = x.to_host();
      const std::vector<float> query = layer.cq.forward(layer.cross_ln.forward(x)).to_host();
      if (query.size() != static_cast<size_t>(width)) fail("tensor");
      std::vector<float> mixed(static_cast<size_t>(width));
      attend(query.data(), layer.k_host.data(), layer.v_host.data(), dec_heads, dec_dh, enc_time, mixed.data());
      nn::Tensor mixed_t = upload(*ctx, {1, 1, width}, mixed);
      add_into(residual, layer.co.forward(mixed_t));
      x = upload(*ctx, {1, 1, width}, residual);

      residual = x.to_host();
      add_into(residual, layer.fc2.forward(layer.gelu.forward(layer.fc1.forward(layer.mlp_ln.forward(x)))));
      x = upload(*ctx, {1, 1, width}, residual);
    }
    if (!want_logits) return {};
    const std::vector<float> logits = proj->forward(dec_ln->forward(x)).to_host();
    if (logits.size() != static_cast<size_t>(vocab)) fail("logits");
    for (float value : logits) {
      if (!std::isfinite(value)) fail("logits");
    }
    return logits;
  }

  int argmax_of(const std::vector<float>& logits, const std::vector<char>& mask) const {
    int best = -1;
    float best_value = -std::numeric_limits<float>::infinity();
    for (int id = 0; id < vocab; ++id) {
      if (!mask.empty() && mask[static_cast<size_t>(id)]) continue;
      const float value = logits[static_cast<size_t>(id)];
      if (best < 0 || value > best_value) {
        best = id;
        best_value = value;
      }
    }
    if (best < 0) fail("logits");
    return best;
  }

  std::string transcribe_chunk(const std::vector<float>& samples, const Config& cfg) {
    const nn::Tensor memory = encode(samples);
    const int enc_time = memory.shape()[1];
    for (const std::unique_ptr<DecLayer>& layer : decoder) {
      layer->k_host = layer->ck.forward(memory).to_host();
      layer->v_host = layer->cv.forward(memory).to_host();
      if (layer->k_host.size() != static_cast<size_t>(enc_time) * static_cast<size_t>(width) ||
          layer->v_host.size() != layer->k_host.size()) {
        fail("tensor");
      }
    }
    // Cache holds tensors, so it has no default constructor. reset_cache replaces the placeholders.
    std::vector<nn::MultiHeadAttention::Cache> caches;
    caches.reserve(decoder.size());
    for (size_t i = 0; i < decoder.size(); ++i) {
      nn::MultiHeadAttention::Cache cache{nn::Tensor(*ctx, {1, 1, 1, 1}), nn::Tensor(*ctx, {1, 1, 1, 1}), 0};
      decoder[i]->self_attn.reset_cache(cache, 1, max_target);
      caches.push_back(std::move(cache));
    }

    const bool detect = cfg.language == "auto";
    int language = -1;
    if (!detect) {
      const std::string token = "<|" + cfg.language + "|>";
      if (const std::optional<int32_t> id = maybe_id(*tok, token)) language = *id;
      else if (cfg.language != "en") throw std::invalid_argument("language");
    }
    const std::string task_token = cfg.task == "translate" ? "<|translate|>" : "<|transcribe|>";
    int task = -1;
    try {
      task = one_id(*tok, task_token);
    } catch (const std::runtime_error&) {
      throw std::invalid_argument("task");
    }

    auto run = [&](int32_t id, bool want) { return step(id, caches, enc_time, want); };
    std::vector<float> logits;
    if (detect) {
      logits = run(sot, true);
      if (translate <= sot + 1) throw std::invalid_argument("language");
      std::vector<char> only(static_cast<size_t>(vocab), 1);
      for (int id = sot + 1; id < translate; ++id) only[static_cast<size_t>(id)] = 0;
      language = argmax_of(logits, only);
      run(language, false);
    } else {
      run(sot, false);
      if (language >= 0) run(language, false);
    }
    run(task, false);
    logits = run(notime, true);

    const int used = caches[0].t;
    const int room = max_target - used;
    if (room < 1) fail("model");
    int limit = cfg.max_new_tokens == 0 ? room : cfg.max_new_tokens;
    if (limit > room) limit = room;
    std::vector<char> first = ban;
    for (int id : begin_ban) {
      if (id >= 0 && id < vocab) first[static_cast<size_t>(id)] = 1;
    }
    std::vector<int32_t> generated;
    for (int n = 0; n < limit; ++n) {
      const int id = argmax_of(logits, n == 0 ? first : ban);
      if (id == eos) break;
      const std::string piece = tok->decode({id});
      if (special_text(piece)) break;
      generated.push_back(id);
      if (n + 1 == limit) break;
      logits = run(id, true);
    }
    return tok->decode(generated);
  }

  std::string transcribe(const speech::Wave& wave, Config cfg) {
    if (cfg.task != "transcribe" && cfg.task != "translate") throw std::invalid_argument("task");
    if (cfg.max_new_tokens < 0) throw std::invalid_argument("max_new_tokens");
    if (cfg.language != "auto") {
      if (cfg.language.size() < 2 || cfg.language.size() > 3) throw std::invalid_argument("language");
      for (char c : cfg.language) {
        if (c < 'a' || c > 'z') throw std::invalid_argument("language");
      }
    }
    if (wave.sample_rate <= 0) throw std::invalid_argument("sample_rate");
    if (wave.samples.empty()) throw std::invalid_argument("wav");
    for (float sample : wave.samples) {
      if (!std::isfinite(sample)) throw std::invalid_argument("wave");
    }
    const std::vector<float> audio = resample(wave.samples, wave.sample_rate, kSampleRate);
    if (audio.empty()) throw std::invalid_argument("wav");
    std::string text;
    for (size_t offset = 0; offset < audio.size();) {
      std::vector<float> window(static_cast<size_t>(chunk_samples), 0.f);
      const size_t n = std::min(audio.size() - offset, static_cast<size_t>(chunk_samples));
      std::copy(audio.begin() + static_cast<std::ptrdiff_t>(offset),
                audio.begin() + static_cast<std::ptrdiff_t>(offset + n), window.begin());
      text += transcribe_chunk(window, cfg);
      offset += n;
    }
    if (!text.empty() && text[0] == ' ') text.erase(text.begin());
    return text;
  }
};

Model::Model(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
Model::~Model() = default;

std::unique_ptr<Model> Model::load(nn::Context& ctx, const std::filesystem::path& dir) {
  if (!std::filesystem::is_directory(dir)) fail("model");
  const Json cfg = read_json(dir / "config.json");
  if (cfg.type != Json::Type::Object) fail("json");
  const Json& kind = need_key(cfg, "model_type", "architecture");
  if (kind.type != Json::Type::String || kind.text != "whisper") fail("architecture");
  if (const Json* activation = find_key(cfg, "activation_function")) {
    if (activation->type != Json::Type::String || activation->text != "gelu") fail("architecture");
  }

  const int width = positive(cfg, "d_model");
  const int enc_layers = positive(cfg, "encoder_layers");
  const int dec_layers = positive(cfg, "decoder_layers");
  const int enc_heads = positive(cfg, "encoder_attention_heads");
  const int dec_heads = positive(cfg, "decoder_attention_heads");
  const int enc_ff = positive(cfg, "encoder_ffn_dim");
  const int dec_ff = positive(cfg, "decoder_ffn_dim");
  const int n_mels = positive(cfg, "num_mel_bins");
  const int max_source = positive(cfg, "max_source_positions");
  const int max_target = positive(cfg, "max_target_positions");
  const int vocab = positive(cfg, "vocab_size");
  if (n_mels > kMaxMels || width % enc_heads != 0 || width % dec_heads != 0) fail("architecture");
  if (width > std::numeric_limits<int>::max() / std::max(enc_ff, dec_ff) ||
      vocab > std::numeric_limits<int>::max() / width ||
      max_source > std::numeric_limits<int>::max() / (kHop * 2)) {
    fail("config");
  }
  float eps = 1e-5f;
  if (const Json* value = find_key(cfg, "layer_norm_eps")) {
    const double parsed = as_f64(*value, "config");
    if (!(parsed > 0.0) || !std::isfinite(parsed)) fail("config");
    eps = static_cast<float>(parsed);
  }
  bool scale = false;
  if (const Json* value = find_key(cfg, "scale_embedding")) {
    if (value->type != Json::Type::Bool) fail("config");
    scale = value->b;
  }
  if (std::filesystem::is_regular_file(dir / "preprocessor_config.json")) {
    const Json prep = read_json(dir / "preprocessor_config.json");
    if (prep.type != Json::Type::Object) fail("json");
    check_optional_int(prep, "n_fft", kNfft);
    check_optional_int(prep, "hop_length", kHop);
    check_optional_int(prep, "sampling_rate", kSampleRate);
    check_optional_int(prep, "feature_size", n_mels);
    const int window = kHop * 2 * max_source;
    check_optional_int(prep, "n_samples", window);
    if (const Json* chunk = find_key(prep, "chunk_length")) {
      if (chunk->type != Json::Type::Null) {
        const int seconds = as_i32(*chunk, "mel");
        if (seconds < 1 || seconds > std::numeric_limits<int>::max() / kSampleRate ||
            seconds * kSampleRate != window) {
          fail("mel");
        }
      }
    }
  }

  std::unique_ptr<HfTokenizer> tok;
  try {
    tok = HfTokenizer::load(dir);
  } catch (const std::invalid_argument&) {
    fail("tokenizer");
  }
  if (!tok || tok->vocab_size() != vocab) fail("tokenizer");
  const int eos = one_id(*tok, "<|endoftext|>");
  const int sot = one_id(*tok, "<|startoftranscript|>");
  const int notime = one_id(*tok, "<|notimestamps|>");
  const int translate = one_id(*tok, "<|translate|>");
  if (const Json* value = find_key(cfg, "eos_token_id")) {
    if (value->type != Json::Type::Null && as_i32(*value, "tokenizer") != eos) fail("tokenizer");
  }
  if (const Json* value = find_key(cfg, "decoder_start_token_id")) {
    if (value->type != Json::Type::Null && as_i32(*value, "tokenizer") != sot) fail("tokenizer");
  }

  std::vector<int> suppress = int_list(find_key(cfg, "suppress_tokens"));
  std::vector<int> begin_ban = int_list(find_key(cfg, "begin_suppress_tokens"));
  if (suppress.empty() && begin_ban.empty() && std::filesystem::is_regular_file(dir / "generation_config.json")) {
    const Json gen = read_json(dir / "generation_config.json");
    if (gen.type != Json::Type::Object) fail("json");
    suppress = int_list(find_key(gen, "suppress_tokens"));
    begin_ban = int_list(find_key(gen, "begin_suppress_tokens"));
  }
  for (const char* name : {"<|startoftranscript|>", "<|translate|>", "<|transcribe|>", "<|notimestamps|>",
                           "<|startoflm|>", "<|startofprev|>"}) {
    if (const std::optional<int32_t> id = maybe_id(*tok, name)) suppress.push_back(*id);
  }
  if (const std::optional<int32_t> stamp = maybe_id(*tok, "<|0.00|>")) {
    for (int id = *stamp; id < vocab; ++id) suppress.push_back(id);
  }
  std::vector<char> ban(static_cast<size_t>(vocab), 0);
  for (int id : suppress) {
    if (id == eos) continue;
    if (id < 0 || id >= vocab) fail("config");
    ban[static_cast<size_t>(id)] = 1;
  }
  for (int id : begin_ban) {
    if (id < 0 || id >= vocab) fail("config");
  }

  const std::map<std::string, Entry> weights = load_weights(dir);
  std::mt19937 rng(1);
  auto impl = std::make_unique<Impl>();
  impl->ctx = &ctx;
  impl->width = width;
  impl->enc_heads = enc_heads;
  impl->dec_heads = dec_heads;
  impl->dec_dh = width / dec_heads;
  impl->n_mels = n_mels;
  impl->max_source = max_source;
  impl->max_target = max_target;
  impl->vocab = vocab;
  impl->chunk_samples = kHop * 2 * max_source;
  impl->scale = scale;
  impl->eos = eos;
  impl->sot = sot;
  impl->notime = notime;
  impl->translate = translate;
  impl->tok = std::move(tok);
  impl->ban = std::move(ban);
  impl->begin_ban = std::move(begin_ban);
  impl->conv1_w = take_tensor(weights, "encoder.conv1.weight", {width, n_mels, 3});
  impl->conv1_b = take_tensor(weights, "encoder.conv1.bias", {width});
  impl->conv2_w = take_tensor(weights, "encoder.conv2.weight", {width, width, 3});
  impl->conv2_b = take_tensor(weights, "encoder.conv2.bias", {width});
  impl->enc_pos = take_tensor(weights, "encoder.embed_positions.weight", {max_source, width});
  impl->dec_pos = take_tensor(weights, "decoder.embed_positions.weight", {max_target, width});
  impl->encoder.reserve(static_cast<size_t>(enc_layers));
  for (int layer = 0; layer < enc_layers; ++layer) {
    auto block = std::make_unique<EncLayer>(ctx, width, enc_heads, enc_ff, eps, rng);
    const std::string prefix = "encoder.layers." + std::to_string(layer);
    load_mha(block->attn, weights, prefix + ".self_attn", width, ctx);
    load_norm(block->attn_ln, weights, prefix + ".self_attn_layer_norm", width, ctx);
    load_linear(block->fc1, weights, prefix + ".fc1", enc_ff, width, true, ctx);
    load_linear(block->fc2, weights, prefix + ".fc2", width, enc_ff, true, ctx);
    load_norm(block->mlp_ln, weights, prefix + ".final_layer_norm", width, ctx);
    block->attn_ln.set_training(false);
    block->attn.set_training(false);
    block->mlp_ln.set_training(false);
    block->fc1.set_training(false);
    block->gelu.set_training(false);
    block->fc2.set_training(false);
    impl->encoder.push_back(std::move(block));
  }
  impl->enc_ln = std::make_unique<nn::LayerNorm>(ctx, width, eps);
  load_norm(*impl->enc_ln, weights, "encoder.layer_norm", width, ctx);
  impl->enc_ln->set_training(false);
  impl->tokens = std::make_unique<nn::Embedding>(ctx, vocab, width, rng);
  store_param(*impl->tokens, "weight", take_tensor(weights, "decoder.embed_tokens.weight", {vocab, width}), ctx);
  impl->tokens->set_training(false);
  impl->decoder.reserve(static_cast<size_t>(dec_layers));
  for (int layer = 0; layer < dec_layers; ++layer) {
    auto block = std::make_unique<DecLayer>(ctx, width, dec_heads, dec_ff, eps, rng);
    const std::string prefix = "decoder.layers." + std::to_string(layer);
    load_mha(block->self_attn, weights, prefix + ".self_attn", width, ctx);
    load_norm(block->self_ln, weights, prefix + ".self_attn_layer_norm", width, ctx);
    load_linear(block->cq, weights, prefix + ".encoder_attn.q_proj", width, width, true, ctx);
    load_linear(block->ck, weights, prefix + ".encoder_attn.k_proj", width, width, true, ctx);
    load_linear(block->cv, weights, prefix + ".encoder_attn.v_proj", width, width, true, ctx);
    load_linear(block->co, weights, prefix + ".encoder_attn.out_proj", width, width, true, ctx);
    load_norm(block->cross_ln, weights, prefix + ".encoder_attn_layer_norm", width, ctx);
    load_linear(block->fc1, weights, prefix + ".fc1", dec_ff, width, true, ctx);
    load_linear(block->fc2, weights, prefix + ".fc2", width, dec_ff, true, ctx);
    load_norm(block->mlp_ln, weights, prefix + ".final_layer_norm", width, ctx);
    block->self_ln.set_training(false);
    block->self_attn.set_training(false);
    block->cross_ln.set_training(false);
    block->cq.set_training(false);
    block->ck.set_training(false);
    block->cv.set_training(false);
    block->co.set_training(false);
    block->mlp_ln.set_training(false);
    block->fc1.set_training(false);
    block->gelu.set_training(false);
    block->fc2.set_training(false);
    impl->decoder.push_back(std::move(block));
  }
  impl->dec_ln = std::make_unique<nn::LayerNorm>(ctx, width, eps);
  load_norm(*impl->dec_ln, weights, "decoder.layer_norm", width, ctx);
  impl->dec_ln->set_training(false);
  impl->proj = std::make_unique<nn::Linear>(ctx, width, vocab, false, rng);
  if (has_tensor(weights, "proj_out.weight")) {
    store_param(*impl->proj, "weight", take_tensor(weights, "proj_out.weight", {vocab, width}), ctx);
  } else {
    store_param(*impl->proj, "weight", take_tensor(weights, "decoder.embed_tokens.weight", {vocab, width}), ctx);
  }
  impl->proj->set_training(false);
  return std::unique_ptr<Model>(new Model(std::move(impl)));
}

std::string Model::transcribe(const speech::Wave& wave, Config cfg) { return impl_->transcribe(wave, cfg); }

namespace {

constexpr int kTinyWidth = 4;
constexpr int kTinyHeads = 2;
constexpr int kTinyFeed = 8;
constexpr int kTinyMels = 4;
constexpr int kTinySource = 2;
constexpr int kTinyTarget = 8;
constexpr int kTinyVocab = 8;

void plant_snapshot(const std::filesystem::path& dir) {
  std::filesystem::create_directories(dir);
  write_bytes(dir / "config.json",
              "{\n"
              "  \"model_type\": \"whisper\",\n"
              "  \"activation_function\": \"gelu\",\n"
              "  \"d_model\": 4,\n"
              "  \"encoder_layers\": 1,\n"
              "  \"decoder_layers\": 1,\n"
              "  \"encoder_attention_heads\": 2,\n"
              "  \"decoder_attention_heads\": 2,\n"
              "  \"encoder_ffn_dim\": 8,\n"
              "  \"decoder_ffn_dim\": 8,\n"
              "  \"num_mel_bins\": 4,\n"
              "  \"max_source_positions\": 2,\n"
              "  \"max_target_positions\": 8,\n"
              "  \"vocab_size\": 8,\n"
              "  \"scale_embedding\": false,\n"
              "  \"eos_token_id\": 0,\n"
              "  \"decoder_start_token_id\": 1\n"
              "}\n");
  write_bytes(dir / "preprocessor_config.json",
              "{\n"
              "  \"feature_size\": 4,\n"
              "  \"sampling_rate\": 16000,\n"
              "  \"hop_length\": 160,\n"
              "  \"n_fft\": 400,\n"
              "  \"n_samples\": 640\n"
              "}\n");
  write_bytes(dir / "tokenizer.json",
              "{\n"
              "  \"model\": {\n"
              "    \"type\": \"BPE\",\n"
              "    \"dropout\": null,\n"
              "    \"unk_token\": null,\n"
              "    \"continuing_subword_prefix\": \"\",\n"
              "    \"end_of_word_suffix\": \"\",\n"
              "    \"fuse_unk\": false,\n"
              "    \"byte_fallback\": false,\n"
              "    \"vocab\": {\"!\": 0},\n"
              "    \"merges\": []\n"
              "  },\n"
              "  \"added_tokens\": [\n"
              "    {\"id\": 0, \"content\": \"<|endoftext|>\", \"lstrip\": false, \"rstrip\": false, \"single_word\": false},\n"
              "    {\"id\": 1, \"content\": \"<|startoftranscript|>\", \"lstrip\": false, \"rstrip\": false, \"single_word\": false},\n"
              "    {\"id\": 2, \"content\": \"<|en|>\", \"lstrip\": false, \"rstrip\": false, \"single_word\": false},\n"
              "    {\"id\": 3, \"content\": \"<|transcribe|>\", \"lstrip\": false, \"rstrip\": false, \"single_word\": false},\n"
              "    {\"id\": 4, \"content\": \"<|translate|>\", \"lstrip\": false, \"rstrip\": false, \"single_word\": false},\n"
              "    {\"id\": 5, \"content\": \"hi\", \"lstrip\": false, \"rstrip\": false, \"single_word\": false},\n"
              "    {\"id\": 6, \"content\": \"<|notimestamps|>\", \"lstrip\": false, \"rstrip\": false, \"single_word\": false},\n"
              "    {\"id\": 7, \"content\": \"<|0.00|>\", \"lstrip\": false, \"rstrip\": false, \"single_word\": false}\n"
              "  ],\n"
              "  \"pre_tokenizer\": {\"type\": \"ByteLevel\", \"add_prefix_space\": false, \"use_regex\": true},\n"
              "  \"decoder\": {\"type\": \"ByteLevel\", \"add_prefix_space\": false}\n"
              "}\n");

  std::vector<NamedWeight> weights;
  auto zeros = [&](const std::string& name, std::vector<int> shape) {
    add_weight(weights, name, shape, 0.f);
  };
  auto ones = [&](const std::string& name) { add_weight(weights, name, {kTinyWidth}, 1.f); };
  auto bias = [&](const std::string& name, int n) { add_weight(weights, name, {n}, 0.f); };
  auto square = [&](const std::string& name) { zeros(name, {kTinyWidth, kTinyWidth}); };
  zeros("encoder.conv1.weight", {kTinyWidth, kTinyMels, 3});
  bias("encoder.conv1.bias", kTinyWidth);
  zeros("encoder.conv2.weight", {kTinyWidth, kTinyWidth, 3});
  bias("encoder.conv2.bias", kTinyWidth);
  zeros("encoder.embed_positions.weight", {kTinySource, kTinyWidth});
  zeros("decoder.embed_positions.weight", {kTinyTarget, kTinyWidth});
  zeros("decoder.embed_tokens.weight", {kTinyVocab, kTinyWidth});
  zeros("proj_out.weight", {kTinyVocab, kTinyWidth});
  const char* blocks[] = {"encoder.layers.0", "decoder.layers.0"};
  for (const char* block : blocks) {
    const std::string base(block);
    for (const char* proj : {"q_proj", "k_proj", "v_proj", "out_proj"}) {
      square(base + ".self_attn." + proj + ".weight");
      bias(base + ".self_attn." + proj + ".bias", kTinyWidth);
    }
    ones(base + ".self_attn_layer_norm.weight");
    bias(base + ".self_attn_layer_norm.bias", kTinyWidth);
    zeros(base + ".fc1.weight", {kTinyFeed, kTinyWidth});
    bias(base + ".fc1.bias", kTinyFeed);
    zeros(base + ".fc2.weight", {kTinyWidth, kTinyFeed});
    bias(base + ".fc2.bias", kTinyWidth);
    ones(base + ".final_layer_norm.weight");
    bias(base + ".final_layer_norm.bias", kTinyWidth);
  }
  for (const char* proj : {"q_proj", "k_proj", "v_proj", "out_proj"}) {
    square(std::string("decoder.layers.0.encoder_attn.") + proj + ".weight");
    bias(std::string("decoder.layers.0.encoder_attn.") + proj + ".bias", kTinyWidth);
  }
  ones("decoder.layers.0.encoder_attn_layer_norm.weight");
  bias("decoder.layers.0.encoder_attn_layer_norm.bias", kTinyWidth);
  ones("encoder.layer_norm.weight");
  bias("encoder.layer_norm.bias", kTinyWidth);
  ones("decoder.layer_norm.weight");
  bias("decoder.layer_norm.bias", kTinyWidth);
  // <|notimestamps|> embeds to a positive axis. "hi" embeds to the opposite axis.
  // The output row for "hi" reads that axis, so the next step falls through to eos.
  find_weight(weights, "decoder.embed_tokens.weight").data[6 * kTinyWidth] = 1.f;
  find_weight(weights, "decoder.embed_tokens.weight").data[5 * kTinyWidth] = -1.f;
  find_weight(weights, "proj_out.weight").data[5 * kTinyWidth] = 1.f;
  write_safetensors(dir / "model.safetensors", weights);
  write_bytes(dir / "model.safetensors.index.json",
              "{\"weight_map\":{\"decoder.embed_tokens.weight\":\"model.safetensors\"}}\n");
}

}  // namespace

void self_test(nn::Context& ctx) {
  ctx.set_activation_dtype(nn::DType::Float32);
  const std::filesystem::path dir = std::filesystem::temp_directory_path() / "llm-whisper-self-test";
  std::filesystem::remove_all(dir);
  struct Cleanup {
    std::filesystem::path path;
    ~Cleanup() { std::filesystem::remove_all(path); }
  } cleanup{dir};
  plant_snapshot(dir);
  if (!is_whisper_directory(dir)) fail("model");
  const std::unique_ptr<Model> model = Model::load(ctx, dir);
  speech::Wave wave;
  wave.sample_rate = kSampleRate;
  wave.samples.assign(640, 0.f);
  const std::string one = model->transcribe(wave);
  wave.samples.assign(1280, 0.f);
  const std::string two = model->transcribe(wave);
  wave.sample_rate = 8000;
  wave.samples.assign(320, 0.f);
  const std::string slow = model->transcribe(wave);
  bool saw_language = false;
  try {
    Config bad;
    bad.language = "nope";
    model->transcribe(wave, bad);
  } catch (const std::invalid_argument& error) {
    saw_language = std::strcmp(error.what(), "language") == 0;
  }
  if (one != "hi" || two != "hihi" || slow != "hi" || !saw_language) {
    std::fprintf(stderr, "whisper self-test got '%s' '%s' '%s'\n", one.c_str(), two.c_str(), slow.c_str());
    fail("self-test");
  }
}

}  // namespace whisper
}  // namespace llm
