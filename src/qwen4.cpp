#include "llm/qwen4.hpp"

#include "llm/generate.hpp"
#include "nn/dtype.hpp"

#ifdef LLM_NN_CUDA_CPU
#include "nn/context.hpp"
#include "nn/place.hpp"
#include "nn/tensor.hpp"
#endif

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#if defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#endif

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <functional>
#include <limits>
#include <map>
#include <mutex>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

namespace llm {
namespace qwen4 {
namespace {

[[noreturn]] void fail(const char* reason) { throw std::runtime_error(reason); }

// Minimal JSON parser for config.json and safetensors headers.
struct Json {
  enum class Type { Null, Bool, Number, String, Array, Object };
  Type type = Type::Null;
  bool b = false;
  double num = 0.0;
  std::string text;
  std::vector<Json> arr;
  std::vector<std::pair<std::string, Json>> obj;
};

class JsonParser {
 public:
  explicit JsonParser(std::string_view in) : in_(in) {}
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
  static void append_utf8(std::string& out, uint32_t cp) {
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
  uint32_t hex4() {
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
          uint32_t cp = hex4();
          if (cp >= 0xD800 && cp <= 0xDBFF) {
            if (i_ + 2 > in_.size() || in_[i_] != '\\' || in_[i_ + 1] != 'u') fail("json");
            i_ += 2;
            const uint32_t lo = hex4();
            if (lo < 0xDC00 || lo > 0xDFFF) fail("json");
            cp = 0x10000 + (((cp - 0xD800) << 10) | (lo - 0xDC00));
          }
          append_utf8(v.text, cp);
        } else {
          fail("json");
        }
      } else {
        v.text.push_back(c);
      }
    }
    fail("json");
  }
  Json number() {
    skip();
    const size_t start = i_;
    if (i_ < in_.size() && in_[i_] == '-') ++i_;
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
    v.text = std::string(in_.substr(start, i_ - start));
    v.num = std::stod(v.text);
    return v;
  }
  Json array(int depth) {
    if (get() != '[') fail("json");
    Json v;
    v.type = Json::Type::Array;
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
    if (peek() == '}') {
      ++i_;
      return v;
    }
    for (;;) {
      Json key = string();
      if (get() != ':') fail("json");
      v.obj.emplace_back(std::move(key.text), read(depth + 1));
      const char c = get();
      if (c == '}') return v;
      if (c != ',') fail("json");
    }
  }
};

const Json* find_key(const Json& obj, const char* key) {
  if (obj.type != Json::Type::Object) return nullptr;
  for (const auto& f : obj.obj) {
    if (f.first == key) return &f.second;
  }
  return nullptr;
}

const Json& need_key(const Json& obj, const char* key, const char* reason = "config") {
  const Json* f = find_key(obj, key);
  if (!f) fail(reason);
  return *f;
}

int as_i32(const Json& v, const char* reason = "config", int min_v = std::numeric_limits<int>::min()) {
  if (v.type != Json::Type::Number || !std::isfinite(v.num) || std::floor(v.num) != v.num ||
      v.num < static_cast<double>(min_v) || v.num > 2147483647.0) {
    fail(reason);
  }
  return static_cast<int>(v.num);
}

int64_t as_i64(const Json& v, const char* reason = "config") {
  if (v.type != Json::Type::Number || !std::isfinite(v.num) || std::floor(v.num) != v.num || v.num < 0.0) {
    fail(reason);
  }
  return static_cast<int64_t>(v.num);
}

float as_f32(const Json& v, const char* reason = "config") {
  if (v.type != Json::Type::Number || !std::isfinite(v.num)) fail(reason);
  return static_cast<float>(v.num);
}

int opt_i32(const Json& obj, const char* key, int fallback, int min_v = 0) {
  const Json* v = find_key(obj, key);
  if (!v || v->type == Json::Type::Null) return fallback;
  return as_i32(*v, "config", min_v);
}

float opt_f32(const Json& obj, const char* key, float fallback) {
  const Json* v = find_key(obj, key);
  if (!v || v->type == Json::Type::Null) return fallback;
  return as_f32(*v, "config");
}

std::string read_text_file(const std::filesystem::path& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) fail("read");
  return std::string((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
}

bool is_qwen4_model_type(std::string_view mt) {
  return mt == "qwen4_moe" || mt == "qwen4_moe_text" || mt == "qwen4_exp" || mt == "qwen4";
}

// Persistent worker thread pool for parallel row-wise GEMV and attention heads.
class ThreadPool {
 public:
  explicit ThreadPool(int n_threads = 0) {
    if (n_threads <= 0) {
      const unsigned hw = std::thread::hardware_concurrency();
      n_threads = hw > 0 ? static_cast<int>(hw) : 1;
    }
    n_threads_ = std::max(1, n_threads);
    if (n_threads_ <= 1) return;
    workers_.reserve(static_cast<size_t>(n_threads_ - 1));
    for (int i = 1; i < n_threads_; ++i) {
      workers_.emplace_back([this, i] { worker_loop(i); });
    }
  }

  ~ThreadPool() {
    {
      std::lock_guard<std::mutex> lock(mu_);
      stop_ = true;
      ++gen_;
    }
    cv_start_.notify_all();
    for (auto& t : workers_) t.join();
  }

  ThreadPool(const ThreadPool&) = delete;
  ThreadPool& operator=(const ThreadPool&) = delete;

  int num_threads() const { return n_threads_; }

  template <typename Fn>
  void parallel_for(int count, Fn&& fn) {
    if (count <= 0) return;
    if (n_threads_ <= 1 || count == 1) {
      for (int i = 0; i < count; ++i) fn(i);
      return;
    }
    const int active = std::min(n_threads_, count);
    std::function<void(int)> task = [&](int tid) {
      const int begin = (count * tid) / active;
      const int end = (count * (tid + 1)) / active;
      for (int i = begin; i < end; ++i) fn(i);
    };
    {
      std::lock_guard<std::mutex> lock(mu_);
      task_ = &task;
      active_ = active;
      remaining_.store(active - 1, std::memory_order_relaxed);
      ++gen_;
    }
    cv_start_.notify_all();
    task(0);
    if (remaining_.load(std::memory_order_acquire) > 0) {
      std::unique_lock<std::mutex> lock(mu_);
      cv_done_.wait(lock, [&] { return remaining_.load(std::memory_order_acquire) == 0; });
    }
  }

 private:
  void worker_loop(int tid) {
    uint64_t seen = 0;
    for (;;) {
      std::function<void(int)>* task = nullptr;
      int active = 0;
      {
        std::unique_lock<std::mutex> lock(mu_);
        cv_start_.wait(lock, [&] { return gen_ != seen; });
        seen = gen_;
        if (stop_) return;
        task = task_;
        active = active_;
      }
      if (tid < active) {
        (*task)(tid);
        if (remaining_.fetch_sub(1, std::memory_order_acq_rel) == 1) {
          std::lock_guard<std::mutex> lock(mu_);
          cv_done_.notify_one();
        }
      }
    }
  }

  int n_threads_ = 1;
  std::vector<std::thread> workers_;
  std::mutex mu_;
  std::condition_variable cv_start_;
  std::condition_variable cv_done_;
  std::function<void(int)>* task_ = nullptr;
  int active_ = 0;
  std::atomic<int> remaining_{0};
  uint64_t gen_ = 0;
  bool stop_ = false;
};

struct MmapFile {
  int fd = -1;
  uint8_t* ptr = nullptr;
  size_t size = 0;

  MmapFile() = default;
  explicit MmapFile(const std::filesystem::path& path) {
    fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) fail("model");
    struct stat st{};
    if (::fstat(fd, &st) != 0 || st.st_size <= 0) {
      ::close(fd);
      fd = -1;
      fail("model");
    }
    size = static_cast<size_t>(st.st_size);
    void* mapped = ::mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (mapped == MAP_FAILED) {
      ::close(fd);
      fd = -1;
      fail("mmap");
    }
    ptr = static_cast<uint8_t*>(mapped);
  }
  ~MmapFile() { reset(); }
  MmapFile(const MmapFile&) = delete;
  MmapFile& operator=(const MmapFile&) = delete;
  MmapFile(MmapFile&& other) noexcept : fd(other.fd), ptr(other.ptr), size(other.size) {
    other.fd = -1;
    other.ptr = nullptr;
    other.size = 0;
  }
  MmapFile& operator=(MmapFile&& other) noexcept {
    if (this != &other) {
      reset();
      fd = other.fd;
      ptr = other.ptr;
      size = other.size;
      other.fd = -1;
      other.ptr = nullptr;
      other.size = 0;
    }
    return *this;
  }
  void reset() {
    if (ptr && ptr != MAP_FAILED) ::munmap(ptr, size);
    if (fd >= 0) ::close(fd);
    ptr = nullptr;
    fd = -1;
    size = 0;
  }
};

enum class DType : uint32_t { F32 = 0, F16 = 1, BF16 = 2, I64 = 4, F8E4M3 = 5, F8E5M2 = 6 };

inline bool is_fp8(DType dt) { return dt == DType::F8E4M3 || dt == DType::F8E5M2; }

size_t dtype_bytes(DType dt) {
  switch (dt) {
    case DType::F32: return 4;
    case DType::F16: return 2;
    case DType::BF16: return 2;
    case DType::I64: return 8;
    case DType::F8E4M3: return 1;
    case DType::F8E5M2: return 1;
  }
  fail("dtype");
}

enum class ScaleMode : uint8_t { None = 0, Scalar = 1, PerRow = 2, Block2D = 3 };

struct MappedTensor {
  const uint8_t* data = nullptr;
  DType dtype = DType::F32;
  std::vector<int64_t> shape;
  int64_t numel = 0;
  // Optional FP8 dequantization scale metadata (attached from *_scale_inv / *_scale).
  ScaleMode scale_mode = ScaleMode::None;
  std::vector<float> scale;
  int64_t scale_inner_rows = 1;  // rows per expert (R_e for 3D [E, R_e, C], or R for 2D [R, C])
  int64_t scale_sr = 1;          // scale rows per matrix/expert
  int64_t scale_sc = 1;          // scale cols per matrix/expert
  int64_t scale_block_r = 1;
  int64_t scale_block_c = 1;
#ifdef LLM_NN_CUDA_CPU
  std::shared_ptr<nn::Tensor> gpu;
#endif
};

inline const float* fp8_lut(DType dt) {
  static const std::array<float, 256> kE4M3 = [] {
    std::array<float, 256> t{};
    for (int i = 0; i < 256; ++i) t[static_cast<size_t>(i)] = nn::fp8_e4m3_to_f32(static_cast<uint8_t>(i));
    return t;
  }();
  static const std::array<float, 256> kE5M2 = [] {
    std::array<float, 256> t{};
    for (int i = 0; i < 256; ++i) t[static_cast<size_t>(i)] = nn::fp8_e5m2_to_f32(static_cast<uint8_t>(i));
    return t;
  }();
  return dt == DType::F8E5M2 ? kE5M2.data() : kE4M3.data();
}

inline float bf16_to_f32(uint16_t bits) {
  const uint32_t u = static_cast<uint32_t>(bits) << 16;
  float f = 0.f;
  std::memcpy(&f, &u, sizeof(f));
  return f;
}

#ifdef LLM_NN_CUDA_CPU
inline uint16_t f32_to_bf16_bits(float v) {
  uint32_t bits = 0;
  std::memcpy(&bits, &v, sizeof(bits));
  if ((bits & 0x7f800000u) == 0x7f800000u) return static_cast<uint16_t>(bits >> 16);
  const uint32_t lsb = (bits >> 16) & 1u;
  bits += 0x7fffu + lsb;
  return static_cast<uint16_t>(bits >> 16);
}
#endif

inline float f16_to_f32(uint16_t bits) {
  const uint32_t sign = static_cast<uint32_t>(bits & 0x8000u) << 16;
  const uint32_t exp = (bits >> 10) & 0x1fu;
  const uint32_t mant = bits & 0x3ffu;
  uint32_t out = 0;
  if (exp == 0) {
    if (mant == 0) {
      out = sign;
    } else {
      uint32_t val = mant;
      uint32_t exp32 = 127 - 15 + 1;
      while ((val & 0x400u) == 0) {
        val <<= 1;
        --exp32;
      }
      val &= 0x3ffu;
      out = sign | (exp32 << 23) | (val << 13);
    }
  } else if (exp == 31) {
    out = sign | 0x7f800000u | (mant << 13);
  } else {
    out = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
  }
  float f = 0.f;
  std::memcpy(&f, &out, sizeof(f));
  return f;
}

inline void decode_row_to_f32(const uint8_t* src, DType dt, int64_t n, float* dst) {
  if (dt == DType::BF16) {
    const auto* p = reinterpret_cast<const uint16_t*>(src);
    for (int64_t i = 0; i < n; ++i) dst[i] = bf16_to_f32(p[i]);
  } else if (dt == DType::F32) {
    std::memcpy(dst, src, static_cast<size_t>(n) * sizeof(float));
  } else if (dt == DType::F16) {
    const auto* p = reinterpret_cast<const uint16_t*>(src);
    for (int64_t i = 0; i < n; ++i) dst[i] = f16_to_f32(p[i]);
  } else if (is_fp8(dt)) {
    const float* lut = fp8_lut(dt);
    for (int64_t i = 0; i < n; ++i) dst[i] = lut[src[i]];
  } else {
    fail("dtype");
  }
}

inline void decode_mapped_row_to_f32(const MappedTensor& mt, int64_t global_row, int64_t cols, float* dst) {
  const size_t stride = static_cast<size_t>(cols) * dtype_bytes(mt.dtype);
  decode_row_to_f32(mt.data + static_cast<size_t>(global_row) * stride, mt.dtype, cols, dst);
  if (mt.scale_mode == ScaleMode::None) return;
  if (mt.scale_mode == ScaleMode::Scalar) {
    const float s = mt.scale[0];
    for (int64_t c = 0; c < cols; ++c) dst[c] *= s;
  } else if (mt.scale_mode == ScaleMode::PerRow) {
    const float s = mt.scale[static_cast<size_t>(global_row)];
    for (int64_t c = 0; c < cols; ++c) dst[c] *= s;
  } else if (mt.scale_mode == ScaleMode::Block2D) {
    const int64_t e = global_row / mt.scale_inner_rows;
    const int64_t lr = global_row % mt.scale_inner_rows;
    const float* srow = mt.scale.data() + static_cast<size_t>(e * mt.scale_sr + lr / mt.scale_block_r) *
                                              static_cast<size_t>(mt.scale_sc);
    for (int64_t c = 0; c < cols; ++c) dst[c] *= srow[c / mt.scale_block_c];
  }
}

std::vector<float> tensor_to_f32(const MappedTensor& t) {
  std::vector<float> out(static_cast<size_t>(t.numel));
  if (t.scale_mode == ScaleMode::None || t.shape.size() < 2) {
    decode_row_to_f32(t.data, t.dtype, t.numel, out.data());
    if (t.scale_mode == ScaleMode::Scalar) {
      const float s = t.scale[0];
      for (float& v : out) v *= s;
    }
    return out;
  }
  const int64_t cols = t.shape.back();
  const int64_t rows = t.numel / cols;
  for (int64_t r = 0; r < rows; ++r) {
    decode_mapped_row_to_f32(t, r, cols, out.data() + static_cast<size_t>(r * cols));
  }
  return out;
}

std::vector<int64_t> tensor_to_i64(const MappedTensor& t) {
  if (t.dtype != DType::I64) fail("dtype");
  std::vector<int64_t> out(static_cast<size_t>(t.numel));
  std::memcpy(out.data(), t.data, static_cast<size_t>(t.numel) * sizeof(int64_t));
  return out;
}

inline float dot_row_bf16(const uint16_t* w, const float* x, int n) {
#if defined(__AVX2__) && defined(__FMA__)
  __m256 acc0 = _mm256_setzero_ps();
  __m256 acc1 = _mm256_setzero_ps();
  int i = 0;
  for (; i + 16 <= n; i += 16) {
    __m128i b0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(w + i));
    __m256i e0 = _mm256_slli_epi32(_mm256_cvtepu16_epi32(b0), 16);
    __m256 wf0 = _mm256_castsi256_ps(e0);
    __m256 xf0 = _mm256_loadu_ps(x + i);
    acc0 = _mm256_fmadd_ps(wf0, xf0, acc0);

    __m128i b1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(w + i + 8));
    __m256i e1 = _mm256_slli_epi32(_mm256_cvtepu16_epi32(b1), 16);
    __m256 wf1 = _mm256_castsi256_ps(e1);
    __m256 xf1 = _mm256_loadu_ps(x + i + 8);
    acc1 = _mm256_fmadd_ps(wf1, xf1, acc1);
  }
  __m256 acc = _mm256_add_ps(acc0, acc1);
  for (; i + 8 <= n; i += 8) {
    __m128i b = _mm_loadu_si128(reinterpret_cast<const __m128i*>(w + i));
    __m256i e = _mm256_slli_epi32(_mm256_cvtepu16_epi32(b), 16);
    acc = _mm256_fmadd_ps(_mm256_castsi256_ps(e), _mm256_loadu_ps(x + i), acc);
  }
  __m128 lo = _mm256_castps256_ps128(acc);
  __m128 hi = _mm256_extractf128_ps(acc, 1);
  __m128 s = _mm_add_ps(lo, hi);
  s = _mm_add_ps(s, _mm_movehl_ps(s, s));
  s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
  float sum = _mm_cvtss_f32(s);
  for (; i < n; ++i) sum += bf16_to_f32(w[i]) * x[i];
  return sum;
#else
  float sum = 0.f;
  for (int i = 0; i < n; ++i) sum += bf16_to_f32(w[i]) * x[i];
  return sum;
#endif
}

inline float dot_row_f32(const float* w, const float* x, int n) {
#if defined(__AVX2__) && defined(__FMA__)
  __m256 acc0 = _mm256_setzero_ps();
  __m256 acc1 = _mm256_setzero_ps();
  int i = 0;
  for (; i + 16 <= n; i += 16) {
    acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(w + i), _mm256_loadu_ps(x + i), acc0);
    acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(w + i + 8), _mm256_loadu_ps(x + i + 8), acc1);
  }
  __m256 acc = _mm256_add_ps(acc0, acc1);
  for (; i + 8 <= n; i += 8) {
    acc = _mm256_fmadd_ps(_mm256_loadu_ps(w + i), _mm256_loadu_ps(x + i), acc);
  }
  __m128 lo = _mm256_castps256_ps128(acc);
  __m128 hi = _mm256_extractf128_ps(acc, 1);
  __m128 s = _mm_add_ps(lo, hi);
  s = _mm_add_ps(s, _mm_movehl_ps(s, s));
  s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
  float sum = _mm_cvtss_f32(s);
  for (; i < n; ++i) sum += w[i] * x[i];
  return sum;
#else
  float sum = 0.f;
  for (int i = 0; i < n; ++i) sum += w[i] * x[i];
  return sum;
#endif
}

inline float dot_row_fp8(const MappedTensor& w, int64_t global_row, const uint8_t* row_ptr, const float* x, int n) {
  const float* lut = fp8_lut(w.dtype);
  if (w.scale_mode == ScaleMode::Block2D) {
    const int64_t e = global_row / w.scale_inner_rows;
    const int64_t lr = global_row % w.scale_inner_rows;
    const float* srow = w.scale.data() + static_cast<size_t>(e * w.scale_sr + lr / w.scale_block_r) *
                                             static_cast<size_t>(w.scale_sc);
    const int bc = static_cast<int>(w.scale_block_c);
    float total = 0.f;
    for (int c0 = 0, b = 0; c0 < n; c0 += bc, ++b) {
      const int c1 = std::min(n, c0 + bc);
      float acc = 0.f;
      for (int c = c0; c < c1; ++c) acc += lut[row_ptr[c]] * x[c];
      total += acc * srow[b];
    }
    return total;
  }
  float sum = 0.f;
  for (int i = 0; i < n; ++i) sum += lut[row_ptr[i]] * x[i];
  if (w.scale_mode == ScaleMode::Scalar) return sum * w.scale[0];
  if (w.scale_mode == ScaleMode::PerRow) return sum * w.scale[static_cast<size_t>(global_row)];
  return sum;
}

inline float dot_row(const MappedTensor& w, int64_t global_row, const uint8_t* row_ptr, DType dt, const float* x,
                     int n) {
  if (dt == DType::BF16) return dot_row_bf16(reinterpret_cast<const uint16_t*>(row_ptr), x, n);
  if (dt == DType::F32) return dot_row_f32(reinterpret_cast<const float*>(row_ptr), x, n);
  if (is_fp8(dt)) return dot_row_fp8(w, global_row, row_ptr, x, n);
  if (dt == DType::F16) {
    const auto* p = reinterpret_cast<const uint16_t*>(row_ptr);
    float sum = 0.f;
    for (int i = 0; i < n; ++i) sum += f16_to_f32(p[i]) * x[i];
    return sum;
  }
  fail("dtype");
}

inline void prefetch_mapped_slice(const MappedTensor& mt, int64_t row_offset, int rows, int cols) {
#ifdef LLM_NN_CUDA_CPU
  if (mt.gpu) return;
#endif
  if (!mt.data || rows <= 0 || cols <= 0) return;
  const size_t stride = static_cast<size_t>(cols) * dtype_bytes(mt.dtype);
  const uintptr_t raw_begin = reinterpret_cast<uintptr_t>(mt.data) + static_cast<size_t>(row_offset) * stride;
  const size_t len = static_cast<size_t>(rows) * stride;
  const long page_sz = ::sysconf(_SC_PAGESIZE);
  if (page_sz <= 0) return;
  const size_t page = static_cast<size_t>(page_sz);
  const uintptr_t aligned_begin = raw_begin & ~(page - 1);
  const uintptr_t aligned_end = (raw_begin + len + page - 1) & ~(page - 1);
  if (aligned_end > aligned_begin) {
    ::madvise(reinterpret_cast<void*>(aligned_begin), aligned_end - aligned_begin, MADV_WILLNEED);
  }
}

void matvec(ThreadPool& pool, const MappedTensor& w, const float* x, float* y, int rows, int cols,
            int64_t row_offset = 0) {
  const size_t stride = static_cast<size_t>(cols) * dtype_bytes(w.dtype);
  const uint8_t* base = w.data + static_cast<size_t>(row_offset) * stride;
  const DType dt = w.dtype;
  if (rows >= 64 && static_cast<int64_t>(rows) * cols >= 65536) {
    pool.parallel_for(
        rows, [&](int r) { y[r] = dot_row(w, row_offset + r, base + static_cast<size_t>(r) * stride, dt, x, cols); });
  } else {
    for (int r = 0; r < rows; ++r) {
      y[r] = dot_row(w, row_offset + r, base + static_cast<size_t>(r) * stride, dt, x, cols);
    }
  }
}

void matvec_add_scaled(ThreadPool& pool, const MappedTensor& w, const float* x, float* y, int rows, int cols,
                       float scale, int64_t row_offset = 0) {
  const size_t stride = static_cast<size_t>(cols) * dtype_bytes(w.dtype);
  const uint8_t* base = w.data + static_cast<size_t>(row_offset) * stride;
  const DType dt = w.dtype;
  if (rows >= 64 && static_cast<int64_t>(rows) * cols >= 65536) {
    pool.parallel_for(rows, [&](int r) {
      y[r] += scale * dot_row(w, row_offset + r, base + static_cast<size_t>(r) * stride, dt, x, cols);
    });
  } else {
    for (int r = 0; r < rows; ++r) {
      y[r] += scale * dot_row(w, row_offset + r, base + static_cast<size_t>(r) * stride, dt, x, cols);
    }
  }
}

inline float sigmoid_f(float x) { return 1.f / (1.f + std::exp(-x)); }
inline float silu_f(float x) { return x / (1.f + std::exp(-x)); }
inline float softplus_f(float x) { return x > 20.f ? x : std::log1p(std::exp(x)); }

// Qwen4ExpTextRMSNorm: x * rsqrt(mean(x^2) + eps) * (1.0 + weight), per group of group_size.
void rms_norm_offset(const float* x, const float* w, float* y, int total_dim, int group_size, float eps) {
  const int n_groups = total_dim / group_size;
  for (int g = 0; g < n_groups; ++g) {
    const int off = g * group_size;
    double ss = 0.0;
    for (int i = 0; i < group_size; ++i) {
      const double v = x[off + i];
      ss += v * v;
    }
    const float inv = static_cast<float>(1.0 / std::sqrt(ss / static_cast<double>(group_size) + static_cast<double>(eps)));
    for (int i = 0; i < group_size; ++i) {
      y[off + i] = x[off + i] * inv * (1.f + w[off + i]);
    }
  }
}

// Standard RMSNorm (no +1 offset) with configurable gate: rms_norm(x) * w * gate(z).
void rms_norm_gated(const float* x, const float* z, const float* w, float* y, int dim, float eps, bool use_sigmoid) {
  double ss = 0.0;
  for (int i = 0; i < dim; ++i) {
    const double v = x[i];
    ss += v * v;
  }
  const float inv = static_cast<float>(1.0 / std::sqrt(ss / static_cast<double>(dim) + static_cast<double>(eps)));
  if (use_sigmoid) {
    for (int i = 0; i < dim; ++i) y[i] = x[i] * inv * w[i] * sigmoid_f(z[i]);
  } else {
    for (int i = 0; i < dim; ++i) y[i] = x[i] * inv * w[i] * silu_f(z[i]);
  }
}

// Partial RoPE (rotate-half) on the first rotary_dim elements of vec.
void apply_partial_rope(float* vec, int rotary_dim, const float* cos_row, const float* sin_row) {
  const int half = rotary_dim / 2;
  for (int i = 0; i < half; ++i) {
    const float x0 = vec[i];
    const float x1 = vec[i + half];
    const float c = cos_row[i];
    const float s = sin_row[i];
    vec[i] = x0 * c - x1 * s;
    vec[i + half] = x1 * c + x0 * s;
  }
}

struct HyperConnectionWeights {
  std::vector<float> hc_norm;       // [hc_count * hidden]
  MappedTensor input_mix_down;      // [hc_lowrank, hc_count * hidden]
  MappedTensor input_mix_up;        // [hc_count * hidden, hc_lowrank]
  bool has_inject = false;
  MappedTensor block_inject;        // [hc_count, hc_count * hidden]
};

struct PleWeights {
  MappedTensor key_proj;            // [hc_hidden, ple_embed_dim]
  MappedTensor value_proj;          // [hidden, ple_embed_dim]
  std::vector<float> norm_key;      // [hc_hidden]
  std::vector<float> norm_query;    // [hc_hidden]
  std::vector<float> norm_conv;     // [hc_hidden]
  std::vector<float> conv1d;        // [hc_hidden * kernel_size]
  std::vector<int64_t> layer_multipliers;        // [ngram_size]
  std::vector<int64_t> ngram_heads_offsets;      // [ngram_heads]
  std::vector<int64_t> ngram_heads_vocab_sizes;  // [ngram_heads]
  std::vector<MappedTensor> ngram_shards;        // 1 or split_ngram_parts shards of [rows_i, head_dim]
  std::vector<int64_t> shard_row_starts;         // prefix sums of shard row counts
  int head_dim = 0;
  int ngram_heads = 0;
};

struct LinearAttnWeights {
  MappedTensor in_proj_qkv;         // [conv_dim, hidden]
  MappedTensor in_proj_z;           // [val_dim, hidden]
  MappedTensor in_proj_a;           // [num_v_heads, hidden]
  MappedTensor in_proj_b;           // [num_v_heads, hidden]
  std::vector<float> conv1d;        // [conv_dim * conv_kernel]
  std::vector<float> A_log;         // [num_v_heads]
  std::vector<float> dt_bias;       // [num_v_heads]
  std::vector<float> norm;          // [v_head_dim]
  MappedTensor out_proj;            // [hidden, val_dim]
};

struct FullAttnWeights {
  MappedTensor q_proj;              // [num_heads * head_dim * 2, hidden]
  MappedTensor k_proj;              // [num_kv_heads * head_dim, hidden]
  MappedTensor v_proj;              // [num_kv_heads * head_dim, hidden]
  MappedTensor o_proj;              // [hidden, num_heads * head_dim]
  std::vector<float> q_norm;        // [head_dim]
  std::vector<float> k_norm;        // [head_dim]
  bool has_indexer = false;
  MappedTensor index_qk_proj;       // [(idx_nh + idx_nkv) * idx_hd, hidden]
  std::vector<float> index_q_norm;  // [idx_hd]
  std::vector<float> index_k_norm;  // [idx_hd]
};

struct MoeWeights {
  bool is_moe = true;
  // MoE fields:
  MappedTensor gate;                // [num_experts, hidden]
  MappedTensor experts_gate_up;     // [num_experts, 2 * moe_inter, hidden]
  MappedTensor experts_down;        // [num_experts, hidden, moe_inter]
  bool has_shared = false;
  MappedTensor shared_gate;         // [shared_inter, hidden]
  MappedTensor shared_up;           // [shared_inter, hidden]
  MappedTensor shared_down;         // [hidden, shared_inter]
  std::vector<float> shared_expert_gate;  // [hidden]
  // Dense MLP fields (when !is_moe):
  MappedTensor dense_gate;
  MappedTensor dense_up;
  MappedTensor dense_down;
};

struct LayerWeights {
  uint8_t kind = 0;  // 0 = linear_attention, 1 = full_attention
  HyperConnectionWeights attn_hc;
  HyperConnectionWeights mlp_hc;
  bool has_ple = false;
  PleWeights ple;
  LinearAttnWeights linear_attn;
  FullAttnWeights full_attn;
  MoeWeights mlp;
};

struct BinReader {
  const uint8_t* ptr = nullptr;
  size_t size = 0;
  size_t pos = 0;

  void need(size_t n) const {
    if (n > size - pos) fail("model");
  }
  uint32_t u32() {
    need(4);
    uint32_t v = static_cast<uint32_t>(ptr[pos]) | (static_cast<uint32_t>(ptr[pos + 1]) << 8) |
                 (static_cast<uint32_t>(ptr[pos + 2]) << 16) | (static_cast<uint32_t>(ptr[pos + 3]) << 24);
    pos += 4;
    return v;
  }
  int32_t i32() { return static_cast<int32_t>(u32()); }
  int64_t i64() {
    const uint64_t lo = u32();
    const uint64_t hi = u32();
    return static_cast<int64_t>(lo | (hi << 32));
  }
  float f32() {
    const uint32_t bits = u32();
    float v = 0.f;
    std::memcpy(&v, &bits, sizeof(v));
    return v;
  }
  uint8_t u8() {
    need(1);
    return ptr[pos++];
  }
  std::string str(size_t n) {
    need(n);
    std::string out(reinterpret_cast<const char*>(ptr + pos), n);
    pos += n;
    return out;
  }
  void align8() {
    while (pos % 8 != 0) {
      need(1);
      ++pos;
    }
  }
};

std::string canonical_tensor_name(std::string_view raw) {
  constexpr std::string_view p1 = "model.language_model.";
  constexpr std::string_view p2 = "model.";
  if (raw.size() > p1.size() && raw.substr(0, p1.size()) == p1) return std::string(raw.substr(p1.size()));
  if (raw.size() > p2.size() && raw.substr(0, p2.size()) == p2) return std::string(raw.substr(p2.size()));
  return std::string(raw);
}

Config parse_hf_config(const Json& root) {
  if (root.type != Json::Type::Object) fail("json");
  const Json* tc = find_key(root, "text_config");
  const Json& cfg = (tc && tc->type == Json::Type::Object) ? *tc : root;

  const Json* mt_root = find_key(root, "model_type");
  const Json* mt_text = find_key(cfg, "model_type");
  const bool ok_type = (mt_root && mt_root->type == Json::Type::String && is_qwen4_model_type(mt_root->text)) ||
                       (mt_text && mt_text->type == Json::Type::String && is_qwen4_model_type(mt_text->text));
  if (!ok_type) fail("architecture");

  Config c;
  c.vocab_size = as_i32(need_key(cfg, "vocab_size"), "config", 1);
  c.hidden_size = as_i32(need_key(cfg, "hidden_size"), "config", 1);
  c.num_hidden_layers = as_i32(need_key(cfg, "num_hidden_layers"), "config", 1);
  c.num_attention_heads = as_i32(need_key(cfg, "num_attention_heads"), "config", 1);
  c.num_key_value_heads = opt_i32(cfg, "num_key_value_heads", c.num_attention_heads, 1);
  c.head_dim = opt_i32(cfg, "head_dim", c.hidden_size / c.num_attention_heads, 2);
  c.max_position_embeddings = opt_i32(cfg, "max_position_embeddings", 32768, 1);
  c.rms_norm_eps = opt_f32(cfg, "rms_norm_eps", 1e-6f);
  c.rope_theta = opt_f32(cfg, "rope_theta", 10000000.f);
  c.partial_rotary_factor = opt_f32(cfg, "partial_rotary_factor", 0.25f);
  if (const Json* rp = find_key(cfg, "rope_parameters"); rp && rp->type == Json::Type::Object) {
    c.rope_theta = opt_f32(*rp, "rope_theta", c.rope_theta);
    c.partial_rotary_factor = opt_f32(*rp, "partial_rotary_factor", c.partial_rotary_factor);
  }

  c.hc_count = opt_i32(cfg, "hc_count", 4, 1);
  c.hc_lowrank = opt_i32(cfg, "hc_lowrank", 256, 1);

  c.linear_conv_kernel_dim = opt_i32(cfg, "linear_conv_kernel_dim", 4, 1);
  c.linear_key_head_dim = opt_i32(cfg, "linear_key_head_dim", 128, 1);
  c.linear_num_key_heads = opt_i32(cfg, "linear_num_key_heads", 16, 1);
  c.linear_num_value_heads = opt_i32(cfg, "linear_num_value_heads", 32, 1);
  c.linear_value_head_dim = opt_i32(cfg, "linear_value_head_dim", 128, 1);
  if (const Json* ogt = find_key(cfg, "output_gate_type"); ogt && ogt->type == Json::Type::String) {
    if (ogt->text == "sigmoid") c.linear_output_gate_sigmoid = true;
    else if (ogt->text == "silu") c.linear_output_gate_sigmoid = false;
    else fail("config");
  } else {
    c.linear_output_gate_sigmoid = false;
  }

  c.indexer_n_heads = opt_i32(cfg, "indexer_n_heads", 4, 0);
  c.indexer_kv_heads = opt_i32(cfg, "indexer_kv_heads", 1, 0);
  c.indexer_head_dim = opt_i32(cfg, "indexer_head_dim", 128, 1);
  c.indexer_budget = opt_i32(cfg, "indexer_budget", 2048, 1);
  c.indexer_compress_ratio = opt_i32(cfg, "indexer_compress_ratio", 4, 1);

  c.num_experts = opt_i32(cfg, "num_experts", 0, 0);
  c.num_experts_per_tok = opt_i32(cfg, "num_experts_per_tok", c.num_experts > 0 ? 8 : 0, 0);
  c.moe_intermediate_size = opt_i32(cfg, "moe_intermediate_size", opt_i32(cfg, "intermediate_size", 512, 1), 1);
  c.shared_expert_intermediate_size = opt_i32(cfg, "shared_expert_intermediate_size", 0, 0);

  c.ngram_size = opt_i32(cfg, "ngram_size", 3, 2);
  c.heads_per_ngram = opt_i32(cfg, "heads_per_ngram", 8, 1);
  c.ple_conv_kernel_size = opt_i32(cfg, "ple_conv_kernel_size", 4, 1);
  c.ple_embed_dim = opt_i32(cfg, "ple_embed_dim", c.hidden_size, 1);
  c.split_ngram_parts = opt_i32(cfg, "split_ngram_parts", 1, 1);

  if (const Json* eos = find_key(cfg, "eos_token_id"); eos && eos->type != Json::Type::Null) {
    if (eos->type == Json::Type::Number) c.eos_token_id = as_i32(*eos, "config", 0);
    else if (eos->type == Json::Type::Array && !eos->arr.empty()) c.eos_token_id = as_i32(eos->arr[0], "config", 0);
  }
  if (const Json* ple_ids = find_key(cfg, "ple_layer_ids"); ple_ids && ple_ids->type == Json::Type::Array) {
    for (const Json& v : ple_ids->arr) c.ple_layer_ids.push_back(as_i32(v, "config", 1));
  }

  c.layer_types.assign(static_cast<size_t>(c.num_hidden_layers), 1u);
  if (const Json* lt = find_key(cfg, "layer_types"); lt && lt->type == Json::Type::Array) {
    if (static_cast<int>(lt->arr.size()) != c.num_hidden_layers) fail("config");
    for (int l = 0; l < c.num_hidden_layers; ++l) {
      if (lt->arr[static_cast<size_t>(l)].type != Json::Type::String) fail("config");
      const std::string& kind = lt->arr[static_cast<size_t>(l)].text;
      if (kind == "linear_attention") c.layer_types[static_cast<size_t>(l)] = 0u;
      else if (kind == "full_attention") c.layer_types[static_cast<size_t>(l)] = 1u;
      else fail("architecture");
    }
  } else {
    const int interval = opt_i32(cfg, "full_attention_interval", 4, 1);
    for (int l = 0; l < c.num_hidden_layers; ++l) {
      c.layer_types[static_cast<size_t>(l)] = ((l + 1) % interval == 0) ? 1u : 0u;
    }
  }
  return c;
}

const MappedTensor& need_tensor(const std::map<std::string, MappedTensor>& tensors, const std::string& name,
                                std::initializer_list<int64_t> want) {
  const auto it = tensors.find(name);
  if (it == tensors.end()) fail("tensor");
  const std::vector<int64_t> expected(want);
  if (it->second.shape != expected) fail("tensor");
  return it->second;
}

HyperConnectionWeights load_hc(const std::map<std::string, MappedTensor>& tensors, const std::string& prefix,
                               const Config& cfg, bool use_combine) {
  const int hc_hidden = cfg.hc_count * cfg.hidden_size;
  HyperConnectionWeights hc;
  hc.hc_norm = tensor_to_f32(need_tensor(tensors, prefix + "hc_norm.weight", {hc_hidden}));
  hc.input_mix_down = need_tensor(tensors, prefix + "input_mix_weight_down.weight", {cfg.hc_lowrank, hc_hidden});
  hc.input_mix_up = need_tensor(tensors, prefix + "input_mix_weight_up.weight", {hc_hidden, cfg.hc_lowrank});
  hc.has_inject = use_combine;
  if (use_combine) {
    hc.block_inject = need_tensor(tensors, prefix + "block_inject_weight.weight", {cfg.hc_count, hc_hidden});
  }
  return hc;
}

#ifdef LLM_NN_CUDA_CPU
size_t gpu_tensor_bytes(const MappedTensor& mt) {
  if (!mt.data || mt.numel <= 0 || mt.numel > static_cast<int64_t>(std::numeric_limits<int>::max())) return 0;
  if (mt.dtype == DType::F32) return static_cast<size_t>(mt.numel) * 4u;
  if (mt.dtype == DType::BF16 || mt.dtype == DType::F16) return static_cast<size_t>(mt.numel) * 2u;
  return 0;
}

bool upload_mapped_tensor(nn::Context& ctx, MappedTensor& mt, size_t& uploaded_bytes) {
  if (!mt.data || mt.numel <= 0 || mt.numel > static_cast<int64_t>(std::numeric_limits<int>::max())) return false;
  if (mt.gpu) return true;
  const int n = static_cast<int>(mt.numel);
  if (mt.dtype == DType::BF16) {
    auto t = std::make_shared<nn::Tensor>(ctx, std::vector<int>{n}, nn::DType::BFloat16, nn::Place::Cuda);
    t->copy_from_host_bf16(reinterpret_cast<const uint16_t*>(mt.data), mt.numel);
    mt.gpu = std::move(t);
    uploaded_bytes += mt.gpu->bytes();
  } else if (mt.dtype == DType::F32) {
    auto t = std::make_shared<nn::Tensor>(ctx, std::vector<int>{n}, nn::DType::Float32, nn::Place::Cuda);
    t->copy_from_host(reinterpret_cast<const float*>(mt.data), mt.numel);
    ctx.synchronize();
    mt.gpu = std::move(t);
    uploaded_bytes += mt.gpu->bytes();
  } else if (mt.dtype == DType::F16 || is_fp8(mt.dtype)) {
    const std::vector<float> f32 = tensor_to_f32(mt);
    std::vector<uint16_t> bf(f32.size());
    for (size_t i = 0; i < f32.size(); ++i) bf[i] = f32_to_bf16_bits(f32[i]);
    auto t = std::make_shared<nn::Tensor>(ctx, std::vector<int>{n}, nn::DType::BFloat16, nn::Place::Cuda);
    t->copy_from_host_bf16(bf.data(), mt.numel);
    mt.gpu = std::move(t);
    uploaded_bytes += mt.gpu->bytes();
  } else {
    return false;
  }

  // Release clean mmap page-cache pages for large tensors now resident in VRAM.
  const size_t src_bytes = static_cast<size_t>(mt.numel) * dtype_bytes(mt.dtype);
  if (src_bytes >= (1ull << 20)) {
    const long page_sz = ::sysconf(_SC_PAGESIZE);
    if (page_sz > 0) {
      const size_t page = static_cast<size_t>(page_sz);
      const uintptr_t raw_begin = reinterpret_cast<uintptr_t>(mt.data);
      const uintptr_t raw_end = raw_begin + src_bytes;
      const uintptr_t aligned_begin = (raw_begin + page - 1) & ~(page - 1);
      const uintptr_t aligned_end = raw_end & ~(page - 1);
      if (aligned_end > aligned_begin) {
        ::madvise(reinterpret_cast<void*>(aligned_begin), aligned_end - aligned_begin, MADV_DONTNEED);
      }
    }
  }
  return true;
}

void collect_hc_tensors(HyperConnectionWeights& hc, std::vector<MappedTensor*>& out) {
  out.push_back(&hc.input_mix_down);
  out.push_back(&hc.input_mix_up);
  if (hc.has_inject) out.push_back(&hc.block_inject);
}

void collect_layer_dense_tensors(LayerWeights& lw, std::vector<MappedTensor*>& out) {
  collect_hc_tensors(lw.attn_hc, out);
  collect_hc_tensors(lw.mlp_hc, out);
  if (lw.has_ple) {
    out.push_back(&lw.ple.key_proj);
    out.push_back(&lw.ple.value_proj);
  }
  if (lw.kind == 0u) {
    out.push_back(&lw.linear_attn.in_proj_qkv);
    out.push_back(&lw.linear_attn.in_proj_z);
    out.push_back(&lw.linear_attn.in_proj_a);
    out.push_back(&lw.linear_attn.in_proj_b);
    out.push_back(&lw.linear_attn.out_proj);
  } else {
    out.push_back(&lw.full_attn.q_proj);
    out.push_back(&lw.full_attn.k_proj);
    out.push_back(&lw.full_attn.v_proj);
    out.push_back(&lw.full_attn.o_proj);
    if (lw.full_attn.has_indexer) out.push_back(&lw.full_attn.index_qk_proj);
  }
  if (lw.mlp.is_moe) {
    out.push_back(&lw.mlp.gate);
    if (lw.mlp.has_shared) {
      out.push_back(&lw.mlp.shared_gate);
      out.push_back(&lw.mlp.shared_up);
      out.push_back(&lw.mlp.shared_down);
    }
  } else {
    out.push_back(&lw.mlp.dense_gate);
    out.push_back(&lw.mlp.dense_up);
    out.push_back(&lw.mlp.dense_down);
  }
}

void collect_layer_moe_tensors(LayerWeights& lw, std::vector<MappedTensor*>& out) {
  if (!lw.mlp.is_moe) return;
  out.push_back(&lw.mlp.experts_gate_up);
  out.push_back(&lw.mlp.experts_down);
}

size_t sum_gpu_bytes(const std::vector<MappedTensor*>& list) {
  size_t total = 0;
  for (const MappedTensor* mt : list) {
    const size_t b = gpu_tensor_bytes(*mt);
    if (b == 0) return 0;  // Unsupported shape/dtype for GPU upload.
    total += b;
  }
  return total;
}

bool try_upload_group(nn::Context& ctx, const std::vector<MappedTensor*>& list, size_t& budget,
                      size_t& total_uploaded) {
  const size_t need = sum_gpu_bytes(list);
  if (need == 0 || need > budget) return false;
  std::vector<MappedTensor*> uploaded;
  uploaded.reserve(list.size());
  size_t group_bytes = 0;
  try {
    for (MappedTensor* mt : list) {
      if (!upload_mapped_tensor(ctx, *mt, group_bytes)) {
        for (MappedTensor* done : uploaded) done->gpu.reset();
        return false;
      }
      uploaded.push_back(mt);
    }
  } catch (...) {
    for (MappedTensor* done : uploaded) done->gpu.reset();
    return false;
  }
  budget = budget > group_bytes ? (budget - group_bytes) : 0;
  total_uploaded += group_bytes;
  return true;
}
#endif

}  // namespace

struct Model::State {
  int pos = 0;
  // PLE per-layer rolling token history and dilated conv1d state.
  struct PleState {
    std::vector<int32_t> token_hist;  // up to ngram_size - 1 tokens in current segment
    std::vector<float> conv_buf;      // [short_conv_state_len * hc_hidden], ring buffer
    int conv_cursor = 0;
    int conv_len = 0;
  };
  // Gated DeltaNet per-layer conv state + recurrent S state.
  struct LinearState {
    std::vector<float> conv_buf;      // [(conv_kernel - 1) * conv_dim], oldest -> newest
    std::vector<float> s_state;       // [num_v_heads * k_head_dim * v_head_dim]
  };
  // Full attention per-layer KV cache + QSA indexer key cache.
  struct FullState {
    std::vector<float> k_cache;       // [seq, num_kv_heads * head_dim]
    std::vector<float> v_cache;       // [seq, num_kv_heads * head_dim]
    std::vector<float> idx_k_cache;   // [seq, idx_nkv * idx_hd]
    int seq_len = 0;
  };

  std::vector<PleState> ple_states;
  std::vector<LinearState> linear_states;
  std::vector<FullState> full_states;
};

struct Model::Impl {
  Config cfg;
  int rotary_dim = 0;
  std::vector<MmapFile> files;
  MappedTensor embed_tokens;
  MappedTensor lm_head;
  HyperConnectionWeights final_hc;
  std::vector<LayerWeights> layers;
  std::vector<float> inv_freq;  // [rotary_dim / 2]
  mutable ThreadPool pool;
#ifdef LLM_NN_CUDA_CPU
  nn::Context* ctx = nullptr;
  mutable std::optional<nn::Tensor> gpu_x;
  mutable std::optional<nn::Tensor> gpu_y;
  int gpu_dense_layers = 0;
  int gpu_moe_layers = 0;
  bool gpu_lm_head = false;
  size_t gpu_weight_bytes = 0;

  nn::Tensor& ensure_gpu_buf(std::optional<nn::Tensor>& buf, int64_t need) const {
    if (!buf || buf->numel() < need) {
      const int64_t cap = std::max<int64_t>(need, buf ? buf->numel() * 2 : 4096);
      buf.emplace(*ctx, std::vector<int>{static_cast<int>(cap)}, nn::DType::Float32, nn::Place::Cuda);
    }
    return *buf;
  }
#endif

  void run_matvec(const MappedTensor& w, const float* x, float* y, int rows, int cols,
                  int64_t row_offset = 0) const {
#ifdef LLM_NN_CUDA_CPU
    if (w.gpu && ctx) {
      nn::Tensor& tx = ensure_gpu_buf(gpu_x, cols);
      nn::Tensor& ty = ensure_gpu_buf(gpu_y, rows);
      tx.copy_from_host_prefix(x, cols);
      nn::matmul_nt(*ctx, tx, *w.gpu, ty, 1, rows, cols, row_offset, 1.f, 0.f);
      ty.copy_to_host_prefix(y, rows);
      return;
    }
#endif
    matvec(pool, w, x, y, rows, cols, row_offset);
  }

  void run_matvec_add_scaled(const MappedTensor& w, const float* x, float* y, int rows, int cols,
                             float scale, int64_t row_offset = 0) const {
#ifdef LLM_NN_CUDA_CPU
    if (w.gpu && ctx) {
      nn::Tensor& tx = ensure_gpu_buf(gpu_x, cols);
      nn::Tensor& ty = ensure_gpu_buf(gpu_y, rows);
      tx.copy_from_host_prefix(x, cols);
      ty.copy_from_host_prefix(y, rows);
      nn::matmul_nt(*ctx, tx, *w.gpu, ty, 1, rows, cols, row_offset, scale, 1.f);
      ty.copy_to_host_prefix(y, rows);
      return;
    }
#endif
    matvec_add_scaled(pool, w, x, y, rows, cols, scale, row_offset);
  }

  // Scratch buffers for single-token forward pass.
  void compute_rope(int pos, std::vector<float>& cos_out, std::vector<float>& sin_out) const {
    const int half = rotary_dim / 2;
    cos_out.resize(static_cast<size_t>(half));
    sin_out.resize(static_cast<size_t>(half));
    for (int i = 0; i < half; ++i) {
      const float angle = static_cast<float>(pos) * inv_freq[static_cast<size_t>(i)];
      cos_out[static_cast<size_t>(i)] = std::cos(angle);
      sin_out[static_cast<size_t>(i)] = std::sin(angle);
    }
  }

  void run_hc_mix(const HyperConnectionWeights& hc, const float* hyper_in, float* mixed_out,
                  float* inject_out) const {
    const int H = cfg.hidden_size;
    const int C = cfg.hc_count;
    const int hc_hidden = C * H;
    const float inv_c = 1.f / static_cast<float>(C);

    std::vector<float> normed(static_cast<size_t>(hc_hidden));
    rms_norm_offset(hyper_in, hc.hc_norm.data(), normed.data(), hc_hidden, H, cfg.rms_norm_eps);

    std::vector<float> low(static_cast<size_t>(cfg.hc_lowrank));
    run_matvec(hc.input_mix_down, normed.data(), low.data(), cfg.hc_lowrank, hc_hidden);
    for (int i = 0; i < cfg.hc_lowrank; ++i) low[static_cast<size_t>(i)] = silu_f(low[static_cast<size_t>(i)] * inv_c);

    std::vector<float> gate(static_cast<size_t>(hc_hidden));
    run_matvec(hc.input_mix_up, low.data(), gate.data(), hc_hidden, cfg.hc_lowrank);

    std::fill(mixed_out, mixed_out + H, 0.f);
    for (int s = 0; s < C; ++s) {
      const int off = s * H;
      for (int i = 0; i < H; ++i) {
        mixed_out[i] += sigmoid_f(gate[static_cast<size_t>(off + i)]) * normed[static_cast<size_t>(off + i)];
      }
    }
    for (int i = 0; i < H; ++i) mixed_out[i] *= inv_c;

    if (hc.has_inject && inject_out) {
      run_matvec(hc.block_inject, normed.data(), inject_out, C, hc_hidden);
      for (int s = 0; s < C; ++s) inject_out[s] = 2.f * sigmoid_f(inject_out[s] * inv_c);
    }
  }

  void run_hc_combine(float* hyper_io, const float* block_out, const float* inject) const {
    const int H = cfg.hidden_size;
    const int C = cfg.hc_count;
    for (int s = 0; s < C; ++s) {
      const float g = inject[s];
      float* dst = hyper_io + static_cast<size_t>(s) * static_cast<size_t>(H);
      for (int i = 0; i < H; ++i) dst[i] += g * block_out[i];
    }
  }

  void lookup_ple_row(const PleWeights& ple, int64_t global_row, float* dst) const {
    // Binary search shard_row_starts to find which shard holds global_row.
    size_t lo = 0;
    size_t hi = ple.ngram_shards.size();
    while (lo + 1 < hi) {
      const size_t mid = (lo + hi) / 2;
      if (ple.shard_row_starts[mid] <= global_row) lo = mid;
      else hi = mid;
    }
    const MappedTensor& shard = ple.ngram_shards[lo];
    const int64_t local_row = global_row - ple.shard_row_starts[lo];
    if (local_row < 0 || local_row >= shard.shape[0]) fail("tensor");
    decode_mapped_row_to_f32(shard, local_row, ple.head_dim, dst);
  }

  void run_ple(const PleWeights& ple, Model::State::PleState& st, int32_t token_id, float* hyper_io) const {
    const int H = cfg.hidden_size;
    const int C = cfg.hc_count;
    const int hc_hidden = C * H;
    const int N = cfg.ngram_size;
    const int hpn = cfg.heads_per_ngram;

    // 1. Shifted token IDs ignoring EOS boundaries.
    std::vector<int64_t> shifted(static_cast<size_t>(N));
    shifted[0] = static_cast<int64_t>(token_id);
    for (int s = 1; s < N; ++s) {
      if (static_cast<size_t>(s) <= st.token_hist.size()) {
        shifted[static_cast<size_t>(s)] = static_cast<int64_t>(st.token_hist[st.token_hist.size() - static_cast<size_t>(s)]);
      } else {
        shifted[static_cast<size_t>(s)] = static_cast<int64_t>(cfg.eos_token_id);
      }
    }
    if (token_id == cfg.eos_token_id) {
      st.token_hist.clear();
    } else {
      st.token_hist.push_back(token_id);
      if (static_cast<int>(st.token_hist.size()) > N - 1) {
        st.token_hist.erase(st.token_hist.begin());
      }
    }

    // 2. Hash n-grams and gather concatenated PLE embedding [ple_embed_dim].
    std::vector<float> emb(static_cast<size_t>(cfg.ple_embed_dim));
    int64_t mixed = shifted[0] * ple.layer_multipliers[0];
    int head_idx = 0;
    for (int pos = 1; pos < N; ++pos) {
      mixed ^= (shifted[static_cast<size_t>(pos)] * ple.layer_multipliers[static_cast<size_t>(pos)]);
      for (int h = 0; h < hpn; ++h, ++head_idx) {
        const int64_t mod = ple.ngram_heads_vocab_sizes[static_cast<size_t>(head_idx)];
        const int64_t rem = ((mixed % mod) + mod) % mod;
        const int64_t global_row = rem + ple.ngram_heads_offsets[static_cast<size_t>(head_idx)];
        lookup_ple_row(ple, global_row, emb.data() + static_cast<size_t>(head_idx) * static_cast<size_t>(ple.head_dim));
      }
    }

    // 3. Project to keys [hc_hidden] and shared value [H], compute stream gates.
    std::vector<float> key_raw(static_cast<size_t>(hc_hidden));
    std::vector<float> val(static_cast<size_t>(H));
    run_matvec(ple.key_proj, emb.data(), key_raw.data(), hc_hidden, cfg.ple_embed_dim);
    run_matvec(ple.value_proj, emb.data(), val.data(), H, cfg.ple_embed_dim);

    std::vector<float> key_n(static_cast<size_t>(hc_hidden));
    std::vector<float> query_n(static_cast<size_t>(hc_hidden));
    rms_norm_offset(key_raw.data(), ple.norm_key.data(), key_n.data(), hc_hidden, H, cfg.rms_norm_eps);
    rms_norm_offset(hyper_io, ple.norm_query.data(), query_n.data(), hc_hidden, H, cfg.rms_norm_eps);

    const float inv_sqrt_h = 1.f / std::sqrt(static_cast<float>(H));
    std::vector<float> gated_val(static_cast<size_t>(hc_hidden));
    for (int s = 0; s < C; ++s) {
      const int off = s * H;
      double dot = 0.0;
      for (int i = 0; i < H; ++i) {
        dot += static_cast<double>(key_n[static_cast<size_t>(off + i)]) *
               static_cast<double>(query_n[static_cast<size_t>(off + i)]);
      }
      const float g = sigmoid_f(static_cast<float>(dot) * inv_sqrt_h);
      for (int i = 0; i < H; ++i) gated_val[static_cast<size_t>(off + i)] = g * val[static_cast<size_t>(i)];
    }

    // 4. norm_conv + causal dilated depthwise conv1d + residual gated_val.
    std::vector<float> conv_in(static_cast<size_t>(hc_hidden));
    rms_norm_offset(gated_val.data(), ple.norm_conv.data(), conv_in.data(), hc_hidden, H, cfg.rms_norm_eps);

    const int K = cfg.ple_conv_kernel_size;
    const int D = cfg.ngram_size;
    const int state_len = st.conv_len;  // (K - 1) * D
    const float* w = ple.conv1d.data();

    for (int c = 0; c < hc_hidden; ++c) {
      const float* wc = w + static_cast<size_t>(c) * static_cast<size_t>(K);
      float acc = wc[K - 1] * conv_in[static_cast<size_t>(c)];
      if (state_len > 0) {
        for (int k = 0; k < K - 1; ++k) {
          const int lag = (K - 1 - k) * D;
          // Ring buffer: slot (cursor - lag) mod state_len holds sample from (t - lag).
          int idx = (st.conv_cursor - lag) % state_len;
          if (idx < 0) idx += state_len;
          acc += wc[k] * st.conv_buf[static_cast<size_t>(idx) * static_cast<size_t>(hc_hidden) + static_cast<size_t>(c)];
        }
      }
      hyper_io[c] += gated_val[static_cast<size_t>(c)] + acc;
    }

    if (state_len > 0) {
      std::memcpy(st.conv_buf.data() + static_cast<size_t>(st.conv_cursor) * static_cast<size_t>(hc_hidden),
                  conv_in.data(), static_cast<size_t>(hc_hidden) * sizeof(float));
      st.conv_cursor = (st.conv_cursor + 1) % state_len;
    }
  }

  void run_linear_attn(const LinearAttnWeights& la, Model::State::LinearState& st, const float* x,
                       float* out) const {
    const int H = cfg.hidden_size;
    const int nk = cfg.linear_num_key_heads;
    const int dk = cfg.linear_key_head_dim;
    const int nv = cfg.linear_num_value_heads;
    const int dv = cfg.linear_value_head_dim;
    const int key_dim = nk * dk;
    const int val_dim = nv * dv;
    const int conv_dim = 2 * key_dim + val_dim;
    const int K = cfg.linear_conv_kernel_dim;

    std::vector<float> qkv(static_cast<size_t>(conv_dim));
    std::vector<float> z(static_cast<size_t>(val_dim));
    std::vector<float> a(static_cast<size_t>(nv));
    std::vector<float> b(static_cast<size_t>(nv));
    run_matvec(la.in_proj_qkv, x, qkv.data(), conv_dim, H);
    run_matvec(la.in_proj_z, x, z.data(), val_dim, H);
    run_matvec(la.in_proj_a, x, a.data(), nv, H);
    run_matvec(la.in_proj_b, x, b.data(), nv, H);

    // Causal depthwise conv1d + SiLU.
    std::vector<float> conv_out(static_cast<size_t>(conv_dim));
    const int hist_len = K - 1;
    for (int c = 0; c < conv_dim; ++c) {
      const float* wc = la.conv1d.data() + static_cast<size_t>(c) * static_cast<size_t>(K);
      float acc = wc[K - 1] * qkv[static_cast<size_t>(c)];
      for (int k = 0; k < hist_len; ++k) {
        acc += wc[k] * st.conv_buf[static_cast<size_t>(k) * static_cast<size_t>(conv_dim) + static_cast<size_t>(c)];
      }
      conv_out[static_cast<size_t>(c)] = silu_f(acc);
    }
    if (hist_len > 0) {
      if (hist_len > 1) {
        std::memmove(st.conv_buf.data(), st.conv_buf.data() + static_cast<size_t>(conv_dim),
                     static_cast<size_t>(hist_len - 1) * static_cast<size_t>(conv_dim) * sizeof(float));
      }
      std::memcpy(st.conv_buf.data() + static_cast<size_t>(hist_len - 1) * static_cast<size_t>(conv_dim),
                  qkv.data(), static_cast<size_t>(conv_dim) * sizeof(float));
    }

    float* q_all = conv_out.data();
    float* k_all = conv_out.data() + key_dim;
    const float* v_all = conv_out.data() + 2 * key_dim;

    // L2 normalize Q and K per head (eps = 1e-6), scale Q by 1/sqrt(dk).
    const float q_scale = 1.f / std::sqrt(static_cast<float>(dk));
    for (int h = 0; h < nk; ++h) {
      float* qh = q_all + static_cast<size_t>(h) * static_cast<size_t>(dk);
      float* kh = k_all + static_cast<size_t>(h) * static_cast<size_t>(dk);
      double qss = 0.0;
      double kss = 0.0;
      for (int i = 0; i < dk; ++i) {
        qss += static_cast<double>(qh[i]) * static_cast<double>(qh[i]);
        kss += static_cast<double>(kh[i]) * static_cast<double>(kh[i]);
      }
      const float qinv = static_cast<float>(1.0 / std::sqrt(qss + 1e-6)) * q_scale;
      const float kinv = static_cast<float>(1.0 / std::sqrt(kss + 1e-6));
      for (int i = 0; i < dk; ++i) {
        qh[i] *= qinv;
        kh[i] *= kinv;
      }
    }

    // Recurrent Gated DeltaNet update per value head (parallel across heads).
    const int repeat = nv / nk;
    std::vector<float> o_all(static_cast<size_t>(val_dim));
    pool.parallel_for(nv, [&](int hv) {
      const int hk = hv / repeat;
      const float* qh = q_all + static_cast<size_t>(hk) * static_cast<size_t>(dk);
      const float* kh = k_all + static_cast<size_t>(hk) * static_cast<size_t>(dk);
      const float* vh = v_all + static_cast<size_t>(hv) * static_cast<size_t>(dv);
      const float* zh = z.data() + static_cast<size_t>(hv) * static_cast<size_t>(dv);
      float* oh = o_all.data() + static_cast<size_t>(hv) * static_cast<size_t>(dv);
      float* S = st.s_state.data() + static_cast<size_t>(hv) * static_cast<size_t>(dk) * static_cast<size_t>(dv);

      const float g = -std::exp(la.A_log[static_cast<size_t>(hv)]) *
                      softplus_f(a[static_cast<size_t>(hv)] + la.dt_bias[static_cast<size_t>(hv)]);
      const float decay = std::exp(g);
      const float beta = sigmoid_f(b[static_cast<size_t>(hv)]);

      std::vector<float> kv_mem(static_cast<size_t>(dv), 0.f);
      for (int i = 0; i < dk; ++i) {
        float* Srow = S + static_cast<size_t>(i) * static_cast<size_t>(dv);
        const float ki = kh[i];
        for (int j = 0; j < dv; ++j) {
          Srow[j] *= decay;
          kv_mem[static_cast<size_t>(j)] += Srow[j] * ki;
        }
      }
      std::vector<float> delta(static_cast<size_t>(dv));
      for (int j = 0; j < dv; ++j) delta[static_cast<size_t>(j)] = (vh[j] - kv_mem[static_cast<size_t>(j)]) * beta;

      std::vector<float> raw_o(static_cast<size_t>(dv), 0.f);
      for (int i = 0; i < dk; ++i) {
        float* Srow = S + static_cast<size_t>(i) * static_cast<size_t>(dv);
        const float ki = kh[i];
        const float qi = qh[i];
        for (int j = 0; j < dv; ++j) {
          const float updated = Srow[j] + ki * delta[static_cast<size_t>(j)];
          Srow[j] = updated;
          raw_o[static_cast<size_t>(j)] += updated * qi;
        }
      }
      rms_norm_gated(raw_o.data(), zh, la.norm.data(), oh, dv, cfg.rms_norm_eps, cfg.linear_output_gate_sigmoid);
    });

    run_matvec(la.out_proj, o_all.data(), out, H, val_dim);
  }

  void run_full_attn(const FullAttnWeights& fa, Model::State::FullState& st, const float* x, int pos,
                     const std::vector<float>& cos_row, const std::vector<float>& sin_row, float* out) const {
    const int H = cfg.hidden_size;
    const int nh = cfg.num_attention_heads;
    const int nkv = cfg.num_key_value_heads;
    const int hd = cfg.head_dim;
    const int q_dim = nh * hd;
    const int kv_dim = nkv * hd;

    std::vector<float> qg(static_cast<size_t>(q_dim * 2));
    std::vector<float> k_cur(static_cast<size_t>(kv_dim));
    std::vector<float> v_cur(static_cast<size_t>(kv_dim));
    run_matvec(fa.q_proj, x, qg.data(), q_dim * 2, H);
    run_matvec(fa.k_proj, x, k_cur.data(), kv_dim, H);
    run_matvec(fa.v_proj, x, v_cur.data(), kv_dim, H);

    // Split per-head [q_h, gate_h] and apply q_norm + partial RoPE.
    std::vector<float> q_cur(static_cast<size_t>(q_dim));
    std::vector<float> gate_cur(static_cast<size_t>(q_dim));
    for (int h = 0; h < nh; ++h) {
      const float* src_q = qg.data() + static_cast<size_t>(h) * static_cast<size_t>(2 * hd);
      const float* src_g = src_q + hd;
      float* dst_q = q_cur.data() + static_cast<size_t>(h) * static_cast<size_t>(hd);
      float* dst_g = gate_cur.data() + static_cast<size_t>(h) * static_cast<size_t>(hd);
      rms_norm_offset(src_q, fa.q_norm.data(), dst_q, hd, hd, cfg.rms_norm_eps);
      apply_partial_rope(dst_q, rotary_dim, cos_row.data(), sin_row.data());
      std::memcpy(dst_g, src_g, static_cast<size_t>(hd) * sizeof(float));
    }
    for (int hk = 0; hk < nkv; ++hk) {
      float* kh = k_cur.data() + static_cast<size_t>(hk) * static_cast<size_t>(hd);
      rms_norm_offset(kh, fa.k_norm.data(), kh, hd, hd, cfg.rms_norm_eps);
      apply_partial_rope(kh, rotary_dim, cos_row.data(), sin_row.data());
    }

    // Append to KV cache.
    st.k_cache.insert(st.k_cache.end(), k_cur.begin(), k_cur.end());
    st.v_cache.insert(st.v_cache.end(), v_cur.begin(), v_cur.end());
    st.seq_len += 1;
    const int seq_len = st.seq_len;

    // QSA Indexer sparse block selection (activates only when seq_len > indexer_budget).
    std::vector<int> selected_tokens;
    bool use_sparse = false;
    if (fa.has_indexer) {
      const int idx_nh = cfg.indexer_n_heads;
      const int idx_nkv = cfg.indexer_kv_heads;
      const int idx_hd = cfg.indexer_head_dim;
      const int idx_total = (idx_nh + idx_nkv) * idx_hd;
      const int idx_rope = std::min(rotary_dim, idx_hd);

      std::vector<float> idx_qk(static_cast<size_t>(idx_total));
      run_matvec(fa.index_qk_proj, x, idx_qk.data(), idx_total, H);
      float* idx_q = idx_qk.data();
      float* idx_k = idx_qk.data() + idx_nh * idx_hd;
      for (int h = 0; h < idx_nh; ++h) {
        float* qh = idx_q + static_cast<size_t>(h) * static_cast<size_t>(idx_hd);
        rms_norm_offset(qh, fa.index_q_norm.data(), qh, idx_hd, idx_hd, cfg.rms_norm_eps);
        apply_partial_rope(qh, idx_rope, cos_row.data(), sin_row.data());
      }
      for (int hk = 0; hk < idx_nkv; ++hk) {
        float* kh = idx_k + static_cast<size_t>(hk) * static_cast<size_t>(idx_hd);
        rms_norm_offset(kh, fa.index_k_norm.data(), kh, idx_hd, idx_hd, cfg.rms_norm_eps);
        apply_partial_rope(kh, idx_rope, cos_row.data(), sin_row.data());
      }
      st.idx_k_cache.insert(st.idx_k_cache.end(), idx_k, idx_k + idx_nkv * idx_hd);

      if (seq_len > cfg.indexer_budget) {
        use_sparse = true;
        const int cr = cfg.indexer_compress_ratio;
        const int num_blocks = (seq_len + cr - 1) / cr;
        const int block_topk = std::min(num_blocks, std::max(1, cfg.indexer_budget / cr));
        const float idx_scale = 1.f / std::sqrt(static_cast<float>(idx_hd));
        std::vector<std::pair<float, int>> block_scores(static_cast<size_t>(num_blocks));
        std::vector<float> k_pool(static_cast<size_t>(idx_hd));
        for (int b = 0; b < num_blocks; ++b) {
          const int t0 = b * cr;
          const int t1 = std::min(seq_len, t0 + cr);
          const float inv_len = 1.f / static_cast<float>(t1 - t0);
          std::fill(k_pool.begin(), k_pool.end(), 0.f);
          for (int t = t0; t < t1; ++t) {
            const float* kt = st.idx_k_cache.data() + static_cast<size_t>(t) * static_cast<size_t>(idx_nkv * idx_hd);
            for (int d = 0; d < idx_hd; ++d) k_pool[static_cast<size_t>(d)] += kt[d];
          }
          for (int d = 0; d < idx_hd; ++d) k_pool[static_cast<size_t>(d)] *= inv_len;
          float score = 0.f;
          for (int h = 0; h < idx_nh; ++h) {
            const float* qh = idx_q + static_cast<size_t>(h) * static_cast<size_t>(idx_hd);
            const float dot = dot_row_f32(qh, k_pool.data(), idx_hd) * idx_scale;
            if (dot > 0.f) score += dot;
          }
          // Current query's block is always kept.
          if (b == num_blocks - 1) score = std::numeric_limits<float>::infinity();
          block_scores[static_cast<size_t>(b)] = {score, b};
        }
        std::nth_element(block_scores.begin(), block_scores.begin() + block_topk, block_scores.end(),
                         [](const auto& a, const auto& b) { return a.first > b.first; });
        std::vector<int> keep_blocks;
        keep_blocks.reserve(static_cast<size_t>(block_topk));
        for (int i = 0; i < block_topk; ++i) keep_blocks.push_back(block_scores[static_cast<size_t>(i)].second);
        std::sort(keep_blocks.begin(), keep_blocks.end());
        selected_tokens.reserve(static_cast<size_t>(block_topk) * static_cast<size_t>(cr));
        for (int b : keep_blocks) {
          const int t0 = b * cr;
          const int t1 = std::min(seq_len, t0 + cr);
          for (int t = t0; t < t1; ++t) selected_tokens.push_back(t);
        }
      }
    }

    // GQA Attention + sigmoid output gate.
    const int n_attend = use_sparse ? static_cast<int>(selected_tokens.size()) : seq_len;
    const int gqa_rep = nh / nkv;
    const float scale = 1.f / std::sqrt(static_cast<float>(hd));
    std::vector<float> attn_out(static_cast<size_t>(q_dim));

    pool.parallel_for(nh, [&](int h) {
      const int hk = h / gqa_rep;
      const float* qh = q_cur.data() + static_cast<size_t>(h) * static_cast<size_t>(hd);
      const float* gh = gate_cur.data() + static_cast<size_t>(h) * static_cast<size_t>(hd);
      float* oh = attn_out.data() + static_cast<size_t>(h) * static_cast<size_t>(hd);

      std::vector<float> scores(static_cast<size_t>(n_attend));
      float max_s = -std::numeric_limits<float>::infinity();
      for (int i = 0; i < n_attend; ++i) {
        const int t = use_sparse ? selected_tokens[static_cast<size_t>(i)] : i;
        const float* kt = st.k_cache.data() + (static_cast<size_t>(t) * static_cast<size_t>(nkv) + static_cast<size_t>(hk)) *
                                                  static_cast<size_t>(hd);
        const float s = dot_row_f32(qh, kt, hd) * scale;
        scores[static_cast<size_t>(i)] = s;
        if (s > max_s) max_s = s;
      }
      double sum_exp = 0.0;
      for (int i = 0; i < n_attend; ++i) {
        const float p = std::exp(scores[static_cast<size_t>(i)] - max_s);
        scores[static_cast<size_t>(i)] = p;
        sum_exp += p;
      }
      const float inv_sum = sum_exp > 0.0 ? static_cast<float>(1.0 / sum_exp) : 0.f;
      std::fill(oh, oh + hd, 0.f);
      for (int i = 0; i < n_attend; ++i) {
        const float p = scores[static_cast<size_t>(i)] * inv_sum;
        const int t = use_sparse ? selected_tokens[static_cast<size_t>(i)] : i;
        const float* vt = st.v_cache.data() + (static_cast<size_t>(t) * static_cast<size_t>(nkv) + static_cast<size_t>(hk)) *
                                                  static_cast<size_t>(hd);
        for (int d = 0; d < hd; ++d) oh[d] += p * vt[d];
      }
      for (int d = 0; d < hd; ++d) oh[d] *= sigmoid_f(gh[d]);
    });

    run_matvec(fa.o_proj, attn_out.data(), out, H, q_dim);
    (void)pos;
  }

  void run_mlp(const MoeWeights& mlp, const float* x, float* out) const {
    const int H = cfg.hidden_size;
    if (!mlp.is_moe) {
      const int F = cfg.moe_intermediate_size;
      std::vector<float> gate(static_cast<size_t>(F));
      std::vector<float> up(static_cast<size_t>(F));
      run_matvec(mlp.dense_gate, x, gate.data(), F, H);
      run_matvec(mlp.dense_up, x, up.data(), F, H);
      for (int i = 0; i < F; ++i) gate[static_cast<size_t>(i)] = silu_f(gate[static_cast<size_t>(i)]) * up[static_cast<size_t>(i)];
      run_matvec(mlp.dense_down, gate.data(), out, H, F);
      return;
    }

    const int E = cfg.num_experts;
    const int K = cfg.num_experts_per_tok;
    const int F = cfg.moe_intermediate_size;

    // 1. Router logits -> FP32 softmax -> top-K -> normalize weights.
    std::vector<float> router(static_cast<size_t>(E));
    run_matvec(mlp.gate, x, router.data(), E, H);
    float max_r = -std::numeric_limits<float>::infinity();
    for (int e = 0; e < E; ++e) {
      if (router[static_cast<size_t>(e)] > max_r) max_r = router[static_cast<size_t>(e)];
    }
    double sum_e = 0.0;
    for (int e = 0; e < E; ++e) {
      router[static_cast<size_t>(e)] = std::exp(router[static_cast<size_t>(e)] - max_r);
      sum_e += router[static_cast<size_t>(e)];
    }
    const float inv_e = sum_e > 0.0 ? static_cast<float>(1.0 / sum_e) : 0.f;
    std::vector<int> order(static_cast<size_t>(E));
    std::iota(order.begin(), order.end(), 0);
    std::partial_sort(order.begin(), order.begin() + K, order.end(), [&](int a, int b) {
      return router[static_cast<size_t>(a)] > router[static_cast<size_t>(b)];
    });
    std::vector<float> weights(static_cast<size_t>(K));
    float wsum = 0.f;
    for (int i = 0; i < K; ++i) {
      weights[static_cast<size_t>(i)] = router[static_cast<size_t>(order[static_cast<size_t>(i)])] * inv_e;
      wsum += weights[static_cast<size_t>(i)];
    }
    if (wsum > 0.f) {
      for (int i = 0; i < K; ++i) weights[static_cast<size_t>(i)] /= wsum;
    }

    // 2. Prefetch all K selected CPU experts concurrently so NVMe queues them while
    // the GPU computes the shared expert.
    for (int i = 0; i < K; ++i) {
      const int eid = order[static_cast<size_t>(i)];
      prefetch_mapped_slice(mlp.experts_gate_up, static_cast<int64_t>(eid) * static_cast<int64_t>(2 * F), 2 * F, H);
      prefetch_mapped_slice(mlp.experts_down, static_cast<int64_t>(eid) * static_cast<int64_t>(H), H, F);
    }

    std::fill(out, out + H, 0.f);

    // 3. Shared expert gated by sigmoid(shared_expert_gate @ x) (overlaps GPU with NVMe prefetch).
    if (mlp.has_shared) {
      const int SF = cfg.shared_expert_intermediate_size;
      const float sh_gate_scale = sigmoid_f(dot_row_f32(mlp.shared_expert_gate.data(), x, H));
      std::vector<float> sg(static_cast<size_t>(SF));
      std::vector<float> su(static_cast<size_t>(SF));
      run_matvec(mlp.shared_gate, x, sg.data(), SF, H);
      run_matvec(mlp.shared_up, x, su.data(), SF, H);
      for (int j = 0; j < SF; ++j) sg[static_cast<size_t>(j)] = silu_f(sg[static_cast<size_t>(j)]) * su[static_cast<size_t>(j)];
      run_matvec_add_scaled(mlp.shared_down, sg.data(), out, H, SF, sh_gate_scale);
    }

    // 4. Run ONLY the K selected routed experts.
    std::vector<float> gate_up(static_cast<size_t>(2 * F));
    std::vector<float> h_act(static_cast<size_t>(F));
    for (int i = 0; i < K; ++i) {
      const int eid = order[static_cast<size_t>(i)];
      const float w = weights[static_cast<size_t>(i)];
      const int64_t gu_row_off = static_cast<int64_t>(eid) * static_cast<int64_t>(2 * F);
      const int64_t dn_row_off = static_cast<int64_t>(eid) * static_cast<int64_t>(H);
      run_matvec(mlp.experts_gate_up, x, gate_up.data(), 2 * F, H, gu_row_off);
      for (int j = 0; j < F; ++j) {
        h_act[static_cast<size_t>(j)] = silu_f(gate_up[static_cast<size_t>(j)]) * gate_up[static_cast<size_t>(F + j)];
      }
      run_matvec_add_scaled(mlp.experts_down, h_act.data(), out, H, F, w, dn_row_off);
    }
  }

  std::vector<float> forward_one_token(int32_t token_id, Model::State& state, bool compute_logits) const {
    if (token_id < 0 || token_id >= cfg.vocab_size) fail("token id");
    const int H = cfg.hidden_size;
    const int C = cfg.hc_count;
    const int hc_hidden = C * H;
    const int pos = state.pos;

    // 1. Token embedding replicated across hc_count hyper-connection streams.
    std::vector<float> emb(static_cast<size_t>(H));
    decode_mapped_row_to_f32(embed_tokens, token_id, H, emb.data());

    std::vector<float> hyper(static_cast<size_t>(hc_hidden));
    for (int s = 0; s < C; ++s) {
      std::memcpy(hyper.data() + static_cast<size_t>(s) * static_cast<size_t>(H), emb.data(),
                  static_cast<size_t>(H) * sizeof(float));
    }

    std::vector<float> cos_row;
    std::vector<float> sin_row;
    compute_rope(pos, cos_row, sin_row);

    std::vector<float> block_in(static_cast<size_t>(H));
    std::vector<float> block_out(static_cast<size_t>(H));
    std::vector<float> inject(static_cast<size_t>(C));

    // 2. Decoder layers.
    int ple_idx = 0;
    int lin_idx = 0;
    int full_idx = 0;
    for (int l = 0; l < cfg.num_hidden_layers; ++l) {
      const LayerWeights& layer = layers[static_cast<size_t>(l)];

      if (layer.has_ple) {
        run_ple(layer.ple, state.ple_states[static_cast<size_t>(ple_idx++)], token_id, hyper.data());
      }

      run_hc_mix(layer.attn_hc, hyper.data(), block_in.data(), inject.data());
      if (layer.kind == 0u) {
        run_linear_attn(layer.linear_attn, state.linear_states[static_cast<size_t>(lin_idx++)], block_in.data(),
                        block_out.data());
      } else {
        run_full_attn(layer.full_attn, state.full_states[static_cast<size_t>(full_idx++)], block_in.data(), pos,
                      cos_row, sin_row, block_out.data());
      }
      run_hc_combine(hyper.data(), block_out.data(), inject.data());

      run_hc_mix(layer.mlp_hc, hyper.data(), block_in.data(), inject.data());
      run_mlp(layer.mlp, block_in.data(), block_out.data());
      run_hc_combine(hyper.data(), block_out.data(), inject.data());
    }

    state.pos = pos + 1;
    if (!compute_logits) return {};

    // 3. Final hyper-connection mixer + LM head.
    std::vector<float> final_h(static_cast<size_t>(H));
    run_hc_mix(final_hc, hyper.data(), final_h.data(), nullptr);

    std::vector<float> logits(static_cast<size_t>(cfg.vocab_size));
    run_matvec(lm_head, final_h.data(), logits.data(), cfg.vocab_size, H);
    return logits;
  }

  std::vector<float> forward_prefill(const std::vector<int32_t>& prompt_ids, Model::State& state) const {
    const int T = static_cast<int>(prompt_ids.size());
    if (T == 1) return forward_one_token(prompt_ids[0], state, true);

    const int H = cfg.hidden_size;
    const int C = cfg.hc_count;
    const int hc_hidden = C * H;
    const int base_pos = state.pos;

    // 1. Embed all prompt tokens and replicate across hc_count streams.
    std::vector<float> hypers(static_cast<size_t>(T) * static_cast<size_t>(hc_hidden));
    std::vector<float> emb(static_cast<size_t>(H));
    for (int t = 0; t < T; ++t) {
      const int32_t tid = prompt_ids[static_cast<size_t>(t)];
      if (tid < 0 || tid >= cfg.vocab_size) fail("token id");
      decode_mapped_row_to_f32(embed_tokens, tid, H, emb.data());
      float* dst = hypers.data() + static_cast<size_t>(t) * static_cast<size_t>(hc_hidden);
      for (int s = 0; s < C; ++s) {
        std::memcpy(dst + static_cast<size_t>(s) * static_cast<size_t>(H), emb.data(),
                    static_cast<size_t>(H) * sizeof(float));
      }
    }

    // Precompute RoPE tables for all prompt positions.
    std::vector<std::vector<float>> cos_rows(static_cast<size_t>(T));
    std::vector<std::vector<float>> sin_rows(static_cast<size_t>(T));
    for (int t = 0; t < T; ++t) {
      compute_rope(base_pos + t, cos_rows[static_cast<size_t>(t)], sin_rows[static_cast<size_t>(t)]);
    }

    std::vector<float> block_in(static_cast<size_t>(H));
    std::vector<float> block_out(static_cast<size_t>(H));
    std::vector<float> inject(static_cast<size_t>(C));

    std::vector<float> mlp_inputs(static_cast<size_t>(T) * static_cast<size_t>(H));
    std::vector<float> mlp_outputs(static_cast<size_t>(T) * static_cast<size_t>(H));
    std::vector<float> mlp_injects(static_cast<size_t>(T) * static_cast<size_t>(C));

    // 2. Process layer-by-layer across all T tokens so each layer's dense and MoE
    // weights are read from memory/page-cache once per prefill instead of T times.
    int ple_idx = 0;
    int lin_idx = 0;
    int full_idx = 0;
    for (int l = 0; l < cfg.num_hidden_layers; ++l) {
      const LayerWeights& layer = layers[static_cast<size_t>(l)];

      if (layer.has_ple) {
        auto& ple_st = state.ple_states[static_cast<size_t>(ple_idx++)];
        for (int t = 0; t < T; ++t) {
          run_ple(layer.ple, ple_st, prompt_ids[static_cast<size_t>(t)],
                  hypers.data() + static_cast<size_t>(t) * static_cast<size_t>(hc_hidden));
        }
      }

      if (layer.kind == 0u) {
        auto& lin_st = state.linear_states[static_cast<size_t>(lin_idx++)];
        for (int t = 0; t < T; ++t) {
          float* ht = hypers.data() + static_cast<size_t>(t) * static_cast<size_t>(hc_hidden);
          run_hc_mix(layer.attn_hc, ht, block_in.data(), inject.data());
          run_linear_attn(layer.linear_attn, lin_st, block_in.data(), block_out.data());
          run_hc_combine(ht, block_out.data(), inject.data());
        }
      } else {
        auto& full_st = state.full_states[static_cast<size_t>(full_idx++)];
        for (int t = 0; t < T; ++t) {
          float* ht = hypers.data() + static_cast<size_t>(t) * static_cast<size_t>(hc_hidden);
          run_hc_mix(layer.attn_hc, ht, block_in.data(), inject.data());
          run_full_attn(layer.full_attn, full_st, block_in.data(), base_pos + t, cos_rows[static_cast<size_t>(t)],
                        sin_rows[static_cast<size_t>(t)], block_out.data());
          run_hc_combine(ht, block_out.data(), inject.data());
        }
      }

      // MLP hyper-connection mix for all T tokens.
      for (int t = 0; t < T; ++t) {
        const float* ht = hypers.data() + static_cast<size_t>(t) * static_cast<size_t>(hc_hidden);
        run_hc_mix(layer.mlp_hc, ht, mlp_inputs.data() + static_cast<size_t>(t) * static_cast<size_t>(H),
                   mlp_injects.data() + static_cast<size_t>(t) * static_cast<size_t>(C));
      }

      if (!layer.mlp.is_moe) {
        for (int t = 0; t < T; ++t) {
          run_mlp(layer.mlp, mlp_inputs.data() + static_cast<size_t>(t) * static_cast<size_t>(H),
                  mlp_outputs.data() + static_cast<size_t>(t) * static_cast<size_t>(H));
        }
      } else {
        const int E = cfg.num_experts;
        const int K = cfg.num_experts_per_tok;
        const int F = cfg.moe_intermediate_size;
        std::fill(mlp_outputs.begin(), mlp_outputs.end(), 0.f);

        // Route all T tokens and bucket by expert id so each active expert weight
        // matrix is scanned once for all prompt tokens assigned to it.
        std::vector<std::vector<std::pair<int, float>>> buckets(static_cast<size_t>(E));
        std::vector<float> router(static_cast<size_t>(E));
        std::vector<int> order(static_cast<size_t>(E));
        for (int t = 0; t < T; ++t) {
          const float* xt = mlp_inputs.data() + static_cast<size_t>(t) * static_cast<size_t>(H);
          run_matvec(layer.mlp.gate, xt, router.data(), E, H);
          float max_r = -std::numeric_limits<float>::infinity();
          for (int e = 0; e < E; ++e) {
            if (router[static_cast<size_t>(e)] > max_r) max_r = router[static_cast<size_t>(e)];
          }
          double sum_e = 0.0;
          for (int e = 0; e < E; ++e) {
            router[static_cast<size_t>(e)] = std::exp(router[static_cast<size_t>(e)] - max_r);
            sum_e += router[static_cast<size_t>(e)];
          }
          const float inv_e = sum_e > 0.0 ? static_cast<float>(1.0 / sum_e) : 0.f;
          std::iota(order.begin(), order.end(), 0);
          std::partial_sort(order.begin(), order.begin() + K, order.end(), [&](int a, int b) {
            return router[static_cast<size_t>(a)] > router[static_cast<size_t>(b)];
          });
          float wsum = 0.f;
          for (int i = 0; i < K; ++i) wsum += router[static_cast<size_t>(order[static_cast<size_t>(i)])] * inv_e;
          const float norm = wsum > 0.f ? (1.f / wsum) : 0.f;
          for (int i = 0; i < K; ++i) {
            const int eid = order[static_cast<size_t>(i)];
            const float w = router[static_cast<size_t>(eid)] * inv_e * norm;
            buckets[static_cast<size_t>(eid)].push_back({t, w});
          }
        }

        std::vector<int> active_eids;
        active_eids.reserve(static_cast<size_t>(E));
        for (int eid = 0; eid < E; ++eid) {
          if (!buckets[static_cast<size_t>(eid)].empty()) active_eids.push_back(eid);
        }

        // Prefetch the first window of active CPU experts while running the GPU shared expert.
        constexpr size_t kPrefetchWindow = 8;
        const size_t init_pf = std::min(kPrefetchWindow, active_eids.size());
        for (size_t idx = 0; idx < init_pf; ++idx) {
          const int eid = active_eids[idx];
          prefetch_mapped_slice(layer.mlp.experts_gate_up, static_cast<int64_t>(eid) * static_cast<int64_t>(2 * F),
                                2 * F, H);
          prefetch_mapped_slice(layer.mlp.experts_down, static_cast<int64_t>(eid) * static_cast<int64_t>(H), H, F);
        }

        // Run shared expert across all T tokens (overlaps GPU compute with NVMe prefetch).
        if (layer.mlp.has_shared) {
          const int SF = cfg.shared_expert_intermediate_size;
          std::vector<float> sg(static_cast<size_t>(SF));
          std::vector<float> su(static_cast<size_t>(SF));
          for (int t = 0; t < T; ++t) {
            const float* xt = mlp_inputs.data() + static_cast<size_t>(t) * static_cast<size_t>(H);
            float* ot = mlp_outputs.data() + static_cast<size_t>(t) * static_cast<size_t>(H);
            const float sh_gate_scale = sigmoid_f(dot_row_f32(layer.mlp.shared_expert_gate.data(), xt, H));
            run_matvec(layer.mlp.shared_gate, xt, sg.data(), SF, H);
            run_matvec(layer.mlp.shared_up, xt, su.data(), SF, H);
            for (int j = 0; j < SF; ++j) {
              sg[static_cast<size_t>(j)] = silu_f(sg[static_cast<size_t>(j)]) * su[static_cast<size_t>(j)];
            }
            run_matvec_add_scaled(layer.mlp.shared_down, sg.data(), ot, H, SF, sh_gate_scale);
          }
        }

        // Run active routed experts grouped by eid with rolling NVMe prefetch.
        std::vector<float> gate_up(static_cast<size_t>(2 * F));
        std::vector<float> h_act(static_cast<size_t>(F));
        for (size_t idx = 0; idx < active_eids.size(); ++idx) {
          if (idx + kPrefetchWindow < active_eids.size()) {
            const int next_eid = active_eids[idx + kPrefetchWindow];
            prefetch_mapped_slice(layer.mlp.experts_gate_up,
                                  static_cast<int64_t>(next_eid) * static_cast<int64_t>(2 * F), 2 * F, H);
            prefetch_mapped_slice(layer.mlp.experts_down, static_cast<int64_t>(next_eid) * static_cast<int64_t>(H),
                                  H, F);
          }
          const int eid = active_eids[idx];
          const auto& items = buckets[static_cast<size_t>(eid)];
          const int64_t gu_row_off = static_cast<int64_t>(eid) * static_cast<int64_t>(2 * F);
          const int64_t dn_row_off = static_cast<int64_t>(eid) * static_cast<int64_t>(H);
          for (const auto& item : items) {
            const int t = item.first;
            const float w = item.second;
            const float* xt = mlp_inputs.data() + static_cast<size_t>(t) * static_cast<size_t>(H);
            float* ot = mlp_outputs.data() + static_cast<size_t>(t) * static_cast<size_t>(H);
            run_matvec(layer.mlp.experts_gate_up, xt, gate_up.data(), 2 * F, H, gu_row_off);
            for (int j = 0; j < F; ++j) {
              h_act[static_cast<size_t>(j)] =
                  silu_f(gate_up[static_cast<size_t>(j)]) * gate_up[static_cast<size_t>(F + j)];
            }
            run_matvec_add_scaled(layer.mlp.experts_down, h_act.data(), ot, H, F, w, dn_row_off);
          }
        }
      }

      for (int t = 0; t < T; ++t) {
        run_hc_combine(hypers.data() + static_cast<size_t>(t) * static_cast<size_t>(hc_hidden),
                       mlp_outputs.data() + static_cast<size_t>(t) * static_cast<size_t>(H),
                       mlp_injects.data() + static_cast<size_t>(t) * static_cast<size_t>(C));
      }
    }

    state.pos = base_pos + T;

    // 3. Final hyper-connection mixer + LM head for the last prompt token only.
    std::vector<float> final_h(static_cast<size_t>(H));
    run_hc_mix(final_hc, hypers.data() + static_cast<size_t>(T - 1) * static_cast<size_t>(hc_hidden), final_h.data(),
               nullptr);

    std::vector<float> logits(static_cast<size_t>(cfg.vocab_size));
    run_matvec(lm_head, final_h.data(), logits.data(), cfg.vocab_size, H);
    return logits;
  }
};

bool is_qwen4_directory(const std::filesystem::path& dir) {
  const std::filesystem::path bin = dir / "model.bin";
  if (std::filesystem::is_regular_file(bin)) {
    std::ifstream in(bin, std::ios::binary);
    uint8_t magic_bytes[4] = {};
    if (in && in.read(reinterpret_cast<char*>(magic_bytes), 4)) {
      const uint32_t magic = static_cast<uint32_t>(magic_bytes[0]) | (static_cast<uint32_t>(magic_bytes[1]) << 8) |
                             (static_cast<uint32_t>(magic_bytes[2]) << 16) | (static_cast<uint32_t>(magic_bytes[3]) << 24);
      if (magic == kQwen4Magic) return true;
      return false;
    }
  }
  const std::filesystem::path cfg_path = dir / "config.json";
  if (!std::filesystem::is_regular_file(cfg_path)) return false;
  try {
    const Json root = JsonParser(read_text_file(cfg_path)).parse();
    if (root.type != Json::Type::Object) return false;
    if (const Json* mt = find_key(root, "model_type");
        mt && mt->type == Json::Type::String && is_qwen4_model_type(mt->text)) {
      return true;
    }
    if (const Json* tc = find_key(root, "text_config"); tc && tc->type == Json::Type::Object) {
      if (const Json* mt = find_key(*tc, "model_type");
          mt && mt->type == Json::Type::String && is_qwen4_model_type(mt->text)) {
        return true;
      }
    }
  } catch (...) {
    return false;
  }
  return false;
}

Model::Model(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
Model::~Model() = default;

const Config& Model::config() const { return impl_->cfg; }
int Model::vocab_size() const { return impl_->cfg.vocab_size; }
int Model::max_seq_len() const { return impl_->cfg.max_position_embeddings; }

bool Model::is_split() const {
#ifdef LLM_NN_CUDA_CPU
  const int total = impl_->cfg.num_hidden_layers;
  const bool has_moe = impl_->cfg.num_experts > 0;
  return impl_->gpu_dense_layers < total || !impl_->gpu_lm_head ||
         (has_moe && impl_->gpu_moe_layers < total);
#else
  return false;
#endif
}

std::string Model::placement_summary() const {
#ifdef LLM_NN_CUDA_CPU
  const int total = impl_->cfg.num_hidden_layers;
  const bool has_moe = impl_->cfg.num_experts > 0;
  const size_t mb = (impl_->gpu_weight_bytes + (512ull << 10)) >> 20;
  std::string out = std::to_string(impl_->gpu_dense_layers) + "/" + std::to_string(total) + " dense";
  if (has_moe && impl_->gpu_moe_layers > 0) {
    out += " + " + std::to_string(impl_->gpu_moe_layers) + "/" + std::to_string(total) + " MoE";
  }
  out += " layers";
  if (impl_->gpu_lm_head) out += " + lm_head";
  out += " on CUDA (" + std::to_string(mb) + " MiB), ";
  const int cpu_dense = total - impl_->gpu_dense_layers;
  if (has_moe) {
    const int cpu_moe = total - impl_->gpu_moe_layers;
    out += std::to_string(cpu_dense) + "/" + std::to_string(total) + " dense + " +
           std::to_string(cpu_moe) + "/" + std::to_string(total) + " MoE layers";
  } else {
    out += std::to_string(cpu_dense) + "/" + std::to_string(total) + " dense layers";
  }
  if (!impl_->gpu_lm_head) out += " + lm_head";
  out += " on CPU";
  return out;
#else
  return "CPU mmap";
#endif
}

std::unique_ptr<Model> Model::load(nn::Context& ctx, const std::filesystem::path& dir) {
  (void)ctx;
  if (!std::filesystem::is_directory(dir)) fail("model");
  auto impl = std::make_unique<Impl>();
  std::map<std::string, MappedTensor> tensors;
  bool tie_embeddings = false;

  const std::filesystem::path bin_path = dir / "model.bin";
  if (std::filesystem::is_regular_file(bin_path)) {
    impl->files.emplace_back(bin_path);
    const MmapFile& mf = impl->files.back();
    BinReader r{mf.ptr, mf.size, 0};
    if (r.u32() != kQwen4Magic || r.u32() != kQwen4Version) fail("model");
    Config& c = impl->cfg;
    c.vocab_size = r.i32();
    c.hidden_size = r.i32();
    c.num_hidden_layers = r.i32();
    c.num_attention_heads = r.i32();
    c.num_key_value_heads = r.i32();
    c.head_dim = r.i32();
    c.max_position_embeddings = r.i32();
    c.rms_norm_eps = r.f32();
    c.rope_theta = r.f32();
    c.partial_rotary_factor = r.f32();
    c.hc_count = r.i32();
    c.hc_lowrank = r.i32();
    c.linear_conv_kernel_dim = r.i32();
    c.linear_key_head_dim = r.i32();
    c.linear_num_key_heads = r.i32();
    c.linear_num_value_heads = r.i32();
    c.linear_value_head_dim = r.i32();
    c.indexer_n_heads = r.i32();
    c.indexer_kv_heads = r.i32();
    c.indexer_head_dim = r.i32();
    c.indexer_budget = r.i32();
    c.indexer_compress_ratio = r.i32();
    c.num_experts = r.i32();
    c.num_experts_per_tok = r.i32();
    c.moe_intermediate_size = r.i32();
    c.shared_expert_intermediate_size = r.i32();
    c.ngram_size = r.i32();
    c.heads_per_ngram = r.i32();
    c.ple_conv_kernel_size = r.i32();
    c.ple_embed_dim = r.i32();
    c.split_ngram_parts = r.i32();
    c.eos_token_id = r.i32();
    const uint32_t num_ple = r.u32();
    if (num_ple > 10000u) fail("config");
    c.ple_layer_ids.resize(num_ple);
    for (uint32_t i = 0; i < num_ple; ++i) c.ple_layer_ids[i] = r.i32();
    if (c.num_hidden_layers < 1 || c.num_hidden_layers > 100000) fail("config");
    c.layer_types.resize(static_cast<size_t>(c.num_hidden_layers));
    for (int l = 0; l < c.num_hidden_layers; ++l) c.layer_types[static_cast<size_t>(l)] = r.u8();
    r.align8();
    const uint32_t flags = r.u32();
    tie_embeddings = (flags & 1u) != 0;
    c.linear_output_gate_sigmoid = (flags & 2u) != 0;
    const uint32_t tensor_count = r.u32();
    if (tensor_count == 0 || tensor_count > 1000000u) fail("model");
    for (uint32_t i = 0; i < tensor_count; ++i) {
      const uint32_t name_len = r.u32();
      if (name_len == 0 || name_len > 4096u) fail("tensor");
      std::string name = r.str(name_len);
      const uint32_t rank = r.u32();
      if (rank == 0 || rank > 4u) fail("tensor");
      MappedTensor mt;
      mt.shape.resize(rank);
      int64_t numel = 1;
      for (uint32_t d = 0; d < rank; ++d) {
        const int64_t dim = r.i64();
        if (dim < 1 || numel > std::numeric_limits<int64_t>::max() / dim) fail("tensor");
        mt.shape[d] = dim;
        numel *= dim;
      }
      mt.numel = numel;
      mt.dtype = static_cast<DType>(r.u32());
      const size_t elem_bytes = dtype_bytes(mt.dtype);
      r.align8();
      const uint64_t nbytes = static_cast<uint64_t>(numel) * static_cast<uint64_t>(elem_bytes);
      r.need(static_cast<size_t>(nbytes));
      mt.data = r.ptr + r.pos;
      r.pos += static_cast<size_t>(nbytes);
      r.align8();
      tensors.emplace(std::move(name), std::move(mt));
    }
  } else {
    // Load directly from an unimported Hugging Face safetensors directory.
    const Json cfg_root = JsonParser(read_text_file(dir / "config.json")).parse();
    impl->cfg = parse_hf_config(cfg_root);
    const Json* tc = find_key(cfg_root, "text_config");
    const Json& tcfg = (tc && tc->type == Json::Type::Object) ? *tc : cfg_root;
    if (const Json* tie = find_key(tcfg, "tie_word_embeddings"); tie && tie->type == Json::Type::Bool) {
      tie_embeddings = tie->b;
    }

    std::vector<std::filesystem::path> shard_paths;
    const std::filesystem::path idx_path = dir / "model.safetensors.index.json";
    if (std::filesystem::is_regular_file(idx_path)) {
      const Json idx = JsonParser(read_text_file(idx_path)).parse();
      const Json& wm = need_key(idx, "weight_map", "tensor");
      if (wm.type != Json::Type::Object) fail("tensor");
      std::map<std::string, int> seen;
      for (const auto& entry : wm.obj) {
        if (entry.second.type != Json::Type::String) fail("json");
        seen.emplace(entry.second.text, 0);
      }
      for (const auto& entry : seen) shard_paths.push_back(dir / entry.first);
    } else if (std::filesystem::is_regular_file(dir / "model.safetensors")) {
      shard_paths.push_back(dir / "model.safetensors");
    } else {
      fail("model");
    }

    impl->files.reserve(shard_paths.size());
    for (const auto& sp : shard_paths) {
      impl->files.emplace_back(sp);
      const MmapFile& mf = impl->files.back();
      if (mf.size < 8) fail("model");
      uint64_t hdr_len = 0;
      for (int i = 0; i < 8; ++i) hdr_len |= static_cast<uint64_t>(mf.ptr[i]) << (8 * i);
      if (hdr_len == 0 || 8 + hdr_len > mf.size) fail("model");
      const Json hdr = JsonParser(std::string_view(reinterpret_cast<const char*>(mf.ptr + 8), hdr_len)).parse();
      if (hdr.type != Json::Type::Object) fail("json");
      const size_t data_base = static_cast<size_t>(8 + hdr_len);
      for (const auto& entry : hdr.obj) {
        if (entry.first == "__metadata__") continue;
        if (entry.first.compare(0, 13, "model.visual.") == 0 || entry.first.compare(0, 4, "mtp.") == 0) continue;
        if (entry.second.type != Json::Type::Object) fail("json");
        const Json& dt_j = need_key(entry.second, "dtype", "tensor");
        if (dt_j.type != Json::Type::String) fail("dtype");
        DType dt = DType::F32;
        if (dt_j.text == "F32") dt = DType::F32;
        else if (dt_j.text == "F16") dt = DType::F16;
        else if (dt_j.text == "BF16") dt = DType::BF16;
        else if (dt_j.text == "I64") dt = DType::I64;
        else if (dt_j.text == "F8_E4M3") dt = DType::F8E4M3;
        else if (dt_j.text == "F8_E5M2") dt = DType::F8E5M2;
        else fail("dtype");
        const Json& sh_j = need_key(entry.second, "shape", "tensor");
        const Json& off_j = need_key(entry.second, "data_offsets", "tensor");
        if (sh_j.type != Json::Type::Array || off_j.type != Json::Type::Array || off_j.arr.size() != 2) fail("tensor");
        MappedTensor mt;
        mt.dtype = dt;
        int64_t numel = 1;
        for (const Json& d : sh_j.arr) {
          const int64_t dv = as_i64(d, "tensor");
          if (dv < 1 || numel > std::numeric_limits<int64_t>::max() / dv) fail("tensor");
          mt.shape.push_back(dv);
          numel *= dv;
        }
        mt.numel = numel;
        const int64_t begin = as_i64(off_j.arr[0], "tensor");
        const int64_t end = as_i64(off_j.arr[1], "tensor");
        if (end < begin || static_cast<uint64_t>(end - begin) != static_cast<uint64_t>(numel) * dtype_bytes(dt) ||
            data_base + static_cast<size_t>(end) > mf.size) {
          fail("tensor");
        }
        mt.data = mf.ptr + data_base + static_cast<size_t>(begin);
        tensors.emplace(canonical_tensor_name(entry.first), std::move(mt));
      }
    }
  }

  // Attach optional FP8 scale tensors (*_scale_inv / *_scale) to their FP8 weight tensors.
  for (auto& kv : tensors) {
    MappedTensor& mt = kv.second;
    if (!is_fp8(mt.dtype)) continue;
    const std::string& name = kv.first;
    std::vector<std::string> candidates = {name + "_scale_inv", name + "_scale"};
    if (name.size() > 7 && name.compare(name.size() - 7, 7, ".weight") == 0) {
      const std::string stem = name.substr(0, name.size() - 7);
      candidates.push_back(stem + ".weight_scale_inv");
      candidates.push_back(stem + ".weight_scale");
    }
    const MappedTensor* sc_t = nullptr;
    for (const std::string& cand : candidates) {
      const auto it = tensors.find(cand);
      if (it != tensors.end()) {
        sc_t = &it->second;
        break;
      }
    }
    if (!sc_t) continue;
    mt.scale = tensor_to_f32(*sc_t);
    if (sc_t->numel == 1) {
      mt.scale_mode = ScaleMode::Scalar;
    } else if (mt.shape.size() == 2) {
      const int64_t R = mt.shape[0];
      const int64_t C = mt.shape[1];
      if ((sc_t->shape.size() == 1 && sc_t->shape[0] == R) ||
          (sc_t->shape.size() == 2 && sc_t->shape[0] == R && sc_t->shape[1] == 1)) {
        mt.scale_mode = ScaleMode::PerRow;
      } else if (sc_t->shape.size() == 2) {
        mt.scale_mode = ScaleMode::Block2D;
        mt.scale_inner_rows = R;
        mt.scale_sr = sc_t->shape[0];
        mt.scale_sc = sc_t->shape[1];
        mt.scale_block_r = (R + mt.scale_sr - 1) / mt.scale_sr;
        mt.scale_block_c = (C + mt.scale_sc - 1) / mt.scale_sc;
      } else {
        fail("tensor");
      }
    } else if (mt.shape.size() == 3) {
      const int64_t E = mt.shape[0];
      const int64_t R = mt.shape[1];
      const int64_t C = mt.shape[2];
      if ((sc_t->shape.size() == 2 && sc_t->shape[0] == E && sc_t->shape[1] == R) ||
          (sc_t->shape.size() == 3 && sc_t->shape[0] == E && sc_t->shape[1] == R && sc_t->shape[2] == 1)) {
        mt.scale_mode = ScaleMode::PerRow;
      } else if (sc_t->shape.size() == 3 && sc_t->shape[0] == E) {
        mt.scale_mode = ScaleMode::Block2D;
        mt.scale_inner_rows = R;
        mt.scale_sr = sc_t->shape[1];
        mt.scale_sc = sc_t->shape[2];
        mt.scale_block_r = (R + mt.scale_sr - 1) / mt.scale_sr;
        mt.scale_block_c = (C + mt.scale_sc - 1) / mt.scale_sc;
      } else {
        fail("tensor");
      }
    } else {
      fail("tensor");
    }
  }

  // Validate config and bind weights.
  const Config& c = impl->cfg;
  if (c.vocab_size < 1 || c.hidden_size < 1 || c.num_hidden_layers < 1 || c.num_attention_heads < 1 ||
      c.num_key_value_heads < 1 || c.num_attention_heads % c.num_key_value_heads != 0 || c.head_dim < 2 ||
      c.hc_count < 1 || c.hc_lowrank < 1 || !(c.rms_norm_eps > 0.f) || !(c.rope_theta > 0.f)) {
    fail("config");
  }
  impl->rotary_dim = static_cast<int>(std::lround(static_cast<double>(c.head_dim) * c.partial_rotary_factor));
  if (impl->rotary_dim < 2 || impl->rotary_dim > c.head_dim || impl->rotary_dim % 2 != 0) fail("rope");
  const int half = impl->rotary_dim / 2;
  impl->inv_freq.resize(static_cast<size_t>(half));
  for (int i = 0; i < half; ++i) {
    impl->inv_freq[static_cast<size_t>(i)] =
        static_cast<float>(1.0 / std::pow(static_cast<double>(c.rope_theta),
                                          static_cast<double>(2 * i) / static_cast<double>(impl->rotary_dim)));
  }

  impl->embed_tokens = need_tensor(tensors, "embed_tokens.weight", {c.vocab_size, c.hidden_size});
  if (tensors.count("lm_head.weight")) {
    impl->lm_head = need_tensor(tensors, "lm_head.weight", {c.vocab_size, c.hidden_size});
  } else if (tie_embeddings) {
    impl->lm_head = impl->embed_tokens;
  } else {
    fail("tensor");
  }
  impl->final_hc = load_hc(tensors, "hyper_connection_mixer.", c, false);

  impl->layers.resize(static_cast<size_t>(c.num_hidden_layers));
  for (int l = 0; l < c.num_hidden_layers; ++l) {
    LayerWeights& lw = impl->layers[static_cast<size_t>(l)];
    lw.kind = c.layer_types[static_cast<size_t>(l)];
    const std::string p = "layers." + std::to_string(l) + ".";
    lw.attn_hc = load_hc(tensors, p + "attn_hyper_connection.", c, true);
    lw.mlp_hc = load_hc(tensors, p + "mlp_hyper_connection.", c, true);

    // Check if layer l has PLE (ple_layer_ids is 1-indexed, e.g. 2 -> layer index 1).
    const bool want_ple =
        std::find(c.ple_layer_ids.begin(), c.ple_layer_ids.end(), l + 1) != c.ple_layer_ids.end();
    if (want_ple) {
      lw.has_ple = true;
      const int hc_hidden = c.hc_count * c.hidden_size;
      const int ngram_heads = (c.ngram_size - 1) * c.heads_per_ngram;
      if (ngram_heads < 1 || c.ple_embed_dim % ngram_heads != 0) fail("config");
      const std::string pp = p + "ple.";
      lw.ple.ngram_heads = ngram_heads;
      lw.ple.head_dim = c.ple_embed_dim / ngram_heads;
      lw.ple.key_proj = need_tensor(tensors, pp + "key_proj.weight", {hc_hidden, c.ple_embed_dim});
      lw.ple.value_proj = need_tensor(tensors, pp + "value_proj.weight", {c.hidden_size, c.ple_embed_dim});
      lw.ple.norm_key = tensor_to_f32(need_tensor(tensors, pp + "norm_key.weight", {hc_hidden}));
      lw.ple.norm_query = tensor_to_f32(need_tensor(tensors, pp + "norm_query.weight", {hc_hidden}));
      lw.ple.norm_conv = tensor_to_f32(need_tensor(tensors, pp + "norm_conv.weight", {hc_hidden}));
      lw.ple.conv1d = tensor_to_f32(need_tensor(tensors, pp + "conv1d.weight", {hc_hidden, 1, c.ple_conv_kernel_size}));
      const std::string ep = pp + "ple_embedding.";
      lw.ple.layer_multipliers = tensor_to_i64(need_tensor(tensors, ep + "layer_multipliers", {c.ngram_size}));
      lw.ple.ngram_heads_offsets = tensor_to_i64(need_tensor(tensors, ep + "ngram_heads_offsets", {ngram_heads}));
      lw.ple.ngram_heads_vocab_sizes =
          tensor_to_i64(need_tensor(tensors, ep + "ngram_heads_vocab_sizes", {ngram_heads}));
      if (tensors.count(ep + "ngram_embedding.weight")) {
        const MappedTensor& t = tensors.at(ep + "ngram_embedding.weight");
        if (t.shape.size() != 2 || t.shape[1] != lw.ple.head_dim) fail("tensor");
        lw.ple.ngram_shards.push_back(t);
        lw.ple.shard_row_starts.push_back(0);
      } else {
        int64_t row_off = 0;
        for (int s = 0; s < c.split_ngram_parts; ++s) {
          const std::string sn = ep + "ngram_embedding.shard_" + std::to_string(s) + ".weight";
          const auto it = tensors.find(sn);
          if (it == tensors.end() || it->second.shape.size() != 2 || it->second.shape[1] != lw.ple.head_dim) {
            fail("tensor");
          }
          lw.ple.shard_row_starts.push_back(row_off);
          lw.ple.ngram_shards.push_back(it->second);
          row_off += it->second.shape[0];
        }
      }
    }

    if (lw.kind == 0u) {
      const int key_dim = c.linear_num_key_heads * c.linear_key_head_dim;
      const int val_dim = c.linear_num_value_heads * c.linear_value_head_dim;
      const int conv_dim = 2 * key_dim + val_dim;
      if (c.linear_num_value_heads % c.linear_num_key_heads != 0) fail("config");
      const std::string lp = p + "linear_attn.";
      lw.linear_attn.in_proj_qkv = need_tensor(tensors, lp + "in_proj_qkv.weight", {conv_dim, c.hidden_size});
      lw.linear_attn.in_proj_z = need_tensor(tensors, lp + "in_proj_z.weight", {val_dim, c.hidden_size});
      lw.linear_attn.in_proj_a = need_tensor(tensors, lp + "in_proj_a.weight", {c.linear_num_value_heads, c.hidden_size});
      lw.linear_attn.in_proj_b = need_tensor(tensors, lp + "in_proj_b.weight", {c.linear_num_value_heads, c.hidden_size});
      lw.linear_attn.conv1d =
          tensor_to_f32(need_tensor(tensors, lp + "conv1d.weight", {conv_dim, 1, c.linear_conv_kernel_dim}));
      lw.linear_attn.A_log = tensor_to_f32(need_tensor(tensors, lp + "A_log", {c.linear_num_value_heads}));
      lw.linear_attn.dt_bias = tensor_to_f32(need_tensor(tensors, lp + "dt_bias", {c.linear_num_value_heads}));
      lw.linear_attn.norm = tensor_to_f32(need_tensor(tensors, lp + "norm.weight", {c.linear_value_head_dim}));
      lw.linear_attn.out_proj = need_tensor(tensors, lp + "out_proj.weight", {c.hidden_size, val_dim});
    } else {
      const int q_dim = c.num_attention_heads * c.head_dim;
      const int kv_dim = c.num_key_value_heads * c.head_dim;
      const std::string ap = p + "self_attn.";
      lw.full_attn.q_proj = need_tensor(tensors, ap + "q_proj.weight", {q_dim * 2, c.hidden_size});
      lw.full_attn.k_proj = need_tensor(tensors, ap + "k_proj.weight", {kv_dim, c.hidden_size});
      lw.full_attn.v_proj = need_tensor(tensors, ap + "v_proj.weight", {kv_dim, c.hidden_size});
      lw.full_attn.o_proj = need_tensor(tensors, ap + "o_proj.weight", {c.hidden_size, q_dim});
      lw.full_attn.q_norm = tensor_to_f32(need_tensor(tensors, ap + "q_norm.weight", {c.head_dim}));
      lw.full_attn.k_norm = tensor_to_f32(need_tensor(tensors, ap + "k_norm.weight", {c.head_dim}));
      if (c.indexer_n_heads > 0 && tensors.count(ap + "indexer.index_qk_proj.weight")) {
        lw.full_attn.has_indexer = true;
        const int idx_total = (c.indexer_n_heads + c.indexer_kv_heads) * c.indexer_head_dim;
        lw.full_attn.index_qk_proj =
            need_tensor(tensors, ap + "indexer.index_qk_proj.weight", {idx_total, c.hidden_size});
        lw.full_attn.index_q_norm =
            tensor_to_f32(need_tensor(tensors, ap + "indexer.q_layernorm.weight", {c.indexer_head_dim}));
        lw.full_attn.index_k_norm =
            tensor_to_f32(need_tensor(tensors, ap + "indexer.k_layernorm.weight", {c.indexer_head_dim}));
      }
    }

    const std::string mp = p + "mlp.";
    if (c.num_experts > 0) {
      lw.mlp.is_moe = true;
      lw.mlp.gate = need_tensor(tensors, mp + "gate.weight", {c.num_experts, c.hidden_size});
      lw.mlp.experts_gate_up =
          need_tensor(tensors, mp + "experts.gate_up_proj", {c.num_experts, 2 * c.moe_intermediate_size, c.hidden_size});
      lw.mlp.experts_down =
          need_tensor(tensors, mp + "experts.down_proj", {c.num_experts, c.hidden_size, c.moe_intermediate_size});
      if (c.shared_expert_intermediate_size > 0) {
        lw.mlp.has_shared = true;
        lw.mlp.shared_gate =
            need_tensor(tensors, mp + "shared_expert.gate_proj.weight", {c.shared_expert_intermediate_size, c.hidden_size});
        lw.mlp.shared_up =
            need_tensor(tensors, mp + "shared_expert.up_proj.weight", {c.shared_expert_intermediate_size, c.hidden_size});
        lw.mlp.shared_down =
            need_tensor(tensors, mp + "shared_expert.down_proj.weight", {c.hidden_size, c.shared_expert_intermediate_size});
        lw.mlp.shared_expert_gate =
            tensor_to_f32(need_tensor(tensors, mp + "shared_expert_gate.weight", {1, c.hidden_size}));
      }
    } else {
      lw.mlp.is_moe = false;
      lw.mlp.dense_gate = need_tensor(tensors, mp + "gate_proj.weight", {c.moe_intermediate_size, c.hidden_size});
      lw.mlp.dense_up = need_tensor(tensors, mp + "up_proj.weight", {c.moe_intermediate_size, c.hidden_size});
      lw.mlp.dense_down = need_tensor(tensors, mp + "down_proj.weight", {c.hidden_size, c.moe_intermediate_size});
    }
  }

#ifdef LLM_NN_CUDA_CPU
  impl->ctx = &ctx;
  const int override_layers = ctx.cuda_layers_override();
  if (override_layers != 0) {
    const size_t avail = ctx.available_cuda_bytes();
    const int64_t max_x = std::max<int64_t>({
        static_cast<int64_t>(c.hc_count) * c.hidden_size,
        static_cast<int64_t>(c.ple_embed_dim),
        static_cast<int64_t>(c.linear_num_value_heads) * c.linear_value_head_dim,
        static_cast<int64_t>(c.num_attention_heads) * c.head_dim,
        static_cast<int64_t>(c.moe_intermediate_size),
        static_cast<int64_t>(c.shared_expert_intermediate_size),
    });
    const int64_t max_y = std::max<int64_t>({
        static_cast<int64_t>(c.vocab_size),
        static_cast<int64_t>(c.hc_count) * c.hidden_size,
        static_cast<int64_t>(2) * c.linear_num_key_heads * c.linear_key_head_dim +
            static_cast<int64_t>(c.linear_num_value_heads) * c.linear_value_head_dim,
        static_cast<int64_t>(2) * c.num_attention_heads * c.head_dim,
        static_cast<int64_t>(2) * c.moe_intermediate_size,
    });
    const size_t min_scratch = static_cast<size_t>(max_x + max_y) * sizeof(float);
    const size_t scratch_reserve = std::max(min_scratch, std::min<size_t>(avail / 8, 64ull << 20));
    size_t budget = avail > scratch_reserve ? (avail - scratch_reserve) : 0;

    if (budget > 0) {
      const int max_layers =
          override_layers > 0 ? std::min(override_layers, c.num_hidden_layers) : c.num_hidden_layers;
      const bool allow_head = (override_layers < 0) || (override_layers >= c.num_hidden_layers);

      // In auto mode, prioritize final_hc + lm_head first because lm_head runs on every
      // generated token over the full vocabulary; then pack prefix dense layers 0..L-1,
      // and finally pack prefix MoE expert layers 0..E-1 with any remaining VRAM.
      if (allow_head && override_layers < 0) {
        std::vector<MappedTensor*> head_group;
        collect_hc_tensors(impl->final_hc, head_group);
        head_group.push_back(&impl->lm_head);
        if (try_upload_group(ctx, head_group, budget, impl->gpu_weight_bytes)) {
          impl->gpu_lm_head = true;
        }
      }

      for (int l = 0; l < max_layers; ++l) {
        std::vector<MappedTensor*> dense_group;
        collect_layer_dense_tensors(impl->layers[static_cast<size_t>(l)], dense_group);
        if (!try_upload_group(ctx, dense_group, budget, impl->gpu_weight_bytes)) break;
        impl->gpu_dense_layers = l + 1;
      }

      if (allow_head && !impl->gpu_lm_head) {
        std::vector<MappedTensor*> head_group;
        collect_hc_tensors(impl->final_hc, head_group);
        head_group.push_back(&impl->lm_head);
        if (try_upload_group(ctx, head_group, budget, impl->gpu_weight_bytes)) {
          impl->gpu_lm_head = true;
        }
      }

      if (c.num_experts > 0 && impl->gpu_dense_layers > 0) {
        const int max_moe = std::min(max_layers, impl->gpu_dense_layers);
        for (int l = 0; l < max_moe; ++l) {
          std::vector<MappedTensor*> moe_group;
          collect_layer_moe_tensors(impl->layers[static_cast<size_t>(l)], moe_group);
          if (!try_upload_group(ctx, moe_group, budget, impl->gpu_weight_bytes)) break;
          impl->gpu_moe_layers = l + 1;
        }
      }

      if (impl->gpu_weight_bytes > 0) {
        impl->gpu_x.emplace(ctx, std::vector<int>{static_cast<int>(max_x)}, nn::DType::Float32,
                            nn::Place::Cuda);
        impl->gpu_y.emplace(ctx, std::vector<int>{static_cast<int>(max_y)}, nn::DType::Float32,
                            nn::Place::Cuda);
      }
    }
  }
#endif

  // Switch large mmap files to random access after sequential GPU weight upload finishes
  // so sparse MoE and PLE lookups do not trigger wasteful sequential readahead.
  for (const MmapFile& mf : impl->files) {
    if (mf.ptr && mf.size >= (1ull << 30)) {
      ::madvise(mf.ptr, mf.size, MADV_RANDOM);
    }
  }

  return std::unique_ptr<Model>(new Model(std::move(impl)));
}

void Model::StateDeleter::operator()(State* p) const { delete p; }

Model::StatePtr Model::create_state() const {
  const Config& c = impl_->cfg;
  StatePtr st(new State());
  const int hc_hidden = c.hc_count * c.hidden_size;
  const int ple_conv_len = (c.ple_conv_kernel_size - 1) * c.ngram_size;
  const int lin_conv_dim =
      2 * c.linear_num_key_heads * c.linear_key_head_dim + c.linear_num_value_heads * c.linear_value_head_dim;
  const int lin_hist = std::max(0, c.linear_conv_kernel_dim - 1);
  const size_t lin_s_size = static_cast<size_t>(c.linear_num_value_heads) *
                            static_cast<size_t>(c.linear_key_head_dim) *
                            static_cast<size_t>(c.linear_value_head_dim);

  for (int l = 0; l < c.num_hidden_layers; ++l) {
    const LayerWeights& lw = impl_->layers[static_cast<size_t>(l)];
    if (lw.has_ple) {
      State::PleState ps;
      ps.conv_len = ple_conv_len;
      ps.conv_buf.assign(static_cast<size_t>(ple_conv_len) * static_cast<size_t>(hc_hidden), 0.f);
      st->ple_states.push_back(std::move(ps));
    }
    if (lw.kind == 0u) {
      State::LinearState ls;
      ls.conv_buf.assign(static_cast<size_t>(lin_hist) * static_cast<size_t>(lin_conv_dim), 0.f);
      ls.s_state.assign(lin_s_size, 0.f);
      st->linear_states.push_back(std::move(ls));
    } else {
      st->full_states.emplace_back();
    }
  }
  return st;
}

std::vector<float> Model::prefill(const std::vector<int32_t>& prompt_ids, State& state) const {
  if (prompt_ids.empty()) throw std::invalid_argument("prompt");
  if (static_cast<int>(prompt_ids.size()) > impl_->cfg.max_position_embeddings) {
    throw std::invalid_argument("max_seq_len");
  }
  state = *create_state();
  return impl_->forward_prefill(prompt_ids, state);
}

std::vector<float> Model::decode_step(int32_t token_id, State& state) const {
  if (state.pos >= impl_->cfg.max_position_embeddings) throw std::invalid_argument("max_seq_len");
  return impl_->forward_one_token(token_id, state, true);
}

std::string Model::generate_ids(const Tokenizer& tok, const std::vector<int32_t>& prompt_ids, GenerateConfig cfg,
                                std::mt19937& rng) const {
  if (cfg.max_new_tokens < 1) throw std::invalid_argument("max_new_tokens");
  if (!std::isfinite(cfg.temperature) || cfg.temperature < 0.f) throw std::invalid_argument("temperature");
  if (cfg.top_k < 0) throw std::invalid_argument("top_k");
  if (!(cfg.top_p > 0.f && cfg.top_p <= 1.f)) throw std::invalid_argument("top_p");
  if (!std::isfinite(cfg.repetition_penalty) || cfg.repetition_penalty <= 0.f) {
    throw std::invalid_argument("repetition_penalty");
  }
  if (prompt_ids.empty()) throw std::invalid_argument("prompt");

  if (cfg.stop_ids.empty() && cfg.eos_id == -1) cfg.stop_ids = tok.stop_ids();
  const std::vector<int32_t> unavailable = tok.unavailable_ids(impl_->cfg.vocab_size);
  for (int32_t id : cfg.stop_ids) {
    if (!tok.has_token(id)) throw std::invalid_argument("stop token id");
  }
  if (cfg.eos_id != -1 && !tok.has_token(cfg.eos_id)) throw std::invalid_argument("eos_id");
  for (int32_t id : prompt_ids) {
    if (!tok.has_token(id)) throw std::invalid_argument("prompt token id");
  }
  if (static_cast<int64_t>(prompt_ids.size()) + static_cast<int64_t>(cfg.max_new_tokens) >
      static_cast<int64_t>(impl_->cfg.max_position_embeddings)) {
    throw std::invalid_argument("max_seq_len");
  }

  auto state = create_state();
  std::vector<float> logits = prefill(prompt_ids, *state);
  std::vector<int32_t> generated;
  std::vector<int32_t> seen = prompt_ids;
  generated.reserve(static_cast<size_t>(cfg.max_new_tokens));

  for (int n = 0; n < cfg.max_new_tokens; ++n) {
    const int32_t id = static_cast<int32_t>(
        sample_token(std::move(logits), cfg, rng, seen.data(), seen.size(), unavailable));
    if (is_stop_id(cfg, id)) break;
    generated.push_back(id);
    seen.push_back(id);
    if (n + 1 == cfg.max_new_tokens) break;
    logits = decode_step(id, *state);
  }
  return tok.decode(generated);
}

std::string Model::generate(const Tokenizer& tok, std::string_view prompt, GenerateConfig cfg,
                            std::mt19937& rng) const {
  const EncodeOptions opt =
      cfg.encode_options.value_or(EncodeOptions{tok.add_bos_default(), tok.add_eos_default()});
  return generate_ids(tok, tok.encode(prompt, opt), std::move(cfg), rng);
}

}  // namespace qwen4
}  // namespace llm
