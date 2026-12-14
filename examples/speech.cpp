#include "llm/data.hpp"
#include "llm/presets.hpp"
#include "llm/placement.hpp"
#include "llm/qwen3_tts.hpp"
#include "llm/speech.hpp"
#include "llm/train.hpp"
#include "tcp_stream.hpp"
#include "webui.hpp"

#include "nn/context.hpp"
#include "nn/optim.hpp"
#include "nn/transformer.hpp"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <iostream>
#include <limits>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unistd.h>
#include <variant>
#include <vector>

namespace {

void usage() {
  std::fputs(
      "usage: speech --model DIR [TEXT] [options]\n"
      "       speech self-test\n"
      "\n"
      "DIR holds either a converted Qwen3-TTS directory from hf import\n"
      "(config.json with model_type qwen3_tts, model.bin, tokenizer.json) or\n"
      "a causal llm::speech model.bin (vocab >= 1285). When TEXT is omitted,\n"
      "lines are read from stdin (/quit stops). Raw signed 16-bit little-endian\n"
      "PCM mono is written to stdout by default (24000 Hz for Qwen3-TTS,\n"
      "16000 Hz for llm::speech). self-test trains speech::tiny, saves and\n"
      "reloads model.bin, and checks synthesis.\n"
      "\n"
      "  --model DIR             model directory (model.bin) or checkpoint file\n"
      "  --text TEXT             text to synthesize (alternative to positional)\n"
      "  --speaker NAME          Qwen3-TTS speaker (e.g. ryan, serena, vivian)\n"
      "  --language NAME         Qwen3-TTS language (default english, or auto)\n"
      "  --instruct TEXT         optional Qwen3-TTS style instruction\n"
      "  --out FILE.wav          write PCM16 WAV to FILE instead of stdout\n"
      "  -o FILE.wav             short form of --out\n"
      "  --wav                   write PCM16 WAV to stdout instead of raw s16le\n"
      "  --stream-buffer [N]     split long input into fragments up to N bytes (default 200)\n"
      "  --pause-ms N            silence (ms) between streamed lines or fragments (default 0)\n"
      "  --max-new-tokens N      max frames per utterance\n"
      "  --temperature FLOAT     sampling temperature, 0 is greedy\n"
      "  --top-k N               top-k filter, 0 disables\n"
      "  --top-p FLOAT           nucleus filter in (0, 1]\n"
      "  --repeat-penalty FLOAT  repetition penalty\n"
      "  --seed N                RNG seed (default 1)\n"
      "  --from HOST PORT        listen on TCP and read UTF-8 text from one connection\n"
      "  --to HOST PORT          connect over TCP and write audio output\n"
      "  --keep-open             keep TCP listener open and reconnect --to automatically\n"
      "  --cuda-layers auto|N    GPU-first layer count on cuda_cpu (default auto)\n"
      "  --gpu-memory-mb N       cap GPU memory budget in MiB on cuda_cpu\n"
      "  --activation-dtype DTYPE f32|bf16|fp8-e4m3|fp8-e5m2\n"
      "  --webui [HOST:]PORT     serve a browser WebUI on http://HOST:PORT/ (default host 127.0.0.1)\n",
      stderr);
}

std::string need(int& i, int argc, char** argv) {
  if (i + 1 >= argc) {
    usage();
    std::exit(2);
  }
  ++i;
  return argv[i];
}

int parse_int(const std::string& text, int min_v, int max_v, const char* reason) {
  char* end = nullptr;
  errno = 0;
  const long value = std::strtol(text.c_str(), &end, 10);
  if (errno == ERANGE || end == text.c_str() || (end && *end != '\0') || value < min_v || value > max_v) {
    throw std::runtime_error(reason);
  }
  return static_cast<int>(value);
}

float parse_float(const std::string& text, const char* reason) {
  char* end = nullptr;
  errno = 0;
  const float value = std::strtof(text.c_str(), &end);
  if (errno == ERANGE || end == text.c_str() || (end && *end != '\0') || !std::isfinite(value)) {
    throw std::runtime_error(reason);
  }
  return value;
}

bool is_integer_token(std::string_view text) {
  if (text.empty()) return false;
  size_t i = 0;
  if (text[0] == '+' || text[0] == '-') {
    if (text.size() == 1) return false;
    i = 1;
  }
  for (; i < text.size(); ++i) {
    if (text[i] < '0' || text[i] > '9') return false;
  }
  return true;
}

bool is_ascii_space(char c) {
  return c == ' ' || c == '\t' || c == '\r' || c == '\n' || c == '\v' || c == '\f';
}

bool is_utf8_cont(char c) {
  return (static_cast<unsigned char>(c) & 0xC0u) == 0x80u;
}

size_t utf8_char_len(char c) {
  const unsigned char b = static_cast<unsigned char>(c);
  if ((b & 0x80u) == 0u) return 1;
  if ((b & 0xE0u) == 0xC0u) return 2;
  if ((b & 0xF0u) == 0xE0u) return 3;
  if ((b & 0xF8u) == 0xF0u) return 4;
  return 1;
}

bool is_cjk_sentence_end(std::string_view s, size_t end) {
  if (end < 3) return false;
  const unsigned char b0 = static_cast<unsigned char>(s[end - 3]);
  const unsigned char b1 = static_cast<unsigned char>(s[end - 2]);
  const unsigned char b2 = static_cast<unsigned char>(s[end - 1]);
  // U+3002 。 (E3 80 82), U+FF01 ！ (EF BC 81), U+FF1F ？ (EF BC 9F)
  return (b0 == 0xE3 && b1 == 0x80 && b2 == 0x82) ||
         (b0 == 0xEF && b1 == 0xBC && (b2 == 0x81 || b2 == 0x9F));
}

bool is_cjk_clause_end(std::string_view s, size_t end) {
  if (end < 3) return false;
  const unsigned char b0 = static_cast<unsigned char>(s[end - 3]);
  const unsigned char b1 = static_cast<unsigned char>(s[end - 2]);
  const unsigned char b2 = static_cast<unsigned char>(s[end - 1]);
  // U+3001 、 (E3 80 81), U+FF0C ， (EF BC 8C), U+FF1B ； (EF BC 9B), U+FF1A ： (EF BC 9A)
  return (b0 == 0xE3 && b1 == 0x80 && b2 == 0x81) ||
         (b0 == 0xEF && b1 == 0xBC && (b2 == 0x8C || b2 == 0x9A || b2 == 0x9B));
}

std::string trim_ascii(std::string_view s) {
  size_t begin = 0;
  while (begin < s.size() && is_ascii_space(s[begin])) ++begin;
  size_t end = s.size();
  while (end > begin && is_ascii_space(s[end - 1])) --end;
  return std::string(s.substr(begin, end - begin));
}

size_t choose_split(std::string_view s, size_t max_chars, bool flushing) {
  const size_t limit = std::min(max_chars, s.size());

  // 1. Prefer a sentence boundary ending at or before max_chars.
  for (size_t i = limit; i-- > 0;) {
    const char c = s[i];
    if (c == '.' || c == '!' || c == '?') {
      size_t end = i + 1;
      while (end < limit) {
        const char next = s[end];
        if (next == '"' || next == '\'' || next == ')' || next == ']') {
          ++end;
        } else if (end + 3 <= limit &&
                   static_cast<unsigned char>(s[end]) == 0xE2 &&
                   static_cast<unsigned char>(s[end + 1]) == 0x80 &&
                   (static_cast<unsigned char>(s[end + 2]) == 0x99 ||
                    static_cast<unsigned char>(s[end + 2]) == 0x9D)) {
          end += 3;
        } else {
          break;
        }
      }
      if (end <= limit && end < s.size() && is_ascii_space(s[end])) {
        return end;
      }
    }
    if (is_cjk_sentence_end(s, i + 1)) {
      return i + 1;
    }
  }

  // 2. Otherwise prefer a clause boundary.
  for (size_t i = limit; i-- > 0;) {
    const char c = s[i];
    if (c == ',' || c == ';' || c == ':') {
      const size_t end = i + 1;
      if (end <= limit && end < s.size() && is_ascii_space(s[end])) {
        return end;
      }
    }
    if (is_cjk_clause_end(s, i + 1)) {
      return i + 1;
    }
  }

  // 3. Otherwise split at the last whitespace boundary at or before max_chars.
  for (size_t i = limit; i > 0; --i) {
    if (i < s.size() && is_ascii_space(s[i])) {
      return i;
    }
  }

  // 4. Fallback: split at the last UTF-8 codepoint boundary <= max_chars.
  size_t cut = limit;
  while (cut > 0 && cut < s.size() && is_utf8_cont(s[cut])) {
    --cut;
  }
  if (cut > 0) return cut;

  // First codepoint itself exceeds max_chars; emit one full codepoint once received.
  const size_t cp_len = utf8_char_len(s[0]);
  if (s.size() < cp_len && !flushing) return 0;
  return std::min(s.size(), cp_len);
}

class StreamTextBuffer {
 public:
  StreamTextBuffer(size_t max_chars, bool allow_quit)
      : max_chars_(max_chars), allow_quit_(allow_quit) {
    if (max_chars_ < 1) throw std::runtime_error("stream_buffer");
  }

  bool stopped() const { return stopped_; }

  std::vector<std::string> push(std::string_view chunk) {
    std::vector<std::string> out;
    if (stopped_ || chunk.empty()) return out;

    size_t pos = 0;
    while (pos < chunk.size() && !stopped_) {
      const size_t nl = chunk.find('\n', pos);
      const bool has_nl = (nl != std::string_view::npos);
      const std::string_view seg =
          has_nl ? chunk.substr(pos, nl - pos) : chunk.substr(pos);

      append_bounded(seg, out);

      if (has_nl) {
        const std::string trimmed = trim_ascii(buf_);
        buf_.clear();
        if (allow_quit_ && !line_had_split_ && trimmed == "/quit") {
          stopped_ = true;
          line_had_split_ = false;
          break;
        }
        if (!trimmed.empty()) out.push_back(trimmed);
        line_had_split_ = false;
        pos = nl + 1;
      } else {
        break;
      }
    }
    return out;
  }

  std::vector<std::string> flush() {
    std::vector<std::string> out;
    if (stopped_) {
      buf_.clear();
      return out;
    }
    trim_leading();
    const std::string trimmed = trim_ascii(buf_);
    if (allow_quit_ && !line_had_split_ && trimmed == "/quit") {
      buf_.clear();
      stopped_ = true;
      line_had_split_ = false;
      return out;
    }
    buf_ = trimmed;
    while (!buf_.empty()) {
      if (buf_.size() <= max_chars_) {
        out.push_back(std::move(buf_));
        buf_.clear();
        break;
      }
      const size_t cut = choose_split(buf_, max_chars_, /*flushing=*/true);
      const std::string frag = trim_ascii(std::string_view(buf_).substr(0, cut));
      buf_.erase(0, cut);
      trim_leading();
      if (!frag.empty()) out.push_back(frag);
    }
    line_had_split_ = false;
    return out;
  }

 private:
  void trim_leading() {
    size_t i = 0;
    while (i < buf_.size() && is_ascii_space(buf_[i])) ++i;
    if (i > 0) buf_.erase(0, i);
  }

  void append_bounded(std::string_view seg, std::vector<std::string>& out) {
    const size_t step = max_chars_ + 4;
    size_t offset = 0;
    while (offset < seg.size()) {
      const size_t take = std::min(step, seg.size() - offset);
      buf_.append(seg.data() + offset, take);
      offset += take;
      drain(out);
    }
  }

  void drain(std::vector<std::string>& out) {
    trim_leading();
    while (buf_.size() > max_chars_) {
      const size_t cut = choose_split(buf_, max_chars_, /*flushing=*/false);
      if (cut == 0) break;
      const std::string frag = trim_ascii(std::string_view(buf_).substr(0, cut));
      buf_.erase(0, cut);
      trim_leading();
      if (!frag.empty()) {
        out.push_back(frag);
        line_had_split_ = true;
      }
    }
  }

  size_t max_chars_;
  bool allow_quit_;
  bool stopped_ = false;
  bool line_had_split_ = false;
  std::string buf_;
};

void write_raw_s16le(tcp_stream::OutputWriter& out, const llm::speech::Wave& wave) {
  if (wave.samples.empty()) return;
  const std::vector<unsigned char> encoded = llm::speech::wav_bytes(wave);
  if (encoded.size() < 44u) throw std::runtime_error("wav");
  out.write_full(encoded.data() + 44u, encoded.size() - 44u);
}

std::filesystem::path resolve_model(const std::filesystem::path& path) {
  if (std::filesystem::is_regular_file(path)) return path;
  const std::filesystem::path file = path / "model.bin";
  if (std::filesystem::is_regular_file(file)) return file;
  throw std::runtime_error("model");
}

void validate_cfg(const llm::speech::SpeechConfig& cfg) {
  if (cfg.max_new_tokens < 1) throw std::runtime_error("max_new_tokens");
  if (!std::isfinite(cfg.temperature) || cfg.temperature < 0.f) throw std::runtime_error("temperature");
  if (cfg.top_k < 0) throw std::runtime_error("top_k");
  if (!(cfg.top_p > 0.f && cfg.top_p <= 1.f)) throw std::runtime_error("top_p");
  if (!std::isfinite(cfg.repetition_penalty) || cfg.repetition_penalty <= 0.f) {
    throw std::runtime_error("repetition_penalty");
  }
}

llm::speech::Wave make_tone(float hz, float amplitude, int frames) {
  llm::speech::Wave wave;
  wave.sample_rate = llm::speech::kSampleRate;
  const int n = frames * llm::speech::kHop;
  wave.samples.resize(static_cast<size_t>(n));
  const float step = 2.f * 3.14159265358979323846f * hz / static_cast<float>(llm::speech::kSampleRate);
  for (int i = 0; i < n; ++i) {
    wave.samples[static_cast<size_t>(i)] = amplitude * std::sin(step * static_cast<float>(i));
  }
  return wave;
}

void append_ids(std::vector<int32_t>& dst, const std::vector<int32_t>& src) {
  dst.insert(dst.end(), src.begin(), src.end());
}

void run_self_test() {
  const llm::speech::Wave hi = make_tone(120.f, 0.25f, 8);
  const llm::speech::Wave lo = make_tone(250.f, 0.6f, 8);
  const std::vector<int32_t> hi_codes = llm::speech::encode_voice(hi);
  const std::vector<int32_t> lo_codes = llm::speech::encode_voice(lo);

  std::vector<int32_t> ids;
  append_ids(ids, llm::speech::speak_document("hi", hi));
  append_ids(ids, llm::speech::speak_document("lo", lo));
  llm::TextDataset data(ids, llm::speech::kVocab, llm::speech::kEos);

  nn::Context ctx;
  nn::Transformer model(ctx, llm::speech::tiny(), /*seed=*/1);
  nn::AdamW opt(llm::adamw_groups(model, 0.f), 1e-2f, 0.9f, 0.95f, 1e-8f);

  llm::TrainConfig train_cfg;
  train_cfg.learning_rate = 1e-2f;
  train_cfg.min_lr = 1e-2f;
  train_cfg.weight_decay = 0.f;
  train_cfg.batch_size = 4;
  train_cfg.seq_len = 12;
  train_cfg.max_steps = 300;
  train_cfg.warmup_steps = 0;
  train_cfg.log_every = 0;
  train_cfg.eval_every = 0;
  train_cfg.ckpt_every = 0;
  train_cfg.min_loss = 0.02f;

  std::mt19937 rng(1);
  llm::Trainer trainer(ctx, model, opt, train_cfg);
  trainer.fit(data, nullptr, rng);

  const std::filesystem::path dir = std::filesystem::temp_directory_path() / "llm-speech-self-test";
  std::filesystem::remove_all(dir);
  struct Cleanup {
    std::filesystem::path path;
    ~Cleanup() { std::filesystem::remove_all(path); }
  } cleanup{dir};
  std::filesystem::create_directories(dir);
  const std::filesystem::path ckpt = dir / "model.bin";
  model.save(ckpt, nullptr);

  nn::Transformer::Loaded loaded = nn::Transformer::load(ctx, ckpt, nn::LoadMode::Inference);
  llm::speech::SpeechConfig gen;
  gen.max_new_tokens = 16;
  gen.temperature = 0.f;
  const llm::speech::Wave said_hi = llm::speech::synthesize(ctx, loaded.model, "hi", gen, rng);
  const llm::speech::Wave said_lo = llm::speech::synthesize(ctx, loaded.model, "lo", gen, rng);
  llm::speech::write_wav(dir / "hi.wav", said_hi);
  llm::speech::write_wav(dir / "lo.wav", said_lo);
  const std::vector<int32_t> got_hi = llm::speech::encode_voice(llm::speech::read_wav(dir / "hi.wav"));
  const std::vector<int32_t> got_lo = llm::speech::encode_voice(llm::speech::read_wav(dir / "lo.wav"));
  const std::vector<unsigned char> wav_hi = llm::speech::wav_bytes(said_hi);
  if (got_hi != hi_codes || got_lo != lo_codes || wav_hi.size() != 44u + said_hi.samples.size() * 2u) {
    throw std::runtime_error("self-test");
  }

  // Test StreamTextBuffer fragmentation, UTF-8 safety, /quit, and chunk-size invariance.
  auto collect_chunks = [](std::string_view text, size_t max_chars, size_t chunk_size, bool allow_quit) {
    StreamTextBuffer buf(max_chars, allow_quit);
    std::vector<std::string> frags;
    for (size_t off = 0; off < text.size() && !buf.stopped(); off += chunk_size) {
      std::vector<std::string> got = buf.push(text.substr(off, std::min(chunk_size, text.size() - off)));
      frags.insert(frags.end(), got.begin(), got.end());
    }
    std::vector<std::string> tail = buf.flush();
    frags.insert(frags.end(), tail.begin(), tail.end());
    return frags;
  };

  // Sentence-boundary preference and chunk-size invariance.
  const std::string prose =
      "First sentence ends here. Second sentence is a bit longer! Third one asks? Fourth finishes.";
  const std::vector<std::string> expected_prose = {
      "First sentence ends here.",
      "Second sentence is a bit longer!",
      "Third one asks? Fourth finishes."};
  if (collect_chunks(prose, 40, prose.size(), false) != expected_prose ||
      collect_chunks(prose, 40, 7, false) != expected_prose ||
      collect_chunks(prose, 40, 1, false) != expected_prose) {
    throw std::runtime_error("self-test");
  }

  // Clause and word-boundary splitting on long unpunctuated streams.
  const std::vector<std::string> clause_frags =
      collect_chunks("alpha beta, gamma delta epsilon zeta", 16, 5, false);
  if (clause_frags != std::vector<std::string>{"alpha beta,", "gamma delta", "epsilon zeta"}) {
    throw std::runtime_error("self-test");
  }

  // Multi-byte UTF-8 boundary safety (CJK sentence enders and tight buffer).
  const std::string cjk = "你好世界。再见朋友！";
  const std::vector<std::string> cjk_frags = collect_chunks(cjk, 18, 2, false);
  if (cjk_frags != std::vector<std::string>{"你好世界。", "再见朋友！"}) {
    throw std::runtime_error("self-test");
  }
  const std::vector<std::string> tight_utf8 = collect_chunks("a中b", 2, 1, false);
  if (tight_utf8 != std::vector<std::string>{"a", "中", "b"}) {
    throw std::runtime_error("self-test");
  }

  // Newlines, blank lines, and /quit stopping on stdin.
  const std::vector<std::string> quit_frags =
      collect_chunks("first line\r\n\nsecond line\n/quit\nignored line\n", 64, 3, true);
  if (quit_frags != std::vector<std::string>{"first line", "second line"}) {
    throw std::runtime_error("self-test");
  }

  tcp_stream::self_test_loopback();
}

}  // namespace

int main(int argc, char** argv) {
  tcp_stream::ignore_sigpipe();
  try {
    if (argc < 2) {
      usage();
      return 2;
    }
    const std::string first = argv[1];
    if (first == "--help" || first == "-h") {
      usage();
      return 0;
    }
    if (first == "self-test") {
      if (argc != 2) {
        usage();
        return 2;
      }
      run_self_test();
      std::puts("ok");
      return 0;
    }

    std::filesystem::path model_arg;
    std::optional<std::string> text_arg;
    std::optional<std::filesystem::path> out_file;
    std::optional<tcp_stream::Endpoint> from;
    std::optional<tcp_stream::Endpoint> to;
    std::optional<tcp_stream::Endpoint> webui_ep;
    bool keep_open = false;
    std::string speaker;
    std::string language = "english";
    std::string instruct;
    bool saw_speaker = false;
    bool saw_language = false;
    bool saw_instruct = false;
    bool wav_stdout = false;
    bool saw_model = false;
    bool stream_buffer = false;
    size_t stream_buffer_size = 200;
    int pause_ms = 0;
    int seed = 1;
    std::optional<int> opt_max_tokens;
    std::optional<float> opt_temperature;
    std::optional<int> opt_top_k;
    std::optional<float> opt_top_p;
    std::optional<float> opt_repeat_penalty;
    llm::PlacementConfig placement;

    for (int i = 1; i < argc; ++i) {
      const std::string flag = argv[i];
      if (flag == "--model") {
        model_arg = need(i, argc, argv);
        saw_model = true;
      } else if (flag == "--text") {
        if (text_arg) throw std::runtime_error(flag);
        text_arg = need(i, argc, argv);
      } else if (flag == "--speaker") {
        speaker = need(i, argc, argv);
        saw_speaker = true;
      } else if (flag == "--language") {
        language = need(i, argc, argv);
        saw_language = true;
      } else if (flag == "--instruct") {
        instruct = need(i, argc, argv);
        saw_instruct = true;
      } else if (flag == "--out" || flag == "-o") {
        out_file = need(i, argc, argv);
      } else if (flag == "--wav") {
        wav_stdout = true;
      } else if (flag == "--stream-buffer") {
        stream_buffer = true;
        if (i + 1 < argc && is_integer_token(argv[i + 1])) {
          stream_buffer_size =
              static_cast<size_t>(parse_int(need(i, argc, argv), 1, 1000000, "stream_buffer"));
        }
      } else if (flag == "--pause-ms") {
        pause_ms = parse_int(need(i, argc, argv), 0, 600000, "pause_ms");
      } else if (flag == "--max-new-tokens") {
        opt_max_tokens = parse_int(need(i, argc, argv), 1, 1000000, "max_new_tokens");
      } else if (flag == "--temperature") {
        opt_temperature = parse_float(need(i, argc, argv), "temperature");
      } else if (flag == "--top-k") {
        opt_top_k = parse_int(need(i, argc, argv), 0, std::numeric_limits<int>::max(), "top_k");
      } else if (flag == "--top-p") {
        opt_top_p = parse_float(need(i, argc, argv), "top_p");
      } else if (flag == "--repeat-penalty") {
        opt_repeat_penalty = parse_float(need(i, argc, argv), "repetition_penalty");
      } else if (flag == "--seed") {
        seed = parse_int(need(i, argc, argv), std::numeric_limits<int>::min(), std::numeric_limits<int>::max(), "seed");
      } else if (flag == "--from") {
        const std::string host = need(i, argc, argv);
        const std::string port = need(i, argc, argv);
        from = tcp_stream::make_endpoint(host, port, "listen");
      } else if (flag == "--to") {
        const std::string host = need(i, argc, argv);
        const std::string port = need(i, argc, argv);
        to = tcp_stream::make_endpoint(host, port, "connect");
      } else if (flag == "--keep-open") {
        keep_open = true;
      } else if (flag == "--cuda-layers") {
        placement.cuda_layers = llm::parse_cuda_layers_arg(need(i, argc, argv));
      } else if (flag == "--gpu-memory-mb") {
        placement.gpu_memory_limit_mb = llm::parse_gpu_memory_mb_arg(need(i, argc, argv));
      } else if (flag == "--activation-dtype") {
        placement.activation_dtype = llm::parse_activation_dtype_arg(need(i, argc, argv));
      } else if (flag == "--webui") {
        webui_ep = webui::parse_listen(need(i, argc, argv));
      } else if (!flag.empty() && flag[0] == '-') {
        throw std::runtime_error(flag);
      } else if (text_arg) {
        throw std::runtime_error(flag);
      } else {
        text_arg = flag;
      }
    }
    if (!saw_model || model_arg.empty()) {
      usage();
      return 2;
    }
    if (out_file && wav_stdout) throw std::runtime_error("--wav");
    if (from && text_arg) throw std::runtime_error("--from");
    if (to && out_file) throw std::runtime_error("--to");
    if (keep_open && !from && !to) throw std::runtime_error("--keep-open");
    if (keep_open && (out_file || wav_stdout)) throw std::runtime_error("--keep-open");
    if (webui_ep && (from || to || keep_open || out_file || wav_stdout || text_arg)) {
      throw std::runtime_error("--webui");
    }

    nn::Context ctx;
    llm::configure_context(ctx, placement, /*for_training=*/false);
    std::unique_ptr<llm::qwen3_tts::Model> qwen_tts;
    std::unique_ptr<nn::Transformer::Loaded> codec_loaded;
    llm::qwen3_tts::Config qwen_cfg;
    llm::speech::SpeechConfig codec_cfg;
    int out_sample_rate = llm::speech::kSampleRate;

    if (llm::qwen3_tts::is_qwen3_tts_directory(model_arg)) {
      qwen_cfg.speaker = speaker;
      qwen_cfg.language = language;
      qwen_cfg.instruct = instruct;
      if (opt_max_tokens) qwen_cfg.max_new_tokens = *opt_max_tokens;
      if (opt_temperature) {
        qwen_cfg.temperature = *opt_temperature;
        qwen_cfg.subtalker_temperature = *opt_temperature;
      }
      if (opt_top_k) {
        qwen_cfg.top_k = *opt_top_k;
        qwen_cfg.subtalker_top_k = *opt_top_k;
      }
      if (opt_top_p) {
        qwen_cfg.top_p = *opt_top_p;
        qwen_cfg.subtalker_top_p = *opt_top_p;
      }
      if (opt_repeat_penalty) qwen_cfg.repetition_penalty = *opt_repeat_penalty;
      qwen_tts = llm::qwen3_tts::Model::load(ctx, model_arg);
      out_sample_rate = qwen_tts->sample_rate();
    } else {
      if (saw_speaker) throw std::runtime_error("speaker");
      if (saw_language) throw std::runtime_error("language");
      if (saw_instruct) throw std::runtime_error("instruct");
      codec_cfg.max_new_tokens = opt_max_tokens.value_or(256);
      codec_cfg.temperature = opt_temperature.value_or(0.f);
      codec_cfg.top_k = opt_top_k.value_or(0);
      codec_cfg.top_p = opt_top_p.value_or(1.f);
      codec_cfg.repetition_penalty = opt_repeat_penalty.value_or(1.f);
      validate_cfg(codec_cfg);
      const std::filesystem::path model_path = resolve_model(model_arg);
      codec_loaded = std::make_unique<nn::Transformer::Loaded>(
          nn::Transformer::load(ctx, model_path, nn::LoadMode::Inference));
      const nn::TransformerConfig& model_cfg =
          std::get<nn::TransformerConfig>(codec_loaded->model.network().config());
      if (!model_cfg.causal) throw std::runtime_error("causal");
      if (model_cfg.vocab_size < llm::speech::kVocab) throw std::runtime_error("vocab");
    }

    if (webui_ep) {
      std::string model_label = std::filesystem::path(model_arg).filename().string();
      if (model_label.empty()) model_label = model_arg;
      const std::vector<std::string> speakers = qwen_tts ? qwen_tts->speakers() : std::vector<std::string>{};
      const std::vector<std::string> languages = qwen_tts ? qwen_tts->languages() : std::vector<std::string>{};
      std::mutex mu;
      std::mt19937 rng(static_cast<uint32_t>(seed));
      const std::string page = webui::speech_page_html();
      webui::Server server;
      server.run_blocking(webui_ep->host, webui_ep->port, [&](const webui::Request& req) -> webui::Response {
        if (req.method == "GET" && (req.path == "/" || req.path == "/index.html")) {
          return webui::html_ok(page);
        }
        if (req.method == "GET" && req.path == "/api/info") {
          std::ostringstream oss;
          oss << "{\"mode\":\"speech\",\"model\":" << webui::json_escape(model_label)
              << ",\"kind\":" << webui::json_escape(qwen_tts ? "qwen3_tts" : "codec")
              << ",\"sample_rate\":" << out_sample_rate
              << ",\"speakers\":" << webui::json_string_array(speakers)
              << ",\"languages\":" << webui::json_string_array(languages)
              << ",\"speaker\":" << webui::json_escape(qwen_cfg.speaker)
              << ",\"language\":" << webui::json_escape(qwen_cfg.language)
              << ",\"instruct\":" << webui::json_escape(qwen_cfg.instruct)
              << ",\"max_new_tokens\":" << (qwen_tts ? qwen_cfg.max_new_tokens : codec_cfg.max_new_tokens)
              << ",\"temperature\":" << (qwen_tts ? qwen_cfg.temperature : codec_cfg.temperature)
              << ",\"top_k\":" << (qwen_tts ? qwen_cfg.top_k : codec_cfg.top_k)
              << ",\"top_p\":" << (qwen_tts ? qwen_cfg.top_p : codec_cfg.top_p)
              << ",\"repetition_penalty\":" << (qwen_tts ? qwen_cfg.repetition_penalty : codec_cfg.repetition_penalty)
              << ",\"activation_dtype\":" << webui::json_escape(llm::activation_dtype_name(ctx.activation_dtype()))
              << ",\"seed\":" << seed << "}";
          return webui::json_ok(oss.str());
        }
        if (req.method == "POST" && req.path == "/api/synthesize") {
          llm_example::Json j;
          try {
            j = llm_example::parse_json(req.body);
          } catch (...) {
            return webui::json_error(400, "invalid json");
          }
          const auto* txt_j = j.find("text");
          if (!txt_j || txt_j->kind != llm_example::Json::Kind::String || txt_j->s.empty()) {
            return webui::json_error(400, "text is required");
          }
          int rseed = seed;
          if (const auto* v = j.find("seed"); v && v->kind == llm_example::Json::Kind::Number) {
            rseed = static_cast<int>(v->n);
          }
          std::lock_guard<std::mutex> lk(mu);
          rng.seed(static_cast<uint32_t>(rseed));
          const auto t0 = std::chrono::steady_clock::now();
          llm::speech::Wave wave;
          if (qwen_tts) {
            llm::qwen3_tts::Config rcfg = qwen_cfg;
            if (const auto* v = j.find("speaker"); v && v->kind == llm_example::Json::Kind::String) rcfg.speaker = v->s;
            if (const auto* v = j.find("language"); v && v->kind == llm_example::Json::Kind::String && !v->s.empty()) {
              rcfg.language = v->s;
            }
            if (const auto* v = j.find("instruct"); v && v->kind == llm_example::Json::Kind::String) rcfg.instruct = v->s;
            if (const auto* v = j.find("max_new_tokens"); v && v->kind == llm_example::Json::Kind::Number) {
              rcfg.max_new_tokens = static_cast<int>(v->n);
            }
            if (const auto* v = j.find("temperature"); v && v->kind == llm_example::Json::Kind::Number) {
              rcfg.temperature = static_cast<float>(v->n);
              rcfg.subtalker_temperature = rcfg.temperature;
            }
            if (const auto* v = j.find("top_k"); v && v->kind == llm_example::Json::Kind::Number) {
              rcfg.top_k = static_cast<int>(v->n);
              rcfg.subtalker_top_k = rcfg.top_k;
            }
            if (const auto* v = j.find("top_p"); v && v->kind == llm_example::Json::Kind::Number) {
              rcfg.top_p = static_cast<float>(v->n);
              rcfg.subtalker_top_p = rcfg.top_p;
            }
            if (const auto* v = j.find("repetition_penalty"); v && v->kind == llm_example::Json::Kind::Number) {
              rcfg.repetition_penalty = static_cast<float>(v->n);
            }
            wave = qwen_tts->synthesize(txt_j->s, rcfg, rng);
          } else {
            llm::speech::SpeechConfig rcfg = codec_cfg;
            if (const auto* v = j.find("max_new_tokens"); v && v->kind == llm_example::Json::Kind::Number) {
              rcfg.max_new_tokens = static_cast<int>(v->n);
            }
            if (const auto* v = j.find("temperature"); v && v->kind == llm_example::Json::Kind::Number) {
              rcfg.temperature = static_cast<float>(v->n);
            }
            if (const auto* v = j.find("top_k"); v && v->kind == llm_example::Json::Kind::Number) {
              rcfg.top_k = static_cast<int>(v->n);
            }
            if (const auto* v = j.find("top_p"); v && v->kind == llm_example::Json::Kind::Number) {
              rcfg.top_p = static_cast<float>(v->n);
            }
            if (const auto* v = j.find("repetition_penalty"); v && v->kind == llm_example::Json::Kind::Number) {
              rcfg.repetition_penalty = static_cast<float>(v->n);
            }
            validate_cfg(rcfg);
            wave = llm::speech::synthesize(ctx, codec_loaded->model, txt_j->s, rcfg, rng);
          }
          const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                              std::chrono::steady_clock::now() - t0)
                              .count();
          const std::vector<unsigned char> wav = llm::speech::wav_bytes(wave);
          return webui::bytes_ok("audio/wav", wav.data(), wav.size(), {{"X-Elapsed-Ms", std::to_string(ms)}});
        }
        return webui::json_error(404, "not found");
      });
      return 0;
    }

    tcp_stream::OwnedFd listener;
    if (from) listener = tcp_stream::listen_tcp(from->host, from->port);
    tcp_stream::OutputWriter out(to, keep_open);
    out.connect_initial();

    std::mt19937 rng(static_cast<uint32_t>(seed));
    const size_t pause_samples =
        static_cast<size_t>(static_cast<int64_t>(out_sample_rate) * pause_ms / 1000);
    const bool buffer_wav = out_file.has_value() || wav_stdout;
    llm::speech::Wave combined;
    combined.sample_rate = out_sample_rate;
    bool emitted_any = false;

    auto speak_one = [&](std::string_view text) {
      if (text.empty()) return;
      const llm::speech::Wave wave =
          qwen_tts ? qwen_tts->synthesize(text, qwen_cfg, rng)
                   : llm::speech::synthesize(ctx, codec_loaded->model, text, codec_cfg, rng);
      if (buffer_wav) {
        if (emitted_any && pause_samples > 0) {
          combined.samples.insert(combined.samples.end(), pause_samples, 0.f);
        }
        combined.samples.insert(combined.samples.end(), wave.samples.begin(), wave.samples.end());
      } else {
        if (emitted_any && pause_samples > 0) {
          llm::speech::Wave gap;
          gap.sample_rate = out_sample_rate;
          gap.samples.assign(pause_samples, 0.f);
          write_raw_s16le(out, gap);
        }
        write_raw_s16le(out, wave);
      }
      emitted_any = true;
    };

    auto process_fd = [&](int in_fd) {
      if (stream_buffer) {
        StreamTextBuffer buffer(stream_buffer_size, /*allow_quit=*/true);
        char raw[4096];
        while (!buffer.stopped()) {
          ssize_t n;
          do {
            n = ::read(in_fd, raw, sizeof(raw));
          } while (n < 0 && errno == EINTR);
          if (n < 0) throw std::runtime_error("io");
          if (n == 0) break;
          for (const std::string& frag : buffer.push(std::string_view(raw, static_cast<size_t>(n)))) {
            speak_one(frag);
          }
        }
        for (const std::string& frag : buffer.flush()) {
          speak_one(frag);
        }
      } else {
        tcp_stream::for_each_line(in_fd, [&](const std::string& line) {
          if (line == "/quit") return false;
          if (line.empty()) return true;
          speak_one(line);
          return true;
        });
      }
    };

    if (text_arg) {
      if (stream_buffer) {
        StreamTextBuffer buffer(stream_buffer_size, /*allow_quit=*/false);
        for (const std::string& frag : buffer.push(*text_arg)) {
          speak_one(frag);
        }
        for (const std::string& frag : buffer.flush()) {
          speak_one(frag);
        }
      } else {
        speak_one(*text_arg);
      }
    } else if (from) {
      do {
        tcp_stream::OwnedFd client = tcp_stream::accept_one(listener.get());
        try {
          process_fd(client.get());
        } catch (const std::exception& error) {
          if (!keep_open) throw;
          std::fprintf(stderr, "speech: %s\n", error.what());
        }
      } while (keep_open);
    } else {
      process_fd(STDIN_FILENO);
    }

    if (out_file) {
      llm::speech::write_wav(*out_file, combined);
    } else if (wav_stdout) {
      const std::vector<unsigned char> bytes = llm::speech::wav_bytes(combined);
      out.write_full(bytes.data(), bytes.size());
    }
    return 0;
  } catch (const std::exception& error) {
    std::fprintf(stderr, "speech: %s\n", error.what());
    return 1;
  }
}
