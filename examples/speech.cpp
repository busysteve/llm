#include "llm/data.hpp"
#include "llm/presets.hpp"
#include "llm/speech.hpp"
#include "llm/train.hpp"

#include "nn/context.hpp"
#include "nn/optim.hpp"
#include "nn/transformer.hpp"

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
      "DIR holds a causal speech model.bin (vocab >= 1285), or DIR may be the\n"
      "model.bin file itself. When TEXT is omitted, lines are read from stdin\n"
      "(/quit stops). Raw signed 16-bit little-endian PCM (16000 Hz mono) is\n"
      "written to stdout by default, ready for aplay -f S16_LE -r 16000 -c 1.\n"
      "self-test trains speech::tiny, saves and reloads model.bin, and checks\n"
      "synthesis.\n"
      "\n"
      "  --model DIR             model directory (model.bin) or checkpoint file\n"
      "  --text TEXT             text to synthesize (alternative to positional)\n"
      "  --out FILE.wav          write PCM16 WAV to FILE instead of stdout\n"
      "  -o FILE.wav             short form of --out\n"
      "  --wav                   write PCM16 WAV to stdout instead of raw s16le\n"
      "  --pause-ms N            silence (ms) between streamed lines (default 0)\n"
      "  --max-new-tokens N      max voice frames per utterance (default 256)\n"
      "  --temperature FLOAT     sampling temperature, 0 is greedy (default 0)\n"
      "  --top-k N               top-k filter, 0 disables (default 0)\n"
      "  --top-p FLOAT           nucleus filter in (0, 1] (default 1)\n"
      "  --repeat-penalty FLOAT  repetition penalty (default 1)\n"
      "  --seed N                RNG seed (default 1)\n",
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

void write_full(int fd, const unsigned char* data, size_t n) {
  while (n > 0) {
    ssize_t wrote;
    do {
      wrote = ::write(fd, data, n);
    } while (wrote < 0 && errno == EINTR);
    if (wrote <= 0) throw std::runtime_error("io");
    data += wrote;
    n -= static_cast<size_t>(wrote);
  }
}

void write_raw_s16le(int fd, const llm::speech::Wave& wave) {
  if (wave.samples.empty()) return;
  const std::vector<unsigned char> encoded = llm::speech::wav_bytes(wave);
  if (encoded.size() < 44u) throw std::runtime_error("wav");
  write_full(fd, encoded.data() + 44u, encoded.size() - 44u);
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
}

}  // namespace

int main(int argc, char** argv) {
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
    bool wav_stdout = false;
    bool saw_model = false;
    int pause_ms = 0;
    int seed = 1;
    llm::speech::SpeechConfig cfg;
    cfg.max_new_tokens = 256;
    cfg.temperature = 0.f;
    cfg.top_k = 0;
    cfg.top_p = 1.f;
    cfg.repetition_penalty = 1.f;

    for (int i = 1; i < argc; ++i) {
      const std::string flag = argv[i];
      if (flag == "--model") {
        model_arg = need(i, argc, argv);
        saw_model = true;
      } else if (flag == "--text") {
        if (text_arg) throw std::runtime_error(flag);
        text_arg = need(i, argc, argv);
      } else if (flag == "--out" || flag == "-o") {
        out_file = need(i, argc, argv);
      } else if (flag == "--wav") {
        wav_stdout = true;
      } else if (flag == "--pause-ms") {
        pause_ms = parse_int(need(i, argc, argv), 0, 600000, "pause_ms");
      } else if (flag == "--max-new-tokens") {
        cfg.max_new_tokens = parse_int(need(i, argc, argv), 1, 1000000, "max_new_tokens");
      } else if (flag == "--temperature") {
        cfg.temperature = parse_float(need(i, argc, argv), "temperature");
      } else if (flag == "--top-k") {
        cfg.top_k = parse_int(need(i, argc, argv), 0, std::numeric_limits<int>::max(), "top_k");
      } else if (flag == "--top-p") {
        cfg.top_p = parse_float(need(i, argc, argv), "top_p");
      } else if (flag == "--repeat-penalty") {
        cfg.repetition_penalty = parse_float(need(i, argc, argv), "repetition_penalty");
      } else if (flag == "--seed") {
        seed = parse_int(need(i, argc, argv), std::numeric_limits<int>::min(), std::numeric_limits<int>::max(), "seed");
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
    validate_cfg(cfg);

    const std::filesystem::path model_path = resolve_model(model_arg);
    nn::Context ctx;
    nn::Transformer::Loaded loaded = nn::Transformer::load(ctx, model_path, nn::LoadMode::Inference);
    const nn::TransformerConfig& model_cfg = std::get<nn::TransformerConfig>(loaded.model.network().config());
    if (!model_cfg.causal) throw std::runtime_error("causal");
    if (model_cfg.vocab_size < llm::speech::kVocab) throw std::runtime_error("vocab");

    std::mt19937 rng(static_cast<uint32_t>(seed));
    const size_t pause_samples =
        static_cast<size_t>(static_cast<int64_t>(llm::speech::kSampleRate) * pause_ms / 1000);
    const bool buffer_wav = out_file.has_value() || wav_stdout;
    llm::speech::Wave combined;
    combined.sample_rate = llm::speech::kSampleRate;
    bool emitted_any = false;

    auto speak_one = [&](std::string_view text) {
      if (text.empty()) return;
      const llm::speech::Wave wave = llm::speech::synthesize(ctx, loaded.model, text, cfg, rng);
      if (buffer_wav) {
        if (emitted_any && pause_samples > 0) {
          combined.samples.insert(combined.samples.end(), pause_samples, 0.f);
        }
        combined.samples.insert(combined.samples.end(), wave.samples.begin(), wave.samples.end());
      } else {
        if (emitted_any && pause_samples > 0) {
          llm::speech::Wave gap;
          gap.sample_rate = llm::speech::kSampleRate;
          gap.samples.assign(pause_samples, 0.f);
          write_raw_s16le(STDOUT_FILENO, gap);
        }
        write_raw_s16le(STDOUT_FILENO, wave);
      }
      emitted_any = true;
    };

    if (text_arg) {
      speak_one(*text_arg);
    } else {
      std::string line;
      while (std::getline(std::cin, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line == "/quit") break;
        if (line.empty()) continue;
        speak_one(line);
      }
    }

    if (out_file) {
      llm::speech::write_wav(*out_file, combined);
    } else if (wav_stdout) {
      const std::vector<unsigned char> bytes = llm::speech::wav_bytes(combined);
      write_full(STDOUT_FILENO, bytes.data(), bytes.size());
    }
    return 0;
  } catch (const std::exception& error) {
    std::fprintf(stderr, "speech: %s\n", error.what());
    return 1;
  }
}
