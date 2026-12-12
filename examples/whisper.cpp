#include "llm/speech.hpp"
#include "llm/whisper.hpp"

#include "nn/context.hpp"

#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <vector>

namespace {

void usage() {
  std::fputs(
      "usage: whisper --model DIR [FILE.wav] [options]\n"
      "       whisper self-test\n"
      "\n"
      "DIR is a converted Whisper directory from hf import (config.json,\n"
      "tokenizer.json, model.bin) or a Hugging Face Whisper snapshot\n"
      "(model.safetensors or model.safetensors.index.json). When FILE.wav is\n"
      "omitted (or -), raw signed 16-bit little-endian PCM (s16le) is read from\n"
      "stdin by default (16000 Hz mono). The transcript is written to stdout.\n"
      "self-test builds a one-layer snapshot and checks it.\n"
      "\n"
      "  --model DIR\n"
      "  --rate N               sample rate for raw s16le input (default 16000)\n"
      "  --channels N           channels for raw s16le input, 1 or 2 (default 1)\n"
      "  --raw                  treat FILE as raw s16le instead of WAV\n"
      "  --language CODE        default en, or auto\n"
      "  --task transcribe|translate\n"
      "  --max-new-tokens N     0 uses the remaining decoder positions\n",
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

std::vector<unsigned char> read_stdin() {
  std::vector<unsigned char> out;
  unsigned char buf[16384];
  for (;;) {
    ssize_t n;
    do {
      n = ::read(STDIN_FILENO, buf, sizeof(buf));
    } while (n < 0 && errno == EINTR);
    if (n < 0) throw std::runtime_error("io");
    if (n == 0) break;
    out.insert(out.end(), buf, buf + n);
  }
  return out;
}

std::vector<unsigned char> read_file_bytes(const std::string& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) throw std::runtime_error("wav");
  in.seekg(0, std::ios::end);
  const std::streamoff size = in.tellg();
  if (size < 0) throw std::runtime_error("wav");
  in.seekg(0, std::ios::beg);
  std::vector<unsigned char> out(static_cast<size_t>(size));
  if (!out.empty()) {
    in.read(reinterpret_cast<char*>(out.data()), size);
    if (!in) throw std::runtime_error("wav");
  }
  return out;
}

bool looks_like_wav(const std::vector<unsigned char>& bytes) {
  return bytes.size() >= 12 && bytes[0] == 'R' && bytes[1] == 'I' && bytes[2] == 'F' && bytes[3] == 'F' &&
         bytes[8] == 'W' && bytes[9] == 'A' && bytes[10] == 'V' && bytes[11] == 'E';
}

llm::speech::Wave decode_raw_s16le(const std::vector<unsigned char>& pcm, int rate, int channels) {
  const size_t align = static_cast<size_t>(channels) * 2u;
  if (pcm.empty() || pcm.size() % align != 0) throw std::runtime_error("wav");
  const size_t frames = pcm.size() / align;
  llm::speech::Wave wave;
  wave.sample_rate = rate;
  wave.samples.resize(frames);
  for (size_t i = 0; i < frames; ++i) {
    float sum = 0.f;
    for (int c = 0; c < channels; ++c) {
      const size_t off = i * align + static_cast<size_t>(c) * 2u;
      const auto sample = static_cast<int16_t>(static_cast<uint16_t>(pcm[off]) |
                                               (static_cast<uint16_t>(pcm[off + 1u]) << 8));
      sum += static_cast<float>(sample) / 32768.f;
    }
    wave.samples[i] = sum / static_cast<float>(channels);
  }
  return wave;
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
      nn::Context ctx;
      llm::whisper::self_test(ctx);
      std::puts("ok");
      return 0;
    }

    std::string model;
    std::string input;
    llm::whisper::Config cfg;
    bool saw_model = false;
    bool force_raw = false;
    bool saw_rate = false;
    bool saw_channels = false;
    int rate = llm::whisper::kSampleRate;
    int channels = 1;
    for (int i = 1; i < argc; ++i) {
      const std::string flag = argv[i];
      if (flag == "--model") {
        model = need(i, argc, argv);
        saw_model = true;
      } else if (flag == "--rate") {
        rate = parse_int(need(i, argc, argv), 1, std::numeric_limits<int>::max(), "rate");
        saw_rate = true;
      } else if (flag == "--channels") {
        channels = parse_int(need(i, argc, argv), 1, 2, "channels");
        saw_channels = true;
      } else if (flag == "--raw") {
        force_raw = true;
      } else if (flag == "--language") {
        cfg.language = need(i, argc, argv);
      } else if (flag == "--task") {
        cfg.task = need(i, argc, argv);
      } else if (flag == "--max-new-tokens") {
        cfg.max_new_tokens = parse_int(need(i, argc, argv), 0, 1000000, "max_new_tokens");
      } else if (flag == "-") {
        if (!input.empty()) throw std::runtime_error(flag);
        input = flag;
      } else if (!flag.empty() && flag[0] == '-') {
        throw std::runtime_error(flag);
      } else if (!input.empty()) {
        throw std::runtime_error(flag);
      } else {
        input = flag;
      }
    }
    if (!saw_model || model.empty()) {
      usage();
      return 2;
    }
    const bool from_stdin = input.empty() || input == "-";
    if (!from_stdin && !force_raw && (saw_rate || saw_channels)) {
      throw std::runtime_error(saw_rate ? "rate" : "channels");
    }

    nn::Context ctx;
    const std::unique_ptr<llm::whisper::Model> loaded = llm::whisper::Model::load(ctx, model);
    llm::speech::Wave wave;
    if (from_stdin) {
      const std::vector<unsigned char> bytes = read_stdin();
      if (!force_raw && !saw_rate && !saw_channels && looks_like_wav(bytes)) {
        wave = llm::speech::read_wav(bytes);
      } else {
        wave = decode_raw_s16le(bytes, rate, channels);
      }
    } else if (force_raw) {
      wave = decode_raw_s16le(read_file_bytes(input), rate, channels);
    } else {
      wave = llm::speech::read_wav(input);
    }
    const std::string text = loaded->transcribe(wave, cfg);
    std::puts(text.c_str());
    return 0;
  } catch (const std::exception& error) {
    std::fprintf(stderr, "whisper: %s\n", error.what());
    return 1;
  }
}
