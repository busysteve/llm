#include "llm/placement.hpp"
#include "llm/speech.hpp"
#include "llm/whisper.hpp"
#include "tcp_stream.hpp"
#include "webui.hpp"

#include "nn/context.hpp"

#include <atomic>
#include <cerrno>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <exception>
#include <fcntl.h>
#include <fstream>
#include <limits>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>

namespace {

void usage() {
  std::fputs(
      "usage: whisper --model DIR [FILE.wav] [options]\n"
      "       whisper --model DIR --stream [options]\n"
      "       whisper self-test\n"
      "\n"
      "DIR is a converted Whisper directory from hf import (config.json,\n"
      "tokenizer.json, model.bin) or a Hugging Face Whisper snapshot\n"
      "(model.safetensors or model.safetensors.index.json). When FILE.wav is\n"
      "omitted (or -), raw signed 16-bit little-endian PCM (s16le) is read from\n"
      "stdin by default (16000 Hz mono). With --stream (or any pause flag),\n"
      "whisper watches the raw audio stream for pauses and triggers --task on\n"
      "each utterance, flushing one line per utterance to stdout.\n"
      "self-test builds a one-layer snapshot and checks it.\n"
      "\n"
      "  --model DIR\n"
      "  --stream                  detect pauses in streamed raw s16le audio\n"
      "  --pause-ms N              silence length to trigger --task (default 800)\n"
      "  --silence-threshold FLOAT RMS threshold in (0, 1] (default 0.015)\n"
      "  --min-speech-ms N         minimum voiced audio to trigger (default 250)\n"
      "  --max-utterance-ms N      max buffered utterance length (default 30000)\n"
      "  --rate N                  sample rate for raw s16le input (default 16000)\n"
      "  --channels N              channels for raw s16le input, 1 or 2 (default 1)\n"
      "  --raw                     treat FILE as raw s16le instead of WAV\n"
      "  --language CODE           default en, or auto\n"
      "  --task transcribe|translate\n"
      "  --max-new-tokens N        0 uses the remaining decoder positions\n"
      "  --from HOST PORT          listen on TCP and read audio from one connection\n"
      "  --to HOST PORT            connect over TCP and write transcript lines\n"
      "  --keep-open               keep TCP listener open and reconnect --to automatically\n"
      "  --cuda-layers auto|N      GPU-first layer count on cuda_cpu (default auto)\n"
      "  --gpu-memory-mb N         cap GPU memory budget in MiB on cuda_cpu\n"
      "  --activation-dtype DTYPE  f32|bf16|fp8-e4m3|fp8-e5m2\n"
      "  --webui [HOST:]PORT       serve a browser WebUI on http://HOST:PORT/ (default host 127.0.0.1)\n",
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

void decode_s16le_frames(const unsigned char* pcm, size_t frames, int channels, std::vector<float>& out) {
  const size_t align = static_cast<size_t>(channels) * 2u;
  out.resize(frames);
  for (size_t i = 0; i < frames; ++i) {
    float sum = 0.f;
    for (int c = 0; c < channels; ++c) {
      const size_t off = i * align + static_cast<size_t>(c) * 2u;
      const auto sample = static_cast<int16_t>(static_cast<uint16_t>(pcm[off]) |
                                               (static_cast<uint16_t>(pcm[off + 1u]) << 8));
      sum += static_cast<float>(sample) / 32768.f;
    }
    out[i] = sum / static_cast<float>(channels);
  }
}

llm::speech::Wave decode_raw_s16le(const std::vector<unsigned char>& pcm, int rate, int channels) {
  const size_t align = static_cast<size_t>(channels) * 2u;
  if (pcm.empty() || pcm.size() % align != 0) throw std::runtime_error("wav");
  llm::speech::Wave wave;
  wave.sample_rate = rate;
  decode_s16le_frames(pcm.data(), pcm.size() / align, channels, wave.samples);
  return wave;
}

std::string trim_ascii(std::string text) {
  auto is_ws = [](unsigned char c) { return c == ' ' || c == '\t' || c == '\r' || c == '\n'; };
  size_t begin = 0;
  while (begin < text.size() && is_ws(static_cast<unsigned char>(text[begin]))) ++begin;
  size_t end = text.size();
  while (end > begin && is_ws(static_cast<unsigned char>(text[end - 1]))) --end;
  return text.substr(begin, end - begin);
}

void validate_whisper_cfg(const llm::whisper::Config& cfg) {
  if (cfg.task != "transcribe" && cfg.task != "translate") throw std::invalid_argument("task");
  if (cfg.max_new_tokens < 0) throw std::invalid_argument("max_new_tokens");
  if (cfg.language != "auto") {
    if (cfg.language.size() < 2 || cfg.language.size() > 3) throw std::invalid_argument("language");
    for (char c : cfg.language) {
      if (c < 'a' || c > 'z') throw std::invalid_argument("language");
    }
  }
}

void run_stream(llm::whisper::Model& model, const llm::whisper::Config& cfg,
                const llm::whisper::StreamConfig& stream_cfg, int in_fd, tcp_stream::OutputWriter& out,
                int channels) {
  llm::whisper::PauseDetector detector(stream_cfg);
  std::mutex mu;
  std::condition_variable cv;
  std::deque<llm::speech::Wave> queue;
  bool done = false;
  std::atomic<bool> stop_reader{false};
  std::exception_ptr reader_error;

  std::thread reader([&] {
    try {
      const size_t align = static_cast<size_t>(channels) * 2u;
      std::vector<unsigned char> carry;
      std::vector<unsigned char> chunk;
      std::vector<float> samples;
      unsigned char buf[4096];
      while (!stop_reader.load()) {
        ssize_t n;
        do {
          n = ::read(in_fd, buf, sizeof(buf));
        } while (n < 0 && errno == EINTR);
        if (stop_reader.load()) break;
        if (n < 0) throw std::runtime_error("io");
        if (n == 0) break;
        chunk.clear();
        if (!carry.empty()) {
          chunk.insert(chunk.end(), carry.begin(), carry.end());
          carry.clear();
        }
        chunk.insert(chunk.end(), buf, buf + n);
        const size_t frames = chunk.size() / align;
        const size_t consumed = frames * align;
        if (consumed < chunk.size()) {
          carry.assign(chunk.begin() + static_cast<std::ptrdiff_t>(consumed), chunk.end());
        }
        if (frames == 0) continue;
        decode_s16le_frames(chunk.data(), frames, channels, samples);
        std::vector<llm::speech::Wave> ready = detector.push(samples.data(), samples.size());
        if (!ready.empty()) {
          std::lock_guard<std::mutex> lock(mu);
          for (llm::speech::Wave& wave : ready) queue.push_back(std::move(wave));
          cv.notify_one();
        }
      }
      if (!stop_reader.load()) {
        if (std::optional<llm::speech::Wave> last = detector.flush()) {
          std::lock_guard<std::mutex> lock(mu);
          queue.push_back(std::move(*last));
        }
      }
    } catch (...) {
      if (!stop_reader.load()) {
        std::lock_guard<std::mutex> lock(mu);
        reader_error = std::current_exception();
      }
    }
    {
      std::lock_guard<std::mutex> lock(mu);
      done = true;
    }
    cv.notify_one();
  });

  std::exception_ptr main_error;
  try {
    for (;;) {
      llm::speech::Wave wave;
      {
        std::unique_lock<std::mutex> lock(mu);
        cv.wait(lock, [&] { return !queue.empty() || done; });
        if (queue.empty()) {
          if (reader_error) std::rethrow_exception(reader_error);
          break;
        }
        wave = std::move(queue.front());
        queue.pop_front();
      }
      const std::string text = trim_ascii(model.transcribe(wave, cfg));
      if (!text.empty()) {
        out.write_line(text);
      }
    }
  } catch (...) {
    main_error = std::current_exception();
    stop_reader.store(true);
    ::shutdown(in_fd, SHUT_RD);
  }
  reader.join();
  if (main_error) std::rethrow_exception(main_error);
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
      nn::Context ctx;
      llm::whisper::self_test(ctx);
      tcp_stream::self_test_loopback();
      webui::self_test();
      std::puts("ok");
      return 0;
    }

    std::string model;
    std::string input;
    std::optional<tcp_stream::Endpoint> from;
    std::optional<tcp_stream::Endpoint> to;
    std::optional<tcp_stream::Endpoint> webui_ep;
    bool keep_open = false;
    llm::whisper::Config cfg;
    llm::whisper::StreamConfig stream_cfg;
    bool saw_model = false;
    bool force_raw = false;
    bool stream_mode = false;
    bool saw_rate = false;
    bool saw_channels = false;
    int rate = llm::whisper::kSampleRate;
    int channels = 1;
    llm::PlacementConfig placement;
    for (int i = 1; i < argc; ++i) {
      const std::string flag = argv[i];
      if (flag == "--model") {
        model = need(i, argc, argv);
        saw_model = true;
      } else if (flag == "--stream") {
        stream_mode = true;
      } else if (flag == "--pause-ms") {
        stream_cfg.pause_ms = parse_int(need(i, argc, argv), 1, 600000, "pause_ms");
        stream_mode = true;
      } else if (flag == "--silence-threshold") {
        stream_cfg.silence_threshold = parse_float(need(i, argc, argv), "silence_threshold");
        stream_mode = true;
      } else if (flag == "--min-speech-ms") {
        stream_cfg.min_speech_ms = parse_int(need(i, argc, argv), 1, 600000, "min_speech_ms");
        stream_mode = true;
      } else if (flag == "--max-utterance-ms") {
        stream_cfg.max_utterance_ms = parse_int(need(i, argc, argv), 1, 600000, "max_utterance_ms");
        stream_mode = true;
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
    validate_whisper_cfg(cfg);
    if (from && !input.empty() && input != "-") {
      throw std::runtime_error("--from");
    }
    if (keep_open && !from && !to) {
      throw std::runtime_error("--keep-open");
    }
    if (webui_ep && (from || to || keep_open || stream_mode || !input.empty())) {
      throw std::runtime_error("--webui");
    }
    if (webui_ep) {
      nn::Context ctx;
      llm::configure_context(ctx, placement, /*for_training=*/false);
      const std::unique_ptr<llm::whisper::Model> loaded = llm::whisper::Model::load(ctx, model);
      std::string model_label = std::filesystem::path(model).filename().string();
      if (model_label.empty()) model_label = model;
      std::mutex mu;
      const std::string page = webui::whisper_page_html();
      webui::Server server;
      server.run_blocking(webui_ep->host, webui_ep->port, [&](const webui::Request& req) -> webui::Response {
        if (req.method == "GET" && (req.path == "/" || req.path == "/index.html")) {
          return webui::html_ok(page);
        }
        if (req.method == "GET" && req.path == "/api/info") {
          std::ostringstream oss;
          oss << "{\"mode\":\"whisper\",\"model\":" << webui::json_escape(model_label)
              << ",\"language\":" << webui::json_escape(cfg.language)
              << ",\"task\":" << webui::json_escape(cfg.task)
              << ",\"activation_dtype\":" << webui::json_escape(llm::activation_dtype_name(ctx.activation_dtype()))
              << ",\"max_new_tokens\":" << cfg.max_new_tokens << "}";
          return webui::json_ok(oss.str());
        }
        if (req.method == "POST" && req.path == "/api/transcribe") {
          if (req.body.empty()) return webui::json_error(400, "empty audio body");
          llm::whisper::Config rcfg = cfg;
          if (auto v = webui::query_param(req.query, "language"); v && !v->empty()) rcfg.language = *v;
          if (auto v = webui::query_param(req.query, "task"); v && !v->empty()) rcfg.task = *v;
          if (auto v = webui::query_param(req.query, "max_new_tokens"); v && !v->empty()) {
            try {
              rcfg.max_new_tokens = parse_int(*v, 0, 1000000, "max_new_tokens");
            } catch (const std::exception& err) {
              return webui::json_error(400, err.what());
            }
          }
          try {
            validate_whisper_cfg(rcfg);
          } catch (const std::exception& err) {
            return webui::json_error(400, err.what());
          }
          std::vector<unsigned char> bytes(req.body.begin(), req.body.end());
          llm::speech::Wave wave;
          try {
            if (looks_like_wav(bytes)) wave = llm::speech::read_wav(bytes);
            else wave = decode_raw_s16le(bytes, rate, channels);
          } catch (const std::exception& err) {
            return webui::json_error(400, err.what());
          }
          std::lock_guard<std::mutex> lk(mu);
          const auto t0 = std::chrono::steady_clock::now();
          const std::string text = loaded->transcribe(wave, rcfg);
          const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                              std::chrono::steady_clock::now() - t0)
                              .count();
          std::ostringstream oss;
          oss << "{\"text\":" << webui::json_escape(text) << ",\"elapsed_ms\":" << ms << "}";
          return webui::json_ok(oss.str());
        }
        return webui::json_error(404, "not found");
      });
      return 0;
    }
    const bool from_stream = from.has_value() || input.empty() || input == "-";
    if (stream_mode) {
      if (!from_stream && !force_raw) throw std::runtime_error("--stream");
      stream_cfg.sample_rate = rate;
      // Validate stream_cfg before loading weights.
      static_cast<void>(llm::whisper::PauseDetector(stream_cfg));
      tcp_stream::OwnedFd file_owned;
      if (!from_stream) {
        const int raw_fd = ::open(input.c_str(), O_RDONLY);
        if (raw_fd < 0) throw std::runtime_error("wav");
        file_owned = tcp_stream::OwnedFd(raw_fd);
      }
      nn::Context ctx;
      llm::configure_context(ctx, placement, /*for_training=*/false);
      const std::unique_ptr<llm::whisper::Model> loaded = llm::whisper::Model::load(ctx, model);
      tcp_stream::OwnedFd listener;
      if (from) listener = tcp_stream::listen_tcp(from->host, from->port);
      tcp_stream::OutputWriter out(to, keep_open);
      out.connect_initial();
      if (from) {
        do {
          tcp_stream::OwnedFd client = tcp_stream::accept_one(listener.get());
          try {
            run_stream(*loaded, cfg, stream_cfg, client.get(), out, channels);
          } catch (const std::exception& error) {
            if (!keep_open) throw;
            std::fprintf(stderr, "whisper: %s\n", error.what());
          }
        } while (keep_open);
      } else {
        const int in_fd = from_stream ? STDIN_FILENO : file_owned.get();
        run_stream(*loaded, cfg, stream_cfg, in_fd, out, channels);
      }
      return 0;
    }
    if (!from_stream && !force_raw && (saw_rate || saw_channels)) {
      throw std::runtime_error(saw_rate ? "rate" : "channels");
    }

    nn::Context ctx;
    llm::configure_context(ctx, placement, /*for_training=*/false);
    const std::unique_ptr<llm::whisper::Model> loaded = llm::whisper::Model::load(ctx, model);
    tcp_stream::OwnedFd listener;
    if (from) listener = tcp_stream::listen_tcp(from->host, from->port);
    tcp_stream::OutputWriter out(to, keep_open);
    out.connect_initial();
    if (from) {
      do {
        tcp_stream::OwnedFd client = tcp_stream::accept_one(listener.get());
        try {
          const std::vector<unsigned char> bytes = tcp_stream::read_all(client.get());
          if (bytes.empty() && keep_open) continue;
          llm::speech::Wave wave;
          if (!force_raw && !saw_rate && !saw_channels && looks_like_wav(bytes)) {
            wave = llm::speech::read_wav(bytes);
          } else {
            wave = decode_raw_s16le(bytes, rate, channels);
          }
          const std::string text = loaded->transcribe(wave, cfg);
          out.write_line(text);
        } catch (const std::exception& error) {
          if (!keep_open) throw;
          std::fprintf(stderr, "whisper: %s\n", error.what());
        }
      } while (keep_open);
      return 0;
    }

    llm::speech::Wave wave;
    if (from_stream) {
      const std::vector<unsigned char> bytes = tcp_stream::read_all(STDIN_FILENO);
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
    out.write_line(text);
    return 0;
  } catch (const std::exception& error) {
    std::fprintf(stderr, "whisper: %s\n", error.what());
    return 1;
  }
}
