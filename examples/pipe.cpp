#include "llm/chat_template.hpp"
#include "llm/generate.hpp"
#include "llm/placement.hpp"
#include "llm/qwen3_tts.hpp"
#include "llm/qwen4.hpp"
#include "llm/speech.hpp"
#include "llm/tokenizer.hpp"
#include "llm/whisper.hpp"

#include "nn/transformer.hpp"

#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/socket.h>
#include <unistd.h>
#include <fcntl.h>

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <iostream>
#include <limits>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <variant>
#include <vector>

namespace {

constexpr unsigned char kTextFrame = 1;
constexpr unsigned char kWavFrame = 2;
constexpr uint32_t kMaxPayload = 64u * 1024u * 1024u;

struct Endpoint {
  std::string host;
  std::string port;
};

struct Frame {
  unsigned char kind = 0;
  std::vector<unsigned char> payload;
};

struct OwnedFd {
  int fd = -1;
  OwnedFd() = default;
  explicit OwnedFd(int raw) : fd(raw) {}
  OwnedFd(const OwnedFd&) = delete;
  OwnedFd& operator=(const OwnedFd&) = delete;
  OwnedFd(OwnedFd&& other) noexcept : fd(other.fd) { other.fd = -1; }
  OwnedFd& operator=(OwnedFd&& other) noexcept {
    if (this != &other) {
      reset();
      fd = other.fd;
      other.fd = -1;
    }
    return *this;
  }
  ~OwnedFd() { reset(); }
  void reset() {
    if (fd >= 0) {
      ::close(fd);
      fd = -1;
    }
  }
  int get() const { return fd; }
};

struct Ends {
  int in_fd = STDIN_FILENO;
  int out_fd = STDOUT_FILENO;
  OwnedFd in_owned;
  OwnedFd out_owned;
};

void usage() {
  std::fputs(
      "usage: pipe <command> [options]\n"
      "\n"
      "Stages share one binary stream. A frame is little-endian:\n"
      "  4 bytes LMP1, 1 kind byte, 3 zero bytes, uint32 length, payload.\n"
      "  Kind 1 is UTF-8 text. Kind 2 is a PCM16 WAV file. Max payload 64 MiB.\n"
      "\n"
      "  stt  --model DIR       WAV frames to text frames\n"
      "  text --model DIR       text frames to text frames\n"
      "  tts  --model DIR       text frames to WAV frames\n"
      "  lines                  each stdin line becomes a text frame\n"
      "  cat                    each text frame becomes a line\n"
      "  wav [FILE]             one WAV file becomes one WAV frame\n"
      "  raw --rate N           raw s16le mono becomes one WAV frame\n"
      "  play                   WAV frames become raw s16le mono\n"
      "  send HOST PORT         copy frames to one TCP connection\n"
      "  recv [HOST] PORT       accept one connection and copy frames out\n"
      "  self-test              frame round-trip and TCP loopback\n"
      "\n"
      "--from HOST PORT listens and reads that one connection.\n"
      "--to HOST PORT connects and writes it. With both, the stage listens,\n"
      "connects downstream, then accepts. Start the last listener first.\n"
      "The connection stays open across the conversation.\n"
      "\n"
      "text on a terminal reads lines and prints replies, as chat does.\n"
      "/quit exits. /reset clears the transcript and writes no frame.\n"
      "lines forwards /reset and stops on /quit. An empty text frame writes\n"
      "no reply. stt reads one WAV from stdin when the bytes begin with RIFF.\n"
      "\n"
      "text sampling defaults match chat: 128 tokens, temperature 0.8, top-k 40,\n"
      "top-p 0.9, repetition penalty 1, seed 1. stt and tts sample greedily.\n"
      "stt allows 128 new tokens. tts allows 256.\n"
      "stt loads DIR/model.bin, or a Whisper snapshot when config.json says\n"
      "whisper. --language and --task set that prompt. They default to en and\n"
      "transcribe. A Whisper snapshot keeps the greedy stt defaults.\n"
      "\n"
      "  --model DIR\n"
      "  --language CODE\n"
      "  --task transcribe|translate\n"
      "  --max-new-tokens N\n"
      "  --temperature FLOAT\n"
      "  --top-k N\n"
      "  --top-p FLOAT\n"
      "  --repeat-penalty FLOAT\n"
      "  --seed N\n"
      "  --plain\n"
      "  --chatml\n"
      "  --template qwen|qwen2.5|qwen3|qwen4\n"
      "  --thinking on|off\n"
      "  --reasoning-effort xhigh|high|low|off\n"
      "  --rate N\n"
      "  --from HOST PORT\n"
      "  --to HOST PORT\n"
      "  --cuda-layers auto|N\n"
      "  --gpu-memory-mb N\n",
      stderr);
}

[[noreturn]] void missing_args() {
  usage();
  std::exit(2);
}

std::string need(int& i, int argc, char** argv) {
  if (i + 1 >= argc) missing_args();
  ++i;
  return argv[i];
}

int need_int(int& i, int argc, char** argv) {
  const std::string text = need(i, argc, argv);
  char* end = nullptr;
  errno = 0;
  const long value = std::strtol(text.c_str(), &end, 10);
  if (errno == ERANGE || end == text.c_str() || *end != '\0' ||
      value < std::numeric_limits<int>::min() || value > std::numeric_limits<int>::max()) {
    throw std::runtime_error(argv[i - 1]);
  }
  return static_cast<int>(value);
}

float need_float(int& i, int argc, char** argv) {
  const std::string text = need(i, argc, argv);
  char* end = nullptr;
  errno = 0;
  const float value = std::strtof(text.c_str(), &end);
  if (errno == ERANGE || end == text.c_str() || *end != '\0' || !std::isfinite(value)) {
    throw std::runtime_error(argv[i - 1]);
  }
  return value;
}

void check_port(const std::string& port, const char* reason) {
  if (port.empty() || port.size() > 5) throw std::runtime_error(reason);
  unsigned long value = 0;
  for (char ch : port) {
    if (ch < '0' || ch > '9') throw std::runtime_error(reason);
    value = value * 10ul + static_cast<unsigned long>(ch - '0');
  }
  if (value > 65535ul) throw std::runtime_error(reason);
}

Endpoint need_endpoint(int& i, int argc, char** argv, const char* reason) {
  Endpoint end;
  end.host = need(i, argc, argv);
  end.port = need(i, argc, argv);
  if (end.host.empty()) throw std::runtime_error(reason);
  check_port(end.port, reason);
  return end;
}

void store_u32(unsigned char* bytes, uint32_t value) {
  bytes[0] = static_cast<unsigned char>(value & 0xffu);
  bytes[1] = static_cast<unsigned char>((value >> 8) & 0xffu);
  bytes[2] = static_cast<unsigned char>((value >> 16) & 0xffu);
  bytes[3] = static_cast<unsigned char>((value >> 24) & 0xffu);
}

uint32_t load_u32(const unsigned char* bytes) {
  return static_cast<uint32_t>(bytes[0]) | (static_cast<uint32_t>(bytes[1]) << 8) |
         (static_cast<uint32_t>(bytes[2]) << 16) | (static_cast<uint32_t>(bytes[3]) << 24);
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

class Reader {
 public:
  explicit Reader(int fd) : fd_(fd) {}

  size_t pull(size_t need) {
    while (pending_.size() - pos_ < need) {
      unsigned char buf[8192];
      const ssize_t n = read_some(buf, sizeof(buf));
      if (n == 0) break;
      pending_.insert(pending_.end(), buf, buf + n);
    }
    return pending_.size() - pos_;
  }

  unsigned char at(size_t index) const { return pending_[pos_ + index]; }

  bool read_exact(unsigned char* dst, size_t n, const char* reason) {
    size_t got = 0;
    while (got < n) {
      if (pos_ >= pending_.size()) {
        unsigned char buf[8192];
        const ssize_t nread = read_some(buf, sizeof(buf));
        if (nread == 0) {
          if (got == 0) return false;
          throw std::runtime_error(reason);
        }
        pending_.assign(buf, buf + nread);
        pos_ = 0;
      }
      const size_t take = std::min(n - got, pending_.size() - pos_);
      std::memcpy(dst + got, pending_.data() + pos_, take);
      pos_ += take;
      got += take;
    }
    return true;
  }

  void read_rest(std::vector<unsigned char>& out) {
    if (pos_ < pending_.size()) {
      out.insert(out.end(), pending_.begin() + static_cast<std::ptrdiff_t>(pos_), pending_.end());
      pos_ = pending_.size();
    }
    if (out.size() > kMaxPayload) throw std::runtime_error("frame");
    unsigned char buf[8192];
    for (;;) {
      const ssize_t n = read_some(buf, sizeof(buf));
      if (n == 0) break;
      if (out.size() >= kMaxPayload || static_cast<size_t>(n) > kMaxPayload - out.size()) {
        throw std::runtime_error("frame");
      }
      out.insert(out.end(), buf, buf + n);
    }
  }

 private:
  ssize_t read_some(unsigned char* buf, size_t n) {
    ssize_t got;
    do {
      got = ::read(fd_, buf, n);
    } while (got < 0 && errno == EINTR);
    if (got < 0) throw std::runtime_error("io");
    return got;
  }

  int fd_;
  std::vector<unsigned char> pending_;
  size_t pos_ = 0;
};

std::vector<unsigned char> read_all(int fd) {
  std::vector<unsigned char> out;
  unsigned char buf[8192];
  for (;;) {
    ssize_t n;
    do {
      n = ::read(fd, buf, sizeof(buf));
    } while (n < 0 && errno == EINTR);
    if (n < 0) {
      if (errno == EISDIR) throw std::runtime_error("wav");
      throw std::runtime_error("io");
    }
    if (n == 0) break;
    if (out.size() >= kMaxPayload || static_cast<size_t>(n) > kMaxPayload - out.size()) {
      throw std::runtime_error("frame");
    }
    out.insert(out.end(), buf, buf + n);
  }
  return out;
}

void write_frame(int fd, unsigned char kind, const unsigned char* data, size_t n) {
  if (n > kMaxPayload) throw std::runtime_error("frame");
  unsigned char header[12] = {'L', 'M', 'P', '1', kind, 0, 0, 0, 0, 0, 0, 0};
  store_u32(header + 8, static_cast<uint32_t>(n));
  write_full(fd, header, 12);
  if (n > 0) write_full(fd, data, n);
}

void write_text(int fd, std::string_view text) {
  write_frame(fd, kTextFrame, reinterpret_cast<const unsigned char*>(text.data()), text.size());
}

bool read_frame(Reader& in, Frame& frame) {
  unsigned char header[12];
  if (!in.read_exact(header, 12, "frame")) return false;
  if (header[0] != 'L' || header[1] != 'M' || header[2] != 'P' || header[3] != '1' || header[5] != 0 ||
      header[6] != 0 || header[7] != 0) {
    throw std::runtime_error("frame");
  }
  if (header[4] != kTextFrame && header[4] != kWavFrame) throw std::runtime_error("kind");
  const uint32_t length = load_u32(header + 8);
  if (length > kMaxPayload) throw std::runtime_error("frame");
  frame.kind = header[4];
  frame.payload.assign(length, 0);
  if (length > 0 && !in.read_exact(frame.payload.data(), length, "frame")) throw std::runtime_error("frame");
  return true;
}

void copy_frames(int in_fd, int out_fd) {
  Reader in(in_fd);
  Frame frame;
  while (read_frame(in, frame)) {
    write_frame(out_fd, frame.kind, frame.payload.data(), frame.payload.size());
  }
}

struct Addrinfo {
  addrinfo* list = nullptr;
  ~Addrinfo() {
    if (list != nullptr) ::freeaddrinfo(list);
  }
  Addrinfo() = default;
  Addrinfo(const Addrinfo&) = delete;
  Addrinfo& operator=(const Addrinfo&) = delete;
};

void set_reuse(int fd) {
  const int on = 1;
  ::setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &on, sizeof(on));
}

void set_nodelay(int fd) {
  const int on = 1;
  ::setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &on, sizeof(on));
}

OwnedFd listen_tcp(const std::string& host, const std::string& port) {
  check_port(port, "listen");
  if (host.empty()) throw std::runtime_error("listen");
  addrinfo hints{};
  hints.ai_family = AF_UNSPEC;
  hints.ai_socktype = SOCK_STREAM;
  hints.ai_protocol = IPPROTO_TCP;
  hints.ai_flags = AI_ADDRCONFIG | AI_PASSIVE;
  Addrinfo info;
  if (::getaddrinfo(host.c_str(), port.c_str(), &hints, &info.list) != 0) throw std::runtime_error("listen");
  for (addrinfo* it = info.list; it != nullptr; it = it->ai_next) {
    const int raw = ::socket(it->ai_family, it->ai_socktype, it->ai_protocol);
    if (raw < 0) continue;
    OwnedFd owned(raw);
    set_reuse(owned.get());
    if (::bind(owned.get(), it->ai_addr, it->ai_addrlen) != 0) continue;
    if (::listen(owned.get(), 1) != 0) continue;
    return owned;
  }
  throw std::runtime_error("listen");
}

OwnedFd connect_tcp(const std::string& host, const std::string& port) {
  check_port(port, "connect");
  if (host.empty()) throw std::runtime_error("connect");
  addrinfo hints{};
  hints.ai_family = AF_UNSPEC;
  hints.ai_socktype = SOCK_STREAM;
  hints.ai_protocol = IPPROTO_TCP;
  hints.ai_flags = AI_ADDRCONFIG;
  Addrinfo info;
  if (::getaddrinfo(host.c_str(), port.c_str(), &hints, &info.list) != 0) throw std::runtime_error("connect");
  for (addrinfo* it = info.list; it != nullptr; it = it->ai_next) {
    const int raw = ::socket(it->ai_family, it->ai_socktype, it->ai_protocol);
    if (raw < 0) continue;
    OwnedFd owned(raw);
    if (::connect(owned.get(), it->ai_addr, it->ai_addrlen) != 0) continue;
    set_nodelay(owned.get());
    return owned;
  }
  throw std::runtime_error("connect");
}

OwnedFd accept_one(int listen_fd) {
  int raw = -1;
  do {
    raw = ::accept(listen_fd, nullptr, nullptr);
  } while (raw < 0 && errno == EINTR);
  if (raw < 0) throw std::runtime_error("listen");
  OwnedFd owned(raw);
  set_nodelay(owned.get());
  return owned;
}

uint16_t bound_port(int fd) {
  sockaddr_storage storage{};
  socklen_t length = sizeof(storage);
  if (::getsockname(fd, reinterpret_cast<sockaddr*>(&storage), &length) != 0) throw std::runtime_error("listen");
  if (storage.ss_family == AF_INET) return ntohs(reinterpret_cast<sockaddr_in*>(&storage)->sin_port);
  if (storage.ss_family == AF_INET6) return ntohs(reinterpret_cast<sockaddr_in6*>(&storage)->sin6_port);
  throw std::runtime_error("listen");
}

// Listen first, then connect downstream, then accept. One connection stays open.
Ends open_ends(const std::optional<Endpoint>& from, const std::optional<Endpoint>& to) {
  Ends ends;
  OwnedFd listener;
  if (from) listener = listen_tcp(from->host, from->port);
  if (to) {
    ends.out_owned = connect_tcp(to->host, to->port);
    ends.out_fd = ends.out_owned.get();
  }
  if (from) {
    ends.in_owned = accept_one(listener.get());
    ends.in_fd = ends.in_owned.get();
  }
  return ends;
}

void take_io(int& i, int argc, char** argv, std::string_view flag, std::optional<Endpoint>& from,
             std::optional<Endpoint>& to) {
  if (flag == "--from") from = need_endpoint(i, argc, argv, "listen");
  else to = need_endpoint(i, argc, argv, "connect");
}

template <class Fn>
void for_each_line(int fd, Fn fn) {
  std::string line;
  unsigned char buf[4096];
  auto emit = [&](std::string& text) {
    if (!text.empty() && text.back() == '\r') text.pop_back();
    const bool keep = fn(text);
    text.clear();
    return keep;
  };
  for (;;) {
    ssize_t n;
    do {
      n = ::read(fd, buf, sizeof(buf));
    } while (n < 0 && errno == EINTR);
    if (n < 0) throw std::runtime_error("io");
    if (n == 0) break;
    for (ssize_t i = 0; i < n; ++i) {
      if (buf[static_cast<size_t>(i)] == '\n') {
        if (!emit(line)) return;
      } else {
        line.push_back(static_cast<char>(buf[static_cast<size_t>(i)]));
      }
    }
  }
  if (!line.empty()) emit(line);
}

struct ModelOpt {
  std::filesystem::path model;
  int max_new_tokens = 128;
  float temperature = 0.8f;
  int top_k = 40;
  float top_p = 0.9f;
  float repetition_penalty = 1.f;
  int seed = 1;
  std::optional<bool> thinking;
  std::string reasoning_effort;
  llm::ChatWrap wrap = llm::ChatWrap::Dialogue;
  std::optional<Endpoint> from;
  std::optional<Endpoint> to;
  std::string language = "en";
  std::string task = "transcribe";
  std::string speaker;
  bool saw_language = false;
  bool saw_task = false;
  bool saw_speaker = false;
  bool saw_max_tokens = false;
  bool saw_temperature = false;
  bool saw_top_k = false;
  bool saw_top_p = false;
  bool saw_repeat_penalty = false;
  llm::PlacementConfig placement;
};

void check_sample(const ModelOpt& opt) {
  if (opt.max_new_tokens < 1) throw std::runtime_error("max_new_tokens");
  if (opt.temperature < 0.f) throw std::runtime_error("temperature");
  if (opt.top_k < 0) throw std::runtime_error("top_k");
  if (!(opt.top_p > 0.f && opt.top_p <= 1.f)) throw std::runtime_error("top_p");
  if (!(opt.repetition_penalty > 0.f)) throw std::runtime_error("repetition_penalty");
}

void check_whisper_sample(const ModelOpt& opt) {
  if (opt.temperature != 0.f) throw std::runtime_error("temperature");
  if (opt.top_k != 0) throw std::runtime_error("top_k");
  if (opt.top_p != 1.f) throw std::runtime_error("top_p");
  if (opt.repetition_penalty != 1.f) throw std::runtime_error("repetition_penalty");
}

void maybe_help(std::string_view flag) {
  if (flag == "--help" || flag == "-h") {
    usage();
    std::exit(0);
  }
}

ModelOpt parse_model(int argc, char** argv, bool speech, int default_tokens) {
  ModelOpt opt;
  opt.max_new_tokens = default_tokens;
  if (speech) {
    opt.temperature = 0.f;
    opt.top_k = 0;
    opt.top_p = 1.f;
  }
  bool saw_model = false;
  for (int i = 2; i < argc; ++i) {
    const std::string_view flag = argv[i];
    maybe_help(flag);
    if (flag == "--model") {
      opt.model = need(i, argc, argv);
      saw_model = true;
    } else if (flag == "--max-new-tokens") {
      opt.max_new_tokens = need_int(i, argc, argv);
      opt.saw_max_tokens = true;
    } else if (flag == "--temperature") {
      opt.temperature = need_float(i, argc, argv);
      opt.saw_temperature = true;
    } else if (flag == "--top-k") {
      opt.top_k = need_int(i, argc, argv);
      opt.saw_top_k = true;
    } else if (flag == "--top-p") {
      opt.top_p = need_float(i, argc, argv);
      opt.saw_top_p = true;
    } else if (flag == "--repeat-penalty") {
      opt.repetition_penalty = need_float(i, argc, argv);
      opt.saw_repeat_penalty = true;
    } else if (flag == "--seed") opt.seed = need_int(i, argc, argv);
    else if (speech && flag == "--speaker") {
      opt.speaker = need(i, argc, argv);
      opt.saw_speaker = true;
    } else if (speech && flag == "--language") {
      opt.language = need(i, argc, argv);
      opt.saw_language = true;
    } else if (speech && flag == "--task") {
      opt.task = need(i, argc, argv);
      opt.saw_task = true;
    } else if (flag == "--from" || flag == "--to") take_io(i, argc, argv, flag, opt.from, opt.to);
    else if (flag == "--cuda-layers") opt.placement.cuda_layers = llm::parse_cuda_layers_arg(need(i, argc, argv));
    else if (flag == "--gpu-memory-mb") opt.placement.gpu_memory_limit_mb = llm::parse_gpu_memory_mb_arg(need(i, argc, argv));
    else if (!speech && flag == "--plain") {
      if (opt.wrap != llm::ChatWrap::Dialogue && opt.wrap != llm::ChatWrap::Plain) throw std::runtime_error("template");
      opt.wrap = llm::ChatWrap::Plain;
    } else if (!speech && flag == "--chatml") {
      if (opt.wrap != llm::ChatWrap::Dialogue && opt.wrap != llm::ChatWrap::ChatML) {
        throw std::runtime_error("template");
      }
      opt.wrap = llm::ChatWrap::ChatML;
    } else if (!speech && flag == "--template") {
      const std::string name = need(i, argc, argv);
      if (opt.wrap == llm::ChatWrap::Plain || opt.wrap == llm::ChatWrap::ChatML) throw std::runtime_error("template");
      if (name == "qwen") opt.wrap = llm::ChatWrap::Qwen;
      else if (name == "qwen2.5") opt.wrap = llm::ChatWrap::Qwen25;
      else if (name == "qwen3") opt.wrap = llm::ChatWrap::Qwen3;
      else if (name == "qwen4") opt.wrap = llm::ChatWrap::Qwen4;
      else throw std::runtime_error("template");
    } else if (!speech && flag == "--thinking") {
      const std::string value = need(i, argc, argv);
      if (value != "on" && value != "off") throw std::runtime_error("thinking");
      opt.thinking = value == "on";
    } else if (!speech && flag == "--reasoning-effort") {
      const std::string value = need(i, argc, argv);
      if (value != "xhigh" && value != "high" && value != "low" && value != "off") {
        throw std::runtime_error("reasoning_effort");
      }
      opt.reasoning_effort = value;
    } else throw std::runtime_error(argv[i]);
  }
  if (!saw_model || opt.model.empty()) missing_args();
  if (opt.thinking && opt.wrap != llm::ChatWrap::Qwen3 && opt.wrap != llm::ChatWrap::Qwen4) {
    throw std::runtime_error("thinking");
  }
  if (!opt.reasoning_effort.empty() && opt.wrap != llm::ChatWrap::Qwen4) {
    throw std::runtime_error("reasoning_effort");
  }
  if (opt.thinking && !opt.reasoning_effort.empty()) {
    if (*opt.thinking && opt.reasoning_effort == "off") throw std::runtime_error("thinking");
    if (!*opt.thinking && opt.reasoning_effort != "off") throw std::runtime_error("thinking");
  }
  check_sample(opt);
  return opt;
}

void parse_stream(int argc, char** argv, std::optional<Endpoint>& from, std::optional<Endpoint>& to) {
  for (int i = 2; i < argc; ++i) {
    const std::string_view flag = argv[i];
    maybe_help(flag);
    if (flag == "--from" || flag == "--to") take_io(i, argc, argv, flag, from, to);
    else throw std::runtime_error(argv[i]);
  }
}

std::filesystem::path model_file(const std::filesystem::path& dir) {
  const std::filesystem::path path = dir / "model.bin";
  if (!std::filesystem::is_regular_file(path)) throw std::runtime_error("model");
  return path;
}

llm::speech::SpeechConfig speech_config(const ModelOpt& opt) {
  llm::speech::SpeechConfig cfg;
  cfg.max_new_tokens = opt.max_new_tokens;
  cfg.temperature = opt.temperature;
  cfg.top_k = opt.top_k;
  cfg.top_p = opt.top_p;
  cfg.repetition_penalty = opt.repetition_penalty;
  return cfg;
}

bool looks_like_riff(Reader& in) {
  if (in.pull(4) < 4) return false;
  return in.at(0) == 'R' && in.at(1) == 'I' && in.at(2) == 'F' && in.at(3) == 'F';
}

std::string payload_line(const std::vector<unsigned char>& bytes) {
  std::string text(reinterpret_cast<const char*>(bytes.data()), bytes.size());
  if (!text.empty() && text.back() == '\n') text.pop_back();
  if (!text.empty() && text.back() == '\r') text.pop_back();
  return text;
}

void report_frame(const std::exception& error) {
  std::fprintf(stderr, "pipe: %s\n", error.what());
}

int run_stt(int argc, char** argv) {
  const ModelOpt opt = parse_model(argc, argv, true, 128);
  if (opt.saw_speaker) throw std::runtime_error("speaker");
  nn::Context ctx;
  llm::configure_context(ctx, opt.placement, /*for_training=*/false);
  std::unique_ptr<llm::whisper::Model> whisper;
  std::unique_ptr<nn::Transformer::Loaded> loaded;
  llm::whisper::Config whisper_cfg;
  llm::speech::SpeechConfig speech_cfg;
  std::mt19937 rng(static_cast<uint32_t>(opt.seed));
  if (llm::whisper::is_whisper_directory(opt.model)) {
    check_whisper_sample(opt);
    whisper = llm::whisper::Model::load(ctx, opt.model);
    whisper_cfg.language = opt.language;
    whisper_cfg.task = opt.task;
    whisper_cfg.max_new_tokens = opt.max_new_tokens;
  } else {
    if (opt.saw_language) throw std::runtime_error("language");
    if (opt.saw_task) throw std::runtime_error("task");
    loaded = std::make_unique<nn::Transformer::Loaded>(
        nn::Transformer::load(ctx, model_file(opt.model), nn::LoadMode::Inference));
    const nn::TransformerConfig& config = std::get<nn::TransformerConfig>(loaded->model.network().config());
    if (!config.causal) throw std::runtime_error("causal");
    if (config.vocab_size < llm::speech::kVocab) throw std::runtime_error("vocab");
    speech_cfg = speech_config(opt);
  }
  auto hear = [&](const std::vector<unsigned char>& bytes) {
    const llm::speech::Wave wave = llm::speech::read_wav(bytes);
    if (whisper) return whisper->transcribe(wave, whisper_cfg);
    return llm::speech::transcribe(ctx, loaded->model, wave, speech_cfg, rng);
  };
  Ends ends = open_ends(opt.from, opt.to);
  Reader in(ends.in_fd);
  if (!opt.from && looks_like_riff(in)) {
    std::vector<unsigned char> bytes;
    in.read_rest(bytes);
    write_text(ends.out_fd, hear(bytes));
    return 0;
  }
  Frame frame;
  while (read_frame(in, frame)) {
    if (frame.kind != kWavFrame) throw std::runtime_error("kind");
    std::string text;
    try {
      text = hear(frame.payload);
    } catch (const std::exception& error) {
      report_frame(error);
      continue;
    }
    write_text(ends.out_fd, text);
  }
  return 0;
}

struct PipeTextEngine {
  llm::Generator* dense = nullptr;
  const llm::qwen4::Model* qwen4 = nullptr;
  const llm::Tokenizer* tok = nullptr;

  std::string generate(const std::vector<llm::ChatTurn>& turns, std::string_view line, llm::ChatWrap wrap,
                       bool thinking, std::string_view effort, const llm::GenerateConfig& cfg,
                       std::mt19937& rng) const {
    if (qwen4) {
      const std::vector<int32_t> ids =
          llm::chat_prompt_ids(*tok, turns, line, wrap, thinking, effort, cfg.encode_options);
      return qwen4->generate_ids(*tok, ids, cfg, rng);
    }
    return dense->generate(llm::chat_prompt(turns, line, wrap, thinking, effort), cfg, rng);
  }
};

bool exceeds_context(const llm::Tokenizer& tok, const std::vector<llm::ChatTurn>& turns, std::string_view line,
                     llm::ChatWrap wrap, bool thinking, std::string_view effort, const llm::GenerateConfig& cfg,
                     int max_seq_len) {
  if (cfg.max_new_tokens < 1 || max_seq_len < 1) return false;
  const std::vector<int32_t> ids =
      llm::chat_prompt_ids(tok, turns, line, wrap, thinking, effort, cfg.encode_options);
  return ids.size() + static_cast<size_t>(cfg.max_new_tokens) > static_cast<size_t>(max_seq_len);
}

bool take_turn(const llm::Tokenizer& tok, const PipeTextEngine& engine, const llm::GenerateConfig& cfg,
               std::mt19937& rng, std::vector<llm::ChatTurn>& turns, const std::string& line, int max_seq_len,
               llm::ChatWrap wrap, bool thinking, std::string_view effort, std::string& shown) {
  std::vector<llm::ChatTurn> kept = turns;
  for (;;) {
    if (!exceeds_context(tok, kept, line, wrap, thinking, effort, cfg, max_seq_len)) break;
    if (kept.empty()) return false;
    kept.erase(kept.begin());
  }
  std::string reply = engine.generate(kept, line, wrap, thinking, effort, cfg, rng);
  reply = llm::chat_cut_reply(std::move(reply), wrap);
  turns = std::move(kept);
  turns.push_back(llm::ChatTurn{line, reply});
  shown = llm::chat_shown_reply(reply, wrap);
  return true;
}

void show_reply(FILE* talk, std::string_view shown) {
  std::fputs("model> ", talk);
  if (!shown.empty()) std::fwrite(shown.data(), 1, shown.size(), talk);
  std::fputc('\n', talk);
  std::fflush(talk);
}

int run_text(int argc, char** argv) {
  const ModelOpt opt = parse_model(argc, argv, false, 128);
  const auto tok = llm::Tokenizer::load_directory(opt.model);
  nn::Context ctx;
  llm::configure_context(ctx, opt.placement, /*for_training=*/false);
  std::unique_ptr<nn::Transformer::Loaded> loaded;
  std::unique_ptr<llm::Generator> generator;
  std::unique_ptr<llm::qwen4::Model> qwen4_model;
  PipeTextEngine engine;
  engine.tok = tok.get();
  int max_seq_len = 0;
  if (llm::qwen4::is_qwen4_directory(opt.model)) {
    qwen4_model = llm::qwen4::Model::load(ctx, opt.model);
    if (qwen4_model->is_split() || opt.placement.has_explicit_override()) {
      std::fprintf(stderr, "pipe: %s\n", qwen4_model->placement_summary().c_str());
    }
    engine.qwen4 = qwen4_model.get();
    max_seq_len = qwen4_model->max_seq_len();
  } else {
    const std::filesystem::path path = model_file(opt.model);
    loaded = std::make_unique<nn::Transformer::Loaded>(nn::Transformer::load(ctx, path, nn::LoadMode::Inference));
    if (llm::is_split(loaded->model) || opt.placement.has_explicit_override()) {
      std::fprintf(stderr, "pipe: %s\n", llm::placement_summary(loaded->model).c_str());
    }
    const nn::TransformerConfig& config = std::get<nn::TransformerConfig>(loaded->model.network().config());
    generator = std::make_unique<llm::Generator>(ctx, loaded->model, *tok);
    engine.dense = generator.get();
    max_seq_len = config.max_seq_len;
  }
  llm::GenerateConfig cfg;
  cfg.max_new_tokens = opt.max_new_tokens;
  cfg.temperature = opt.temperature;
  cfg.top_k = opt.top_k;
  cfg.top_p = opt.top_p;
  cfg.repetition_penalty = opt.repetition_penalty;
  cfg.eos_id = tok->eos_id();
  cfg.stop_ids = tok->stop_ids();
  if (llm::chat_uses_chatml(opt.wrap)) cfg.encode_options = llm::EncodeOptions{};
  const bool thinking = opt.thinking.value_or(true);
  std::mt19937 rng(static_cast<uint32_t>(opt.seed));
  std::vector<llm::ChatTurn> turns;
  Ends ends = open_ends(opt.from, opt.to);

  auto reply_to = [&](const std::string& line, std::string& shown) {
    try {
      if (!take_turn(*tok, engine, cfg, rng, turns, line, max_seq_len, opt.wrap, thinking, opt.reasoning_effort,
                     shown)) {
        std::fprintf(stderr, "pipe: max_seq_len\n");
        return false;
      }
    } catch (const std::exception& error) {
      report_frame(error);
      return false;
    }
    return true;
  };

  const bool line_mode = !opt.from && ends.in_fd == STDIN_FILENO && ::isatty(STDIN_FILENO) == 1;
  const bool stdout_tty = ::isatty(STDOUT_FILENO) == 1;
  const bool write_frames = ::isatty(ends.out_fd) != 1;
  if (line_mode) {
    FILE* talk = stdout_tty ? stdout : stderr;
    for (;;) {
      std::fputs("you> ", talk);
      std::fflush(talk);
      std::string line;
      if (!std::getline(std::cin, line)) break;
      if (!line.empty() && line.back() == '\r') line.pop_back();
      if (line == "/quit") break;
      if (line == "/reset") {
        turns.clear();
        continue;
      }
      if (line.empty()) continue;
      std::string shown;
      if (!reply_to(line, shown)) continue;
      if (stdout_tty) show_reply(stdout, shown);
      if (write_frames) write_text(ends.out_fd, shown);
    }
    return 0;
  }

  Reader in(ends.in_fd);
  Frame frame;
  while (read_frame(in, frame)) {
    if (frame.kind != kTextFrame) throw std::runtime_error("kind");
    const std::string line = payload_line(frame.payload);
    if (line == "/quit") break;
    if (line == "/reset") {
      turns.clear();
      continue;
    }
    if (line.empty()) continue;
    std::string shown;
    if (!reply_to(line, shown)) continue;
    write_text(ends.out_fd, shown);
  }
  return 0;
}

int run_tts(int argc, char** argv) {
  const ModelOpt opt = parse_model(argc, argv, true, 256);
  if (opt.saw_task) throw std::runtime_error("task");
  nn::Context ctx;
  llm::configure_context(ctx, opt.placement, /*for_training=*/false);
  std::unique_ptr<llm::qwen3_tts::Model> qwen_tts;
  std::unique_ptr<nn::Transformer::Loaded> loaded;
  llm::qwen3_tts::Config qwen_cfg;
  llm::speech::SpeechConfig cfg;
  if (llm::qwen3_tts::is_qwen3_tts_directory(opt.model)) {
    qwen_cfg.speaker = opt.speaker;
    qwen_cfg.language = opt.saw_language ? opt.language : "english";
    if (opt.saw_max_tokens) qwen_cfg.max_new_tokens = opt.max_new_tokens;
    if (opt.saw_temperature) {
      qwen_cfg.temperature = opt.temperature;
      qwen_cfg.subtalker_temperature = opt.temperature;
    }
    if (opt.saw_top_k) {
      qwen_cfg.top_k = opt.top_k;
      qwen_cfg.subtalker_top_k = opt.top_k;
    }
    if (opt.saw_top_p) {
      qwen_cfg.top_p = opt.top_p;
      qwen_cfg.subtalker_top_p = opt.top_p;
    }
    if (opt.saw_repeat_penalty) qwen_cfg.repetition_penalty = opt.repetition_penalty;
    qwen_tts = llm::qwen3_tts::Model::load(ctx, opt.model);
  } else {
    if (opt.saw_language) throw std::runtime_error("language");
    if (opt.saw_speaker) throw std::runtime_error("speaker");
    const std::filesystem::path path = model_file(opt.model);
    loaded = std::make_unique<nn::Transformer::Loaded>(nn::Transformer::load(ctx, path, nn::LoadMode::Inference));
    const nn::TransformerConfig& config = std::get<nn::TransformerConfig>(loaded->model.network().config());
    if (!config.causal) throw std::runtime_error("causal");
    if (config.vocab_size < llm::speech::kVocab) throw std::runtime_error("vocab");
    cfg = speech_config(opt);
  }
  std::mt19937 rng(static_cast<uint32_t>(opt.seed));
  Ends ends = open_ends(opt.from, opt.to);
  Reader in(ends.in_fd);
  Frame frame;
  while (read_frame(in, frame)) {
    if (frame.kind != kTextFrame) throw std::runtime_error("kind");
    std::vector<unsigned char> bytes;
    try {
      const std::string text(reinterpret_cast<const char*>(frame.payload.data()), frame.payload.size());
      const llm::speech::Wave wave =
          qwen_tts ? qwen_tts->synthesize(text, qwen_cfg, rng)
                   : llm::speech::synthesize(ctx, loaded->model, text, cfg, rng);
      bytes = llm::speech::wav_bytes(wave);
    } catch (const std::exception& error) {
      report_frame(error);
      continue;
    }
    write_frame(ends.out_fd, kWavFrame, bytes.data(), bytes.size());
  }
  return 0;
}

int run_lines(int argc, char** argv) {
  std::optional<Endpoint> from;
  std::optional<Endpoint> to;
  parse_stream(argc, argv, from, to);
  Ends ends = open_ends(from, to);
  for_each_line(ends.in_fd, [&](const std::string& line) {
    if (line == "/quit") return false;
    if (!line.empty()) write_text(ends.out_fd, line);
    return true;
  });
  return 0;
}

int run_cat(int argc, char** argv) {
  std::optional<Endpoint> from;
  std::optional<Endpoint> to;
  parse_stream(argc, argv, from, to);
  Ends ends = open_ends(from, to);
  Reader in(ends.in_fd);
  Frame frame;
  while (read_frame(in, frame)) {
    if (frame.kind != kTextFrame) throw std::runtime_error("kind");
    if (!frame.payload.empty()) write_full(ends.out_fd, frame.payload.data(), frame.payload.size());
    const unsigned char nl = '\n';
    write_full(ends.out_fd, &nl, 1);
  }
  return 0;
}

int run_wav(int argc, char** argv) {
  std::optional<std::filesystem::path> file;
  std::optional<Endpoint> from;
  std::optional<Endpoint> to;
  for (int i = 2; i < argc; ++i) {
    const std::string_view flag = argv[i];
    maybe_help(flag);
    if (flag == "--from" || flag == "--to") take_io(i, argc, argv, flag, from, to);
    else if (!flag.empty() && flag[0] == '-') throw std::runtime_error(argv[i]);
    else if (file) throw std::runtime_error(argv[i]);
    else file = argv[i];
  }
  if (file && from) throw std::runtime_error("--from");
  Ends ends = open_ends(from, to);
  std::vector<unsigned char> bytes;
  if (file) {
    std::error_code ec;
    if (!std::filesystem::is_regular_file(*file, ec) || ec) throw std::runtime_error("wav");
    const int raw = ::open(file->c_str(), O_RDONLY);
    if (raw < 0) throw std::runtime_error("wav");
    OwnedFd owned(raw);
    bytes = read_all(owned.get());
  } else {
    bytes = read_all(ends.in_fd);
  }
  static_cast<void>(llm::speech::read_wav(bytes));
  write_frame(ends.out_fd, kWavFrame, bytes.data(), bytes.size());
  return 0;
}

int run_raw(int argc, char** argv) {
  std::optional<int> rate;
  std::optional<Endpoint> from;
  std::optional<Endpoint> to;
  for (int i = 2; i < argc; ++i) {
    const std::string_view flag = argv[i];
    maybe_help(flag);
    if (flag == "--rate") rate = need_int(i, argc, argv);
    else if (flag == "--from" || flag == "--to") take_io(i, argc, argv, flag, from, to);
    else throw std::runtime_error(argv[i]);
  }
  if (!rate) missing_args();
  if (*rate <= 0) throw std::runtime_error("rate");
  Ends ends = open_ends(from, to);
  const std::vector<unsigned char> pcm = read_all(ends.in_fd);
  if (pcm.size() % 2u != 0) throw std::runtime_error("wav");
  llm::speech::Wave wave;
  wave.sample_rate = *rate;
  wave.samples.resize(pcm.size() / 2u);
  for (size_t i = 0; i < wave.samples.size(); ++i) {
    const auto sample = static_cast<int16_t>(static_cast<uint16_t>(pcm[i * 2u]) |
                                              (static_cast<uint16_t>(pcm[i * 2u + 1u]) << 8));
    wave.samples[i] = static_cast<float>(sample) / 32768.f;
  }
  const std::vector<unsigned char> bytes = llm::speech::wav_bytes(wave);
  write_frame(ends.out_fd, kWavFrame, bytes.data(), bytes.size());
  return 0;
}

int run_play(int argc, char** argv) {
  std::optional<Endpoint> from;
  std::optional<Endpoint> to;
  parse_stream(argc, argv, from, to);
  Ends ends = open_ends(from, to);
  Reader in(ends.in_fd);
  Frame frame;
  while (read_frame(in, frame)) {
    if (frame.kind != kWavFrame) throw std::runtime_error("kind");
    // wav_bytes writes a 44-byte PCM16 header and then the samples.
    const std::vector<unsigned char> encoded = llm::speech::wav_bytes(llm::speech::read_wav(frame.payload));
    if (encoded.size() < 44) throw std::runtime_error("wav");
    write_full(ends.out_fd, encoded.data() + 44, encoded.size() - 44);
  }
  return 0;
}

int run_send(int argc, char** argv) {
  std::string host;
  std::string port;
  int positionals = 0;
  for (int i = 2; i < argc; ++i) {
    const std::string_view flag = argv[i];
    maybe_help(flag);
    if (!flag.empty() && flag[0] == '-') throw std::runtime_error(argv[i]);
    if (positionals == 0) host = argv[i];
    else if (positionals == 1) port = argv[i];
    else throw std::runtime_error(argv[i]);
    ++positionals;
  }
  if (positionals != 2) missing_args();
  OwnedFd conn = connect_tcp(host, port);
  copy_frames(STDIN_FILENO, conn.get());
  return 0;
}

int run_recv(int argc, char** argv) {
  std::string host = "0.0.0.0";
  std::string port;
  int positionals = 0;
  for (int i = 2; i < argc; ++i) {
    const std::string_view flag = argv[i];
    maybe_help(flag);
    if (!flag.empty() && flag[0] == '-') throw std::runtime_error(argv[i]);
    if (positionals == 0) port = argv[i];
    else if (positionals == 1) {
      host = port;
      port = argv[i];
    } else throw std::runtime_error(argv[i]);
    ++positionals;
  }
  if (positionals < 1 || positionals > 2) missing_args();
  OwnedFd listener = listen_tcp(host, port);
  OwnedFd client = accept_one(listener.get());
  listener.reset();
  copy_frames(client.get(), STDOUT_FILENO);
  return 0;
}

template <class Fn>
void expect_reason(Fn fn, const char* reason) {
  try {
    fn();
  } catch (const std::runtime_error& error) {
    if (std::string(error.what()) != reason) throw;
    return;
  }
  throw std::runtime_error(reason);
}

void local_round_trip(const std::vector<unsigned char>& text, const std::vector<unsigned char>& wav) {
  int fds[2] = {-1, -1};
  if (::pipe(fds) != 0) throw std::runtime_error("io");
  OwnedFd read_end(fds[0]);
  OwnedFd write_end(fds[1]);
  write_frame(write_end.get(), kTextFrame, text.data(), text.size());
  write_frame(write_end.get(), kWavFrame, wav.data(), wav.size());
  write_end.reset();
  Reader in(read_end.get());
  Frame first;
  Frame second;
  if (!read_frame(in, first) || !read_frame(in, second)) throw std::runtime_error("frame");
  if (first.kind != kTextFrame || first.payload != text) throw std::runtime_error("frame");
  if (second.kind != kWavFrame || second.payload != wav) throw std::runtime_error("frame");
  const llm::speech::Wave back = llm::speech::read_wav(second.payload);
  if (back.sample_rate != 8000 || back.samples.size() != 4) throw std::runtime_error("wav");
}

void expect_header(const unsigned char* header, size_t n, const char* reason) {
  int fds[2] = {-1, -1};
  if (::pipe(fds) != 0) throw std::runtime_error("io");
  OwnedFd read_end(fds[0]);
  OwnedFd write_end(fds[1]);
  write_full(write_end.get(), header, n);
  write_end.reset();
  Reader in(read_end.get());
  expect_reason([&] {
    Frame frame;
    static_cast<void>(read_frame(in, frame));
  }, reason);
}

void tcp_round_trip(const std::vector<unsigned char>& text, const std::vector<unsigned char>& wav) {
  OwnedFd listener = listen_tcp("127.0.0.1", "0");
  const uint16_t port = bound_port(listener.get());
  std::exception_ptr worker_error;
  Frame got_text;
  Frame got_wav;
  std::thread worker([&] {
    try {
      OwnedFd client = accept_one(listener.get());
      Reader in(client.get());
      if (!read_frame(in, got_text) || !read_frame(in, got_wav)) throw std::runtime_error("frame");
    } catch (...) {
      worker_error = std::current_exception();
    }
  });
  try {
    OwnedFd conn = connect_tcp("127.0.0.1", std::to_string(port));
    write_frame(conn.get(), kTextFrame, text.data(), text.size());
    write_frame(conn.get(), kWavFrame, wav.data(), wav.size());
  } catch (...) {
    listener.reset();
    worker.join();
    throw;
  }
  worker.join();
  if (worker_error) std::rethrow_exception(worker_error);
  if (got_text.kind != kTextFrame || got_text.payload != text) throw std::runtime_error("frame");
  if (got_wav.kind != kWavFrame || got_wav.payload != wav) throw std::runtime_error("frame");
}

int self_test(int argc, char** argv) {
  if (argc != 2) throw std::runtime_error(argv[2]);
  llm::speech::Wave wave;
  wave.sample_rate = 8000;
  wave.samples = {0.f, 0.25f, -0.25f, 0.5f};
  const std::vector<unsigned char> wav = llm::speech::wav_bytes(wave);
  const std::vector<unsigned char> text = {'h', 'e', 'l', 'l', 'o'};
  local_round_trip(text, wav);
  unsigned char bad[12] = {};
  expect_header(bad, sizeof(bad), "frame");
  unsigned char oversize[12] = {'L', 'M', 'P', '1', kTextFrame, 0, 0, 0, 0, 0, 0, 0};
  store_u32(oversize + 8, kMaxPayload + 1u);
  expect_header(oversize, sizeof(oversize), "frame");
  unsigned char kind[12] = {'L', 'M', 'P', '1', 9, 0, 0, 0, 0, 0, 0, 0};
  expect_header(kind, sizeof(kind), "kind");
  tcp_round_trip(text, wav);
  std::fputs("ok\n", stdout);
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  std::signal(SIGPIPE, SIG_IGN);
  if (argc < 2) {
    usage();
    return 2;
  }
  const std::string_view cmd = argv[1];
  if (cmd == "--help" || cmd == "-h" || cmd == "help") {
    usage();
    return 0;
  }
  try {
    if (cmd == "self-test") return self_test(argc, argv);
    if (cmd == "stt") return run_stt(argc, argv);
    if (cmd == "text") return run_text(argc, argv);
    if (cmd == "tts") return run_tts(argc, argv);
    if (cmd == "lines") return run_lines(argc, argv);
    if (cmd == "cat") return run_cat(argc, argv);
    if (cmd == "wav") return run_wav(argc, argv);
    if (cmd == "raw") return run_raw(argc, argv);
    if (cmd == "play") return run_play(argc, argv);
    if (cmd == "send") return run_send(argc, argv);
    if (cmd == "recv") return run_recv(argc, argv);
  } catch (const std::exception& error) {
    std::fprintf(stderr, "pipe: %s\n", error.what());
    return 1;
  }
  usage();
  return 2;
}
