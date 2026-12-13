#include "llm/chat_template.hpp"
#include "llm/generate.hpp"
#include "llm/tokenizer.hpp"
#include "tcp_stream.hpp"

#include "nn/transformer.hpp"

#include <unistd.h>

#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <limits>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

namespace {

struct Options {
  std::filesystem::path model;
  int max_new_tokens = 128;
  float temperature = 0.8f;
  int top_k = 40;
  float top_p = 0.9f;
  float repetition_penalty = 1.f;
  int seed = 1;
  std::optional<std::string> once;
  std::optional<bool> thinking;
  llm::ChatWrap wrap = llm::ChatWrap::Dialogue;
  std::optional<tcp_stream::Endpoint> from;
  std::optional<tcp_stream::Endpoint> to;
  bool keep_open = false;
};

void usage() {
  std::fputs(
      "usage: chat --model DIR [options]\n"
      "\n"
      "DIR has model.bin and tokenizer.bpe, or model.bin and tokenizer.json\n"
      "from hf import. tokenizer.bpe is used when that file is present.\n"
      "Train one exchange per file so that file's eos ends the assistant turn:\n"
      "\n"
      "  User: What is the harbor bell for?\n"
      "  Assistant: It marks the hour.\n"
      "\n"
      "chat reads a line after you>. /quit and end of input exit. /reset clears\n"
      "the transcript. --once TEXT prints one reply and exits. --plain continues\n"
      "the line with no User or Assistant tags. --chatml wraps each turn as ChatML\n"
      "for models trained with --chatml. --template qwen wraps each turn as ChatML\n"
      "for a Qwen GGUF.\n"
      "\n"
      "  --model DIR                required\n"
      "  --max-new-tokens N         default 128\n"
      "  --temperature FLOAT        default 0.8 (0 is greedy)\n"
      "  --top-k N                  default 40 (0 disables)\n"
      "  --top-p FLOAT              default 0.9\n"
      "  --repeat-penalty FLOAT     default 1 (1 disables)\n"
      "  --seed N                   default 1\n"
      "  --once TEXT                one reply, then exit\n"
      "  --plain                    no User:/Assistant: tags\n"
      "  --chatml                   ChatML turns (<|im_start|>user / assistant)\n"
      "  --template qwen|qwen2.5|qwen3  Basic ChatML or upstream Qwen text prompts\n"
      "  --thinking on|off              Qwen3 thinking mode (default on)\n"
      "  --from HOST PORT               listen on TCP and read lines from one connection\n"
      "  --to HOST PORT                 connect over TCP and write reply lines\n"
      "  --keep-open                    keep TCP listener open and reconnect --to automatically\n"
      "\n"
      "--from and --to stream raw newline-delimited UTF-8 lines (no you>/model>\n"
      "prefixes on the TCP stream). With both, chat listens, connects downstream,\n"
      "then accepts. With --keep-open, chat stays up across client disconnects and\n"
      "automatically reconnects to --to.\n"
      "\n"
      "The prompt is the transcript, then \"User: \", the line, a newline, and\n"
      "\"Assistant:\". Older turns drop off the front while the encoded prompt plus\n"
      "--max-new-tokens is above max_seq_len. A decoded newline and \"User:\" ends\n"
      "the reply. One leading space is hidden on screen and kept in the transcript.\n"
      "\n"
      "--plain leaves those tags off. The prompt is the transcript then the line.\n"
      "The reply is printed as generated. A decoded newline and \"User:\" does not\n"
      "end it.\n"
      "\n"
      "--chatml and --template qwen write <|im_start|>user, the line, <|im_end|>,\n"
      "and <|im_start|>assistant. A completed turn closes the assistant text with\n"
      "<|im_end|>. The reply is cut at <|im_end|> or <|im_start|>, and trailing CR\n"
      "and LF are removed. The leading space stays on screen. Combining --plain,\n"
      "--chatml, or --template is rejected.\n"
      "\n"
      "A causal checkpoint prefills the prompt and samples with decode_step.\n"
      "A bidirectional checkpoint, including bert-*, appends the pad id and\n"
      "scores that position with forward. The pad id is the mask. Sampling\n"
      "flags are the same. Eos stops the reply and is left off the string.\n",
      stderr);
}

std::string need(int& i, int argc, char** argv) {
  if (i + 1 >= argc) throw std::runtime_error(argv[i]);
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

Options parse(int argc, char** argv) {
  Options opt;
  bool help = false;
  for (int i = 1; i < argc; ++i) {
    const std::string_view flag = argv[i];
    if (flag == "--help" || flag == "-h") help = true;
    else if (flag == "--model") opt.model = need(i, argc, argv);
    else if (flag == "--max-new-tokens") opt.max_new_tokens = need_int(i, argc, argv);
    else if (flag == "--temperature") opt.temperature = need_float(i, argc, argv);
    else if (flag == "--top-k") opt.top_k = need_int(i, argc, argv);
    else if (flag == "--top-p") opt.top_p = need_float(i, argc, argv);
    else if (flag == "--repeat-penalty") opt.repetition_penalty = need_float(i, argc, argv);
    else if (flag == "--seed") opt.seed = need_int(i, argc, argv);
    else if (flag == "--once") opt.once = need(i, argc, argv);
    else if (flag == "--plain") {
      if (opt.wrap != llm::ChatWrap::Dialogue && opt.wrap != llm::ChatWrap::Plain) {
        throw std::runtime_error("template");
      }
      opt.wrap = llm::ChatWrap::Plain;
    } else if (flag == "--chatml") {
      if (opt.wrap != llm::ChatWrap::Dialogue && opt.wrap != llm::ChatWrap::ChatML) {
        throw std::runtime_error("template");
      }
      opt.wrap = llm::ChatWrap::ChatML;
    } else if (flag == "--template") {
      const std::string name = need(i, argc, argv);
      if (opt.wrap == llm::ChatWrap::Plain || opt.wrap == llm::ChatWrap::ChatML) {
        throw std::runtime_error("template");
      }
      if (name == "qwen") opt.wrap = llm::ChatWrap::Qwen;
      else if (name == "qwen2.5") opt.wrap = llm::ChatWrap::Qwen25;
      else if (name == "qwen3") opt.wrap = llm::ChatWrap::Qwen3;
      else throw std::runtime_error("template");
    } else if (flag == "--thinking") {
      const std::string value = need(i, argc, argv);
      if (value != "on" && value != "off") throw std::runtime_error("thinking");
      opt.thinking = value == "on";
    } else if (flag == "--from") {
      const std::string host = need(i, argc, argv);
      const std::string port = need(i, argc, argv);
      opt.from = tcp_stream::make_endpoint(host, port, "listen");
    } else if (flag == "--to") {
      const std::string host = need(i, argc, argv);
      const std::string port = need(i, argc, argv);
      opt.to = tcp_stream::make_endpoint(host, port, "connect");
    } else if (flag == "--keep-open") {
      opt.keep_open = true;
    } else throw std::runtime_error(argv[i]);
  }
  if (help) {
    usage();
    std::exit(0);
  }
  if (opt.model.empty()) {
    usage();
    throw std::runtime_error("model");
  }
  if (opt.from && opt.once) throw std::runtime_error("--from");
  if (opt.keep_open && !opt.from && !opt.to) throw std::runtime_error("--keep-open");
  if (opt.keep_open && opt.once) throw std::runtime_error("--keep-open");
  if (opt.thinking && opt.wrap != llm::ChatWrap::Qwen3) throw std::runtime_error("thinking requires --template qwen3");
  if (opt.max_new_tokens < 1) throw std::runtime_error("max_new_tokens");
  if (opt.temperature < 0.f) throw std::runtime_error("temperature");
  if (opt.top_k < 0) throw std::runtime_error("top_k");
  if (!(opt.top_p > 0.f && opt.top_p <= 1.f)) throw std::runtime_error("top_p");
  if (!(opt.repetition_penalty > 0.f)) throw std::runtime_error("repetition_penalty");
  return opt;
}

bool exceeds_context(const llm::Tokenizer& tok, std::string_view prompt, const llm::GenerateConfig& cfg,
                     int max_seq_len) {
  if (cfg.max_new_tokens < 1 || max_seq_len < 1) return false;
  const auto options = cfg.encode_options.value_or(llm::EncodeOptions{tok.add_bos_default(), tok.add_eos_default()});
  return tok.encode(prompt, options).size() + static_cast<size_t>(cfg.max_new_tokens) >
         static_cast<size_t>(max_seq_len);
}

bool take_turn(const llm::Tokenizer& tok, llm::Generator& generator, llm::GenerateConfig cfg,
               std::mt19937& rng, std::vector<llm::ChatTurn>& turns, const std::string& line, int max_seq_len,
               llm::ChatWrap wrap, bool thinking, std::string& shown) {
  std::vector<llm::ChatTurn> kept = turns;
  std::string prompt;
  for (;;) {
    prompt = llm::chat_prompt(kept, line, wrap, thinking);
    if (!exceeds_context(tok, prompt, cfg, max_seq_len)) break;
    if (kept.empty()) return false;
    kept.erase(kept.begin());
  }

  std::string reply = generator.generate(prompt, cfg, rng);
  reply = llm::chat_cut_reply(std::move(reply), wrap);
  turns = std::move(kept);
  turns.push_back(llm::ChatTurn{line, reply});
  shown = llm::chat_shown_reply(reply, wrap);
  return true;
}

void interact(const llm::Tokenizer& tok, llm::Generator& generator, llm::GenerateConfig cfg,
              std::mt19937& rng, int max_seq_len, llm::ChatWrap wrap, bool thinking,
              const std::optional<tcp_stream::Endpoint>& from, const std::optional<tcp_stream::Endpoint>& to,
              bool keep_open, int listen_fd, tcp_stream::OutputWriter& out) {
  auto run_line = [&](std::vector<llm::ChatTurn>& turns, const std::string& line, std::string& shown) {
    try {
      if (!take_turn(tok, generator, cfg, rng, turns, line, max_seq_len, wrap, thinking, shown)) {
        std::fprintf(stderr, "chat: max_seq_len\n");
        return false;
      }
      return true;
    } catch (const std::exception& error) {
      std::fprintf(stderr, "chat: %s\n", error.what());
      return false;
    }
  };

  if (from) {
    do {
      tcp_stream::OwnedFd client = tcp_stream::accept_one(listen_fd);
      std::vector<llm::ChatTurn> turns;
      try {
        tcp_stream::for_each_line(client.get(), [&](const std::string& line) {
          if (line == "/quit") return false;
          if (line == "/reset") {
            turns.clear();
            return true;
          }
          if (line.empty()) return true;
          std::string shown;
          if (!run_line(turns, line, shown)) return true;
          out.write_line(shown);
          return true;
        });
      } catch (const std::exception& error) {
        if (!keep_open) throw;
        std::fprintf(stderr, "chat: %s\n", error.what());
      }
    } while (keep_open);
    return;
  }

  std::vector<llm::ChatTurn> turns;
  const bool show_prompt = !to || ::isatty(STDIN_FILENO) == 1;
  const bool show_local_reply = !to || (::isatty(STDIN_FILENO) == 1 && ::isatty(STDOUT_FILENO) == 1);
  for (;;) {
    if (show_prompt) {
      std::fputs("you> ", stdout);
      std::fflush(stdout);
    }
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
    if (!run_line(turns, line, shown)) continue;
    if (show_local_reply) {
      std::printf("model> %s\n", shown.c_str());
      std::fflush(stdout);
    }
    if (to) {
      out.write_line(shown);
    }
  }
}

}  // namespace

int main(int argc, char** argv) {
  tcp_stream::ignore_sigpipe();
  try {
    const Options opt = parse(argc, argv);
    const std::filesystem::path model_path = opt.model / "model.bin";
    if (!std::filesystem::is_regular_file(model_path)) throw std::runtime_error("model");
    const auto tok = llm::Tokenizer::load_directory(opt.model);

    nn::Context ctx;
    nn::Transformer::Loaded loaded =
        nn::Transformer::load(ctx, model_path, nn::LoadMode::Inference);
    const nn::TransformerConfig& config =
        std::get<nn::TransformerConfig>(loaded.model.network().config());
    llm::Generator generator(ctx, loaded.model, *tok);
    const int max_seq_len = config.max_seq_len;

    llm::GenerateConfig cfg;
    cfg.max_new_tokens = opt.max_new_tokens;
    cfg.temperature = opt.temperature;
    cfg.top_k = opt.top_k;
    cfg.top_p = opt.top_p;
    cfg.repetition_penalty = opt.repetition_penalty;
    cfg.eos_id = tok->eos_id();
    cfg.stop_ids = tok->stop_ids();
    if (llm::chat_uses_chatml(opt.wrap)) {
      cfg.encode_options = llm::EncodeOptions{};
    }
    const bool thinking = opt.thinking.value_or(true);
    std::mt19937 rng(static_cast<uint32_t>(opt.seed));

    if (opt.once && opt.once->empty()) throw std::runtime_error("prompt");
    tcp_stream::OwnedFd listener;
    if (opt.from) listener = tcp_stream::listen_tcp(opt.from->host, opt.from->port);
    tcp_stream::OutputWriter out(opt.to, opt.keep_open);
    out.connect_initial();

    if (opt.once) {
      std::vector<llm::ChatTurn> turns;
      std::string shown;
      if (!take_turn(*tok, generator, cfg, rng, turns, *opt.once, max_seq_len, opt.wrap, thinking, shown)) {
        throw std::runtime_error("max_seq_len");
      }
      if (opt.to) {
        out.write_line(shown);
      } else {
        std::printf("model> %s\n", shown.c_str());
        std::fflush(stdout);
      }
      return 0;
    }

    interact(*tok, generator, cfg, rng, max_seq_len, opt.wrap, thinking, opt.from, opt.to, opt.keep_open,
             listener.get(), out);
    return 0;
  } catch (const std::exception& error) {
    std::fprintf(stderr, "chat: %s\n", error.what());
    return 1;
  }
}
