#include "llm/bpe.hpp"
#include "llm/chatml.hpp"
#include "llm/data.hpp"
#include "llm/generate.hpp"
#include "llm/hf_tokenizer.hpp"
#include "llm/placement.hpp"
#include "llm/presets.hpp"
#include "llm/train.hpp"

#include "nn/transformer.hpp"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

#include <random>

namespace {

constexpr int kDefaultVocab = 4096;

struct Options {
  std::filesystem::path files;
  std::filesystem::path dir;
  std::filesystem::path out;
  std::filesystem::path tokenizer_dir;
  std::string preset = "tiny";
  std::optional<int> vocab;
  bool qwen_tokenizer = false;
  std::string qwen_tokenizer_name;
  int seq_len = 256;
  int batch = 4;
  int steps = 1000;
  bool steps_set = false;
  std::optional<int> epochs;
  int accum = 1;
  int warmup = 100;
  int log_every = 10;
  int early_stop = 0;
  int eval_every = 0;
  bool eval_every_set = false;
  float valid_fraction = 0.1f;
  float min_loss = std::numeric_limits<float>::quiet_NaN();
  float lr = 3e-4f;
  float min_lr = 3e-5f;
  bool min_lr_set = false;
  bool lr_anneal = false;
  int max_new_tokens = 80;
  float temperature = 0.8f;
  int top_k = 40;
  float top_p = 0.9f;
  int seed = 1;
  bool resume = false;
  bool lr_new = false;
  bool reuse_tokens = false;
  bool tokenize_only = false;
  bool from_stdin = false;
  bool chatml = false;
  std::string prompt;
  std::optional<int> layers;
  std::optional<int> d_model;
  std::optional<int> heads;
  std::optional<int> d_ff;
  std::optional<int> max_seq;
  std::optional<int> kv_heads;
  std::optional<int> head_dim;
  llm::PlacementConfig placement;
};

nn::TransformerConfig model_config(const Options& opt, int vocab);

volatile std::sig_atomic_t g_stop = 0;

void on_stop(int sig) {
  if (g_stop != 0) {
    std::signal(sig, SIG_DFL);
    std::raise(sig);
    return;
  }
  g_stop = 1;
}

// Installs the stop handler for one training call. A second signal aborts.
struct StopGuard {
  StopGuard() {
    g_stop = 0;
    std::signal(SIGINT, on_stop);
    std::signal(SIGTERM, on_stop);
  }
  ~StopGuard() {
    std::signal(SIGINT, SIG_DFL);
    std::signal(SIGTERM, SIG_DFL);
  }
  StopGuard(const StopGuard&) = delete;
  StopGuard& operator=(const StopGuard&) = delete;
};

void usage() {
  std::fputs(
      "usage: train_data (--files LIST | --dir DIR | --stdin) --out DIR [options]\n"
      "\n"
      "LIST is one book path per line. Blank lines and lines starting with # are\n"
      "ignored. A relative path is resolved from the directory that contains LIST.\n"
      "--dir recurses DIR and reads every regular file, in lexicographic path\n"
      "order. Directory symlinks are not followed, and a symbolic link to a\n"
      "file is skipped. --stdin reads one document from standard input instead\n"
      "of LIST or DIR. That document is one tokenizer string, with one eos\n"
      "token appended. --chatml splits each input on a blank line, and each\n"
      "ChatML document is its own tokenizer string with its own eos.\n"
      "\n"
      "Trains a byte-level BPE tokenizer or loads a Qwen2.5/Qwen4 tokenizer, trains a\n"
      "preset transformer, writes the tokenizer and model.bin, then loads both and\n"
      "generates a continuation.\n"
      "\n"
      "SIGINT or SIGTERM finishes the current update, writes model.bin, and\n"
      "exits without sampling. --resume continues that checkpoint. Weights,\n"
      "AdamW moments, and the learning-rate step are kept. --steps is the\n"
      "total update count from the start of the run. --lr-new with --resume\n"
      "keeps the weights and moments and starts that schedule at step 1.\n"
      "--reuse-tokens starts a\n"
      "new model on the tokenizer and token file already in --out.\n"
      "--tokenize-only writes that tokenizer and token file and exits before\n"
      "the model. --dir or --stdin can supply the text for that tokenization.\n"
      "\n"
      "  --preset tiny|small|mid|base|base-medium|base-large|medium|large|\n"
      "          llama-tiny|llama-small|llama-mid|llama-base|llama-base-medium|llama-base-large|\n"
      "          llama-medium|llama-large|\n"
      "          qwen-tiny|qwen-small|qwen-mid|qwen-base|qwen-base-medium|qwen-base-large|\n"
      "          qwen-medium|qwen-large|\n"
      "          gpt2-tiny|gpt2-small|gpt2-mid|gpt2-base|gpt2-base-medium|gpt2-base-large|\n"
      "          gpt2-medium|gpt2-large|\n"
      "          gpt3-tiny|gpt3-small|gpt3-mid|gpt3-base|gpt3-base-medium|gpt3-base-large|\n"
      "          gpt3-medium|gpt3-large|\n"
      "          bert-tiny|bert-small|bert-mid|bert-base|bert-base-medium|bert-base-large|\n"
      "          bert-medium|bert-large\n"
      "                             default tiny\n"
      "  --layers N                 override the preset layer count\n"
      "  --d-model N                override the preset model width\n"
      "  --heads N                  override the preset query-head count\n"
      "  --d-ff N                   override the preset feed-forward width\n"
      "  --max-seq N                override the preset context cap\n"
      "  --kv-heads N               override KV heads. 0 uses one KV head\n"
      "                             per query head\n"
      "  --head-dim N               override the head width. 0 uses\n"
      "                             d_model / heads\n"
      "  --vocab N                  default 4096 (minimum 259)\n"
      "  --tokenizer qwen2.5|qwen4  use the Qwen2.5 or Qwen4 tokenizer and its fixed vocab\n"
      "  --tokenizer-dir DIR        Qwen tokenizer files, default qwen25-hf or qwen4-hf\n"
      "                             Resume and reuse load the tokenizer from --out.\n"
      "  --seq-len N                default 256, at most the context cap\n"
      "  --batch N                  default 4\n"
      "  --steps N                  default 1000\n"
      "  --epochs N                 train for N epochs instead of --steps\n"
      "  --accum N                  default 1\n"
      "  --warmup N                 default 100\n"
      "  --log-every N              default 10\n"
      "  --early-stop N             default 0 (off). Stop after N validation\n"
      "                             evals with no loss drop and keep the best\n"
      "                             step, so later updates do not overfit.\n"
      "  --min-loss FLOAT           default off. Stop when a step's training\n"
      "                             loss is at or below FLOAT and keep that\n"
      "                             step.\n"
      "  --eval-every N             default 0, or min(50, total steps) when\n"
      "                             --early-stop is positive\n"
      "  --valid-fraction FLOAT     default 0.1. Fraction of tokens held\n"
      "                             out as whole files. Used when\n"
      "                             --early-stop is positive.\n"
      "  --lr FLOAT                 default 3e-4\n"
      "  --min-lr FLOAT             default one tenth of --lr\n"
      "  --lr-anneal                hold --lr constant after warmup until the last\n"
      "                             epoch, then linearly anneal to --min-lr\n"
      "  --prompt TEXT              default: opening of the first book,\n"
      "                             or of the stdin document. With --chatml,\n"
      "                             the first user turn plus the assistant head.\n"
      "  --max-new-tokens N         default 80\n"
      "  --temperature FLOAT        default 0.8 (0 is greedy)\n"
      "  --top-k N                  default 40 (0 disables)\n"
      "  --top-p FLOAT              default 0.9\n"
      "  --seed N                   default 1\n"
      "  --resume                   continue --out. Requires the saved tokenizer,\n"
      "                             tokens.bin, tokens.meta, and model.bin.\n"
      "  --lr-new                   with --resume, start the learning-rate\n"
      "                             schedule at step 1. --lr, --min-lr, --warmup,\n"
      "                             --lr-anneal, and --steps/--epochs apply to that\n"
      "                             schedule. The AdamW step is kept.\n"
      "  --reuse-tokens             restart training on the tokens in --out.\n"
      "                             Requires the saved tokenizer, tokens.bin, and\n"
      "                             tokens.meta. Does not load model.bin.\n"
      "  --tokenize-only            write the tokenizer, tokens.bin, and\n"
      "                             tokens.meta, then exit before the model.\n"
      "  --dir DIR                  recurse DIR and read every regular file\n"
      "                             instead of --files. Paths are sorted.\n"
      "  --stdin                    read one document from standard input\n"
      "                             instead of --files or --dir.\n"
      "  --chatml                   each input is ChatML. A blank line\n"
      "                             separates documents. Each document gets\n"
      "                             its own eos token.\n"
      "  --cuda-layers auto|N       GPU-first layer count on cuda_cpu (default auto)\n"
      "  --gpu-memory-mb N          cap GPU memory budget in MiB on cuda_cpu\n"
      "  --activation-dtype DTYPE   f32|bf16|fp8-e4m3|fp8-e5m2\n"
      "\n"
      "Each book is one tokenizer string, then encoded with an eos token appended.\n"
      "With --chatml, each document is that string. The default continuation\n"
      "prompt is the first user turn, closed, then <|im_start|>assistant.\n"
      "A training window stays inside one file. Tokenizer training updates the\n"
      "pairs a merge touches, so a large vocab on long books is still the slow\n"
      "part. --vocab 1024 is a faster first run.\n"
      "tiny fits in 12 GB at this default batch and length. small prefers 24 GB.\n"
      "mid is 9 layers at width 640, between small and base. It prefers 24 GB.\n"
      "base is a 24 GB model; prefer --seq-len 512 or less on a smaller card.\n"
      "base-medium is 18 layers at the base width. base-large is 20 layers\n"
      "at the base width. medium is 24 layers at width 1024. large is 36\n"
      "layers at width 1280.\n"
      "--layers, --d-model, --heads, --d-ff, --max-seq, --kv-heads, and\n"
      "--head-dim replace those fields of the selected preset. An omitted\n"
      "flag keeps the preset value. Resume repeats the same size flags.\n"
      "llama-* is that width with RoPE and RMSNorm. qwen-* is the Qwen3 block:\n"
      "grouped-query attention, head dim 128, QK-norm, RoPE base 1e6, and\n"
      "RMSNorm epsilon 1e-6. Train a qwen preset from scratch.\n"
      "gpt2-* is the GPT-2 block: GELU, linear bias, d_ff = 4 * d_model, and\n"
      "learned positions, context 1024. gpt3-* is that dense block with context\n"
      "2048. The GPT-3 paper's sparse attention is not in this library.\n"
      "bert-* is that dense block with bidirectional attention, a segment\n"
      "table of size 2, and context 512. It trains masked tokens. The pad id is\n"
      "the mask. This program does not sample from a bert checkpoint. chat\n"
      "loads it and scores the pad id with forward.\n",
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
  bool eval_every_set = false;
  bool min_loss_set = false;
  for (int i = 1; i < argc; ++i) {
    const std::string_view flag = argv[i];
    if (flag == "--help" || flag == "-h") help = true;
    else if (flag == "--files") opt.files = need(i, argc, argv);
    else if (flag == "--dir") opt.dir = need(i, argc, argv);
    else if (flag == "--out") opt.out = need(i, argc, argv);
    else if (flag == "--tokenizer") {
      const std::string kind = need(i, argc, argv);
      if (kind != "qwen2.5" && kind != "qwen4") throw std::runtime_error("--tokenizer");
      opt.qwen_tokenizer = true;
      opt.qwen_tokenizer_name = kind;
    } else if (flag == "--tokenizer-dir") opt.tokenizer_dir = need(i, argc, argv);
    else if (flag == "--preset") opt.preset = need(i, argc, argv);
    else if (flag == "--layers") opt.layers = need_int(i, argc, argv);
    else if (flag == "--d-model") opt.d_model = need_int(i, argc, argv);
    else if (flag == "--heads") opt.heads = need_int(i, argc, argv);
    else if (flag == "--d-ff") opt.d_ff = need_int(i, argc, argv);
    else if (flag == "--max-seq") opt.max_seq = need_int(i, argc, argv);
    else if (flag == "--kv-heads") opt.kv_heads = need_int(i, argc, argv);
    else if (flag == "--head-dim") opt.head_dim = need_int(i, argc, argv);
    else if (flag == "--vocab") opt.vocab = need_int(i, argc, argv);
    else if (flag == "--seq-len") opt.seq_len = need_int(i, argc, argv);
    else if (flag == "--batch") opt.batch = need_int(i, argc, argv);
    else if (flag == "--steps") {
      opt.steps = need_int(i, argc, argv);
      opt.steps_set = true;
    } else if (flag == "--epochs") opt.epochs = need_int(i, argc, argv);
    else if (flag == "--accum") opt.accum = need_int(i, argc, argv);
    else if (flag == "--warmup") opt.warmup = need_int(i, argc, argv);
    else if (flag == "--log-every") opt.log_every = need_int(i, argc, argv);
    else if (flag == "--early-stop") opt.early_stop = need_int(i, argc, argv);
    else if (flag == "--min-loss") {
      opt.min_loss = need_float(i, argc, argv);
      min_loss_set = true;
    } else if (flag == "--eval-every") {
      opt.eval_every = need_int(i, argc, argv);
      eval_every_set = true;
    } else if (flag == "--valid-fraction") opt.valid_fraction = need_float(i, argc, argv);
    else if (flag == "--lr") opt.lr = need_float(i, argc, argv);
    else if (flag == "--min-lr") {
      opt.min_lr = need_float(i, argc, argv);
      opt.min_lr_set = true;
    } else if (flag == "--lr-anneal") opt.lr_anneal = true;
    else if (flag == "--prompt") opt.prompt = need(i, argc, argv);
    else if (flag == "--max-new-tokens") opt.max_new_tokens = need_int(i, argc, argv);
    else if (flag == "--temperature") opt.temperature = need_float(i, argc, argv);
    else if (flag == "--top-k") opt.top_k = need_int(i, argc, argv);
    else if (flag == "--top-p") opt.top_p = need_float(i, argc, argv);
    else if (flag == "--seed") opt.seed = need_int(i, argc, argv);
    else if (flag == "--resume") opt.resume = true;
    else if (flag == "--lr-new") opt.lr_new = true;
    else if (flag == "--reuse-tokens") opt.reuse_tokens = true;
    else if (flag == "--tokenize-only") opt.tokenize_only = true;
    else if (flag == "--stdin") opt.from_stdin = true;
    else if (flag == "--chatml") opt.chatml = true;
    else if (flag == "--cuda-layers") opt.placement.cuda_layers = llm::parse_cuda_layers_arg(need(i, argc, argv));
    else if (flag == "--gpu-memory-mb") opt.placement.gpu_memory_limit_mb = llm::parse_gpu_memory_mb_arg(need(i, argc, argv));
    else if (flag == "--activation-dtype") opt.placement.activation_dtype = llm::parse_activation_dtype_arg(need(i, argc, argv));
    else throw std::runtime_error(argv[i]);
  }
  if (help) {
    usage();
    std::exit(0);
  }
  if (opt.seq_len < 1) throw std::runtime_error("seq_len");
  if (opt.batch < 1) throw std::runtime_error("batch");
  if (opt.steps < 1) throw std::runtime_error("steps");
  if (opt.epochs) {
    if (*opt.epochs < 1 || opt.steps_set) throw std::runtime_error("epochs");
  }
  if (opt.accum < 1) throw std::runtime_error("accum");
  if (opt.warmup < 0) throw std::runtime_error("warmup");
  if (opt.log_every < 0) throw std::runtime_error("log_every");
  if (opt.lr < 0.f) throw std::runtime_error("lr");
  if (opt.min_lr_set) {
    if (!std::isfinite(opt.min_lr) || opt.min_lr < 0.f || opt.min_lr > opt.lr) {
      throw std::runtime_error("min_lr");
    }
  } else {
    opt.min_lr = opt.lr * 0.1f;
  }
  if (opt.max_new_tokens < 1) throw std::runtime_error("max_new_tokens");
  if (opt.temperature < 0.f) throw std::runtime_error("temperature");
  if (opt.top_k < 0) throw std::runtime_error("top_k");
  if (!(opt.top_p > 0.f && opt.top_p <= 1.f)) throw std::runtime_error("top_p");
  opt.eval_every_set = eval_every_set;
  if (!eval_every_set && !opt.epochs) {
    opt.eval_every = (opt.early_stop > 0 && opt.steps > 0) ? std::min(opt.steps, 50) : 0;
  }
  if (opt.early_stop < 0) throw std::runtime_error("early_stop");
  if (min_loss_set && (!std::isfinite(opt.min_loss) || opt.min_loss < 0.f)) {
    throw std::runtime_error("min_loss");
  }
  if (!std::isfinite(opt.valid_fraction) || opt.valid_fraction <= 0.f || opt.valid_fraction >= 1.f) {
    throw std::runtime_error("valid_fraction");
  }
  if (opt.early_stop > 0) {
    if (eval_every_set && opt.eval_every < 1) throw std::runtime_error("eval_every");
    if (!opt.epochs && opt.steps > 0 && (opt.eval_every < 1 || opt.eval_every > opt.steps)) {
      throw std::runtime_error("eval_every");
    }
  }
  if (opt.lr_new && !opt.resume) throw std::runtime_error("lr-new");
  if (opt.tokenize_only && (opt.resume || opt.reuse_tokens)) {
    throw std::runtime_error("tokenize-only");
  }
  if (opt.resume && opt.reuse_tokens) throw std::runtime_error("reuse-tokens");
  if (!opt.tokenizer_dir.empty() && (!opt.qwen_tokenizer || opt.resume || opt.reuse_tokens)) {
    throw std::runtime_error("--tokenizer-dir requires --tokenizer qwen2.5 or qwen4 on a new run");
  }
  if (opt.from_stdin &&
      (opt.resume || opt.reuse_tokens || !opt.files.empty() || !opt.dir.empty())) {
    throw std::runtime_error("stdin");
  }
  if (!opt.dir.empty() && !opt.files.empty()) throw std::runtime_error("dir");
  (void)model_config(opt, opt.vocab.value_or(kDefaultVocab));
  if (opt.out.empty() || (opt.files.empty() && opt.dir.empty() && !opt.from_stdin)) {
    usage();
    throw std::runtime_error("files");
  }
  return opt;
}

std::string trim(std::string line) {
  while (!line.empty() && std::isspace(static_cast<unsigned char>(line.back()))) line.pop_back();
  size_t i = 0;
  while (i < line.size() && std::isspace(static_cast<unsigned char>(line[i]))) ++i;
  return line.substr(i);
}

std::vector<std::filesystem::path> read_list(const std::filesystem::path& list_path) {
  std::ifstream in(list_path);
  if (!in) throw std::runtime_error("files");
  const std::filesystem::path base = list_path.parent_path();
  std::vector<std::filesystem::path> paths;
  std::string line;
  while (std::getline(in, line)) {
    line = trim(std::move(line));
    if (line.empty() || line[0] == '#') continue;
    std::filesystem::path path(line);
    if (path.is_relative()) path = base / path;
    if (!std::filesystem::is_regular_file(path)) throw std::runtime_error(path.string());
    paths.push_back(std::move(path));
  }
  if (paths.empty()) throw std::runtime_error("files");
  return paths;
}

// Every regular file under root, in lexicographic path order. A symlink is
// skipped, and a directory symlink is not followed.
std::vector<std::filesystem::path> read_dir(const std::filesystem::path& root) {
  if (!std::filesystem::is_directory(root)) throw std::runtime_error("dir");
  std::vector<std::filesystem::path> paths;
  const std::filesystem::recursive_directory_iterator end;
  for (std::filesystem::recursive_directory_iterator it(root); it != end; ++it) {
    if (it->is_symlink()) {
      it.disable_recursion_pending();
      continue;
    }
    if (!it->is_regular_file()) continue;
    paths.push_back(it->path());
  }
  if (paths.empty()) throw std::runtime_error("dir");
  std::sort(paths.begin(), paths.end());
  return paths;
}

std::vector<std::filesystem::path> read_paths(const Options& opt) {
  if (opt.from_stdin) return {};
  if (!opt.dir.empty()) return read_dir(opt.dir);
  return read_list(opt.files);
}

std::string read_stdin() {
  std::string text;
  char buf[65536];
  while (true) {
    const std::size_t n = std::fread(buf, 1, sizeof buf, stdin);
    if (n > 0) text.append(buf, n);
    if (std::ferror(stdin)) throw std::runtime_error("stdin");
    if (n < sizeof buf) break;
  }
  if (text.empty()) throw std::runtime_error("stdin");
  return text;
}

std::string read_book(const std::filesystem::path& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) throw std::runtime_error(path.string());
  in.seekg(0, std::ios::end);
  const std::streamoff n = in.tellg();
  if (n <= 0) throw std::runtime_error(path.string());
  in.seekg(0);
  std::string text(static_cast<size_t>(n), '\0');
  in.read(text.data(), n);
  if (!in) throw std::runtime_error(path.string());
  return text;
}

void append_text(std::vector<std::string>& books, std::string text, bool chatml, std::string& first_user) {
  if (!chatml) {
    books.push_back(std::move(text));
    return;
  }
  llm::ChatMLCorpus corpus = llm::parse_chatml(text);
  if (first_user.empty()) first_user = corpus.first_user;
  for (llm::ChatMLDocument& doc : corpus.documents) books.push_back(std::move(doc.text));
}

std::string opening_of(const std::string& book) {
  size_t i = 0;
  while (i < book.size() && std::isspace(static_cast<unsigned char>(book[i]))) ++i;
  size_t end = i;
  int points = 0;
  while (end < book.size() && book[end] != '\n' && points < 48) {
    const auto lead = static_cast<unsigned char>(book[end]);
    if ((lead & 0xC0) == 0x80) {
      ++end;
      continue;
    }
    ++points;
    ++end;
    while (end < book.size() && (static_cast<unsigned char>(book[end]) & 0xC0) == 0x80) ++end;
  }
  if (end == i) throw std::runtime_error("prompt");
  return book.substr(i, end - i);
}

std::string default_prompt(const std::string& text, bool chatml) {
  if (!chatml) return opening_of(text);
  return llm::chatml_prompt(llm::parse_chatml(text).first_user);
}

void report_pass(int64_t tokens, int batch, int accum, int seq) {
  if (tokens < 1 || batch < 1 || accum < 1 || seq < 1) return;
  const int steps = llm::steps_per_epoch(tokens, batch, accum, seq);
  if (accum > 1) {
    std::fprintf(stderr, "one pass is %d steps at batch %d accum %d seq %d\n", steps, batch, accum,
                 seq);
  } else {
    std::fprintf(stderr, "one pass is %d steps at batch %d seq %d\n", steps, batch, seq);
  }
}

nn::TransformerConfig preset_config(const std::string& name, int vocab) {
  if (name == "tiny") return llm::presets::tiny(vocab);
  if (name == "small") return llm::presets::small(vocab);
  if (name == "mid") return llm::presets::mid(vocab);
  if (name == "base") return llm::presets::base(vocab);
  if (name == "base-medium") return llm::presets::base_medium(vocab);
  if (name == "base-large") return llm::presets::base_large(vocab);
  if (name == "medium") return llm::presets::medium(vocab);
  if (name == "large") return llm::presets::large(vocab);
  if (name == "llama-tiny") return llm::presets::llama_tiny(vocab);
  if (name == "llama-small") return llm::presets::llama_small(vocab);
  if (name == "llama-mid") return llm::presets::llama_mid(vocab);
  if (name == "llama-base") return llm::presets::llama_base(vocab);
  if (name == "llama-base-medium") return llm::presets::llama_base_medium(vocab);
  if (name == "llama-base-large") return llm::presets::llama_base_large(vocab);
  if (name == "llama-medium") return llm::presets::llama_medium(vocab);
  if (name == "llama-large") return llm::presets::llama_large(vocab);
  if (name == "qwen-tiny") return llm::presets::qwen_tiny(vocab);
  if (name == "qwen-small") return llm::presets::qwen_small(vocab);
  if (name == "qwen-mid") return llm::presets::qwen_mid(vocab);
  if (name == "qwen-base") return llm::presets::qwen_base(vocab);
  if (name == "qwen-base-medium") return llm::presets::qwen_base_medium(vocab);
  if (name == "qwen-base-large") return llm::presets::qwen_base_large(vocab);
  if (name == "qwen-medium") return llm::presets::qwen_medium(vocab);
  if (name == "qwen-large") return llm::presets::qwen_large(vocab);
  if (name == "gpt2-tiny") return llm::presets::gpt2_tiny(vocab);
  if (name == "gpt2-small") return llm::presets::gpt2_small(vocab);
  if (name == "gpt2-mid") return llm::presets::gpt2_mid(vocab);
  if (name == "gpt2-base") return llm::presets::gpt2_base(vocab);
  if (name == "gpt2-base-medium") return llm::presets::gpt2_base_medium(vocab);
  if (name == "gpt2-base-large") return llm::presets::gpt2_base_large(vocab);
  if (name == "gpt2-medium") return llm::presets::gpt2_medium(vocab);
  if (name == "gpt2-large") return llm::presets::gpt2_large(vocab);
  if (name == "gpt3-tiny") return llm::presets::gpt3_tiny(vocab);
  if (name == "gpt3-small") return llm::presets::gpt3_small(vocab);
  if (name == "gpt3-mid") return llm::presets::gpt3_mid(vocab);
  if (name == "gpt3-base") return llm::presets::gpt3_base(vocab);
  if (name == "gpt3-base-medium") return llm::presets::gpt3_base_medium(vocab);
  if (name == "gpt3-base-large") return llm::presets::gpt3_base_large(vocab);
  if (name == "gpt3-medium") return llm::presets::gpt3_medium(vocab);
  if (name == "gpt3-large") return llm::presets::gpt3_large(vocab);
  if (name == "bert-tiny") return llm::presets::bert_tiny(vocab);
  if (name == "bert-small") return llm::presets::bert_small(vocab);
  if (name == "bert-mid") return llm::presets::bert_mid(vocab);
  if (name == "bert-base") return llm::presets::bert_base(vocab);
  if (name == "bert-base-medium") return llm::presets::bert_base_medium(vocab);
  if (name == "bert-base-large") return llm::presets::bert_base_large(vocab);
  if (name == "bert-medium") return llm::presets::bert_medium(vocab);
  if (name == "bert-large") return llm::presets::bert_large(vocab);
  throw std::runtime_error("preset");
}

void require_min(const std::optional<int>& value, int min, const char* name) {
  if (value.has_value() && *value < min) throw std::runtime_error(name);
}

bool spec_set(const Options& opt) {
  return opt.layers.has_value() || opt.d_model.has_value() || opt.heads.has_value() ||
         opt.d_ff.has_value() || opt.max_seq.has_value() || opt.kv_heads.has_value() ||
         opt.head_dim.has_value();
}

nn::TransformerConfig model_config(const Options& opt, int vocab) {
  require_min(opt.layers, 1, "layers");
  require_min(opt.d_model, 1, "d-model");
  require_min(opt.heads, 1, "heads");
  require_min(opt.d_ff, 1, "d-ff");
  require_min(opt.max_seq, 1, "max-seq");
  require_min(opt.kv_heads, 0, "kv-heads");
  require_min(opt.head_dim, 0, "head-dim");
  nn::TransformerConfig config = preset_config(opt.preset, vocab);
  if (opt.layers) config.num_layers = *opt.layers;
  if (opt.d_model) config.d_model = *opt.d_model;
  if (opt.heads) config.num_heads = *opt.heads;
  if (opt.d_ff) config.d_ff = *opt.d_ff;
  if (opt.max_seq) config.max_seq_len = *opt.max_seq;
  if (opt.kv_heads) config.num_kv_heads = *opt.kv_heads;
  if (opt.head_dim) config.head_dim = *opt.head_dim;
  nn::validate(config);
  if (opt.seq_len > config.max_seq_len) throw std::runtime_error("seq_len");
  return config;
}

bool same_config(const nn::TransformerConfig& lhs, const nn::TransformerConfig& rhs) {
  const nn::TransformerConfig a = nn::apply_bias_flags(lhs);
  const nn::TransformerConfig b = nn::apply_bias_flags(rhs);
  return a.vocab_size == b.vocab_size && a.d_model == b.d_model && a.num_heads == b.num_heads &&
         a.num_layers == b.num_layers && a.d_ff == b.d_ff && a.max_seq_len == b.max_seq_len &&
         a.dropout == b.dropout && a.tie_embeddings == b.tie_embeddings && a.bias == b.bias &&
         a.activation == b.activation && a.positional == b.positional && a.head_dim == b.head_dim &&
         a.num_kv_heads == b.num_kv_heads && a.qk_norm == b.qk_norm && a.rope_theta == b.rope_theta &&
         a.rms_eps == b.rms_eps && a.causal == b.causal && a.type_vocab_size == b.type_vocab_size &&
         a.qkv_bias == b.qkv_bias && a.attn_out_bias == b.attn_out_bias &&
         a.mlp_bias == b.mlp_bias && a.lm_head_bias == b.lm_head_bias &&
         a.gelu_tanh == b.gelu_tanh && a.rope_dims == b.rope_dims &&
         a.sliding_window == b.sliding_window && a.rope_scaling == b.rope_scaling &&
         a.rope_factor == b.rope_factor && a.rope_low_freq_factor == b.rope_low_freq_factor &&
         a.rope_high_freq_factor == b.rope_high_freq_factor &&
         a.rope_original_context == b.rope_original_context && a.post_norm == b.post_norm &&
         a.embed_norm == b.embed_norm && a.embed_norm_eps == b.embed_norm_eps &&
         a.final_norm == b.final_norm && a.mlm_head == b.mlm_head;
}

bool is_file(const std::filesystem::path& path) { return std::filesystem::is_regular_file(path); }

}  // namespace

int main(int argc, char** argv) {
  try {
    const Options opt = parse(argc, argv);
    const std::vector<std::filesystem::path> paths = read_paths(opt);

    const std::filesystem::path tok_path = opt.out / "tokenizer.bpe";
    const std::filesystem::path model_path = opt.out / "model.bin";
    const std::filesystem::path bin_path = opt.out / "tokens.bin";
    const std::filesystem::path meta_path = opt.out / "tokens.meta";
    const bool keep_tokens = opt.resume || opt.reuse_tokens;
    const bool native_tokenizer = is_file(tok_path);
    const bool saved_tokenizer = is_file(opt.out / "tokenizer.json") || is_file(opt.out / "tiktoken.model") ||
                                 (native_tokenizer && !opt.qwen_tokenizer);
    if (opt.resume && (!saved_tokenizer || !is_file(model_path) || !is_file(bin_path) ||
                       !is_file(meta_path))) {
      throw std::runtime_error("resume");
    }
    if (opt.reuse_tokens && (!saved_tokenizer || !is_file(bin_path) || !is_file(meta_path))) {
      throw std::runtime_error("reuse-tokens");
    }
    if (opt.qwen_tokenizer && std::filesystem::exists(tok_path)) {
      throw std::runtime_error("output tokenizer.bpe");
    }
    std::filesystem::create_directories(opt.out);

    std::unique_ptr<llm::Tokenizer> tok;
    const std::filesystem::path default_tok_dir =
        opt.qwen_tokenizer_name == "qwen4" ? std::filesystem::path("qwen4-hf") : std::filesystem::path("qwen25-hf");
    const std::filesystem::path tokenizer_source =
        opt.tokenizer_dir.empty() ? default_tok_dir : opt.tokenizer_dir;
    const std::filesystem::path saved_tok_path =
        opt.qwen_tokenizer ? (is_file(tokenizer_source / "tiktoken.model") ? opt.out / "tiktoken.model"
                                                                           : opt.out / "tokenizer.json")
                           : tok_path;
    const auto save_tokenizer = [&] {
      if (opt.qwen_tokenizer) llm::HfTokenizer::copy_directory(tokenizer_source, opt.out);
      else tok->save(tok_path);
    };
    std::string prompt;
    std::vector<int32_t> ids;
    std::optional<llm::TextDataset> resume_tokens;
    if (keep_tokens) {
      tok = llm::Tokenizer::load_directory(opt.out);
      const int expected_vocab = opt.vocab.value_or(native_tokenizer ? kDefaultVocab : tok->vocab_size());
      if (tok->vocab_size() != expected_vocab) throw std::runtime_error("vocab_size");
      if (tok->eos_id() < 0) throw std::runtime_error("eos_id");
      resume_tokens.emplace(bin_path, meta_path, tok->eos_id());
      if (resume_tokens->vocab_size() != tok->vocab_size()) throw std::runtime_error("vocab_size");
      if (resume_tokens->numel() < static_cast<int64_t>(opt.seq_len) + 1) {
        throw std::runtime_error("short corpus");
      }
      prompt = opt.prompt.empty() ? default_prompt(read_book(paths.front()), opt.chatml) : opt.prompt;
      std::fprintf(stderr, opt.resume ? "loaded %zu tokens\n" : "reusing %zu tokens\n",
                   resume_tokens->ids().size());
    } else {
      std::vector<std::string> books;
      std::string first_user;
      int64_t bytes = 0;
      if (opt.from_stdin) {
        const std::string text = read_stdin();
        bytes = static_cast<int64_t>(text.size());
        const size_t before = books.size();
        append_text(books, text, opt.chatml, first_user);
        if (opt.chatml) {
          std::fprintf(stderr, "read stdin (%zu bytes, %zu documents)\n", text.size(),
                       books.size() - before);
        } else {
          std::fprintf(stderr, "read stdin (%zu bytes)\n", text.size());
        }
      } else {
        books.reserve(paths.size());
        for (const std::filesystem::path& path : paths) {
          const std::string text = read_book(path);
          bytes += static_cast<int64_t>(text.size());
          const size_t before = books.size();
          append_text(books, text, opt.chatml, first_user);
          if (opt.chatml) {
            std::fprintf(stderr, "read %s (%zu bytes, %zu documents)\n", path.string().c_str(),
                         text.size(), books.size() - before);
          } else {
            std::fprintf(stderr, "read %s (%zu bytes)\n", path.string().c_str(), text.size());
          }
        }
      }
      if (opt.prompt.empty()) {
        prompt = opt.chatml ? llm::chatml_prompt(first_user) : opening_of(books.front());
      } else {
        prompt = opt.prompt;
      }

      const llm::BpeTokenizer* bpe = nullptr;
      if (opt.qwen_tokenizer) {
        tok = llm::HfTokenizer::load(tokenizer_source);
        if (opt.vocab && *opt.vocab != tok->vocab_size()) throw std::runtime_error("vocab_size");
        if (tok->eos_id() < 0) throw std::runtime_error("eos_id");
        const char* tok_label = opt.qwen_tokenizer_name == "qwen4" ? "Qwen4" : "Qwen2.5";
        std::fprintf(stderr, "loaded %s tokenizer from %s, vocab=%d on %zu %s\n", tok_label,
                     tokenizer_source.string().c_str(), tok->vocab_size(), books.size(),
                     opt.chatml ? "documents" : "books");
      } else {
        const int vocab = opt.vocab.value_or(kDefaultVocab);
        std::fprintf(stderr, "training tokenizer vocab=%d on %zu %s, %lld bytes\n", vocab,
                     books.size(), opt.chatml ? "documents" : "books", static_cast<long long>(bytes));
        auto trained = llm::BpeTokenizer::train(books, vocab);
        bpe = trained.get();
        tok = std::move(trained);
      }

      const auto encode_books = [&](const llm::TokenBatchSink& emit,
                                    int64_t* usable_out = nullptr) {
        llm::EncodeOptions encode_opt;
        encode_opt.add_bos = tok->add_bos_default();
        encode_opt.add_eos = true;
        const int64_t min_doc = static_cast<int64_t>(opt.seq_len) + 1;
        for (std::string& book : books) {
          int64_t doc_tokens = 0;
          const auto forward = [&](const std::vector<int32_t>& part) {
            emit(part);
            doc_tokens += static_cast<int64_t>(part.size());
          };
          if (bpe) bpe->encode_chunks(book, encode_opt, forward);
          else forward(tok->encode(book, encode_opt));
          if (usable_out != nullptr && doc_tokens >= min_doc) *usable_out += doc_tokens;
          std::string().swap(book);
        }
      };
      if (opt.tokenize_only) {
        model_config(opt, tok->vocab_size());
        const int64_t min_tokens = static_cast<int64_t>(opt.seq_len) + 1;
        int64_t usable_count = 0;
        const auto produce = [&](const llm::TokenBatchSink& emit) {
          int64_t count = 0;
          encode_books(
              [&](const std::vector<int32_t>& part) {
                emit(part);
                count += static_cast<int64_t>(part.size());
              },
              &usable_count);
          // Save the tokenizer before the staged token stream replaces any previous files.
          if (count >= min_tokens) save_tokenizer();
        };
        const int64_t count = llm::write_token_batches(bin_path, meta_path, tok->vocab_size(),
                                                       min_tokens, produce);
        std::fprintf(stderr, "encoded %lld tokens\n", static_cast<long long>(count));
        report_pass(usable_count > 0 ? usable_count : count, opt.batch, opt.accum, opt.seq_len);
        std::fprintf(stderr, "saved %s\n", saved_tok_path.string().c_str());
        std::fprintf(stderr, "tokenize only\n");
        return 0;
      }

      encode_books([&](const std::vector<int32_t>& part) {
        ids.insert(ids.end(), part.begin(), part.end());
      });
      std::fprintf(stderr, "encoded %zu tokens\n", ids.size());
      if (static_cast<int64_t>(ids.size()) < static_cast<int64_t>(opt.seq_len) + 1) {
        throw std::runtime_error("short corpus");
      }
    }

    const nn::TransformerConfig config = model_config(opt, tok->vocab_size());
    const bool encoder = !config.causal;

    std::vector<int32_t> train_ids;
    std::vector<int32_t> valid_ids;
    size_t holdout_train_size = 0;
    size_t holdout_valid_size = 0;
    size_t holdout_train_files = 0;
    size_t holdout_valid_files = 0;
    if (opt.early_stop > 0) {
      if (opt.seq_len < 1) throw std::runtime_error("seq_len");
      const std::vector<int32_t>& source = keep_tokens ? resume_tokens->ids() : ids;
      const llm::TokenHoldout held =
          llm::holdout_documents(source, opt.seq_len, opt.valid_fraction, tok->eos_id());
      holdout_train_size = held.train.size();
      holdout_valid_size = held.valid.size();
      holdout_train_files = held.train_files;
      holdout_valid_files = held.valid_files;
      train_ids = held.train;
      valid_ids = held.valid;
      resume_tokens.reset();
    }

    if (!keep_tokens) {
      save_tokenizer();
      llm::write_token_file(bin_path, meta_path, ids, static_cast<int32_t>(tok->vocab_size()));
      std::fprintf(stderr, "saved %s\n", saved_tok_path.string().c_str());
    }
    ids.clear();
    ids.shrink_to_fit();

    bool stopped = false;
    bool saved_model = false;
    {
      // Release the training context before the inference load allocates another model.
      std::optional<llm::TextDataset> train_mem;
      std::optional<llm::TextDataset> valid_mem;
      std::optional<llm::TextDataset> file_data;
      llm::TextDataset* train_data = nullptr;
      llm::TextDataset* valid_data = nullptr;
      if (opt.early_stop > 0) {
        const int32_t vocab = static_cast<int32_t>(tok->vocab_size());
        train_mem.emplace(std::move(train_ids), vocab, tok->eos_id());
        valid_mem.emplace(std::move(valid_ids), vocab, tok->eos_id());
        train_data = &*train_mem;
        valid_data = &*valid_mem;
      } else if (resume_tokens) {
        file_data.emplace(std::move(*resume_tokens));
        resume_tokens.reset();
        train_data = &*file_data;
      } else {
        file_data.emplace(bin_path, meta_path, tok->eos_id());
        train_data = &*file_data;
      }
      const int64_t usable = train_data->usable_starts(opt.seq_len);
      const int64_t usable_tokens = train_data->usable_tokens(opt.seq_len);
      const size_t skipped = train_data->skipped_documents(opt.seq_len);
      if (skipped > 0) {
        std::fprintf(stderr, "warning: skipped %zu document(s) shorter than seq_len+1 (%d)\n",
                     skipped, opt.seq_len + 1);
      }
      if (usable < 1 || usable_tokens < 1) throw std::runtime_error("short corpus");

      const int spe = llm::steps_per_epoch(usable_tokens, opt.batch, opt.accum, opt.seq_len);
      int total_steps = opt.steps;
      if (opt.epochs) {
        const int64_t want = static_cast<int64_t>(*opt.epochs) * static_cast<int64_t>(spe);
        if (want > static_cast<int64_t>(std::numeric_limits<int>::max())) {
          throw std::runtime_error("epochs");
        }
        total_steps = static_cast<int>(want);
      }
      int eval_every = opt.eval_every;
      if (!opt.eval_every_set) {
        eval_every = (opt.early_stop > 0 && total_steps > 0) ? std::min(total_steps, 50) : 0;
      }
      if (opt.early_stop > 0 && total_steps > 0 &&
          (eval_every < 1 || eval_every > total_steps)) {
        throw std::runtime_error("eval_every");
      }
      if (opt.early_stop > 0) {
        std::fprintf(stderr, "holdout train=%zu valid=%zu files=%zu+%zu early_stop=%d eval_every=%d\n",
                     holdout_train_size, holdout_valid_size, holdout_train_files, holdout_valid_files,
                     opt.early_stop, eval_every);
      }
      report_pass(usable_tokens, opt.batch, opt.accum, opt.seq_len);
      if (opt.epochs) {
        std::fprintf(stderr, "epochs %d (%d steps, %d steps/epoch)\n", *opt.epochs, total_steps,
                     spe);
      }

      nn::Context ctx;
      llm::configure_context(ctx, opt.placement, /*for_training=*/true);
      std::optional<nn::Transformer> fresh;
      std::optional<nn::Transformer::Loaded> loaded;
      nn::Transformer* model = nullptr;
      std::optional<nn::AdamW> fresh_opt;
      nn::AdamW* optimizer = nullptr;
      uint64_t done = 0;
      if (opt.resume) {
        loaded.emplace(nn::Transformer::load(ctx, model_path, nn::LoadMode::Resume));
        model = &loaded->model;
        const nn::TransformerConfig& got = std::get<nn::TransformerConfig>(model->network().config());
        if (got.vocab_size != tok->vocab_size()) throw std::runtime_error("vocab_size");
        if (!same_config(got, config)) throw std::runtime_error("preset");
        if (!loaded->adamw) throw std::runtime_error("adamw");
        optimizer = &*loaded->adamw;
        done = optimizer->step_count();
      } else {
        fresh.emplace(ctx, config, static_cast<uint32_t>(opt.seed));
        model = &*fresh;
        fresh_opt.emplace(llm::adamw_groups(*model, 0.1f), opt.lr, 0.9f, 0.95f, 1e-8f);
        optimizer = &*fresh_opt;
      }
      if (llm::is_split(*model) || opt.placement.has_explicit_override()) {
        std::fprintf(stderr, "placement: %s\n", llm::placement_summary(*model).c_str());
      }

      // --steps / --epochs sets the total schedule length. A finished checkpoint is left as it is.
      // --lr-new starts a new schedule at step 1 and still trains.
      const bool restart_lr = opt.resume && opt.lr_new;
      const bool train_more = !opt.resume || restart_lr || done < static_cast<uint64_t>(total_steps);
      if (train_more) {
        if (spec_set(opt)) {
          std::fprintf(stderr,
                       "spec layers=%d d_model=%d heads=%d kv_heads=%d head_dim=%d d_ff=%d "
                       "max_seq=%d\n",
                       config.num_layers, config.d_model, config.num_heads, config.num_kv_heads,
                       config.head_dim, config.d_ff, config.max_seq_len);
        }
        if (!restart_lr && done > static_cast<uint64_t>(std::numeric_limits<int>::max()) - 1) {
          throw std::runtime_error("resume");
        }
        if (restart_lr) {
          std::fprintf(stderr, "lr-new step 1 (AdamW step %llu)\n",
                       static_cast<unsigned long long>(done));
        } else if (opt.resume) {
          std::fprintf(stderr, "resuming step %llu\n", static_cast<unsigned long long>(done));
        }
        llm::TrainConfig cfg;
        cfg.learning_rate = opt.lr;
        cfg.min_lr = opt.min_lr;
        cfg.lr_schedule = opt.lr_anneal ? llm::LrSchedule::ConstantAnneal : llm::LrSchedule::Cosine;
        cfg.steps_per_epoch = spe;
        cfg.weight_decay = 0.1f;
        cfg.batch_size = opt.batch;
        cfg.seq_len = opt.seq_len;
        cfg.max_steps = total_steps;
        cfg.start_step = restart_lr ? 1 : static_cast<int>(done) + 1;
        cfg.grad_accum_steps = opt.accum;
        cfg.warmup_steps = opt.warmup;
        cfg.log_every = opt.log_every;
        cfg.eval_every = 0;
        cfg.ckpt_every = total_steps >= 500 ? 500 : 0;
        cfg.checkpoint_path = model_path;
        cfg.min_loss = opt.min_loss;
        cfg.stop_flag = &g_stop;
        if (opt.early_stop > 0) {
          cfg.eval_every = eval_every;
          cfg.eval_batches = 20;
          cfg.early_stop_patience = opt.early_stop;
        }
        if (encoder) {
          cfg.masked_lm = true;
          cfg.mask_token = tok->pad_id();
        }

        StopGuard guard;
        const uint32_t run_seed =
            static_cast<uint32_t>(opt.seed) ^
            static_cast<uint32_t>((done & 0xFFFFFFFFull) * 2654435761ull);
        std::mt19937 rng(run_seed);
        llm::Trainer trainer(ctx, *model, *optimizer, cfg);
        const int last_step = trainer.fit(*train_data, valid_data, rng);
        const bool eval_ran =
            opt.early_stop > 0 && cfg.eval_every > 0 &&
            ((cfg.start_step - 1) / cfg.eval_every) < (last_step / cfg.eval_every);
        const bool already_saved =
            g_stop != 0 || last_step < total_steps || eval_ran ||
            (cfg.ckpt_every > 0 && last_step % cfg.ckpt_every == 0);
        // Skip the second write when fit already saved the final checkpoint.
        if (!already_saved) model->save(model_path, optimizer);
        stopped = g_stop != 0;
        saved_model = true;
      } else {
        std::fprintf(stderr, "resume step %llu reached steps %d\n",
                     static_cast<unsigned long long>(done), total_steps);
      }
    }
    if (saved_model) std::fprintf(stderr, "saved %s\n", model_path.string().c_str());
    if (stopped) return 0;

    if (encoder) {
      std::printf("encoder: masked lm, mask token %d\n", tok->pad_id());
      return 0;
    }

    nn::Context ctx;
    llm::configure_context(ctx, opt.placement, /*for_training=*/false);
    const std::unique_ptr<llm::Tokenizer> loaded_tok = llm::Tokenizer::load_directory(opt.out);
    nn::Transformer::Loaded loaded =
        nn::Transformer::load(ctx, model_path, nn::LoadMode::Inference);
    llm::Generator generator(ctx, loaded.model, *loaded_tok);
    llm::GenerateConfig gen;
    gen.max_new_tokens = opt.max_new_tokens;
    gen.temperature = opt.temperature;
    gen.top_k = opt.top_k;
    gen.top_p = opt.top_p;
    gen.eos_id = loaded_tok->eos_id();
    gen.stop_ids = loaded_tok->stop_ids();
    if (opt.chatml) gen.encode_options = llm::EncodeOptions{};
    std::mt19937 rng(static_cast<uint32_t>(opt.seed) + 1);
    std::string text = generator.generate(prompt, gen, rng);
    if (opt.chatml) text = llm::cut_chatml_reply(std::move(text));
    std::printf("prompt: %s\ncontinuation: %s\n", prompt.c_str(), text.c_str());
    return 0;
  } catch (const std::exception& error) {
    std::fprintf(stderr, "train_data: %s\n", error.what());
    return 1;
  }
}
