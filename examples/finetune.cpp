#include "llm/chatml.hpp"
#include "llm/data.hpp"
#include "llm/generate.hpp"
#include "llm/hf_tokenizer.hpp"
#include "llm/placement.hpp"
#include "llm/presets.hpp"
#include "llm/tokenizer.hpp"
#include "llm/train.hpp"

#include "nn/transformer.hpp"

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
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

namespace {

struct Options {
  std::filesystem::path from;
  std::filesystem::path files;
  std::filesystem::path out;
  std::filesystem::path tokenizer_dir;
  bool qwen_tokenizer = false;
  int seq_len = 256;
  int batch = 4;
  int steps = 200;
  int accum = 1;
  int warmup = 0;
  int log_every = 10;
  float lr = 1e-4f;
  float wd = 0.1f;
  bool resume = false;
  int max_new_tokens = 80;
  float temperature = 0.8f;
  int top_k = 40;
  float top_p = 0.9f;
  int seed = 1;
  std::string prompt;
  bool chatml = false;
  llm::PlacementConfig placement;
};

volatile std::sig_atomic_t g_stop = 0;

void on_stop(int sig) {
  if (g_stop != 0) {
    std::signal(sig, SIG_DFL);
    std::raise(sig);
    return;
  }
  g_stop = 1;
}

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
      "usage: finetune --from DIR --files LIST --out DIR [options]\n"
      "\n"
      "--from contains model.bin and, by default, tokenizer.bpe or tokenizer.json.\n"
      "LIST is one text path per line. Blank lines and lines starting with # are\n"
      "ignored. A relative path is resolved from the directory that contains LIST.\n"
      "--chatml splits each file on a blank line. Each ChatML document is encoded\n"
      "with its own eos token.\n"
      "\n"
      "Encodes LIST with that tokenizer, keeps training the checkpoint, and writes\n"
      "a new directory. The vocab and the model shape stay as they are in the\n"
      "checkpoint. The learning-rate schedule starts at step 1 of this run.\n"
      "\n"
      "  --from DIR                 required, read-only\n"
      "  --files LIST               required\n"
      "  --out DIR                  required, must differ from --from\n"
      "  --tokenizer qwen2.5|qwen4  use the Qwen2.5 or Qwen4 tokenizer from --from\n"
      "  --tokenizer-dir DIR        load matching Qwen tokenizer files from DIR instead\n"
      "  --seq-len N                default 256, at most the checkpoint max\n"
      "  --batch N                  default 4\n"
      "  --steps N                  default 200\n"
      "  --accum N                  default 1\n"
      "  --warmup N                 default 0\n"
      "  --log-every N              default 10\n"
      "  --lr FLOAT                 default 1e-4\n"
      "  --wd FLOAT                 default 0.1, fresh AdamW only\n"
      "  --resume                   keep AdamW moments from the checkpoint\n"
      "  --prompt TEXT              default: opening of the first new file.\n"
      "                             With --chatml, the first user turn plus\n"
      "                             the assistant head.\n"
      "  --chatml                   each file is ChatML. A blank line separates\n"
      "                             documents. Each document gets its own eos.\n"
      "  --max-new-tokens N         default 80\n"
      "  --temperature FLOAT        default 0.8 (0 is greedy)\n"
      "  --top-k N                  default 40 (0 disables)\n"
      "  --top-p FLOAT              default 0.9\n"
      "  --seed N                   default 1\n"
      "  --cuda-layers auto|N       GPU-first layer count on cuda_cpu (default auto)\n"
      "  --gpu-memory-mb N          cap GPU memory budget in MiB on cuda_cpu\n"
      "  --activation-dtype DTYPE   f32|bf16|fp8-e4m3|fp8-e5m2\n"
      "\n"
      "Each new file is encoded with an eos token appended. With --chatml, each\n"
      "document is that string. Without --resume the\n"
      "run builds a new AdamW. With --resume the checkpoint moments and optimizer\n"
      "step are kept, and --wd is ignored. The cosine floor is one tenth of --lr.\n",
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
    else if (flag == "--from") opt.from = need(i, argc, argv);
    else if (flag == "--files") opt.files = need(i, argc, argv);
    else if (flag == "--out") opt.out = need(i, argc, argv);
    else if (flag == "--tokenizer") {
      const std::string kind = need(i, argc, argv);
      if (kind != "qwen2.5" && kind != "qwen4") throw std::runtime_error("--tokenizer");
      opt.qwen_tokenizer = true;
    } else if (flag == "--tokenizer-dir") opt.tokenizer_dir = need(i, argc, argv);
    else if (flag == "--seq-len") opt.seq_len = need_int(i, argc, argv);
    else if (flag == "--batch") opt.batch = need_int(i, argc, argv);
    else if (flag == "--steps") opt.steps = need_int(i, argc, argv);
    else if (flag == "--accum") opt.accum = need_int(i, argc, argv);
    else if (flag == "--warmup") opt.warmup = need_int(i, argc, argv);
    else if (flag == "--log-every") opt.log_every = need_int(i, argc, argv);
    else if (flag == "--lr") opt.lr = need_float(i, argc, argv);
    else if (flag == "--wd") opt.wd = need_float(i, argc, argv);
    else if (flag == "--resume") opt.resume = true;
    else if (flag == "--prompt") opt.prompt = need(i, argc, argv);
    else if (flag == "--max-new-tokens") opt.max_new_tokens = need_int(i, argc, argv);
    else if (flag == "--temperature") opt.temperature = need_float(i, argc, argv);
    else if (flag == "--top-k") opt.top_k = need_int(i, argc, argv);
    else if (flag == "--top-p") opt.top_p = need_float(i, argc, argv);
    else if (flag == "--seed") opt.seed = need_int(i, argc, argv);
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
  if (opt.from.empty()) {
    usage();
    throw std::runtime_error("from");
  }
  if (opt.files.empty()) {
    usage();
    throw std::runtime_error("files");
  }
  if (opt.out.empty()) {
    usage();
    throw std::runtime_error("out");
  }
  if (!opt.tokenizer_dir.empty() && !opt.qwen_tokenizer) {
    throw std::runtime_error("--tokenizer-dir requires --tokenizer qwen2.5 or qwen4");
  }
  if (opt.seq_len < 1) throw std::runtime_error("seq_len");
  if (opt.batch < 1) throw std::runtime_error("batch");
  if (opt.steps < 1) throw std::runtime_error("steps");
  if (opt.accum < 1) throw std::runtime_error("accum");
  if (opt.warmup < 0) throw std::runtime_error("warmup");
  if (opt.log_every < 0) throw std::runtime_error("log_every");
  if (opt.lr < 0.f) throw std::runtime_error("lr");
  if (opt.wd < 0.f) throw std::runtime_error("wd");
  if (opt.max_new_tokens < 1) throw std::runtime_error("max_new_tokens");
  if (opt.temperature < 0.f) throw std::runtime_error("temperature");
  if (opt.top_k < 0) throw std::runtime_error("top_k");
  if (!(opt.top_p > 0.f && opt.top_p <= 1.f)) throw std::runtime_error("top_p");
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

}  // namespace

int main(int argc, char** argv) {
  try {
    const Options opt = parse(argc, argv);
    const std::filesystem::path from_model = opt.from / "model.bin";
    if (!std::filesystem::is_regular_file(from_model)) {
      throw std::runtime_error("from");
    }
    if (std::filesystem::weakly_canonical(std::filesystem::absolute(opt.from)) ==
        std::filesystem::weakly_canonical(std::filesystem::absolute(opt.out))) {
      throw std::runtime_error("out");
    }
    std::filesystem::create_directories(opt.out);

    const std::vector<std::filesystem::path> paths = read_list(opt.files);
    const std::filesystem::path tokenizer_source = opt.tokenizer_dir.empty() ? opt.from : opt.tokenizer_dir;
    const std::unique_ptr<llm::Tokenizer> tok = opt.qwen_tokenizer
        ? llm::HfTokenizer::load(tokenizer_source)
        : llm::Tokenizer::load_directory(tokenizer_source);
    std::vector<std::string> books;
    books.reserve(paths.size());
    std::string first_user;
    int64_t bytes = 0;
    for (const std::filesystem::path& path : paths) {
      const std::string text = read_book(path);
      bytes += static_cast<int64_t>(text.size());
      if (opt.chatml) {
        llm::ChatMLCorpus corpus = llm::parse_chatml(text);
        if (first_user.empty()) first_user = corpus.first_user;
        std::fprintf(stderr, "read %s (%zu bytes, %zu documents)\n", path.string().c_str(),
                     text.size(), corpus.documents.size());
        for (llm::ChatMLDocument& doc : corpus.documents) books.push_back(std::move(doc.text));
      } else {
        std::fprintf(stderr, "read %s (%zu bytes)\n", path.string().c_str(), text.size());
        books.push_back(text);
      }
    }
    const std::string prompt =
        opt.prompt.empty() ? (opt.chatml ? llm::chatml_prompt(first_user) : opening_of(books.front()))
                           : opt.prompt;

    if (tok->eos_id() < 0) throw std::runtime_error("eos_id");
    llm::EncodeOptions encode_opt;
    encode_opt.add_bos = tok->add_bos_default();
    encode_opt.add_eos = true;
    std::vector<int32_t> ids;
    for (const std::string& book : books) {
      const std::vector<int32_t> part = tok->encode(book, encode_opt);
      ids.insert(ids.end(), part.begin(), part.end());
    }
    books.clear();
    books.shrink_to_fit();
    std::fprintf(stderr, "encoded %zu tokens from %lld bytes, vocab=%d\n", ids.size(),
                 static_cast<long long>(bytes), tok->vocab_size());
    if (static_cast<int64_t>(ids.size()) < static_cast<int64_t>(opt.seq_len) + 1) {
      throw std::runtime_error("short corpus");
    }

    const std::filesystem::path model_path = opt.out / "model.bin";
    const std::filesystem::path bin_path = opt.out / "tokens.bin";
    const std::filesystem::path meta_path = opt.out / "tokens.meta";

    bool encoder = false;
    bool stopped = false;
    {
      nn::Context ctx;
      llm::configure_context(ctx, opt.placement, /*for_training=*/true);
      nn::Transformer::Loaded loaded = nn::Transformer::load(
          ctx, from_model, opt.resume ? nn::LoadMode::Resume : nn::LoadMode::Inference);
      if (llm::is_split(loaded.model) || opt.placement.has_explicit_override()) {
        std::fprintf(stderr, "placement: %s\n", llm::placement_summary(loaded.model).c_str());
      }
      const nn::TransformerConfig& config =
          std::get<nn::TransformerConfig>(loaded.model.network().config());
      tok->unavailable_ids(config.vocab_size);
      if (opt.seq_len > config.max_seq_len) throw std::runtime_error("seq_len");
      encoder = !config.causal;
      std::fprintf(stderr, "loaded vocab=%d max_seq_len=%d layers=%d d_model=%d\n",
                   config.vocab_size, config.max_seq_len, config.num_layers, config.d_model);

      std::optional<nn::AdamW> fresh;
      nn::AdamW* optimizer = nullptr;
      if (opt.resume) {
        if (!loaded.adamw) throw std::runtime_error("adamw");
        std::fprintf(stderr, "resuming AdamW step %llu\n",
                     static_cast<unsigned long long>(loaded.adamw->step_count()));
        optimizer = &*loaded.adamw;
      } else {
        fresh.emplace(llm::adamw_groups(loaded.model, opt.wd), opt.lr, 0.9f, 0.95f, 1e-8f);
        optimizer = &*fresh;
        std::fprintf(stderr, "fresh AdamW\n");
      }

      if (opt.qwen_tokenizer) llm::HfTokenizer::copy_directory(tokenizer_source, opt.out);
      else llm::Tokenizer::copy_directory(tokenizer_source, opt.out);
      llm::write_token_file(bin_path, meta_path, ids, config.vocab_size);
      ids.clear();
      ids.shrink_to_fit();
      llm::TextDataset data(bin_path, meta_path, tok->eos_id());
      const int64_t usable = data.usable_starts(opt.seq_len);
      const size_t skipped = data.skipped_documents(opt.seq_len);
      if (skipped > 0) {
        std::fprintf(stderr, "warning: skipped %zu document(s) shorter than seq_len+1 (%d)\n",
                     skipped, opt.seq_len + 1);
      }
      if (usable < 1) throw std::runtime_error("short corpus");

      llm::TrainConfig cfg;
      cfg.learning_rate = opt.lr;
      cfg.min_lr = opt.lr * 0.1f;
      cfg.weight_decay = opt.wd;
      cfg.batch_size = opt.batch;
      cfg.seq_len = opt.seq_len;
      cfg.max_steps = opt.steps;
      cfg.grad_accum_steps = opt.accum;
      cfg.warmup_steps = opt.warmup;
      cfg.log_every = opt.log_every;
      cfg.eval_every = 0;
      cfg.ckpt_every = opt.steps >= 100 ? 100 : 0;
      cfg.checkpoint_path = model_path;
      cfg.stop_flag = &g_stop;
      if (encoder) {
        cfg.masked_lm = true;
        cfg.mask_token = tok->pad_id();
      }

      StopGuard guard;
      std::mt19937 rng(static_cast<uint32_t>(opt.seed));
      llm::Trainer trainer(ctx, loaded.model, *optimizer, cfg);
      const int last_step = trainer.fit(data, nullptr, rng);
      const bool already_saved =
          g_stop != 0 || (cfg.ckpt_every > 0 && last_step % cfg.ckpt_every == 0);
      if (!already_saved) loaded.model.save(model_path, optimizer);
      stopped = g_stop != 0;
    }
    std::fprintf(stderr, "saved %s\n", model_path.string().c_str());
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
    std::fprintf(stderr, "finetune: %s\n", error.what());
    return 1;
  }
}
