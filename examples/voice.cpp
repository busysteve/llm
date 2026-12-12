#include "llm/data.hpp"
#include "llm/presets.hpp"
#include "llm/speech.hpp"
#include "llm/train.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include <fcntl.h>
#include <unistd.h>

#include <random>

namespace {

constexpr int kFrames = 8;
constexpr int kSeqLen = 12;
constexpr int kMaxSteps = 300;
constexpr float kLearningRate = 1e-2f;

class StdoutCapture {
 public:
  explicit StdoutCapture(const std::filesystem::path& path) {
    const int fd = ::open(path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fd < 0) throw std::runtime_error("stdout");
    std::fflush(stdout);
    saved_ = ::dup(fileno(stdout));
    if (saved_ < 0 || ::dup2(fd, fileno(stdout)) < 0) {
      if (saved_ >= 0) ::close(saved_);
      saved_ = -1;
      ::close(fd);
      throw std::runtime_error("stdout");
    }
    ::close(fd);
  }

  ~StdoutCapture() { restore(); }

  void restore() {
    if (saved_ < 0) return;
    std::fflush(stdout);
    ::dup2(saved_, fileno(stdout));
    ::close(saved_);
    saved_ = -1;
  }

 private:
  int saved_ = -1;
};

std::string read_text(const std::filesystem::path& path) {
  std::ifstream in(path);
  if (!in) throw std::runtime_error("fit log");
  std::ostringstream buffer;
  buffer << in.rdbuf();
  return buffer.str();
}

bool loss_at(const std::string& log, int step, float& loss) {
  std::istringstream in(log);
  std::string line;
  bool found = false;
  while (std::getline(in, line)) {
    const char* text = line.c_str();
    int year = 0;
    int month = 0;
    int day = 0;
    int hour = 0;
    int minute = 0;
    int second = 0;
    int millis = 0;
    int consumed = 0;
    if (std::sscanf(text, "%d-%d-%d %d:%d:%d.%d %n", &year, &month, &day, &hour, &minute, &second,
                    &millis, &consumed) == 7 &&
        consumed > 0) {
      text += consumed;
    }
    int epoch = 0;
    int got = 0;
    float value = 0.f;
    if ((std::sscanf(text, "epoch %d step %d loss %f", &epoch, &got, &value) == 3 ||
         std::sscanf(text, "step %d loss %f", &got, &value) == 2) &&
        got == step) {
      loss = value;
      found = true;
    }
  }
  return found;
}

llm::speech::Wave tone(float hz, float amplitude) {
  llm::speech::Wave wave;
  wave.sample_rate = llm::speech::kSampleRate;
  const int n = kFrames * llm::speech::kHop;
  wave.samples.resize(static_cast<size_t>(n));
  const float step = 2.f * 3.14159265358979323846f * hz / static_cast<float>(llm::speech::kSampleRate);
  for (int i = 0; i < n; ++i) {
    wave.samples[static_cast<size_t>(i)] = amplitude * std::sin(step * static_cast<float>(i));
  }
  return wave;
}

void append(std::vector<int32_t>& ids, const std::vector<int32_t>& more) {
  ids.insert(ids.end(), more.begin(), more.end());
}

}  // namespace

int main() {
  try {
    const llm::speech::Wave hi = tone(120.f, 0.25f);
    const llm::speech::Wave lo = tone(250.f, 0.6f);
    const std::vector<int32_t> hi_codes = llm::speech::encode_voice(hi);
    const std::vector<int32_t> lo_codes = llm::speech::encode_voice(lo);

    std::vector<int32_t> ids;
    append(ids, llm::speech::listen_document(hi, "hi"));
    append(ids, llm::speech::speak_document("hi", hi));
    append(ids, llm::speech::listen_document(lo, "lo"));
    append(ids, llm::speech::speak_document("lo", lo));
    llm::TextDataset data(ids, llm::speech::kVocab, llm::speech::kEos);

    nn::Context ctx;
    nn::Transformer model(ctx, llm::speech::tiny(), /*seed=*/1);
    nn::AdamW opt(llm::adamw_groups(model, 0.f), kLearningRate, 0.9f, 0.95f, 1e-8f);

    llm::TrainConfig cfg;
    cfg.learning_rate = kLearningRate;
    cfg.min_lr = kLearningRate;
    cfg.weight_decay = 0.f;
    cfg.batch_size = 4;
    cfg.seq_len = kSeqLen;
    cfg.max_steps = kMaxSteps;
    cfg.warmup_steps = 0;
    cfg.log_every = 1;
    cfg.eval_every = 0;
    cfg.ckpt_every = 0;
    cfg.min_loss = 0.02f;

    const std::filesystem::path dir = std::filesystem::temp_directory_path() / "llm-voice";
    std::filesystem::remove_all(dir);
    std::filesystem::create_directories(dir);
    const std::filesystem::path fit_log = dir / "fit.log";

    std::mt19937 rng(1);
    int steps = 0;
    {
      StdoutCapture capture(fit_log);
      llm::Trainer trainer(ctx, model, opt, cfg);
      steps = trainer.fit(data, nullptr, rng);
    }
    const std::string log = read_text(fit_log);
    std::fputs(log.c_str(), stdout);
    if (!log.empty() && log.back() != '\n') std::fputc('\n', stdout);

    float first = 0.f;
    float last = 0.f;
    if (!loss_at(log, 1, first) || !loss_at(log, steps, last)) {
      std::fprintf(stderr, "missing step loss\n");
      std::filesystem::remove_all(dir);
      return 1;
    }
    std::printf("first_loss %.6f\nlast_loss %.6f\n", first, last);

    llm::speech::SpeechConfig gen;
    gen.max_new_tokens = 8;
    gen.temperature = 0.f;
    const std::string heard_hi = llm::speech::transcribe(ctx, model, hi, gen, rng);
    const std::string heard_lo = llm::speech::transcribe(ctx, model, lo, gen, rng);
    const llm::speech::Wave said_hi = llm::speech::synthesize(ctx, model, "hi", gen, rng);
    const llm::speech::Wave said_lo = llm::speech::synthesize(ctx, model, "lo", gen, rng);
    llm::speech::write_wav(dir / "hi.wav", said_hi);
    llm::speech::write_wav(dir / "lo.wav", said_lo);
    const std::vector<int32_t> said_hi_codes = llm::speech::encode_voice(llm::speech::read_wav(dir / "hi.wav"));
    const std::vector<int32_t> said_lo_codes = llm::speech::encode_voice(llm::speech::read_wav(dir / "lo.wav"));
    const int hi_pitch = said_hi_codes.empty() ? 0 : llm::speech::code_pitch(said_hi_codes[0]);
    const int lo_pitch = said_lo_codes.empty() ? 0 : llm::speech::code_pitch(said_lo_codes[0]);
    std::printf("transcribe hi %s\ntranscribe lo %s\n", heard_hi.c_str(), heard_lo.c_str());
    std::printf("synthesize hi frames %zu pitch %.1f\n", said_hi_codes.size(),
                static_cast<double>(llm::speech::pitch_hz(hi_pitch)));
    std::printf("synthesize lo frames %zu pitch %.1f\n", said_lo_codes.size(),
                static_cast<double>(llm::speech::pitch_hz(lo_pitch)));
    std::fflush(stdout);
    std::filesystem::remove_all(dir);

    if (!std::isfinite(first) || !std::isfinite(last) || !(last < first) || heard_hi != "hi" ||
        heard_lo != "lo" || said_hi_codes != hi_codes || said_lo_codes != lo_codes) {
      std::fprintf(stderr, "voice did not learn the pairs\n");
      return 1;
    }
    return 0;
  } catch (const std::exception& error) {
    std::fprintf(stderr, "voice: %s\n", error.what());
    return 1;
  }
}
