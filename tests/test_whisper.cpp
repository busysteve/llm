#include "llm/whisper.hpp"

#include "nn/context.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

#define CHECK(cond)                                                                  \
  do {                                                                               \
    if (!(cond)) {                                                                   \
      std::fprintf(stderr, "CHECK failed: %s:%d: %s\n", __FILE__, __LINE__, #cond); \
      std::exit(1);                                                                  \
    }                                                                                \
  } while (0)

template <typename F>
void check_runtime(F&& call, const char* message) {
  try {
    call();
  } catch (const std::runtime_error& error) {
    CHECK(std::strcmp(error.what(), message) == 0);
    return;
  }
  CHECK(false);
}

void write_text(const std::filesystem::path& path, const std::string& text) {
  std::ofstream out(path);
  CHECK(static_cast<bool>(out));
  out << text;
}

void test_mel() {
  const llm::whisper::Mel silence = llm::whisper::log_mel(std::vector<float>(640, 0.f), 80);
  CHECK(silence.frames == 4);
  CHECK(silence.n_mels == 80);
  CHECK(silence.value.size() == 80u * 4u);
  for (float value : silence.value) CHECK(std::fabs(value + 1.5f) < 1e-4f);

  std::vector<float> tone(640);
  for (int i = 0; i < 640; ++i) {
    tone[static_cast<size_t>(i)] = 0.5f * std::sin(2.f * 3.14159265f * 400.f * static_cast<float>(i) / 16000.f);
  }
  const llm::whisper::Mel voiced = llm::whisper::log_mel(tone, 80);
  float peak = -1e9f;
  for (float value : voiced.value) peak = std::max(peak, value);
  CHECK(peak > -1.f);

  CHECK(llm::whisper::conv_frames(1) == 1);
  CHECK(llm::whisper::conv_frames(4) == 2);
  CHECK(llm::whisper::conv_frames(3000) == 1500);
  bool saw_mel = false;
  try {
    llm::whisper::log_mel(std::vector<float>(10, 0.f), 80);
  } catch (const std::invalid_argument& error) {
    saw_mel = std::strcmp(error.what(), "mel") == 0;
  }
  CHECK(saw_mel);
  saw_mel = false;
  try {
    llm::whisper::conv_frames(0);
  } catch (const std::invalid_argument& error) {
    saw_mel = std::strcmp(error.what(), "mel") == 0;
  }
  CHECK(saw_mel);
}

void test_reject(nn::Context& ctx) {
  const std::filesystem::path dir = std::filesystem::temp_directory_path() / "llm-whisper-reject";
  std::filesystem::remove_all(dir);
  std::filesystem::create_directories(dir);
  CHECK(!llm::whisper::is_whisper_directory(dir));
  write_text(dir / "config.json", "{\"model_type\":\"llama\"}\n");
  CHECK(!llm::whisper::is_whisper_directory(dir));
  check_runtime([&] { llm::whisper::Model::load(ctx, dir); }, "architecture");
  write_text(dir / "config.json",
             "{\n"
             "  \"model_type\": \"whisper\",\n"
             "  \"activation_function\": \"gelu\",\n"
             "  \"d_model\": 4,\n"
             "  \"encoder_layers\": 1,\n"
             "  \"decoder_layers\": 1,\n"
             "  \"encoder_attention_heads\": 2,\n"
             "  \"decoder_attention_heads\": 2,\n"
             "  \"encoder_ffn_dim\": 8,\n"
             "  \"decoder_ffn_dim\": 8,\n"
             "  \"num_mel_bins\": 4,\n"
             "  \"max_source_positions\": 2,\n"
             "  \"max_target_positions\": 8,\n"
             "  \"vocab_size\": 8\n"
             "}\n");
  CHECK(llm::whisper::is_whisper_directory(dir));
  check_runtime([&] { llm::whisper::Model::load(ctx, dir); }, "tokenizer");
  std::filesystem::remove_all(dir);
}

}  // namespace

void run_whisper_tests() {
  test_mel();
  nn::Context ctx;
  llm::whisper::self_test(ctx);
  test_reject(ctx);
}
