#pragma once

#include "llm/speech.hpp"

#include <filesystem>
#include <memory>
#include <random>
#include <string>
#include <string_view>
#include <vector>

namespace nn {
class Context;
}

namespace llm {
namespace qwen3_tts {

struct Config {
  // Preset speaker name (e.g. "ryan", "serena", "vivian"). Empty uses the
  // default speaker for custom_voice models ("ryan" when available, else first).
  std::string speaker;
  // Language name ("english", "chinese", "japanese", ..., or "auto").
  std::string language = "english";
  // Optional style/emotion instruction prepended as a user turn.
  std::string instruct;
  // Maximum number of 12.5 Hz audio frames to generate.
  int max_new_tokens = 2048;
  // Talker sampling parameters (0 temperature is greedy).
  float temperature = 0.9f;
  int top_k = 50;
  float top_p = 1.0f;
  float repetition_penalty = 1.05f;
  // CodePredictor (subtalker) sampling parameters.
  float subtalker_temperature = 0.9f;
  int subtalker_top_k = 50;
  float subtalker_top_p = 1.0f;
};

// True when dir/config.json parses and its model_type is qwen3_tts.
bool is_qwen3_tts_directory(const std::filesystem::path& dir);

class Model {
 public:
  // dir holds config.json, tokenizer.json, speech_tokenizer/config.json, and
  // model.bin (Q3T1 format written by hf import). The context must outlive the model.
  static std::unique_ptr<Model> load(nn::Context& ctx, const std::filesystem::path& dir);

  std::vector<std::string> speakers() const;
  std::vector<std::string> languages() const;
  int sample_rate() const;

  // Synthesize text into a mono float waveform (typically 24 kHz).
  speech::Wave synthesize(std::string_view text, const Config& cfg, std::mt19937& rng);

  ~Model();
  Model(const Model&) = delete;
  Model& operator=(const Model&) = delete;

 private:
  struct Impl;
  explicit Model(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> impl_;
};

}  // namespace qwen3_tts
}  // namespace llm
