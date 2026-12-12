#pragma once

#include "llm/speech.hpp"

#include <cstddef>
#include <cstdint>
#include <deque>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace nn {
class Context;
}

namespace llm {
namespace whisper {

// OpenAI Whisper front-end. 16 kHz, 400-point FFT, hop 160, Slaney mel,
// then log10 clamped to 8 decades and scaled by (x + 4) / 4.
constexpr int kSampleRate = 16000;
constexpr int kNfft = 400;
constexpr int kHop = 160;

struct Config {
  // "en", another token code, or "auto". "auto" picks a language id between
  // <|startoftranscript|> and <|translate|>.
  std::string language = "en";
  // "transcribe" or "translate".
  std::string task = "transcribe";
  // 0 uses the remaining decoder positions. A positive cap is also limited
  // by that table. <|endoftext|> stops the loop and is not decoded.
  int max_new_tokens = 0;
};

struct Mel {
  int n_mels = 0;
  int frames = 0;
  // Channel-major, n_mels * frames. One column is one hop.
  std::vector<float> value;
};

// samples are already kSampleRate. frames is floor(samples / kHop), which is
// the centered STFT after the last frame is dropped. An empty buffer, a
// buffer shorter than one hop, or n_mels outside 1..512 throws.
Mel log_mel(const std::vector<float>& samples, int n_mels);

// Length after conv1 (kernel 3, stride 1, pad 1) and conv2 (kernel 3, stride 2, pad 1).
int conv_frames(int mel_frames);

// True when dir/config.json parses and its model_type is whisper.
bool is_whisper_directory(const std::filesystem::path& dir);

class Model {
 public:
  // dir holds config.json, tokenizer.json, and either model.bin (from hf import),
  // model.safetensors, or model.safetensors.index.json. F32, F16, and BF16 widen
  // to float32. The context must outlive the model.
  static std::unique_ptr<Model> load(nn::Context& ctx, const std::filesystem::path& dir);

  // Greedy. Audio is resampled to 16 kHz and split into windows of
  // kHop * 2 * max_source_positions samples. Each window is zero-padded.
  // A leading space on the joined text is removed.
  std::string transcribe(const speech::Wave& wave, Config cfg = {});

  ~Model();
  Model(const Model&) = delete;
  Model& operator=(const Model&) = delete;

 private:
  struct Impl;
  explicit Model(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> impl_;
};

// Pause-based utterance segmenter for streamed mono audio.
struct StreamConfig {
  int sample_rate = kSampleRate;
  // Frame RMS energy threshold in (0, 1] separating speech from silence.
  float silence_threshold = 0.015f;
  // Consecutive silence duration (ms) that closes an utterance.
  int pause_ms = 800;
  // Minimum voiced duration (ms) required to emit an utterance.
  int min_speech_ms = 250;
  // Audio kept before speech onset (ms) so leading consonants are not clipped.
  int pre_roll_ms = 200;
  // Maximum buffered utterance length (ms) before forcing a flush.
  int max_utterance_ms = 30000;
};

class PauseDetector {
 public:
  explicit PauseDetector(StreamConfig cfg = {});

  // Feed mono samples in [-1, 1]. Returns zero or more completed utterances.
  std::vector<speech::Wave> push(const float* samples, size_t count);

  // Flush any remaining spoken audio at end-of-stream.
  std::optional<speech::Wave> flush();

 private:
  void process_frame(const float* frame, std::vector<speech::Wave>& out);
  void emit_if_voiced(std::vector<speech::Wave>& out, int trim_silence_frames);
  void reset_utterance();

  StreamConfig cfg_;
  int frame_samples_ = 0;
  int pause_frames_ = 0;
  int min_speech_frames_ = 0;
  int pre_roll_frames_ = 0;
  size_t max_utterance_samples_ = 0;
  bool speaking_ = false;
  int voiced_frames_ = 0;
  int silence_frames_ = 0;
  std::vector<float> pending_;
  std::deque<std::vector<float>> pre_roll_;
  std::vector<float> utterance_;
};

// Sets the context activation dtype to float32, writes a one-layer snapshot
// under a temp directory, and checks that silence transcribes as "hi".
void self_test(nn::Context& ctx);

}  // namespace whisper
}  // namespace llm
