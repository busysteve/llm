#pragma once

#include "nn/context.hpp"
#include "nn/transformer.hpp"

#include <cstdint>
#include <filesystem>
#include <random>
#include <string>
#include <string_view>
#include <vector>

namespace llm {
namespace speech {

// One causal vocabulary for both directions. A voice code is
// pitch * kEnergyBins + energy, and each code is kHop samples at
// kSampleRate (10 ms). Pitch 0 is unvoiced. Pitches 1..63 are log-spaced
// from kPitchMinHz to kPitchMaxHz. Text ids are kTextBase plus the raw byte.
// LISTEN, voice codes, TEXT asks for text. SPEAK, text bytes, VOICE asks for
// voice codes. A document of either shape ends with EOS.

constexpr int kSampleRate = 16000;
constexpr int kHop = 160;
constexpr int kWindow = 320;
constexpr int kPitchBins = 64;
constexpr int kEnergyBins = 16;
constexpr int kVoiceCodes = kPitchBins * kEnergyBins;
constexpr int kTextBase = kVoiceCodes;
constexpr int kTextCount = 256;
constexpr int kListen = kTextBase + kTextCount;
constexpr int kSpeak = kListen + 1;
constexpr int kText = kSpeak + 1;
constexpr int kVoice = kText + 1;
constexpr int kEos = kVoice + 1;
constexpr int kVocab = kEos + 1;

constexpr float kPitchMinHz = 60.f;
constexpr float kPitchMaxHz = 400.f;

struct Wave {
  int sample_rate = kSampleRate;
  std::vector<float> samples;
};

// PCM16. Stereo is averaged on read. wav_bytes is the mono file write_wav stores.
Wave read_wav(const std::filesystem::path& path);
Wave read_wav(const std::vector<unsigned char>& bytes);
std::vector<unsigned char> wav_bytes(const Wave& wave);
void write_wav(const std::filesystem::path& path, const Wave& wave);

// encode_voice resamples to kSampleRate and drops a tail shorter than kHop.
std::vector<int32_t> encode_voice(const Wave& wave);
Wave decode_voice(const std::vector<int32_t>& codes);

int code_pitch(int32_t code);
int code_energy(int32_t code);
int32_t make_code(int pitch, int energy);
float pitch_hz(int pitch);

std::vector<int32_t> listen_prompt(const Wave& wave);
std::vector<int32_t> speak_prompt(std::string_view text);
std::vector<int32_t> listen_document(const Wave& wave, std::string_view text);
std::vector<int32_t> speak_document(std::string_view text, const Wave& wave);

struct SpeechConfig {
  int max_new_tokens = 64;
  float temperature = 0.f;
  int top_k = 0;
  float top_p = 1.f;
  float repetition_penalty = 1.f;
};

// Both calls put the model in eval mode, prefill the prompt, and sample with
// sample_token. Logits outside the answer span are masked. EOS stops the loop
// and is not returned. The model vocabulary must be at least kVocab.
std::string transcribe(nn::Context& ctx, nn::Transformer& model, const Wave& wave, SpeechConfig cfg,
                       std::mt19937& rng);
Wave synthesize(nn::Context& ctx, nn::Transformer& model, std::string_view text, SpeechConfig cfg,
                std::mt19937& rng);

// Two blocks, width 64, context 1024. Vocab is kVocab.
nn::TransformerConfig tiny();

}  // namespace speech
}  // namespace llm
