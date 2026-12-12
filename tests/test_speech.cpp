#include "llm/data.hpp"
#include "llm/presets.hpp"
#include "llm/speech.hpp"
#include "llm/train.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <random>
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
void check_invalid(F&& call, const char* message) {
  try {
    call();
  } catch (const std::invalid_argument& error) {
    CHECK(std::strcmp(error.what(), message) == 0);
    return;
  }
  CHECK(false);
}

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

llm::speech::Wave tone(float hz, float amplitude, int frames) {
  llm::speech::Wave wave;
  wave.sample_rate = llm::speech::kSampleRate;
  const int n = frames * llm::speech::kHop;
  wave.samples.resize(static_cast<size_t>(n));
  const float step = 2.f * 3.14159265358979323846f * hz / static_cast<float>(llm::speech::kSampleRate);
  for (int i = 0; i < n; ++i) wave.samples[static_cast<size_t>(i)] = amplitude * std::sin(step * static_cast<float>(i));
  return wave;
}

void check_round_trip(int pitch, int energy, int frames) {
  std::vector<int32_t> codes(static_cast<size_t>(frames), llm::speech::make_code(pitch, energy));
  const llm::speech::Wave wave = llm::speech::decode_voice(codes);
  CHECK(llm::speech::decode_voice(codes).samples == wave.samples);
  CHECK(wave.sample_rate == llm::speech::kSampleRate);
  CHECK(wave.samples.size() == static_cast<size_t>(frames) * static_cast<size_t>(llm::speech::kHop));
  const std::vector<int32_t> again = llm::speech::encode_voice(wave);
  if (again != codes) {
    std::fprintf(stderr, "round trip pitch %d energy %d frames %d\n", pitch, energy, frames);
    const size_t n = std::max(codes.size(), again.size());
    for (size_t i = 0; i < n; ++i) {
      const int want = i < codes.size() ? codes[i] : -1;
      const int got = i < again.size() ? again[i] : -1;
      std::fprintf(stderr, "  %zu %d -> %d\n", i, want, got);
    }
    CHECK(false);
  }
}

void check_codec() {
  CHECK(llm::speech::kVocab == 1285);
  CHECK(llm::speech::kListen == 1280);
  CHECK(llm::speech::kEos == 1284);
  CHECK(llm::speech::make_code(0, 0) == 0);
  CHECK(llm::speech::make_code(63, 15) == 1023);
  CHECK(llm::speech::code_pitch(llm::speech::make_code(40, 7)) == 40);
  CHECK(llm::speech::code_energy(llm::speech::make_code(40, 7)) == 7);
  CHECK(std::fabs(llm::speech::pitch_hz(0)) < 1e-6f);
  CHECK(std::fabs(llm::speech::pitch_hz(1) - 60.f) < 1e-3f);
  CHECK(std::fabs(llm::speech::pitch_hz(63) - 400.f) < 1e-2f);
  check_invalid([] { llm::speech::make_code(-1, 0); }, "pitch");
  check_invalid([] { llm::speech::make_code(64, 0); }, "pitch");
  check_invalid([] { llm::speech::make_code(1, 16); }, "energy");
  check_invalid([] { llm::speech::code_pitch(1024); }, "code");
  check_invalid([] { llm::speech::decode_voice({-1}); }, "code");
  check_invalid([] { llm::speech::pitch_hz(-1); }, "pitch");

  llm::speech::Wave silence;
  silence.sample_rate = llm::speech::kSampleRate;
  silence.samples.assign(static_cast<size_t>(8 * llm::speech::kHop), 0.f);
  const std::vector<int32_t> quiet = llm::speech::encode_voice(silence);
  CHECK(quiet.size() == 8);
  for (int32_t code : quiet) CHECK(code == 0);
  const llm::speech::Wave decoded = llm::speech::decode_voice(quiet);
  CHECK(decoded.samples.size() == silence.samples.size());
  for (float sample : decoded.samples) CHECK(sample == 0.f);

  const llm::speech::Wave partial = tone(200.f, 0.4f, 1);
  llm::speech::Wave trimmed = partial;
  trimmed.samples.pop_back();
  CHECK(llm::speech::encode_voice(trimmed).empty());

  for (int pitch : {1, 8, 20, 40, 63}) {
    for (int energy : {1, 8, 15}) check_round_trip(pitch, energy, 12);
  }

  const llm::speech::Wave sine = tone(200.f, 0.4f, 32);
  const std::vector<int32_t> codes = llm::speech::encode_voice(sine);
  CHECK(codes.size() == 32);
  const int pitch = llm::speech::code_pitch(codes[8]);
  const int energy = llm::speech::code_energy(codes[8]);
  CHECK(pitch > 0);
  CHECK(energy > 0);
  CHECK(std::fabs(llm::speech::pitch_hz(pitch) - 200.f) < 12.f);
  for (int32_t code : codes) {
    CHECK(llm::speech::code_pitch(code) == pitch);
    CHECK(llm::speech::code_energy(code) == energy);
  }

  llm::speech::Wave nan = silence;
  nan.samples[0] = std::numeric_limits<float>::quiet_NaN();
  check_invalid([&] { llm::speech::encode_voice(nan); }, "wave");
  llm::speech::Wave bad_rate = silence;
  bad_rate.sample_rate = 0;
  check_invalid([&] { llm::speech::encode_voice(bad_rate); }, "sample_rate");
}

void write_bytes(const std::filesystem::path& path, const std::vector<unsigned char>& bytes) {
  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  CHECK(static_cast<bool>(out));
  out.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
  CHECK(static_cast<bool>(out));
}

void push_u16(std::vector<unsigned char>& out, uint16_t value) {
  out.push_back(static_cast<unsigned char>(value & 0xff));
  out.push_back(static_cast<unsigned char>((value >> 8) & 0xff));
}

void push_u32(std::vector<unsigned char>& out, uint32_t value) {
  out.push_back(static_cast<unsigned char>(value & 0xff));
  out.push_back(static_cast<unsigned char>((value >> 8) & 0xff));
  out.push_back(static_cast<unsigned char>((value >> 16) & 0xff));
  out.push_back(static_cast<unsigned char>((value >> 24) & 0xff));
}

void check_wav(const std::filesystem::path& dir) {
  const llm::speech::Wave sine = tone(200.f, 0.4f, 8);
  const std::filesystem::path path = dir / "tone.wav";
  llm::speech::write_wav(path, sine);
  const llm::speech::Wave loaded = llm::speech::read_wav(path);
  CHECK(loaded.sample_rate == llm::speech::kSampleRate);
  CHECK(loaded.samples.size() == sine.samples.size());
  float max_err = 0.f;
  for (size_t i = 0; i < sine.samples.size(); ++i) {
    max_err = std::max(max_err, std::fabs(loaded.samples[i] - sine.samples[i]));
  }
  CHECK(max_err < 1e-4f);
  const std::vector<int32_t> from_memory = llm::speech::encode_voice(sine);
  const std::vector<int32_t> from_file = llm::speech::encode_voice(loaded);
  CHECK(from_memory == from_file);

  std::vector<unsigned char> stereo;
  stereo.insert(stereo.end(), {'R', 'I', 'F', 'F'});
  push_u32(stereo, 36 + 8);
  stereo.insert(stereo.end(), {'W', 'A', 'V', 'E', 'f', 'm', 't', ' '});
  push_u32(stereo, 16);
  push_u16(stereo, 1);
  push_u16(stereo, 2);
  push_u32(stereo, 8000);
  push_u32(stereo, 8000 * 4);
  push_u16(stereo, 4);
  push_u16(stereo, 16);
  stereo.insert(stereo.end(), {'d', 'a', 't', 'a'});
  push_u32(stereo, 8);
  push_u16(stereo, 16384);
  push_u16(stereo, static_cast<uint16_t>(static_cast<int16_t>(-16384)));
  push_u16(stereo, 0);
  push_u16(stereo, 0);
  write_bytes(dir / "stereo.wav", stereo);
  const llm::speech::Wave averaged = llm::speech::read_wav(dir / "stereo.wav");
  CHECK(averaged.sample_rate == 8000);
  CHECK(averaged.samples.size() == 2);
  CHECK(std::fabs(averaged.samples[0]) < 1e-5f);
  CHECK(std::fabs(averaged.samples[1]) < 1e-5f);

  llm::speech::Wave slow = tone(200.f, 0.4f, 20);
  slow.sample_rate = 8000;
  slow.samples.resize(8000);
  for (int i = 0; i < 8000; ++i) {
    const float step = 2.f * 3.14159265358979323846f * 200.f / 8000.f;
    slow.samples[static_cast<size_t>(i)] = 0.4f * std::sin(step * static_cast<float>(i));
  }
  const std::vector<int32_t> resampled = llm::speech::encode_voice(slow);
  CHECK(resampled.size() == 100);
  const int native = llm::speech::code_pitch(from_memory[4]);
  CHECK(llm::speech::code_pitch(resampled[20]) == native);

  write_bytes(dir / "bad.wav", {'n', 'o', 'p', 'e'});
  check_invalid([&] { llm::speech::read_wav(dir / "bad.wav"); }, "wav");
  check_runtime([&] { llm::speech::read_wav(dir / "missing.wav"); }, "wav");
  check_invalid([&] { llm::speech::write_wav(dir / "zero.wav", llm::speech::Wave{0, {0.f}}); }, "sample_rate");
}

void check_prompts() {
  llm::speech::Wave silence;
  silence.sample_rate = llm::speech::kSampleRate;
  silence.samples.assign(static_cast<size_t>(llm::speech::kHop), 0.f);
  const std::vector<int32_t> listen = llm::speech::listen_prompt(silence);
  CHECK((listen == std::vector<int32_t>{llm::speech::kListen, 0, llm::speech::kText}));
  const std::vector<int32_t> speak = llm::speech::speak_prompt(std::string("A\0B", 3));
  CHECK(speak.size() == 5);
  CHECK(speak[0] == llm::speech::kSpeak);
  CHECK(speak[1] == llm::speech::kTextBase + 'A');
  CHECK(speak[2] == llm::speech::kTextBase);
  CHECK(speak[3] == llm::speech::kTextBase + 'B');
  CHECK(speak[4] == llm::speech::kVoice);
  const std::vector<int32_t> document = llm::speech::listen_document(silence, "A");
  CHECK((document == std::vector<int32_t>{llm::speech::kListen, 0, llm::speech::kText,
                                         llm::speech::kTextBase + 'A', llm::speech::kEos}));
  const std::vector<int32_t> spoken = llm::speech::speak_document("A", silence);
  CHECK((spoken == std::vector<int32_t>{llm::speech::kSpeak, llm::speech::kTextBase + 'A', llm::speech::kVoice, 0,
                                       llm::speech::kEos}));
  CHECK(llm::speech::listen_prompt(llm::speech::Wave{llm::speech::kSampleRate, {}}).size() == 2);
  CHECK(llm::speech::speak_prompt("").size() == 2);
}

std::vector<int32_t> pair_ids(const std::string& text, const llm::speech::Wave& wave) {
  std::vector<int32_t> ids = llm::speech::listen_document(wave, text);
  const std::vector<int32_t> speak = llm::speech::speak_document(text, wave);
  ids.insert(ids.end(), speak.begin(), speak.end());
  return ids;
}

void check_model(nn::Context& ctx) {
  const nn::TransformerConfig preset = llm::speech::tiny();
  CHECK(preset.vocab_size == llm::speech::kVocab);
  CHECK(preset.causal);
  CHECK(preset.max_seq_len == 1024);
  CHECK(preset.num_layers == 2);
  CHECK(preset.d_model == 64);

  nn::Transformer model(ctx, preset, 1);
  std::mt19937 rng(1);
  llm::speech::SpeechConfig cfg;
  cfg.max_new_tokens = 2;
  cfg.temperature = 0.f;
  llm::speech::Wave silence;
  silence.sample_rate = llm::speech::kSampleRate;
  silence.samples.assign(static_cast<size_t>(llm::speech::kHop), 0.f);
  const std::string heard = llm::speech::transcribe(ctx, model, silence, cfg, rng);
  CHECK(heard.size() <= 2);
  const llm::speech::Wave spoken = llm::speech::synthesize(ctx, model, "a", cfg, rng);
  CHECK(spoken.sample_rate == llm::speech::kSampleRate);
  CHECK(spoken.samples.size() % static_cast<size_t>(llm::speech::kHop) == 0);
  CHECK(spoken.samples.size() / static_cast<size_t>(llm::speech::kHop) <= 2);
  CHECK(!model.training());

  llm::speech::SpeechConfig bad = cfg;
  bad.temperature = -1.f;
  check_invalid([&] { llm::speech::transcribe(ctx, model, silence, bad, rng); }, "temperature");
  bad = cfg;
  bad.max_new_tokens = 0;
  check_invalid([&] { llm::speech::synthesize(ctx, model, "a", bad, rng); }, "max_new_tokens");
  bad = cfg;
  bad.top_p = 0.f;
  check_invalid([&] { llm::speech::transcribe(ctx, model, silence, bad, rng); }, "top_p");

  nn::TransformerConfig short_cfg = preset;
  short_cfg.max_seq_len = 32;
  nn::Transformer short_model(ctx, short_cfg, 1);
  check_invalid([&] { llm::speech::transcribe(ctx, short_model, tone(200.f, 0.4f, 40), cfg, rng); },
                "max_seq_len");

  nn::TransformerConfig wide = preset;
  wide.causal = false;
  wide.max_seq_len = 32;
  nn::Transformer encoder(ctx, wide, 1);
  check_invalid([&] { llm::speech::transcribe(ctx, encoder, silence, cfg, rng); }, "causal");

  nn::TransformerConfig small = preset;
  small.vocab_size = 32;
  small.max_seq_len = 32;
  nn::Transformer tiny_vocab(ctx, small, 1);
  check_invalid([&] { llm::speech::synthesize(ctx, tiny_vocab, "a", cfg, rng); }, "vocab");

  const llm::speech::Wave hi = tone(120.f, 0.25f, 8);
  const llm::speech::Wave lo = tone(250.f, 0.6f, 8);
  const std::vector<int32_t> hi_codes = llm::speech::encode_voice(hi);
  const std::vector<int32_t> lo_codes = llm::speech::encode_voice(lo);
  CHECK(hi_codes.size() == 8);
  CHECK(lo_codes.size() == 8);
  CHECK(hi_codes != lo_codes);
  CHECK(llm::speech::listen_document(hi, "hi").size() == 13);
  CHECK(llm::speech::speak_document("hi", hi).size() == 13);

  std::vector<int32_t> ids = pair_ids("hi", hi);
  const std::vector<int32_t> lo_ids = pair_ids("lo", lo);
  ids.insert(ids.end(), lo_ids.begin(), lo_ids.end());
  llm::TextDataset data(ids, llm::speech::kVocab, llm::speech::kEos);
  CHECK(data.usable_starts(12) == 4);

  std::vector<nn::AdamWGroup> groups = llm::adamw_groups(model, 0.f);
  nn::AdamW opt(std::move(groups), 1e-2f, 0.9f, 0.95f, 1e-8f);
  llm::TrainConfig train;
  train.learning_rate = 1e-2f;
  train.min_lr = 1e-2f;
  train.weight_decay = 0.f;
  train.batch_size = 4;
  train.seq_len = 12;
  train.max_steps = 300;
  train.warmup_steps = 0;
  train.log_every = 0;
  train.eval_every = 0;
  train.ckpt_every = 0;
  train.min_loss = 0.02f;
  llm::Trainer trainer(ctx, model, opt, train);
  std::mt19937 fit_rng(1);
  const int steps = trainer.fit(data, nullptr, fit_rng);
  CHECK(steps >= 1);
  CHECK(steps <= 300);

  llm::speech::SpeechConfig greedy;
  greedy.max_new_tokens = 8;
  greedy.temperature = 0.f;
  std::mt19937 gen_rng(1);
  CHECK(llm::speech::transcribe(ctx, model, hi, greedy, gen_rng) == "hi");
  CHECK(llm::speech::transcribe(ctx, model, lo, greedy, gen_rng) == "lo");
  const std::vector<int32_t> said_hi = llm::speech::encode_voice(llm::speech::synthesize(ctx, model, "hi", greedy, gen_rng));
  const std::vector<int32_t> said_lo = llm::speech::encode_voice(llm::speech::synthesize(ctx, model, "lo", greedy, gen_rng));
  if (said_hi != hi_codes || said_lo != lo_codes) {
    std::fprintf(stderr, "synthesize mismatch after %d steps\n", steps);
    CHECK(false);
  }
}

}  // namespace

void run_speech_tests() {
  check_codec();
  const std::filesystem::path dir = std::filesystem::temp_directory_path() / "llm-speech-test";
  std::filesystem::remove_all(dir);
  std::filesystem::create_directories(dir);
  check_wav(dir);
  check_prompts();
  {
    nn::Context ctx;
    check_model(ctx);
  }
  std::filesystem::remove_all(dir);
}
