#include "llm/speech.hpp"

#include "llm/generate.hpp"

#include "nn/index_tensor.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <variant>
#include <vector>

namespace llm {
namespace speech {
namespace {

constexpr float kPi = 3.14159265358979323846f;
constexpr int kMinLag = 40;   // 400 Hz at 16 kHz
constexpr int kMaxLag = 266;  // 60.15 Hz at 16 kHz
constexpr float kEnergyFloor = 1e-3f;
constexpr float kEnergyCeil = 1.f;
constexpr float kYinThreshold = 0.15f;
constexpr float kYinUnvoiced = 0.30f;

int energy_bin_of(float rms) {
  if (!(rms > kEnergyFloor)) return 0;
  if (rms >= kEnergyCeil) return kEnergyBins - 1;
  const float t = std::log(rms / kEnergyFloor) / std::log(kEnergyCeil / kEnergyFloor);
  int bin = static_cast<int>(std::lround(t * static_cast<float>(kEnergyBins - 1)));
  if (bin < 1) bin = 1;
  if (bin > kEnergyBins - 1) bin = kEnergyBins - 1;
  return bin;
}

float energy_rms(int bin) {
  if (bin <= 0) return 0.f;
  if (bin >= kEnergyBins) bin = kEnergyBins - 1;
  const float t = static_cast<float>(bin) / static_cast<float>(kEnergyBins - 1);
  return kEnergyFloor * std::exp(t * std::log(kEnergyCeil / kEnergyFloor));
}

int bin_for_hz(float hz) {
  if (!(hz >= kPitchMinHz)) return 1;
  const float t = std::log(hz / kPitchMinHz) / std::log(kPitchMaxHz / kPitchMinHz);
  int bin = 1 + static_cast<int>(std::lround(t * static_cast<float>(kPitchBins - 2)));
  if (bin < 1) bin = 1;
  if (bin > kPitchBins - 1) bin = kPitchBins - 1;
  return bin;
}

float hz_of(int pitch) {
  if (pitch <= 0) return 0.f;
  const float t = static_cast<float>(pitch - 1) / static_cast<float>(kPitchBins - 2);
  return kPitchMinHz * std::exp(t * std::log(kPitchMaxHz / kPitchMinHz));
}

// An integer period whose analysis bin is this pitch. A pure sine at that
// period comes back as the same bin.
int lag_for_pitch(int pitch) {
  const float want = hz_of(pitch);
  int best = kMinLag;
  float best_df = std::numeric_limits<float>::infinity();
  int fallback = kMinLag;
  float fallback_df = std::numeric_limits<float>::infinity();
  for (int lag = kMinLag; lag <= kMaxLag; ++lag) {
    const float hz = static_cast<float>(kSampleRate) / static_cast<float>(lag);
    const float df = std::fabs(hz - want);
    if (df < fallback_df) {
      fallback_df = df;
      fallback = lag;
    }
    if (bin_for_hz(hz) != pitch) continue;
    if (df < best_df) {
      best_df = df;
      best = lag;
    }
  }
  if (best_df < std::numeric_limits<float>::infinity()) return best;
  return fallback;
}

void require_finite(const std::vector<float>& samples) {
  for (float sample : samples) {
    if (!std::isfinite(sample)) throw std::invalid_argument("wave");
  }
}

std::vector<float> resample(const std::vector<float>& in, int src, int dst) {
  if (src <= 0 || dst <= 0) throw std::invalid_argument("sample_rate");
  if (src == dst) return in;
  if (in.empty()) return {};
  const double out_n_d =
      static_cast<double>(in.size()) * static_cast<double>(dst) / static_cast<double>(src);
  if (!(out_n_d >= 1.0) || out_n_d > static_cast<double>(std::numeric_limits<int>::max())) {
    throw std::invalid_argument("wave");
  }
  const size_t out_n = static_cast<size_t>(std::llround(out_n_d));
  std::vector<float> out(out_n);
  const size_t last = in.size() - 1;
  for (size_t i = 0; i < out_n; ++i) {
    const double pos = static_cast<double>(i) * static_cast<double>(src) / static_cast<double>(dst);
    size_t i0 = static_cast<size_t>(pos);
    if (i0 > last) i0 = last;
    const size_t i1 = std::min(i0 + 1, last);
    const double frac = pos - static_cast<double>(i0);
    out[i] = static_cast<float>((1.0 - frac) * static_cast<double>(in[i0]) +
                                frac * static_cast<double>(in[i1]));
  }
  return out;
}

struct Frame {
  int pitch = 0;
  int energy = 0;
  bool trusted = false;
};

int span_start(int frame) {
  const int span = kWindow + kMaxLag;
  return frame * kHop + kHop / 2 - span / 2;
}

bool span_inside(int frame, int n_samples) {
  const int start = span_start(frame);
  return start >= 0 && start + kWindow + kMaxLag <= n_samples;
}

// Cumulative mean normalized difference. The first valley under the threshold
// is the fundamental; a short lag looks smooth on a low tone and is not a period.
int yin_pitch(const std::vector<float>& samples, int frame) {
  const int span = kWindow + kMaxLag;
  const int start = span_start(frame);
  std::vector<double> x(static_cast<size_t>(span), 0.0);
  for (int i = 0; i < span; ++i) {
    const int index = start + i;
    if (index >= 0 && static_cast<size_t>(index) < samples.size()) {
      x[static_cast<size_t>(i)] = static_cast<double>(samples[static_cast<size_t>(index)]);
    }
  }

  std::vector<double> cmnd(static_cast<size_t>(kMaxLag + 1), 1.0);
  double acc = 0.0;
  for (int tau = 1; tau <= kMaxLag; ++tau) {
    double sum = 0.0;
    for (int j = 0; j < kWindow; ++j) {
      const double diff = x[static_cast<size_t>(j)] - x[static_cast<size_t>(j + tau)];
      sum += diff * diff;
    }
    acc += sum;
    cmnd[static_cast<size_t>(tau)] = acc > 0.0 ? sum * static_cast<double>(tau) / acc : 1.0;
  }

  int tau = kMinLag;
  for (; tau <= kMaxLag; ++tau) {
    if (cmnd[static_cast<size_t>(tau)] < static_cast<double>(kYinThreshold)) break;
  }
  if (tau > kMaxLag) {
    int best = kMinLag;
    double best_v = cmnd[static_cast<size_t>(kMinLag)];
    for (int t = kMinLag + 1; t <= kMaxLag; ++t) {
      if (cmnd[static_cast<size_t>(t)] < best_v) {
        best_v = cmnd[static_cast<size_t>(t)];
        best = t;
      }
    }
    if (best_v > static_cast<double>(kYinUnvoiced)) return 0;
    tau = best;
  } else {
    while (tau + 1 <= kMaxLag &&
           cmnd[static_cast<size_t>(tau + 1)] < cmnd[static_cast<size_t>(tau)]) {
      ++tau;
    }
  }
  return bin_for_hz(static_cast<float>(kSampleRate) / static_cast<float>(tau));
}

Frame analyze(const std::vector<float>& samples, int frame) {
  const int hop_at = frame * kHop;
  double energy = 0.0;
  for (int i = 0; i < kHop; ++i) {
    const double x = static_cast<double>(samples[static_cast<size_t>(hop_at + i)]);
    energy += x * x;
  }
  const float rms = static_cast<float>(std::sqrt(energy / static_cast<double>(kHop)));
  const int ebin = energy_bin_of(rms);
  if (ebin == 0) return Frame{0, 0, true};
  const bool inside = span_inside(frame, static_cast<int>(samples.size()));
  return Frame{yin_pitch(samples, frame), ebin, inside};
}

uint32_t mix(uint32_t x) {
  x ^= x << 13;
  x ^= x >> 17;
  x ^= x << 5;
  return x;
}

void append_text(std::vector<int32_t>& ids, std::string_view text) {
  ids.reserve(ids.size() + text.size());
  for (char ch : text) ids.push_back(kTextBase + static_cast<int32_t>(static_cast<unsigned char>(ch)));
}

std::vector<int32_t> voice_ids(const Wave& wave) {
  const std::vector<int32_t> codes = encode_voice(wave);
  for (int32_t code : codes) {
    if (code < 0 || code >= kVoiceCodes) throw std::invalid_argument("code");
  }
  return codes;
}

void validate_config(const SpeechConfig& cfg) {
  if (cfg.max_new_tokens < 1) throw std::invalid_argument("max_new_tokens");
  if (!std::isfinite(cfg.temperature) || cfg.temperature < 0.f) throw std::invalid_argument("temperature");
  if (cfg.top_k < 0) throw std::invalid_argument("top_k");
  if (!(cfg.top_p > 0.f && cfg.top_p <= 1.f)) throw std::invalid_argument("top_p");
  if (!std::isfinite(cfg.repetition_penalty) || cfg.repetition_penalty <= 0.f) {
    throw std::invalid_argument("repetition_penalty");
  }
}

void mask_span(std::vector<float>& logits, int lo, int hi) {
  for (size_t i = 0; i < logits.size(); ++i) {
    const int id = static_cast<int>(i);
    if (id == kEos) continue;
    if (id < lo || id > hi) logits[i] = -std::numeric_limits<float>::infinity();
  }
}

std::vector<int32_t> complete(nn::Context& ctx, nn::Transformer& model, const std::vector<int32_t>& prompt,
                              const SpeechConfig& cfg, std::mt19937& rng, int lo, int hi) {
  validate_config(cfg);
  const nn::TransformerConfig& model_cfg = std::get<nn::TransformerConfig>(model.network().config());
  if (!model_cfg.causal) throw std::invalid_argument("causal");
  if (model_cfg.vocab_size < kVocab) throw std::invalid_argument("vocab");
  if (prompt.empty()) throw std::invalid_argument("prompt");
  if (prompt.size() > static_cast<size_t>(std::numeric_limits<int>::max())) {
    throw std::invalid_argument("max_seq_len");
  }
  const int prompt_len = static_cast<int>(prompt.size());
  if (prompt_len > model_cfg.max_seq_len) throw std::invalid_argument("max_seq_len");
  if (cfg.max_new_tokens > std::numeric_limits<int>::max() - prompt_len) {
    throw std::invalid_argument("max_seq_len");
  }
  if (prompt_len + cfg.max_new_tokens > model_cfg.max_seq_len) throw std::invalid_argument("max_seq_len");
  for (int32_t id : prompt) {
    if (id < 0 || id >= model_cfg.vocab_size) throw std::invalid_argument("prompt");
  }

  model.eval();
  std::vector<int64_t> host(prompt.size());
  for (size_t i = 0; i < prompt.size(); ++i) host[i] = static_cast<int64_t>(prompt[i]);
  nn::IndexTensor prompt_ids(ctx, {1, prompt_len});
  prompt_ids.copy_from_host(host.data(), prompt_ids.numel());
  ctx.synchronize();

  GenerateConfig gen;
  gen.max_new_tokens = cfg.max_new_tokens;
  gen.temperature = cfg.temperature;
  gen.top_k = cfg.top_k;
  gen.top_p = cfg.top_p;
  gen.repetition_penalty = cfg.repetition_penalty;
  gen.eos_id = kEos;

  nn::Transformer::GenerateState state;
  const nn::Tensor* logits = &model.prefill(prompt_ids, state, prompt_len + cfg.max_new_tokens);
  std::vector<int32_t> generated;
  std::vector<int32_t> seen = prompt;
  generated.reserve(static_cast<size_t>(cfg.max_new_tokens));
  nn::IndexTensor next_ids(ctx, {1, 1});
  int64_t one = 0;
  for (int n = 0; n < cfg.max_new_tokens; ++n) {
    std::vector<float> row = logits->to_host();
    if (row.size() != static_cast<size_t>(model_cfg.vocab_size)) throw std::invalid_argument("logits");
    mask_span(row, lo, hi);
    const int32_t id = static_cast<int32_t>(sample_token(std::move(row), gen, rng, seen.data(), seen.size()));
    if (id != kEos && (id < lo || id > hi)) throw std::invalid_argument("logits");
    if (is_stop_id(gen, id)) break;
    generated.push_back(id);
    seen.push_back(id);
    if (n + 1 == cfg.max_new_tokens) break;
    one = static_cast<int64_t>(id);
    next_ids.copy_from_host(&one, 1);
    ctx.synchronize();
    logits = &model.decode_step(next_ids, state);
  }
  return generated;
}

std::string text_from(const std::vector<int32_t>& ids) {
  std::string out;
  out.reserve(ids.size());
  for (int32_t id : ids) {
    if (id < kTextBase || id >= kTextBase + kTextCount) break;
    out.push_back(static_cast<char>(id - kTextBase));
  }
  return out;
}

uint16_t read_u16(const unsigned char* p) {
  return static_cast<uint16_t>(p[0] | (static_cast<uint16_t>(p[1]) << 8));
}

uint32_t read_u32(const unsigned char* p) {
  return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
         (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
}

bool id_is(const unsigned char* p, char a, char b, char c, char d) {
  return p[0] == static_cast<unsigned char>(a) && p[1] == static_cast<unsigned char>(b) &&
         p[2] == static_cast<unsigned char>(c) && p[3] == static_cast<unsigned char>(d);
}

void write_u16(std::vector<unsigned char>& out, uint16_t value) {
  out.push_back(static_cast<unsigned char>(value & 0xff));
  out.push_back(static_cast<unsigned char>((value >> 8) & 0xff));
}

void write_u32(std::vector<unsigned char>& out, uint32_t value) {
  out.push_back(static_cast<unsigned char>(value & 0xff));
  out.push_back(static_cast<unsigned char>((value >> 8) & 0xff));
  out.push_back(static_cast<unsigned char>((value >> 16) & 0xff));
  out.push_back(static_cast<unsigned char>((value >> 24) & 0xff));
}

int quantize(float sample) {
  if (sample > 1.f) sample = 1.f;
  if (sample < -1.f) sample = -1.f;
  int value = static_cast<int>(std::lrint(static_cast<double>(sample) * 32767.0));
  if (value > 32767) value = 32767;
  if (value < -32767) value = -32767;
  return value;
}

std::vector<unsigned char> read_file(const std::filesystem::path& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) throw std::runtime_error("wav");
  in.seekg(0, std::ios::end);
  const std::streamoff size = in.tellg();
  if (size < 0) throw std::runtime_error("wav");
  in.seekg(0, std::ios::beg);
  std::vector<unsigned char> bytes(static_cast<size_t>(size));
  if (!bytes.empty()) {
    in.read(reinterpret_cast<char*>(bytes.data()), size);
    if (!in) throw std::runtime_error("wav");
  }
  return bytes;
}

}  // namespace

int code_pitch(int32_t code) {
  if (code < 0 || code >= kVoiceCodes) throw std::invalid_argument("code");
  return static_cast<int>(code) / kEnergyBins;
}

int code_energy(int32_t code) {
  if (code < 0 || code >= kVoiceCodes) throw std::invalid_argument("code");
  return static_cast<int>(code) % kEnergyBins;
}

int32_t make_code(int pitch, int energy) {
  if (pitch < 0 || pitch >= kPitchBins) throw std::invalid_argument("pitch");
  if (energy < 0 || energy >= kEnergyBins) throw std::invalid_argument("energy");
  return static_cast<int32_t>(pitch * kEnergyBins + energy);
}

float pitch_hz(int pitch) {
  if (pitch < 0 || pitch >= kPitchBins) throw std::invalid_argument("pitch");
  return hz_of(pitch);
}

Wave read_wav(const std::vector<unsigned char>& bytes) {
  if (bytes.size() < 12 || !id_is(bytes.data(), 'R', 'I', 'F', 'F') ||
      !id_is(bytes.data() + 8, 'W', 'A', 'V', 'E')) {
    throw std::invalid_argument("wav");
  }

  bool have_fmt = false;
  bool have_data = false;
  int format = 0;
  int channels = 0;
  int rate = 0;
  int bits = 0;
  int align = 0;
  std::vector<unsigned char> data;
  size_t offset = 12;
  while (offset + 8 <= bytes.size()) {
    const unsigned char* header = bytes.data() + offset;
    const uint32_t chunk = read_u32(header + 4);
    if (static_cast<uint64_t>(offset) + 8ull + static_cast<uint64_t>(chunk) > bytes.size()) {
      throw std::invalid_argument("wav");
    }
    const unsigned char* payload = header + 8;
    if (!have_fmt && id_is(header, 'f', 'm', 't', ' ')) {
      if (chunk < 16) throw std::invalid_argument("wav");
      format = read_u16(payload);
      channels = read_u16(payload + 2);
      rate = static_cast<int>(read_u32(payload + 4));
      align = read_u16(payload + 12);
      bits = read_u16(payload + 14);
      have_fmt = true;
    } else if (!have_data && id_is(header, 'd', 'a', 't', 'a')) {
      data.assign(payload, payload + chunk);
      have_data = true;
    }
    offset += 8ull + static_cast<size_t>(chunk);
    if ((chunk & 1u) != 0 && offset < bytes.size()) ++offset;
  }
  if (!have_fmt || !have_data) throw std::invalid_argument("wav");
  if (format != 1 || bits != 16 || (channels != 1 && channels != 2) || rate <= 0) {
    throw std::invalid_argument("wav");
  }
  if (align != channels * 2) throw std::invalid_argument("wav");
  if (data.size() % static_cast<size_t>(align) != 0) throw std::invalid_argument("wav");

  Wave wave;
  wave.sample_rate = rate;
  const size_t frames = data.size() / static_cast<size_t>(align);
  wave.samples.resize(frames);
  for (size_t i = 0; i < frames; ++i) {
    const unsigned char* p = data.data() + i * static_cast<size_t>(align);
    float sum = 0.f;
    for (int c = 0; c < channels; ++c) {
      const auto sample = static_cast<int16_t>(read_u16(p + static_cast<size_t>(c) * 2));
      sum += static_cast<float>(sample) / 32768.f;
    }
    wave.samples[i] = sum / static_cast<float>(channels);
  }
  return wave;
}

Wave read_wav(const std::filesystem::path& path) {
  return read_wav(read_file(path));
}

std::vector<unsigned char> wav_bytes(const Wave& wave) {
  if (wave.sample_rate <= 0) throw std::invalid_argument("sample_rate");
  require_finite(wave.samples);
  if (wave.samples.size() > (static_cast<size_t>(std::numeric_limits<uint32_t>::max()) - 36u) / 2u) {
    throw std::invalid_argument("wave");
  }
  const auto data_bytes = static_cast<uint32_t>(wave.samples.size() * 2u);
  std::vector<unsigned char> bytes;
  bytes.reserve(static_cast<size_t>(44u + data_bytes));
  bytes.push_back('R');
  bytes.push_back('I');
  bytes.push_back('F');
  bytes.push_back('F');
  write_u32(bytes, 36u + data_bytes);
  bytes.push_back('W');
  bytes.push_back('A');
  bytes.push_back('V');
  bytes.push_back('E');
  bytes.push_back('f');
  bytes.push_back('m');
  bytes.push_back('t');
  bytes.push_back(' ');
  write_u32(bytes, 16);
  write_u16(bytes, 1);
  write_u16(bytes, 1);
  write_u32(bytes, static_cast<uint32_t>(wave.sample_rate));
  write_u32(bytes, static_cast<uint32_t>(wave.sample_rate) * 2u);
  write_u16(bytes, 2);
  write_u16(bytes, 16);
  bytes.push_back('d');
  bytes.push_back('a');
  bytes.push_back('t');
  bytes.push_back('a');
  write_u32(bytes, data_bytes);
  for (float sample : wave.samples) {
    write_u16(bytes, static_cast<uint16_t>(static_cast<int16_t>(quantize(sample))));
  }
  return bytes;
}

void write_wav(const std::filesystem::path& path, const Wave& wave) {
  const std::vector<unsigned char> bytes = wav_bytes(wave);
  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  if (!out) throw std::runtime_error("wav");
  out.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
  if (!out) throw std::runtime_error("wav");
}

std::vector<int32_t> encode_voice(const Wave& wave) {
  if (wave.sample_rate <= 0) throw std::invalid_argument("sample_rate");
  require_finite(wave.samples);
  const std::vector<float> samples =
      wave.sample_rate == kSampleRate ? wave.samples : resample(wave.samples, wave.sample_rate, kSampleRate);
  if (samples.size() / static_cast<size_t>(kHop) > static_cast<size_t>(std::numeric_limits<int>::max())) {
    throw std::invalid_argument("wave");
  }
  const int frames = static_cast<int>(samples.size() / static_cast<size_t>(kHop));
  std::vector<Frame> analyzed(static_cast<size_t>(frames));
  for (int frame = 0; frame < frames; ++frame) analyzed[static_cast<size_t>(frame)] = analyze(samples, frame);
  // A frame whose period window hangs off the clip copies the nearest frame
  // that was measured in full. Silence is already trusted.
  for (int frame = 0; frame < frames; ++frame) {
    if (analyzed[static_cast<size_t>(frame)].trusted) continue;
    int source = -1;
    for (int dist = 1; dist < frames; ++dist) {
      if (frame - dist >= 0 && analyzed[static_cast<size_t>(frame - dist)].trusted) {
        source = frame - dist;
        break;
      }
      if (frame + dist < frames && analyzed[static_cast<size_t>(frame + dist)].trusted) {
        source = frame + dist;
        break;
      }
    }
    if (source >= 0) analyzed[static_cast<size_t>(frame)] = analyzed[static_cast<size_t>(source)];
  }
  std::vector<int32_t> codes;
  codes.reserve(static_cast<size_t>(frames));
  for (const Frame& frame : analyzed) codes.push_back(make_code(frame.pitch, frame.energy));
  return codes;
}

Wave decode_voice(const std::vector<int32_t>& codes) {
  Wave wave;
  wave.sample_rate = kSampleRate;
  wave.samples.reserve(codes.size() * static_cast<size_t>(kHop));
  float phase = 0.f;
  for (size_t frame = 0; frame < codes.size(); ++frame) {
    const int32_t code = codes[frame];
    const int pitch = code_pitch(code);
    const int energy = code_energy(code);
    const float rms = energy_rms(energy);
    float step = 0.f;
    if (pitch > 0 && rms > 0.f) {
      const float hz = static_cast<float>(kSampleRate) / static_cast<float>(lag_for_pitch(pitch));
      step = 2.f * kPi * hz / static_cast<float>(kSampleRate);
    }
    float raw[kHop];
    double sum_sq = 0.0;
    uint32_t noise = 0x6d2b79f5u ^ (static_cast<uint32_t>(frame + 1) * 0x9e3779b9u);
    for (int i = 0; i < kHop; ++i) {
      float sample = 0.f;
      if (rms > 0.f && pitch == 0) {
        noise = mix(noise);
        sample = (static_cast<float>(noise >> 8) / 16777216.f) * 2.f - 1.f;
      } else if (rms > 0.f) {
        sample = std::sin(phase);
        phase += step;
        if (phase > 2.f * kPi) phase -= 2.f * kPi;
      }
      raw[i] = sample;
      sum_sq += static_cast<double>(sample) * static_cast<double>(sample);
    }
    const double got = std::sqrt(sum_sq / static_cast<double>(kHop));
    const float scale = (rms > 0.f && got > 1e-8) ? static_cast<float>(static_cast<double>(rms) / got) : 0.f;
    for (int i = 0; i < kHop; ++i) wave.samples.push_back(raw[i] * scale);
  }
  return wave;
}

std::vector<int32_t> listen_prompt(const Wave& wave) {
  std::vector<int32_t> ids;
  ids.push_back(kListen);
  const std::vector<int32_t> codes = voice_ids(wave);
  ids.insert(ids.end(), codes.begin(), codes.end());
  ids.push_back(kText);
  return ids;
}

std::vector<int32_t> speak_prompt(std::string_view text) {
  std::vector<int32_t> ids;
  ids.push_back(kSpeak);
  append_text(ids, text);
  ids.push_back(kVoice);
  return ids;
}

std::vector<int32_t> listen_document(const Wave& wave, std::string_view text) {
  std::vector<int32_t> ids = listen_prompt(wave);
  append_text(ids, text);
  ids.push_back(kEos);
  return ids;
}

std::vector<int32_t> speak_document(std::string_view text, const Wave& wave) {
  std::vector<int32_t> ids = speak_prompt(text);
  const std::vector<int32_t> codes = voice_ids(wave);
  ids.insert(ids.end(), codes.begin(), codes.end());
  ids.push_back(kEos);
  return ids;
}

std::string transcribe(nn::Context& ctx, nn::Transformer& model, const Wave& wave, SpeechConfig cfg,
                       std::mt19937& rng) {
  const std::vector<int32_t> ids =
      complete(ctx, model, listen_prompt(wave), cfg, rng, kTextBase, kTextBase + kTextCount - 1);
  return text_from(ids);
}

Wave synthesize(nn::Context& ctx, nn::Transformer& model, std::string_view text, SpeechConfig cfg,
                std::mt19937& rng) {
  const std::vector<int32_t> ids = complete(ctx, model, speak_prompt(text), cfg, rng, 0, kVoiceCodes - 1);
  return decode_voice(ids);
}

nn::TransformerConfig tiny() {
  nn::TransformerConfig config;
  config.vocab_size = kVocab;
  config.d_model = 64;
  config.num_heads = 4;
  config.num_layers = 2;
  config.d_ff = 128;
  config.max_seq_len = 1024;
  config.dropout = 0.f;
  config.tie_embeddings = false;
  config.bias = false;
  config.activation = nn::TransformerActivation::SwiGLU;
  config.positional = nn::PositionalEncoding::LearnedAbsolute;
  return config;
}

}  // namespace speech
}  // namespace llm
