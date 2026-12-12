#include "llm/whisper.hpp"

#include "nn/context.hpp"
#include "nn/dtype.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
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

void test_no_k_bias_and_wsp1(nn::Context& ctx) {
  ctx.set_activation_dtype(nn::DType::Float32);
  const std::filesystem::path dir = std::filesystem::temp_directory_path() / "llm-whisper-v3-shape";
  std::filesystem::remove_all(dir);
  std::filesystem::create_directories(dir);
  // Mirrors real OpenAI Whisper checkpoints: no k_proj.bias, tied proj_out,
  // config.json sets begin_suppress_tokens while generation_config.json sets suppress_tokens.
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
             "  \"vocab_size\": 9,\n"
             "  \"scale_embedding\": false,\n"
             "  \"eos_token_id\": 0,\n"
             "  \"decoder_start_token_id\": 1,\n"
             "  \"begin_suppress_tokens\": [7]\n"
             "}\n");
  write_text(dir / "generation_config.json",
             "{\n"
             "  \"suppress_tokens\": [5],\n"
             "  \"begin_suppress_tokens\": []\n"
             "}\n");
  write_text(dir / "tokenizer.json",
             "{\n"
             "  \"model\": {\n"
             "    \"type\": \"BPE\",\n"
             "    \"dropout\": null,\n"
             "    \"unk_token\": null,\n"
             "    \"continuing_subword_prefix\": \"\",\n"
             "    \"end_of_word_suffix\": \"\",\n"
             "    \"fuse_unk\": false,\n"
             "    \"byte_fallback\": false,\n"
             "    \"vocab\": {\"!\": 0},\n"
             "    \"merges\": []\n"
             "  },\n"
             "  \"added_tokens\": [\n"
             "    {\"id\": 0, \"content\": \"<|endoftext|>\", \"lstrip\": false, \"rstrip\": false, \"single_word\": false},\n"
             "    {\"id\": 1, \"content\": \"<|startoftranscript|>\", \"lstrip\": false, \"rstrip\": false, \"single_word\": false},\n"
             "    {\"id\": 2, \"content\": \"<|en|>\", \"lstrip\": false, \"rstrip\": false, \"single_word\": false},\n"
             "    {\"id\": 3, \"content\": \"<|transcribe|>\", \"lstrip\": false, \"rstrip\": false, \"single_word\": false},\n"
             "    {\"id\": 4, \"content\": \"<|translate|>\", \"lstrip\": false, \"rstrip\": false, \"single_word\": false},\n"
             "    {\"id\": 5, \"content\": \"bad\", \"lstrip\": false, \"rstrip\": false, \"single_word\": false},\n"
             "    {\"id\": 6, \"content\": \"<|notimestamps|>\", \"lstrip\": false, \"rstrip\": false, \"single_word\": false},\n"
             "    {\"id\": 7, \"content\": \"ok\", \"lstrip\": false, \"rstrip\": false, \"single_word\": false},\n"
             "    {\"id\": 8, \"content\": \"<|0.00|>\", \"lstrip\": false, \"rstrip\": false, \"single_word\": false}\n"
             "  ],\n"
             "  \"pre_tokenizer\": {\"type\": \"ByteLevel\", \"add_prefix_space\": false, \"use_regex\": true},\n"
             "  \"decoder\": {\"type\": \"ByteLevel\", \"add_prefix_space\": false}\n"
             "}\n");

  struct TensorSpec {
    std::string name;
    std::vector<int> shape;
    std::vector<float> data;
  };
  std::vector<TensorSpec> tensors;
  auto push = [&](const std::string& name, std::vector<int> shape, float fill) {
    size_t n = 1;
    for (int d : shape) n *= static_cast<size_t>(d);
    tensors.push_back(TensorSpec{name, std::move(shape), std::vector<float>(n, fill)});
  };
  push("model.encoder.conv1.weight", {4, 4, 3}, 0.f);
  push("model.encoder.conv1.bias", {4}, 0.f);
  push("model.encoder.conv2.weight", {4, 4, 3}, 0.f);
  push("model.encoder.conv2.bias", {4}, 0.f);
  push("model.encoder.embed_positions.weight", {2, 4}, 0.f);
  for (const char* p : {"q_proj", "k_proj", "v_proj", "out_proj"}) {
    push(std::string("model.encoder.layers.0.self_attn.") + p + ".weight", {4, 4}, 0.f);
    if (std::strcmp(p, "k_proj") != 0) {
      push(std::string("model.encoder.layers.0.self_attn.") + p + ".bias", {4}, 0.f);
    }
  }
  push("model.encoder.layers.0.self_attn_layer_norm.weight", {4}, 1.f);
  push("model.encoder.layers.0.self_attn_layer_norm.bias", {4}, 0.f);
  push("model.encoder.layers.0.fc1.weight", {8, 4}, 0.f);
  push("model.encoder.layers.0.fc1.bias", {8}, 0.f);
  push("model.encoder.layers.0.fc2.weight", {4, 8}, 0.f);
  push("model.encoder.layers.0.fc2.bias", {4}, 0.f);
  push("model.encoder.layers.0.final_layer_norm.weight", {4}, 1.f);
  push("model.encoder.layers.0.final_layer_norm.bias", {4}, 0.f);
  push("model.encoder.layer_norm.weight", {4}, 1.f);
  push("model.encoder.layer_norm.bias", {4}, 0.f);
  push("model.decoder.embed_tokens.weight", {9, 4}, 0.f);
  // Tied proj_out = embed_tokens.
  // Step 1 (tok 6 = [1,0,0,0], LN = [1.73,-0.58,-0.58,-0.58]):
  //   tok 5 ("bad") scores +3.46 (suppressed by generation_config.json),
  //   tok 7 ("ok") scores +1.15 (allowed since generation_config.json clears begin_suppress_tokens),
  //   tok 0 (eos) scores -1.73. So tok 7 wins.
  // Step 2 (tok 7 = [1,1,0,0], LN = [1,1,-1,-1]):
  //   tok 0 (eos) scores +3.0 > tok 7 (+2.0), stopping the loop.
  tensors.back().data[0 * 4 + 1] = 3.f;
  tensors.back().data[6 * 4 + 0] = 1.f;
  tensors.back().data[5 * 4 + 0] = 2.f;
  tensors.back().data[7 * 4 + 0] = 1.f;
  tensors.back().data[7 * 4 + 1] = 1.f;
  push("model.decoder.embed_positions.weight", {8, 4}, 0.f);
  for (const char* p : {"q_proj", "k_proj", "v_proj", "out_proj"}) {
    push(std::string("model.decoder.layers.0.self_attn.") + p + ".weight", {4, 4}, 0.f);
    if (std::strcmp(p, "k_proj") != 0) {
      push(std::string("model.decoder.layers.0.self_attn.") + p + ".bias", {4}, 0.f);
    }
    push(std::string("model.decoder.layers.0.encoder_attn.") + p + ".weight", {4, 4}, 0.f);
    if (std::strcmp(p, "k_proj") != 0) {
      push(std::string("model.decoder.layers.0.encoder_attn.") + p + ".bias", {4}, 0.f);
    }
  }
  push("model.decoder.layers.0.self_attn_layer_norm.weight", {4}, 1.f);
  push("model.decoder.layers.0.self_attn_layer_norm.bias", {4}, 0.f);
  push("model.decoder.layers.0.encoder_attn_layer_norm.weight", {4}, 1.f);
  push("model.decoder.layers.0.encoder_attn_layer_norm.bias", {4}, 0.f);
  push("model.decoder.layers.0.fc1.weight", {8, 4}, 0.f);
  push("model.decoder.layers.0.fc1.bias", {8}, 0.f);
  push("model.decoder.layers.0.fc2.weight", {4, 8}, 0.f);
  push("model.decoder.layers.0.fc2.bias", {4}, 0.f);
  push("model.decoder.layers.0.final_layer_norm.weight", {4}, 1.f);
  push("model.decoder.layers.0.final_layer_norm.bias", {4}, 0.f);
  push("model.decoder.layer_norm.weight", {4}, 1.f);
  push("model.decoder.layer_norm.bias", {4}, 0.f);

  // Write safetensors and check transcription.
  {
    std::ostringstream hdr;
    hdr << '{';
    uint64_t off = 0;
    for (size_t i = 0; i < tensors.size(); ++i) {
      if (i) hdr << ',';
      const uint64_t nb = static_cast<uint64_t>(tensors[i].data.size()) * 4u;
      hdr << '"' << tensors[i].name << "\":{\"dtype\":\"F32\",\"shape\":[";
      for (size_t d = 0; d < tensors[i].shape.size(); ++d) {
        if (d) hdr << ',';
        hdr << tensors[i].shape[d];
      }
      hdr << "],\"data_offsets\":[" << off << ',' << (off + nb) << "]}";
      off += nb;
    }
    hdr << '}';
    const std::string text = hdr.str();
    std::ofstream out(dir / "model.safetensors", std::ios::binary);
    CHECK(static_cast<bool>(out));
    const uint64_t len = text.size();
    unsigned char lb[8];
    for (int i = 0; i < 8; ++i) lb[i] = static_cast<unsigned char>((len >> (8 * i)) & 0xffu);
    out.write(reinterpret_cast<char*>(lb), 8);
    out.write(text.data(), static_cast<std::streamsize>(text.size()));
    for (const TensorSpec& t : tensors) {
      out.write(reinterpret_cast<const char*>(t.data.data()),
                static_cast<std::streamsize>(t.data.size() * sizeof(float)));
    }
  }

  llm::speech::Wave wave;
  wave.sample_rate = llm::whisper::kSampleRate;
  wave.samples.assign(640, 0.f);
  {
    const auto model = llm::whisper::Model::load(ctx, dir);
    CHECK(model->transcribe(wave) == "ok");
  }

  // Replace safetensors with a WSP1 model.bin and verify it loads and transcribes identically.
  std::filesystem::remove(dir / "model.safetensors");
  {
    std::ofstream out(dir / "model.bin", std::ios::binary);
    CHECK(static_cast<bool>(out));
    auto put_u32 = [&](uint32_t v) {
      unsigned char b[4] = {static_cast<unsigned char>(v), static_cast<unsigned char>(v >> 8),
                            static_cast<unsigned char>(v >> 16), static_cast<unsigned char>(v >> 24)};
      out.write(reinterpret_cast<char*>(b), 4);
    };
    auto put_i32 = [&](int v) { put_u32(static_cast<uint32_t>(v)); };
    auto put_f32 = [&](float v) {
      uint32_t bits = 0;
      std::memcpy(&bits, &v, 4);
      put_u32(bits);
    };
    put_u32(0x31505357u);  // WSP1
    put_u32(1u);
    put_i32(4);
    put_i32(1);
    put_i32(1);
    put_i32(2);
    put_i32(2);
    put_i32(8);
    put_i32(8);
    put_i32(4);
    put_i32(2);
    put_i32(8);
    put_i32(9);
    put_f32(1e-5f);
    put_u32(0u);
    put_u32(static_cast<uint32_t>(tensors.size()));
    for (const TensorSpec& t : tensors) {
      const std::string name = t.name.compare(0, 6, "model.") == 0 ? t.name.substr(6) : t.name;
      put_u32(static_cast<uint32_t>(name.size()));
      out.write(name.data(), static_cast<std::streamsize>(name.size()));
      put_u32(static_cast<uint32_t>(t.shape.size()));
      for (int d : t.shape) put_i32(d);
      put_u32(0u);
      out.write(reinterpret_cast<const char*>(t.data.data()),
                static_cast<std::streamsize>(t.data.size() * sizeof(float)));
    }
  }
  {
    const auto model = llm::whisper::Model::load(ctx, dir);
    CHECK(model->transcribe(wave) == "ok");
  }
  std::filesystem::remove_all(dir);
}

void test_pause_detector() {
  llm::whisper::StreamConfig cfg;
  cfg.sample_rate = 16000;
  cfg.silence_threshold = 0.05f;
  cfg.pause_ms = 200;
  cfg.min_speech_ms = 100;
  cfg.pre_roll_ms = 40;
  cfg.max_utterance_ms = 1000;
  llm::whisper::PauseDetector det(cfg);

  auto make_tone = [](int ms, float amp) {
    const size_t n = static_cast<size_t>(16 * ms);
    std::vector<float> buf(n);
    for (size_t i = 0; i < n; ++i) {
      buf[i] = amp * std::sin(2.f * 3.14159265f * 440.f * static_cast<float>(i) / 16000.f);
    }
    return buf;
  };
  auto make_silence = [](int ms) { return std::vector<float>(static_cast<size_t>(16 * ms), 0.f); };

  // Leading silence + short click (40 ms < 100 ms min_speech_ms) + pause -> must not trigger.
  CHECK(det.push(make_silence(100).data(), 1600).empty());
  CHECK(det.push(make_tone(40, 0.5f).data(), 640).empty());
  CHECK(det.push(make_silence(300).data(), 4800).empty());

  // First real utterance (300 ms) + 200 ms pause -> emits 1 utterance with pre-roll.
  CHECK(det.push(make_tone(300, 0.5f).data(), 4800).empty());
  const std::vector<llm::speech::Wave> first = det.push(make_silence(200).data(), 3200);
  CHECK(first.size() == 1);
  CHECK(first[0].sample_rate == 16000);
  // Pre-roll (40 ms) + speech (300 ms) + kept tail (40 ms) = 380 ms = 6080 samples.
  CHECK(first[0].samples.size() == 6080u);

  // Second utterance fed in odd-sized chunks, flushed on EOF.
  const std::vector<float> second_tone = make_tone(200, 0.4f);
  CHECK(det.push(second_tone.data(), 1000).empty());
  CHECK(det.push(second_tone.data() + 1000, second_tone.size() - 1000).empty());
  const std::optional<llm::speech::Wave> flushed = det.flush();
  CHECK(flushed.has_value());
  CHECK(flushed->samples.size() == 3200u);
  CHECK(!det.flush().has_value());

  // Continuous speech exceeding max_utterance_ms (1000 ms) forces an emission without a pause.
  const std::vector<float> long_tone = make_tone(1100, 0.5f);
  const std::vector<llm::speech::Wave> forced = det.push(long_tone.data(), long_tone.size());
  CHECK(forced.size() == 1);
  CHECK(forced[0].samples.size() == 16000u);

  // Invalid configs throw std::invalid_argument.
  bool saw_bad = false;
  try {
    llm::whisper::StreamConfig bad = cfg;
    bad.silence_threshold = 0.f;
    llm::whisper::PauseDetector unused(bad);
  } catch (const std::invalid_argument&) {
    saw_bad = true;
  }
  CHECK(saw_bad);
}

}  // namespace

void run_whisper_tests() {
  test_mel();
  test_pause_detector();
  nn::Context ctx;
  llm::whisper::self_test(ctx);
  test_no_k_bias_and_wsp1(ctx);
  test_reject(ctx);
}
