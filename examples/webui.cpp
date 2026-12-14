#include "llm/bpe.hpp"
#include "llm/chat_template.hpp"
#include "llm/data.hpp"
#include "llm/generate.hpp"
#include "llm/placement.hpp"
#include "llm/presets.hpp"
#include "llm/qwen3_tts.hpp"
#include "llm/qwen4.hpp"
#include "llm/speech.hpp"
#include "llm/tokenizer.hpp"
#include "llm/train.hpp"
#include "llm/whisper.hpp"
#include "webui.hpp"

#include "nn/context.hpp"
#include "nn/optim.hpp"
#include "nn/transformer.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <memory>
#include <mutex>
#include <optional>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

namespace {

void usage() {
  std::fputs(
      "usage: webui [options]\n"
      "       webui self-test\n"
      "\n"
      "Serves a browser WebUI that discovers, loads, and runs llm models:\n"
      "  - Text / Chat: nn::Transformer checkpoints (causal, Qwen2/3, Llama, GPT, BERT)\n"
      "                 and Qwen4 (Q4M1 model.bin or HF safetensors snapshot)\n"
      "  - Speech-to-Text: Whisper (WSP1 model.bin or HF safetensors snapshot)\n"
      "  - Text-to-Speech: Qwen3-TTS (Q3T1 model.bin) and llm::speech checkpoints\n"
      "  - Voice Chat: chains browser mic -> Whisper -> Chat -> Speech\n"
      "\n"
      "  --host HOST                 bind address (default 127.0.0.1)\n"
      "  --port PORT                 bind port (default 8080)\n"
      "  --listen [HOST:]PORT        shorthand for --host and --port\n"
      "  --models-dir DIR            scan DIR for loadable model directories (repeatable)\n"
      "  --model DIR                 auto-detect and preload DIR into chat/stt/tts (repeatable)\n"
      "  --chat DIR                  preload a chat/text model directory\n"
      "  --stt DIR                   preload a Whisper STT model directory\n"
      "  --tts DIR                   preload a Qwen3-TTS or llm::speech model directory\n"
      "  --template NAME             dialogue|plain|chatml|qwen|qwen2.5|qwen3|qwen4\n"
      "  --thinking on|off           Qwen3/Qwen4 thinking mode (default on)\n"
      "  --reasoning-effort LEVEL    Qwen4 reasoning effort: xhigh|high|low|off\n"
      "  --cuda-layers auto|N        GPU-first layer count on cuda_cpu (default auto)\n"
      "  --gpu-memory-mb N           cap GPU memory budget in MiB on cuda_cpu\n"
      "  --activation-dtype DTYPE    f32|bf16|fp8-e4m3|fp8-e5m2\n",
      stderr);
}

std::string need(int& i, int argc, char** argv) {
  if (i + 1 >= argc) {
    usage();
    std::exit(2);
  }
  ++i;
  return argv[i];
}

const char* wrap_name(llm::ChatWrap w) {
  switch (w) {
    case llm::ChatWrap::Dialogue: return "dialogue";
    case llm::ChatWrap::Plain: return "plain";
    case llm::ChatWrap::ChatML: return "chatml";
    case llm::ChatWrap::Qwen: return "qwen";
    case llm::ChatWrap::Qwen25: return "qwen2.5";
    case llm::ChatWrap::Qwen3: return "qwen3";
    case llm::ChatWrap::Qwen4: return "qwen4";
  }
  return "dialogue";
}

llm::ChatWrap parse_wrap(std::string_view s) {
  if (s == "dialogue") return llm::ChatWrap::Dialogue;
  if (s == "plain") return llm::ChatWrap::Plain;
  if (s == "chatml") return llm::ChatWrap::ChatML;
  if (s == "qwen") return llm::ChatWrap::Qwen;
  if (s == "qwen2.5") return llm::ChatWrap::Qwen25;
  if (s == "qwen3") return llm::ChatWrap::Qwen3;
  if (s == "qwen4") return llm::ChatWrap::Qwen4;
  throw std::runtime_error("template");
}

struct DiscoveredModel {
  std::string name;
  std::string path;
  std::string kind;  // qwen4, chat, whisper, qwen3_tts, speech
  std::string slot;  // chat, stt, tts
};

bool has_any_tokenizer(const std::filesystem::path& dir) {
  return std::filesystem::is_regular_file(dir / "tokenizer.bpe") ||
         std::filesystem::is_regular_file(dir / "tokenizer.json") ||
         std::filesystem::is_regular_file(dir / "tiktoken.model");
}

std::optional<DiscoveredModel> classify_dir(const std::filesystem::path& dir) {
  if (!std::filesystem::is_directory(dir)) return std::nullopt;
  std::string name = dir.filename().string();
  if (name.empty()) name = dir.string();
  const std::string full = dir.string();

  if (llm::qwen4::is_qwen4_directory(dir)) {
    return DiscoveredModel{name, full, "qwen4", "chat"};
  }
  if (llm::whisper::is_whisper_directory(dir)) {
    const bool has_weights = std::filesystem::is_regular_file(dir / "model.bin") ||
                             std::filesystem::is_regular_file(dir / "model.safetensors") ||
                             std::filesystem::is_regular_file(dir / "model.safetensors.index.json");
    if (has_weights) return DiscoveredModel{name, full, "whisper", "stt"};
  }
  if (llm::qwen3_tts::is_qwen3_tts_directory(dir)) {
    if (std::filesystem::is_regular_file(dir / "model.bin")) {
      return DiscoveredModel{name, full, "qwen3_tts", "tts"};
    }
  }
  if (std::filesystem::is_regular_file(dir / "model.bin")) {
    if (has_any_tokenizer(dir)) return DiscoveredModel{name, full, "chat", "chat"};
    return DiscoveredModel{name, full, "speech", "tts"};
  }
  return std::nullopt;
}

std::vector<DiscoveredModel> scan_models_dirs(const std::vector<std::filesystem::path>& roots) {
  std::vector<DiscoveredModel> out;
  std::vector<std::string> seen;
  auto push_unique = [&](const DiscoveredModel& m) {
    if (std::find(seen.begin(), seen.end(), m.path) != seen.end()) return;
    seen.push_back(m.path);
    out.push_back(m);
  };
  for (const auto& root : roots) {
    if (!std::filesystem::is_directory(root)) continue;
    if (auto self = classify_dir(root)) push_unique(*self);
    std::error_code ec;
    for (const auto& entry : std::filesystem::directory_iterator(root, ec)) {
      if (ec) break;
      if (!entry.is_directory()) continue;
      const std::string fname = entry.path().filename().string();
      if (!fname.empty() && fname[0] == '.') continue;
      if (auto m = classify_dir(entry.path())) push_unique(*m);
    }
  }
  std::sort(out.begin(), out.end(), [](const DiscoveredModel& a, const DiscoveredModel& b) {
    return a.name < b.name;
  });
  return out;
}

struct Runtime {
  nn::Context ctx;
  std::mutex mu;
  std::vector<std::filesystem::path> scan_roots;

  // Chat slot
  struct ChatSlot {
    bool loaded = false;
    std::string name;
    std::string path;
    std::string kind;  // qwen4, causal, bert
    int max_seq_len = 0;
    llm::ChatWrap default_wrap = llm::ChatWrap::Dialogue;
    bool default_thinking = true;
    std::string default_effort;
    std::unique_ptr<llm::Tokenizer> tok;
    std::unique_ptr<nn::Transformer::Loaded> dense_loaded;
    std::unique_ptr<llm::Generator> dense_gen;
    std::unique_ptr<llm::qwen4::Model> qwen4;
    std::vector<llm::ChatTurn> turns;
    std::mt19937 rng{1};
  } chat;

  // STT slot
  struct SttSlot {
    bool loaded = false;
    std::string name;
    std::string path;
    std::unique_ptr<llm::whisper::Model> whisper;
  } stt;

  // TTS slot
  struct TtsSlot {
    bool loaded = false;
    std::string name;
    std::string path;
    std::string kind;  // qwen3_tts, codec
    int sample_rate = llm::speech::kSampleRate;
    std::vector<std::string> speakers;
    std::vector<std::string> languages;
    std::unique_ptr<llm::qwen3_tts::Model> qwen_tts;
    std::unique_ptr<nn::Transformer::Loaded> codec_loaded;
    std::mt19937 rng{1};
  } tts;

  std::optional<llm::ChatWrap> cli_wrap;
  bool cli_thinking = true;
  std::string cli_effort;

  void unload_chat() {
    chat.loaded = false;
    chat.name.clear();
    chat.path.clear();
    chat.kind.clear();
    chat.max_seq_len = 0;
    chat.turns.clear();
    chat.dense_gen.reset();
    chat.dense_loaded.reset();
    chat.qwen4.reset();
    chat.tok.reset();
  }

  void unload_stt() {
    stt.loaded = false;
    stt.name.clear();
    stt.path.clear();
    stt.whisper.reset();
  }

  void unload_tts() {
    tts.loaded = false;
    tts.name.clear();
    tts.path.clear();
    tts.kind.clear();
    tts.speakers.clear();
    tts.languages.clear();
    tts.qwen_tts.reset();
    tts.codec_loaded.reset();
  }

  void load_chat(const std::filesystem::path& dir) {
    auto tok = llm::Tokenizer::load_directory(dir);
    std::unique_ptr<llm::qwen4::Model> q4;
    std::unique_ptr<nn::Transformer::Loaded> dense_loaded;
    std::unique_ptr<llm::Generator> dense_gen;
    std::string kind = "causal";
    int max_seq = 0;
    llm::ChatWrap wrap = cli_wrap.value_or(llm::ChatWrap::Dialogue);

    if (llm::qwen4::is_qwen4_directory(dir)) {
      q4 = llm::qwen4::Model::load(ctx, dir);
      kind = "qwen4";
      max_seq = q4->max_seq_len();
      if (!cli_wrap) wrap = llm::ChatWrap::Qwen4;
    } else {
      const std::filesystem::path model_path = dir / "model.bin";
      if (!std::filesystem::is_regular_file(model_path)) throw std::runtime_error("model");
      dense_loaded = std::make_unique<nn::Transformer::Loaded>(
          nn::Transformer::load(ctx, model_path, nn::LoadMode::Inference));
      const auto& tc = std::get<nn::TransformerConfig>(dense_loaded->model.network().config());
      if (!tc.causal) kind = "bert";
      max_seq = tc.max_seq_len;
      dense_gen = std::make_unique<llm::Generator>(ctx, dense_loaded->model, *tok);
    }

    unload_chat();
    chat.loaded = true;
    chat.name = dir.filename().empty() ? dir.string() : dir.filename().string();
    chat.path = dir.string();
    chat.kind = kind;
    chat.max_seq_len = max_seq;
    chat.default_wrap = wrap;
    chat.default_thinking = cli_thinking;
    chat.default_effort = cli_effort;
    chat.tok = std::move(tok);
    chat.qwen4 = std::move(q4);
    chat.dense_loaded = std::move(dense_loaded);
    chat.dense_gen = std::move(dense_gen);
  }

  void load_stt(const std::filesystem::path& dir) {
    auto w = llm::whisper::Model::load(ctx, dir);
    unload_stt();
    stt.loaded = true;
    stt.name = dir.filename().empty() ? dir.string() : dir.filename().string();
    stt.path = dir.string();
    stt.whisper = std::move(w);
  }

  void load_tts(const std::filesystem::path& dir) {
    if (llm::qwen3_tts::is_qwen3_tts_directory(dir)) {
      auto qt = llm::qwen3_tts::Model::load(ctx, dir);
      unload_tts();
      tts.loaded = true;
      tts.name = dir.filename().empty() ? dir.string() : dir.filename().string();
      tts.path = dir.string();
      tts.kind = "qwen3_tts";
      tts.sample_rate = qt->sample_rate();
      tts.speakers = qt->speakers();
      tts.languages = qt->languages();
      tts.qwen_tts = std::move(qt);
      return;
    }
    const std::filesystem::path mp = std::filesystem::is_regular_file(dir) ? dir : (dir / "model.bin");
    if (!std::filesystem::is_regular_file(mp)) throw std::runtime_error("model");
    auto loaded = std::make_unique<nn::Transformer::Loaded>(
        nn::Transformer::load(ctx, mp, nn::LoadMode::Inference));
    const auto& tc = std::get<nn::TransformerConfig>(loaded->model.network().config());
    if (!tc.causal) throw std::runtime_error("causal");
    if (tc.vocab_size < llm::speech::kVocab) throw std::runtime_error("vocab");
    unload_tts();
    tts.loaded = true;
    tts.name = dir.filename().empty() ? dir.string() : dir.filename().string();
    tts.path = dir.string();
    tts.kind = "codec";
    tts.sample_rate = llm::speech::kSampleRate;
    tts.codec_loaded = std::move(loaded);
  }

  void load_auto(const std::filesystem::path& dir, const std::string& explicit_slot = "") {
    if (explicit_slot == "chat") {
      load_chat(dir);
      return;
    }
    if (explicit_slot == "stt") {
      load_stt(dir);
      return;
    }
    if (explicit_slot == "tts") {
      load_tts(dir);
      return;
    }
    const auto classified = classify_dir(dir);
    if (!classified) throw std::runtime_error("unrecognized model directory");
    if (classified->slot == "chat") load_chat(dir);
    else if (classified->slot == "stt") load_stt(dir);
    else if (classified->slot == "tts") load_tts(dir);
    else throw std::runtime_error("unsupported model slot");
  }

  std::string info_json() const {
    std::ostringstream oss;
    oss << "{\"chat\":{\"loaded\":" << (chat.loaded ? "true" : "false")
        << ",\"name\":" << webui::json_escape(chat.name)
        << ",\"path\":" << webui::json_escape(chat.path)
        << ",\"kind\":" << webui::json_escape(chat.kind)
        << ",\"max_seq_len\":" << chat.max_seq_len
        << ",\"template\":" << webui::json_escape(wrap_name(chat.default_wrap))
        << ",\"thinking\":" << (chat.default_thinking ? "true" : "false")
        << ",\"reasoning_effort\":" << webui::json_escape(chat.default_effort)
        << ",\"turns\":" << chat.turns.size()
        << "},\"stt\":{\"loaded\":" << (stt.loaded ? "true" : "false")
        << ",\"name\":" << webui::json_escape(stt.name)
        << ",\"path\":" << webui::json_escape(stt.path)
        << "},\"tts\":{\"loaded\":" << (tts.loaded ? "true" : "false")
        << ",\"name\":" << webui::json_escape(tts.name)
        << ",\"path\":" << webui::json_escape(tts.path)
        << ",\"kind\":" << webui::json_escape(tts.kind)
        << ",\"sample_rate\":" << tts.sample_rate
        << ",\"speakers\":" << webui::json_string_array(tts.speakers)
        << ",\"languages\":" << webui::json_string_array(tts.languages) << "}}";
    return oss.str();
  }

  webui::Response handle(const webui::Request& req, const std::string& page) {
    if (req.method == "GET" && (req.path == "/" || req.path == "/index.html")) {
      return webui::html_ok(page);
    }
    if (req.method == "GET" && req.path == "/api/info") {
      std::lock_guard<std::mutex> lk(mu);
      return webui::json_ok(info_json());
    }
    if (req.method == "GET" && req.path == "/api/models") {
      const auto models = scan_models_dirs(scan_roots);
      std::ostringstream oss;
      oss << "{\"models\":[";
      for (size_t i = 0; i < models.size(); ++i) {
        if (i) oss << ',';
        oss << "{\"name\":" << webui::json_escape(models[i].name)
            << ",\"path\":" << webui::json_escape(models[i].path)
            << ",\"kind\":" << webui::json_escape(models[i].kind)
            << ",\"slot\":" << webui::json_escape(models[i].slot) << "}";
      }
      oss << "]}";
      return webui::json_ok(oss.str());
    }
    if (req.method == "POST" && req.path == "/api/load") {
      llm_example::Json j;
      try {
        j = llm_example::parse_json(req.body);
      } catch (...) {
        return webui::json_error(400, "invalid json");
      }
      const auto* p = j.find("path");
      if (!p || p->kind != llm_example::Json::Kind::String || p->s.empty()) {
        return webui::json_error(400, "path is required");
      }
      std::string slot;
      if (const auto* s = j.find("slot"); s && s->kind == llm_example::Json::Kind::String) slot = s->s;
      std::lock_guard<std::mutex> lk(mu);
      try {
        load_auto(p->s, slot);
      } catch (const std::exception& err) {
        return webui::json_error(400, err.what());
      }
      return webui::json_ok(info_json());
    }
    if (req.method == "POST" && req.path == "/api/unload") {
      llm_example::Json j;
      try {
        j = llm_example::parse_json(req.body);
      } catch (...) {
        return webui::json_error(400, "invalid json");
      }
      const auto* s = j.find("slot");
      if (!s || s->kind != llm_example::Json::Kind::String) return webui::json_error(400, "slot is required");
      std::lock_guard<std::mutex> lk(mu);
      if (s->s == "chat") unload_chat();
      else if (s->s == "stt") unload_stt();
      else if (s->s == "tts") unload_tts();
      else return webui::json_error(400, "unknown slot");
      return webui::json_ok(info_json());
    }
    if (req.method == "POST" && req.path == "/api/reset") {
      std::lock_guard<std::mutex> lk(mu);
      chat.turns.clear();
      return webui::json_ok("{\"ok\":true}");
    }
    if (req.method == "POST" && req.path == "/api/chat") {
      llm_example::Json j;
      try {
        j = llm_example::parse_json(req.body);
      } catch (...) {
        return webui::json_error(400, "invalid json");
      }
      const auto* msg_j = j.find("message");
      if (!msg_j || msg_j->kind != llm_example::Json::Kind::String || msg_j->s.empty()) {
        return webui::json_error(400, "message is required");
      }
      std::lock_guard<std::mutex> lk(mu);
      if (!chat.loaded) return webui::json_error(400, "no chat model loaded");

      llm::GenerateConfig cfg;
      cfg.max_new_tokens = 128;
      cfg.temperature = 0.8f;
      cfg.top_k = 40;
      cfg.top_p = 0.9f;
      cfg.repetition_penalty = 1.f;
      cfg.eos_id = chat.tok->eos_id();
      cfg.stop_ids = chat.tok->stop_ids();

      llm::ChatWrap wrap = chat.default_wrap;
      bool thinking = chat.default_thinking;
      std::string effort = chat.default_effort;
      try {
        if (const auto* v = j.find("template"); v && v->kind == llm_example::Json::Kind::String) {
          wrap = parse_wrap(v->s);
        }
        if (const auto* v = j.find("thinking"); v && v->kind == llm_example::Json::Kind::Bool) thinking = v->b;
        if (const auto* v = j.find("reasoning_effort"); v && v->kind == llm_example::Json::Kind::String) {
          effort = v->s;
        }
        if (const auto* v = j.find("max_new_tokens"); v && v->kind == llm_example::Json::Kind::Number) {
          cfg.max_new_tokens = static_cast<int>(v->n);
        }
        if (const auto* v = j.find("temperature"); v && v->kind == llm_example::Json::Kind::Number) {
          cfg.temperature = static_cast<float>(v->n);
        }
        if (const auto* v = j.find("top_k"); v && v->kind == llm_example::Json::Kind::Number) {
          cfg.top_k = static_cast<int>(v->n);
        }
        if (const auto* v = j.find("top_p"); v && v->kind == llm_example::Json::Kind::Number) {
          cfg.top_p = static_cast<float>(v->n);
        }
        if (const auto* v = j.find("repetition_penalty"); v && v->kind == llm_example::Json::Kind::Number) {
          cfg.repetition_penalty = static_cast<float>(v->n);
        }
        if (const auto* v = j.find("seed"); v && v->kind == llm_example::Json::Kind::Number) {
          chat.rng.seed(static_cast<uint32_t>(static_cast<int>(v->n)));
        }
      } catch (const std::exception& err) {
        return webui::json_error(400, err.what());
      }
      if (llm::chat_uses_chatml(wrap)) cfg.encode_options = llm::EncodeOptions{};

      std::vector<llm::ChatTurn> kept = chat.turns;
      for (;;) {
        const auto ids =
            llm::chat_prompt_ids(*chat.tok, kept, msg_j->s, wrap, thinking, effort, cfg.encode_options);
        if (ids.size() + static_cast<size_t>(cfg.max_new_tokens) <= static_cast<size_t>(chat.max_seq_len)) break;
        if (kept.empty()) return webui::json_error(400, "max_seq_len");
        kept.erase(kept.begin());
      }

      const auto t0 = std::chrono::steady_clock::now();
      std::string reply;
      if (chat.qwen4) {
        const auto ids =
            llm::chat_prompt_ids(*chat.tok, kept, msg_j->s, wrap, thinking, effort, cfg.encode_options);
        reply = chat.qwen4->generate_ids(*chat.tok, ids, cfg, chat.rng);
      } else {
        reply = chat.dense_gen->generate(llm::chat_prompt(kept, msg_j->s, wrap, thinking, effort), cfg, chat.rng);
      }
      reply = llm::chat_cut_reply(std::move(reply), wrap);
      chat.turns = std::move(kept);
      chat.turns.push_back(llm::ChatTurn{msg_j->s, reply});
      const std::string shown = llm::chat_shown_reply(reply, wrap);
      const auto ms =
          std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count();
      const webui::SplitReply split = webui::split_thought_and_reply(shown);

      std::ostringstream oss;
      oss << "{\"reply\":" << webui::json_escape(split.content)
          << ",\"raw_reply\":" << webui::json_escape(shown)
          << ",\"thought\":" << webui::json_escape(split.thought)
          << ",\"turns\":" << chat.turns.size()
          << ",\"elapsed_ms\":" << ms << "}";
      return webui::json_ok(oss.str());
    }
    if (req.method == "POST" && req.path == "/api/transcribe") {
      if (req.body.empty()) return webui::json_error(400, "empty audio body");
      std::lock_guard<std::mutex> lk(mu);
      if (!stt.loaded) return webui::json_error(400, "no stt model loaded");
      llm::whisper::Config cfg;
      if (auto v = webui::query_param(req.query, "language"); v && !v->empty()) cfg.language = *v;
      if (auto v = webui::query_param(req.query, "task"); v && !v->empty()) cfg.task = *v;
      if (auto v = webui::query_param(req.query, "max_new_tokens"); v && !v->empty()) {
        cfg.max_new_tokens = std::atoi(v->c_str());
      }
      std::vector<unsigned char> bytes(req.body.begin(), req.body.end());
      llm::speech::Wave wave;
      try {
        wave = llm::speech::read_wav(bytes);
      } catch (const std::exception& err) {
        return webui::json_error(400, err.what());
      }
      const auto t0 = std::chrono::steady_clock::now();
      const std::string text = stt.whisper->transcribe(wave, cfg);
      const auto ms =
          std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count();
      std::ostringstream oss;
      oss << "{\"text\":" << webui::json_escape(text) << ",\"elapsed_ms\":" << ms << "}";
      return webui::json_ok(oss.str());
    }
    if (req.method == "POST" && req.path == "/api/synthesize") {
      llm_example::Json j;
      try {
        j = llm_example::parse_json(req.body);
      } catch (...) {
        return webui::json_error(400, "invalid json");
      }
      const auto* txt_j = j.find("text");
      if (!txt_j || txt_j->kind != llm_example::Json::Kind::String || txt_j->s.empty()) {
        return webui::json_error(400, "text is required");
      }
      std::lock_guard<std::mutex> lk(mu);
      if (!tts.loaded) return webui::json_error(400, "no tts model loaded");
      const auto t0 = std::chrono::steady_clock::now();
      llm::speech::Wave wave;
      if (tts.qwen_tts) {
        llm::qwen3_tts::Config rcfg;
        if (const auto* v = j.find("speaker"); v && v->kind == llm_example::Json::Kind::String) rcfg.speaker = v->s;
        if (const auto* v = j.find("language"); v && v->kind == llm_example::Json::Kind::String && !v->s.empty()) {
          rcfg.language = v->s;
        }
        if (const auto* v = j.find("instruct"); v && v->kind == llm_example::Json::Kind::String) rcfg.instruct = v->s;
        if (const auto* v = j.find("max_new_tokens"); v && v->kind == llm_example::Json::Kind::Number) {
          rcfg.max_new_tokens = static_cast<int>(v->n);
        }
        if (const auto* v = j.find("temperature"); v && v->kind == llm_example::Json::Kind::Number) {
          rcfg.temperature = static_cast<float>(v->n);
          rcfg.subtalker_temperature = rcfg.temperature;
        }
        if (const auto* v = j.find("seed"); v && v->kind == llm_example::Json::Kind::Number) {
          tts.rng.seed(static_cast<uint32_t>(static_cast<int>(v->n)));
        }
        wave = tts.qwen_tts->synthesize(txt_j->s, rcfg, tts.rng);
      } else {
        llm::speech::SpeechConfig rcfg;
        rcfg.max_new_tokens = 256;
        rcfg.temperature = 0.f;
        rcfg.top_k = 0;
        rcfg.top_p = 1.f;
        if (const auto* v = j.find("max_new_tokens"); v && v->kind == llm_example::Json::Kind::Number) {
          rcfg.max_new_tokens = static_cast<int>(v->n);
        }
        if (const auto* v = j.find("temperature"); v && v->kind == llm_example::Json::Kind::Number) {
          rcfg.temperature = static_cast<float>(v->n);
        }
        if (const auto* v = j.find("seed"); v && v->kind == llm_example::Json::Kind::Number) {
          tts.rng.seed(static_cast<uint32_t>(static_cast<int>(v->n)));
        }
        wave = llm::speech::synthesize(ctx, tts.codec_loaded->model, txt_j->s, rcfg, tts.rng);
      }
      const auto ms =
          std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count();
      const auto wav = llm::speech::wav_bytes(wave);
      return webui::bytes_ok("audio/wav", wav.data(), wav.size(), {{"X-Elapsed-Ms", std::to_string(ms)}});
    }
    return webui::json_error(404, "not found");
  }
};

void run_self_test() {
  webui::self_test();

  const std::filesystem::path root = std::filesystem::temp_directory_path() / "llm-webui-self-test";
  std::filesystem::remove_all(root);
  const std::filesystem::path chat_dir = root / "tiny-chat";
  const std::filesystem::path tts_dir = root / "tiny-speech";
  std::filesystem::create_directories(chat_dir);
  std::filesystem::create_directories(tts_dir);

  {
    nn::Context ctx;
    // Build a minimal chat checkpoint + tokenizer.bpe.
    const std::vector<std::string> corpus = {"User: hi\nAssistant: hello\n", "User: bye\nAssistant: goodbye\n"};
    auto tok = llm::BpeTokenizer::train(corpus, 265);
    tok->save(chat_dir / "tokenizer.bpe");
    nn::TransformerConfig tc = llm::presets::tiny(tok->vocab_size());
    tc.num_layers = 1;
    tc.d_model = 32;
    tc.num_heads = 2;
    tc.d_ff = 64;
    tc.max_seq_len = 64;
    nn::Transformer model(ctx, tc, 1);
    model.save(chat_dir / "model.bin", nullptr);

    // Build a minimal speech checkpoint.
    nn::TransformerConfig sc = llm::speech::tiny();
    sc.num_layers = 1;
    sc.d_model = 32;
    sc.num_heads = 2;
    sc.d_ff = 64;
    sc.max_seq_len = 128;
    nn::Transformer smodel(ctx, sc, 2);
    smodel.save(tts_dir / "model.bin", nullptr);
  }

  Runtime rt;
  rt.scan_roots.push_back(root);
  const std::string page = webui::unified_page_html();
  webui::Server srv;
  srv.start("127.0.0.1", "0", [&](const webui::Request& req) { return rt.handle(req, page); }, /*quiet=*/true);

  const std::string r_root = webui::http_request_loopback(srv.port(), "GET", "/");
  if (r_root.find("200 OK") == std::string::npos || r_root.find("llm WebUI") == std::string::npos) {
    throw std::runtime_error("webui self-test root");
  }
  const std::string r_models = webui::http_request_loopback(srv.port(), "GET", "/api/models");
  if (r_models.find("tiny-chat") == std::string::npos || r_models.find("tiny-speech") == std::string::npos) {
    throw std::runtime_error("webui self-test models");
  }
  const std::string r_load_chat = webui::http_request_loopback(
      srv.port(), "POST", "/api/load", "{\"path\":" + webui::json_escape(chat_dir.string()) + "}");
  if (r_load_chat.find("200 OK") == std::string::npos || r_load_chat.find("\"loaded\":true") == std::string::npos) {
    throw std::runtime_error("webui self-test load chat");
  }
  const std::string r_chat = webui::http_request_loopback(
      srv.port(), "POST", "/api/chat", "{\"message\":\"hi\",\"max_new_tokens\":4,\"temperature\":0}");
  if (r_chat.find("200 OK") == std::string::npos || r_chat.find("\"turns\":1") == std::string::npos) {
    throw std::runtime_error("webui self-test chat");
  }
  const std::string r_reset = webui::http_request_loopback(srv.port(), "POST", "/api/reset", "{}");
  if (r_reset.find("200 OK") == std::string::npos) throw std::runtime_error("webui self-test reset");

  const std::string r_load_tts = webui::http_request_loopback(
      srv.port(), "POST", "/api/load", "{\"path\":" + webui::json_escape(tts_dir.string()) + "}");
  if (r_load_tts.find("200 OK") == std::string::npos) throw std::runtime_error("webui self-test load tts");

  const std::string r_tts = webui::http_request_loopback(
      srv.port(), "POST", "/api/synthesize", "{\"text\":\"hi\",\"max_new_tokens\":4,\"temperature\":0}");
  if (r_tts.find("200 OK") == std::string::npos || r_tts.find("RIFF") == std::string::npos ||
      r_tts.find("WAVE") == std::string::npos) {
    throw std::runtime_error("webui self-test synthesize");
  }

  srv.stop();
  std::filesystem::remove_all(root);
}

}  // namespace

int main(int argc, char** argv) {
  tcp_stream::ignore_sigpipe();
  try {
    if (argc >= 2) {
      const std::string_view first = argv[1];
      if (first == "--help" || first == "-h") {
        usage();
        return 0;
      }
      if (first == "self-test") {
        if (argc != 2) {
          usage();
          return 2;
        }
        run_self_test();
        std::puts("ok");
        return 0;
      }
    }

    std::string host = "127.0.0.1";
    std::string port = "8080";
    std::vector<std::filesystem::path> models_dirs;
    std::vector<std::filesystem::path> preload_auto;
    std::optional<std::filesystem::path> preload_chat;
    std::optional<std::filesystem::path> preload_stt;
    std::optional<std::filesystem::path> preload_tts;
    std::optional<llm::ChatWrap> cli_wrap;
    bool cli_thinking = true;
    std::string cli_effort;
    llm::PlacementConfig placement;

    for (int i = 1; i < argc; ++i) {
      const std::string_view flag = argv[i];
      if (flag == "--help" || flag == "-h") {
        usage();
        return 0;
      } else if (flag == "--host") {
        host = need(i, argc, argv);
      } else if (flag == "--port") {
        port = need(i, argc, argv);
      } else if (flag == "--listen") {
        const auto ep = webui::parse_listen(need(i, argc, argv));
        host = ep.host;
        port = ep.port;
      } else if (flag == "--models-dir") {
        models_dirs.emplace_back(need(i, argc, argv));
      } else if (flag == "--model") {
        preload_auto.emplace_back(need(i, argc, argv));
      } else if (flag == "--chat") {
        preload_chat = need(i, argc, argv);
      } else if (flag == "--stt") {
        preload_stt = need(i, argc, argv);
      } else if (flag == "--tts") {
        preload_tts = need(i, argc, argv);
      } else if (flag == "--template") {
        cli_wrap = parse_wrap(need(i, argc, argv));
      } else if (flag == "--thinking") {
        const std::string v = need(i, argc, argv);
        if (v != "on" && v != "off") throw std::runtime_error("thinking");
        cli_thinking = (v == "on");
      } else if (flag == "--reasoning-effort") {
        const std::string v = need(i, argc, argv);
        if (v != "xhigh" && v != "high" && v != "low" && v != "off") throw std::runtime_error("reasoning_effort");
        cli_effort = v;
      } else if (flag == "--cuda-layers") {
        placement.cuda_layers = llm::parse_cuda_layers_arg(need(i, argc, argv));
      } else if (flag == "--gpu-memory-mb") {
        placement.gpu_memory_limit_mb = llm::parse_gpu_memory_mb_arg(need(i, argc, argv));
      } else if (flag == "--activation-dtype") {
        placement.activation_dtype = llm::parse_activation_dtype_arg(need(i, argc, argv));
      } else {
        throw std::runtime_error(argv[i]);
      }
    }

    Runtime rt;
    llm::configure_context(rt.ctx, placement, /*for_training=*/false);
    rt.cli_wrap = cli_wrap;
    rt.cli_thinking = cli_thinking;
    rt.cli_effort = cli_effort;
    if (models_dirs.empty() && preload_auto.empty() && !preload_chat && !preload_stt && !preload_tts) {
      models_dirs.emplace_back(".");
    }
    rt.scan_roots = std::move(models_dirs);

    for (const auto& p : preload_auto) rt.load_auto(p);
    if (preload_chat) rt.load_chat(*preload_chat);
    if (preload_stt) rt.load_stt(*preload_stt);
    if (preload_tts) rt.load_tts(*preload_tts);

    const std::string page = webui::unified_page_html();
    webui::Server server;
    server.run_blocking(host, port, [&](const webui::Request& req) { return rt.handle(req, page); });
    return 0;
  } catch (const std::exception& err) {
    std::fprintf(stderr, "webui: %s\n", err.what());
    return 1;
  }
}
