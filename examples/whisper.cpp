#include "llm/speech.hpp"
#include "llm/whisper.hpp"

#include "nn/context.hpp"

#include <cstdio>
#include <cstdlib>
#include <exception>
#include <string>

namespace {

void usage() {
  std::fputs(
      "usage: whisper --model DIR FILE.wav [options]\n"
      "       whisper self-test\n"
      "\n"
      "DIR is a converted Whisper directory from hf import (config.json,\n"
      "tokenizer.json, model.bin) or a Hugging Face Whisper snapshot\n"
      "(model.safetensors or model.safetensors.index.json). The transcript\n"
      "is written to stdout. self-test builds a one-layer snapshot and checks it.\n"
      "\n"
      "  --model DIR\n"
      "  --language CODE        default en, or auto\n"
      "  --task transcribe|translate\n"
      "  --max-new-tokens N     0 uses the remaining decoder positions\n",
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

}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc < 2) {
      usage();
      return 2;
    }
    const std::string first = argv[1];
    if (first == "--help" || first == "-h") {
      usage();
      return 0;
    }
    if (first == "self-test") {
      if (argc != 2) {
        usage();
        return 2;
      }
      nn::Context ctx;
      llm::whisper::self_test(ctx);
      std::puts("ok");
      return 0;
    }

    std::string model;
    std::string wav;
    llm::whisper::Config cfg;
    bool saw_model = false;
    for (int i = 1; i < argc; ++i) {
      const std::string flag = argv[i];
      if (flag == "--model") {
        model = need(i, argc, argv);
        saw_model = true;
      } else if (flag == "--language") {
        cfg.language = need(i, argc, argv);
      } else if (flag == "--task") {
        cfg.task = need(i, argc, argv);
      } else if (flag == "--max-new-tokens") {
        const std::string text = need(i, argc, argv);
        char* end = nullptr;
        const long value = std::strtol(text.c_str(), &end, 10);
        if (end == text.c_str() || (end && *end != '\0') || value < 0 || value > 1000000) {
          throw std::runtime_error("max_new_tokens");
        }
        cfg.max_new_tokens = static_cast<int>(value);
      } else if (!flag.empty() && flag[0] == '-') {
        throw std::runtime_error(flag);
      } else if (!wav.empty()) {
        throw std::runtime_error(flag);
      } else {
        wav = flag;
      }
    }
    if (!saw_model || model.empty() || wav.empty()) {
      usage();
      return 2;
    }
    nn::Context ctx;
    const std::unique_ptr<llm::whisper::Model> loaded = llm::whisper::Model::load(ctx, model);
    const std::string text = loaded->transcribe(llm::speech::read_wav(wav), cfg);
    std::puts(text.c_str());
    return 0;
  } catch (const std::exception& error) {
    std::fprintf(stderr, "whisper: %s\n", error.what());
    return 1;
  }
}
