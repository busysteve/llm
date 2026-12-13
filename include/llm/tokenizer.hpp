#pragma once

#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace llm {

struct EncodeOptions {
  bool add_bos = false;
  bool add_eos = false;
  bool allow_special = true;
};

class Tokenizer {
 public:
  virtual ~Tokenizer() = default;

  virtual int vocab_size() const = 0;
  virtual std::vector<int32_t> encode(std::string_view text, EncodeOptions opt = {}) const = 0;
  virtual std::string decode(const std::vector<int32_t>& ids) const = 0;
  virtual int32_t bos_id() const = 0;
  virtual int32_t eos_id() const = 0;
  virtual int32_t pad_id() const = 0;
  // LPB1 returns false. A Hugging Face tokenizer reads tokenizer_config.json.
  virtual bool add_bos_default() const { return false; }
  virtual bool add_eos_default() const { return false; }
  // Empty means generation stops on eos_id only.
  virtual std::vector<int32_t> stop_ids() const { return {}; }
  virtual bool has_token(int32_t id) const { return id >= 0 && id < vocab_size(); }
  virtual bool supports_model_vocab(int model_vocab) const { return model_vocab == vocab_size(); }
  std::vector<int32_t> unavailable_ids(int model_vocab) const;

  virtual void save(const std::filesystem::path& path) const = 0;

  static std::unique_ptr<Tokenizer> load(const std::filesystem::path& path);
  static std::unique_ptr<Tokenizer> load_directory(const std::filesystem::path& dir);
  static void copy_directory(const std::filesystem::path& from, const std::filesystem::path& to);
};

}  // namespace llm
