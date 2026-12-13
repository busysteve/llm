#pragma once

#include "llm/tokenizer.hpp"

#include <cstdint>
#include <optional>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace llm {

// Byte-level BPE from a Hugging Face directory: tokenizer.json or tiktoken.model,
// and when present tokenizer_config.json and generation_config.json. Ids stay in
// file order. Tokenizer::load still reads LPB1 only.
class HfTokenizer : public Tokenizer {
 public:
  static std::unique_ptr<HfTokenizer> load(const std::filesystem::path& dir);
  static void copy_directory(const std::filesystem::path& from, const std::filesystem::path& to);

  int vocab_size() const override;
  std::vector<int32_t> encode(std::string_view text, EncodeOptions opt = {}) const override;
  std::string decode(const std::vector<int32_t>& ids) const override;
  int32_t bos_id() const override;
  int32_t eos_id() const override;
  int32_t pad_id() const override;
  bool add_bos_default() const override;
  bool add_eos_default() const override;
  std::vector<int32_t> stop_ids() const override;
  bool has_token(int32_t id) const override;
  bool supports_model_vocab(int model_vocab) const override { return model_vocab >= vocab_size_; }
  void save(const std::filesystem::path& path) const override;

 private:
  enum class Pretok { Gpt2, Llama3, Qwen, Qwen35 };

  struct Added {
    std::string content;
    int32_t id = 0;
    bool lstrip = false;
    bool rstrip = false;
    bool single_word = false;
  };

  struct Hit {
    int32_t id = 0;
    size_t end = 0;
  };

  HfTokenizer() = default;

  std::optional<Hit> match_special(std::string_view text, size_t at) const;
  void encode_gap(std::string_view gap, std::vector<int32_t>& ids) const;
  std::vector<int32_t> bpe_piece(std::string_view piece) const;
  std::vector<int32_t> tiktoken_piece(std::string_view piece) const;

  int vocab_size_ = 0;
  int32_t bos_id_ = -1;
  int32_t eos_id_ = -1;
  int32_t pad_id_ = -1;
  bool is_tiktoken_ = false;
  bool normalize_nfc_ = false;
  bool add_bos_ = false;
  bool add_eos_ = false;
  bool add_prefix_space_ = false;
  bool strip_prefix_space_ = false;
  bool ignore_merges_ = false;
  bool has_lstrip_ = false;
  Pretok pretok_ = Pretok::Gpt2;
  std::vector<int32_t> stop_ids_;
  std::unordered_map<std::string, int32_t> vocab_;
  std::unordered_map<std::string, int32_t> tiktoken_ranks_;
  std::vector<std::string> id_to_token_;
  std::vector<char> is_added_;
  int32_t byte_syms_[256] = {};
  std::vector<int32_t> sym_to_vocab_;
  struct MergeTarget {
    int rank = 0;
    int32_t merged_sym = -1;
  };
  std::unordered_map<uint64_t, MergeTarget> merge_id_rank_;
  std::vector<Added> added_;
  std::vector<size_t> added_by_byte_[256];
};

}  // namespace llm
