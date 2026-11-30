#pragma once

#include <string>
#include <vector>

namespace llm {

// One ChatML turn. role is user, assistant, or system.
struct ChatMLTurn {
  std::string role;
  std::string content;
};

// text is the canonical document and ends with a newline.
struct ChatMLDocument {
  std::vector<ChatMLTurn> turns;
  std::string text;
};

// documents are the blank-line separated blocks. text joins them with a
// blank line. turns counts assistant roles. first_user is the first user
// content. Throws chatml when the text has no such document.
struct ChatMLCorpus {
  std::vector<ChatMLDocument> documents;
  std::string text;
  std::string first_user;
  size_t turns = 0;
};

// A document is <|im_start|>role, a newline, the text, and <|im_end|>.
// A blank line separates documents. Throws std::runtime_error("chatml").
ChatMLCorpus parse_chatml(const std::string& text);

// <|im_start|>user\n + user + <|im_end|>\n<|im_start|>assistant\n
// An empty user throws chatml.
std::string chatml_prompt(const std::string& user);

// Drops a <|im_end|> or <|im_start|> suffix, then trailing CR and LF.
std::string cut_chatml_reply(std::string reply);

}  // namespace llm
