#include "llm/chatml.hpp"
#include "llm/chat_template.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>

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

}  // namespace

void run_chatml_tests() {
  const std::string file =
      "<|im_start|>user\n"
      "Who rings the bell at dawn?<|im_end|>\n"
      "<|im_start|>assistant\n"
      "The keeper rings the bell at dawn.<|im_end|>\n"
      "\n"
      "<|im_start|>system\n"
      "Be brief.<|im_end|>\n"
      "<|im_start|>user\n"
      "Tell me about keeper.<|im_end|>\n"
      "<|im_start|>assistant\n"
      "The keeper rings the bell at dawn.<|im_end|>\n";
  const llm::ChatMLCorpus corpus = llm::parse_chatml(file);
  CHECK(corpus.documents.size() == 2);
  CHECK(corpus.turns == 2);
  CHECK(corpus.first_user == "Who rings the bell at dawn?");
  CHECK(corpus.documents[0].turns.size() == 2);
  CHECK(corpus.documents[1].turns[0].role == "system");
  CHECK(corpus.documents[1].turns[1].content == "Tell me about keeper.");
  CHECK(corpus.text == file);
  CHECK(llm::parse_chatml(corpus.documents[0].text).documents.size() == 1);

  const std::string crlf = "<|im_start|>user\r\nWho?\r\n<|im_end|>\r\n<|im_start|>assistant\r\nHi.\r\n<|im_end|>\r\n";
  const llm::ChatMLCorpus lines = llm::parse_chatml(crlf);
  CHECK(lines.documents.size() == 1);
  CHECK(lines.first_user == "Who?");
  CHECK(lines.documents[0].turns[1].content == "Hi.");

  const std::string quoted =
      "<|im_start|>user\nSay \"hi\"<|im_end|>\n"
      "<|im_start|>assistant\nLine\n\tand café<|im_end|>\n";
  const llm::ChatMLCorpus raw = llm::parse_chatml(quoted);
  CHECK(raw.documents[0].turns[0].content == "Say \"hi\"");
  CHECK(raw.documents[0].turns[1].content == "Line\n\tand café");

  CHECK(llm::chatml_prompt("Who?") ==
        "<|im_start|>user\nWho?<|im_end|>\n<|im_start|>assistant\n");
  CHECK(llm::cut_chatml_reply("The keeper.<|im_end|>\n<|im_start|>user") == "The keeper.");
  CHECK(llm::cut_chatml_reply("The keeper.\n<|im_start|>user\nnext") == "The keeper.");
  CHECK(llm::cut_chatml_reply("hello") == "hello");

  // Blank lines inside a turn belong to that turn; blank lines outside turns split documents.
  const std::string multipara =
      "\xEF\xBB\xBF"
      "<|im_start|>user\nPara 1.\n\nPara 2.<|im_end|>\n"
      "<|im_start|>assistant\nReply 1.\n\nReply 2.<|im_end|>\n"
      "\n"
      "<|im_start|>user\nSecond?<|im_end|>\n"
      "<|im_start|>assistant\nYes.<|im_end|>\n";
  const llm::ChatMLCorpus mp = llm::parse_chatml(multipara);
  CHECK(mp.documents.size() == 2);
  CHECK(mp.documents[0].turns[0].content == "Para 1.\n\nPara 2.");
  CHECK(mp.documents[0].turns[1].content == "Reply 1.\n\nReply 2.");
  CHECK(mp.documents[1].turns[0].content == "Second?");

  // Chat template helpers: ChatML wrap, cut at offset 0, and insert missing Dialogue space.
  CHECK(llm::chat_uses_chatml(llm::ChatWrap::ChatML));
  CHECK(llm::chat_prompt_prefix(llm::ChatWrap::ChatML).empty());
  CHECK(llm::chat_prompt({}, "Who?", llm::ChatWrap::ChatML) == llm::chatml_prompt("Who?"));
  CHECK(llm::chat_completed_turn("Who?", "The keeper.", llm::ChatWrap::ChatML) ==
        "<|im_start|>user\nWho?<|im_end|>\n<|im_start|>assistant\nThe keeper.<|im_end|>\n");
  CHECK(llm::chat_prompt({{"Who?", "The keeper."}}, "When?", llm::ChatWrap::ChatML) ==
        "<|im_start|>user\nWho?<|im_end|>\n<|im_start|>assistant\nThe keeper.<|im_end|>\n"
        "<|im_start|>user\nWhen?<|im_end|>\n<|im_start|>assistant\n");
  CHECK(llm::chat_cut_reply("The keeper.<|im_end|>\n<|im_start|>user", llm::ChatWrap::ChatML) ==
        "The keeper.");
  CHECK(llm::chat_cut_reply("The keeper.\n<|im_start|>user\nnext", llm::ChatWrap::ChatML) ==
        "The keeper.");
  CHECK(llm::chat_cut_reply("The keeper.\r\n", llm::ChatWrap::ChatML) == "The keeper.");
  CHECK(llm::chat_cut_reply("<|im_start|>user\nhi", llm::ChatWrap::ChatML).empty());
  CHECK(llm::chat_shown_reply(" hi", llm::ChatWrap::ChatML) == " hi");
  CHECK(llm::chat_cut_reply("<|im_start|>user\nhi", llm::ChatWrap::Qwen).empty());
  CHECK(llm::chat_cut_reply("hi\n<|im_start|>user", llm::ChatWrap::Qwen) == "hi");
  CHECK(llm::chat_completed_turn("Hi?", "Hello.", llm::ChatWrap::Dialogue) ==
        "User: Hi?\nAssistant: Hello.\n");
  CHECK(llm::chat_completed_turn("Hi?", " Hello.", llm::ChatWrap::Dialogue) ==
        "User: Hi?\nAssistant: Hello.\n");

  check_runtime([] { llm::parse_chatml(""); }, "chatml");
  check_runtime([] { llm::parse_chatml("The keeper rings the bell.\n"); }, "chatml");
  check_runtime([] { llm::parse_chatml("<|im_start|>user\nWho?"); }, "chatml");
  check_runtime(
      [] {
        llm::parse_chatml("<|im_start|>user\nUnclosed\n<|im_start|>assistant\nHi.<|im_end|>\n");
      },
      "chatml");
  check_runtime([] { llm::parse_chatml("<|im_start|>tool\nHi.<|im_end|>\n"); }, "chatml");
  check_runtime([] { llm::parse_chatml("<|im_start|>assistant\nHi.<|im_end|>\n"); }, "chatml");
  check_runtime([] { llm::chatml_prompt(""); }, "chatml");
}
