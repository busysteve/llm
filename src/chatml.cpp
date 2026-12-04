#include "llm/chatml.hpp"

#include <stdexcept>
#include <utility>

namespace llm {
namespace {

constexpr const char* kStart = "<|im_start|>";
constexpr const char* kEnd = "<|im_end|>";

[[noreturn]] void bad() { throw std::runtime_error("chatml"); }

bool blank_span(const std::string& text, size_t begin, size_t end) {
  for (size_t k = begin; k < end; ++k) {
    const unsigned char c = static_cast<unsigned char>(text[k]);
    if (c != ' ' && c != '\t' && c != '\r') return false;
  }
  return true;
}

bool known_role(const std::string& role) {
  return role == "user" || role == "assistant" || role == "system";
}

bool skip_blank_lines(const std::string& text, size_t& i) {
  bool skipped = false;
  while (i < text.size()) {
    const size_t nl = text.find('\n', i);
    const size_t line_end = nl == std::string::npos ? text.size() : nl;
    if (!blank_span(text, i, line_end)) break;
    skipped = true;
    if (nl == std::string::npos) {
      i = text.size();
      break;
    }
    i = nl + 1;
  }
  return skipped;
}

std::string render_turn(const ChatMLTurn& turn) {
  std::string out;
  out.reserve(turn.role.size() + turn.content.size() + 32);
  out += kStart;
  out += turn.role;
  out.push_back('\n');
  out += turn.content;
  out += kEnd;
  out.push_back('\n');
  return out;
}

}  // namespace

ChatMLCorpus parse_chatml(const std::string& text) {
  const std::string start = kStart;
  const std::string end = kEnd;
  size_t i = 0;
  if (text.size() >= 3 && static_cast<unsigned char>(text[0]) == 0xEF &&
      static_cast<unsigned char>(text[1]) == 0xBB && static_cast<unsigned char>(text[2]) == 0xBF) {
    i = 3;
  }
  skip_blank_lines(text, i);
  if (i >= text.size()) bad();

  ChatMLCorpus corpus;
  while (i < text.size()) {
    ChatMLDocument doc;
    while (i < text.size()) {
      if (text.compare(i, start.size(), start) != 0) bad();
      i += start.size();
      const size_t nl = text.find('\n', i);
      if (nl == std::string::npos) bad();
      std::string role = text.substr(i, nl - i);
      if (!role.empty() && role.back() == '\r') role.pop_back();
      if (!known_role(role)) bad();
      i = nl + 1;
      const size_t at = text.find(end, i);
      if (at == std::string::npos) bad();
      std::string content = text.substr(i, at - i);
      if (content.find(start) != std::string::npos) bad();
      if (!content.empty() && content.back() == '\n') content.pop_back();
      if (!content.empty() && content.back() == '\r') content.pop_back();
      if (content.empty()) bad();
      doc.turns.push_back(ChatMLTurn{std::move(role), std::move(content)});
      i = at + end.size();
      if (i < text.size() && text[i] == '\r') ++i;
      if (i < text.size() && text[i] == '\n') {
        ++i;
      } else if (i != text.size()) {
        bad();
      }
      if (skip_blank_lines(text, i)) break;
    }
    if (doc.turns.empty()) bad();
    for (const ChatMLTurn& turn : doc.turns) {
      doc.text += render_turn(turn);
      if (turn.role == "assistant") ++corpus.turns;
      if (corpus.first_user.empty() && turn.role == "user") corpus.first_user = turn.content;
    }
    corpus.documents.push_back(std::move(doc));
  }
  if (corpus.documents.empty() || corpus.first_user.empty()) bad();
  for (size_t idx = 0; idx < corpus.documents.size(); ++idx) {
    if (idx != 0) corpus.text.push_back('\n');
    corpus.text += corpus.documents[idx].text;
  }
  return corpus;
}

std::string chatml_prompt(const std::string& user) {
  if (user.empty()) bad();
  std::string out;
  out.reserve(user.size() + 48);
  out += kStart;
  out += "user\n";
  out += user;
  out += kEnd;
  out += "\n";
  out += kStart;
  out += "assistant\n";
  return out;
}

std::string cut_chatml_reply(std::string reply) {
  const size_t end = reply.find(kEnd);
  const size_t start = reply.find(kStart);
  size_t cut = std::string::npos;
  if (end != std::string::npos) cut = end;
  if (start != std::string::npos && start < cut) cut = start;
  if (cut != std::string::npos) reply.resize(cut);
  while (!reply.empty() && (reply.back() == '\n' || reply.back() == '\r')) reply.pop_back();
  return reply;
}

}  // namespace llm
