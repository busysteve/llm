#include "llm/chatml.hpp"

#include <stdexcept>
#include <utility>

namespace llm {
namespace {

constexpr const char* kStart = "<|im_start|>";
constexpr const char* kEnd = "<|im_end|>";

[[noreturn]] void bad() { throw std::runtime_error("chatml"); }

bool blank_line(const std::string& line) {
  for (unsigned char c : line) {
    if (c != ' ' && c != '\t' && c != '\r') return false;
  }
  return true;
}

bool known_role(const std::string& role) {
  return role == "user" || role == "assistant" || role == "system";
}

std::vector<std::string> blocks_of(const std::string& text) {
  std::vector<std::string> blocks;
  std::string current;
  size_t i = 0;
  while (i < text.size()) {
    const size_t nl = text.find('\n', i);
    const bool last = nl == std::string::npos;
    const std::string line = text.substr(i, last ? std::string::npos : nl - i);
    if (blank_line(line)) {
      if (!current.empty()) {
        blocks.push_back(std::move(current));
        current.clear();
      }
    } else {
      current += line;
      if (!last) current.push_back('\n');
    }
    if (last) break;
    i = nl + 1;
  }
  if (!current.empty()) blocks.push_back(std::move(current));
  return blocks;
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

void parse_block(const std::string& block, std::vector<ChatMLTurn>& turns) {
  const std::string start = kStart;
  const std::string end = kEnd;
  size_t i = 0;
  while (i < block.size()) {
    if (block.compare(i, start.size(), start) != 0) bad();
    i += start.size();
    const size_t nl = block.find('\n', i);
    if (nl == std::string::npos) bad();
    std::string role = block.substr(i, nl - i);
    if (!role.empty() && role.back() == '\r') role.pop_back();
    if (!known_role(role)) bad();
    i = nl + 1;
    const size_t at = block.find(end, i);
    if (at == std::string::npos) bad();
    std::string content = block.substr(i, at - i);
    if (!content.empty() && content.back() == '\n') content.pop_back();
    if (!content.empty() && content.back() == '\r') content.pop_back();
    if (content.empty()) bad();
    turns.push_back(ChatMLTurn{std::move(role), std::move(content)});
    i = at + end.size();
    if (i < block.size() && block[i] == '\r') ++i;
    if (i < block.size() && block[i] == '\n') ++i;
    else if (i != block.size()) bad();
  }
  if (turns.empty()) bad();
}

}  // namespace

ChatMLCorpus parse_chatml(const std::string& text) {
  const std::vector<std::string> blocks = blocks_of(text);
  if (blocks.empty()) bad();
  ChatMLCorpus corpus;
  for (const std::string& block : blocks) {
    ChatMLDocument doc;
    parse_block(block, doc.turns);
    for (const ChatMLTurn& turn : doc.turns) {
      doc.text += render_turn(turn);
      if (turn.role == "assistant") ++corpus.turns;
      if (corpus.first_user.empty() && turn.role == "user") corpus.first_user = turn.content;
    }
    corpus.documents.push_back(std::move(doc));
  }
  if (corpus.first_user.empty()) bad();
  for (size_t i = 0; i < corpus.documents.size(); ++i) {
    if (i != 0) corpus.text.push_back('\n');
    corpus.text += corpus.documents[i].text;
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
