#pragma once

#include "llm/tokenizer.hpp"

#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace llm {

// How chat wraps a typed line. Dialogue is User:/Assistant:. Plain is the line
// alone. ChatML is basic ChatML for models trained with --chatml. Qwen is
// basic ChatML, which a Qwen GGUF expects.
enum class ChatWrap { Dialogue, Plain, ChatML, Qwen, Qwen25, Qwen3, Qwen4 };

inline bool chat_uses_chatml(ChatWrap wrap) {
  return wrap == ChatWrap::ChatML || wrap == ChatWrap::Qwen ||
         wrap == ChatWrap::Qwen25 || wrap == ChatWrap::Qwen3 ||
         wrap == ChatWrap::Qwen4;
}

inline std::string_view qwen4_reasoning_effort(bool thinking, std::string_view effort = {}) {
  if (!effort.empty()) {
    if (effort == "xhigh" || effort == "high" || effort == "low" || effort == "off") {
      return effort;
    }
    throw std::invalid_argument("reasoning_effort");
  }
  return thinking ? "high" : "off";
}

inline std::string_view qwen4_trim_ws(std::string_view text) {
  auto is_ws = [](unsigned char c) { return c == ' ' || c == '\t' || c == '\n' || c == '\r'; };
  while (!text.empty() && is_ws(static_cast<unsigned char>(text.front()))) text.remove_prefix(1);
  while (!text.empty() && is_ws(static_cast<unsigned char>(text.back()))) text.remove_suffix(1);
  return text;
}

inline void qwen4_split_reply(std::string_view reply, std::string_view& reasoning, std::string_view& content) {
  constexpr std::string_view kOpen = "<think>";
  constexpr std::string_view kClose = "</think>";
  if (reply.size() >= kOpen.size() && reply.substr(0, kOpen.size()) == kOpen) {
    reply.remove_prefix(kOpen.size());
  }
  const size_t end = reply.rfind(kClose);
  if (end != std::string_view::npos) {
    reasoning = qwen4_trim_ws(reply.substr(0, end));
    content = qwen4_trim_ws(reply.substr(end + kClose.size()));
  } else {
    reasoning = {};
    content = qwen4_trim_ws(reply);
  }
}

inline std::string chat_prompt_prefix(ChatWrap wrap, bool thinking = true, std::string_view effort = {}) {
  if (wrap == ChatWrap::Qwen25) {
    return "<|im_start|>system\nYou are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>\n";
  }
  if (wrap == ChatWrap::Qwen4) {
    std::string text = "<|im_start|>system\nReasoning effort is set to ";
    text.append(qwen4_reasoning_effort(thinking, effort));
    text += ".<|im_end|>\n";
    return text;
  }
  return {};
}

inline std::string_view qwen3_answer(std::string_view reply) {
  const size_t end = reply.rfind("</think>");
  if (end != std::string_view::npos) {
    reply.remove_prefix(end + std::string_view("</think>").size());
    while (!reply.empty() && reply.front() == '\n') reply.remove_prefix(1);
  }
  return reply;
}

inline std::string chat_completed_turn(std::string_view line, std::string_view reply, ChatWrap wrap,
                                       bool thinking = true, std::string_view effort = {}) {
  std::string text;
  if (wrap == ChatWrap::Plain) {
    text.append(line);
    text.append(reply);
    text.push_back('\n');
    return text;
  }
  if (wrap == ChatWrap::Qwen4) {
    std::string_view reasoning;
    std::string_view content;
    qwen4_split_reply(reply, reasoning, content);
    const std::string_view eff = qwen4_reasoning_effort(thinking, effort);
    text += "<|im_start|>user\n";
    text.append(line);
    text += "<|im_end|>\n<|im_start|>assistant\n<think>";
    if (!(eff == "off" && reasoning.empty())) {
      text.append(reasoning);
    }
    text += "</think>";
    text.append(content);
    text += "<|im_end|>\n";
    return text;
  }
  if (chat_uses_chatml(wrap)) {
    text += "<|im_start|>user\n";
    text.append(line);
    text += "<|im_end|>\n<|im_start|>assistant\n";
    text.append(wrap == ChatWrap::Qwen3 ? qwen3_answer(reply) : reply);
    text += "<|im_end|>\n";
    return text;
  }
  text += "User: ";
  text.append(line);
  text += "\nAssistant:";
  if (!reply.empty() && reply.front() != ' ') text.push_back(' ');
  text.append(reply);
  text.push_back('\n');
  return text;
}

inline std::string chat_prompt_suffix(std::string_view line, ChatWrap wrap, bool thinking = true,
                                      std::string_view effort = {}) {
  if (wrap == ChatWrap::Plain) return std::string(line);
  if (wrap == ChatWrap::Qwen4) {
    const std::string_view eff = qwen4_reasoning_effort(thinking, effort);
    std::string text = "<|im_start|>user\n";
    text.append(line);
    text += "<|im_end|>\n<|im_start|>assistant\n<think>";
    if (eff == "off") text += "</think>";
    return text;
  }
  if (chat_uses_chatml(wrap)) {
    std::string text = "<|im_start|>user\n";
    text.append(line);
    text += "<|im_end|>\n<|im_start|>assistant\n";
    if (wrap == ChatWrap::Qwen3 && !thinking) text += "<think>\n\n</think>\n\n";
    return text;
  }
  std::string text = "User: ";
  text.append(line);
  text += "\nAssistant:";
  return text;
}

struct ChatTurn {
  std::string line;
  std::string reply;
};

inline std::string chat_prompt(const std::vector<ChatTurn>& turns, std::string_view line, ChatWrap wrap,
                               bool thinking = true, std::string_view effort = {}) {
  std::string prompt = chat_prompt_prefix(wrap, thinking, effort);
  for (const auto& turn : turns) prompt += chat_completed_turn(turn.line, turn.reply, wrap, thinking, effort);
  prompt += chat_prompt_suffix(line, wrap, thinking, effort);
  return prompt;
}

// Encodes a chat prompt into token ids. For ChatWrap::Qwen4, uses Qwen4's segment
// protocol (scaffolding segments recognize control tokens; user and assistant text
// segments encode literally with allow_special=false so data cannot inject control
// tokens). Other wraps encode chat_prompt() directly.
inline std::vector<int32_t> chat_prompt_ids(const Tokenizer& tok, const std::vector<ChatTurn>& turns,
                                            std::string_view line, ChatWrap wrap, bool thinking = true,
                                            std::string_view effort = {},
                                            std::optional<EncodeOptions> encode_options = std::nullopt) {
  if (wrap != ChatWrap::Qwen4) {
    const EncodeOptions opt = encode_options.value_or(
        chat_uses_chatml(wrap) ? EncodeOptions{} : EncodeOptions{tok.add_bos_default(), tok.add_eos_default()});
    return tok.encode(chat_prompt(turns, line, wrap, thinking, effort), opt);
  }
  const std::string_view eff = qwen4_reasoning_effort(thinking, effort);
  std::vector<int32_t> ids;
  auto push_seg = [&](std::string_view text, bool allow_special) {
    if (text.empty()) return;
    EncodeOptions opt;
    opt.allow_special = allow_special;
    const std::vector<int32_t> seg = tok.encode(text, opt);
    ids.insert(ids.end(), seg.begin(), seg.end());
  };
  push_seg("<|im_start|>system\n", true);
  std::string sys_msg = "Reasoning effort is set to ";
  sys_msg.append(eff);
  sys_msg.push_back('.');
  push_seg(sys_msg, false);
  push_seg("<|im_end|>\n", true);
  for (const auto& turn : turns) {
    push_seg("<|im_start|>user\n", true);
    push_seg(turn.line, false);
    push_seg("<|im_end|>\n", true);
    std::string_view reasoning;
    std::string_view content;
    qwen4_split_reply(turn.reply, reasoning, content);
    push_seg("<|im_start|>assistant\n", true);
    push_seg("<think>", true);
    if (!(eff == "off" && reasoning.empty())) push_seg(reasoning, false);
    push_seg("</think>", true);
    push_seg(content, false);
    push_seg("<|im_end|>\n", true);
  }
  push_seg("<|im_start|>user\n", true);
  push_seg(line, false);
  push_seg("<|im_end|>\n", true);
  push_seg("<|im_start|>assistant\n", true);
  push_seg("<think>", true);
  if (eff == "off") push_seg("</think>", true);
  return ids;
}

inline std::string chat_cut_reply(std::string reply, ChatWrap wrap) {
  if (chat_uses_chatml(wrap)) {
    const size_t end_tok = reply.find("<|im_end|>");
    const size_t next_turn = reply.find("<|im_start|>");
    size_t cut = std::string::npos;
    if (end_tok != std::string::npos) cut = end_tok;
    if (next_turn != std::string::npos && (cut == std::string::npos || next_turn < cut)) cut = next_turn;
    if (cut != std::string::npos) reply.resize(cut);
    while (!reply.empty() && (reply.back() == '\n' || reply.back() == '\r')) reply.pop_back();
    return reply;
  }
  if (wrap == ChatWrap::Dialogue) {
    const size_t cut = reply.find("\nUser:");
    if (cut != std::string::npos) reply.resize(cut);
  }
  return reply;
}

inline std::string chat_shown_reply(std::string_view reply, ChatWrap wrap) {
  if (wrap == ChatWrap::Dialogue && !reply.empty() && reply.front() == ' ') reply.remove_prefix(1);
  return std::string(reply);
}

}  // namespace llm
