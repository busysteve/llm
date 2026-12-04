#include "llm/generate.hpp"

#include "nn/index_tensor.hpp"

#include <algorithm>
#include <cstddef>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <utility>
#include <variant>
#include <vector>

namespace llm {
namespace {

void validate(const GenerateConfig& cfg) {
  if (cfg.max_new_tokens < 1) throw std::invalid_argument("max_new_tokens");
  if (!std::isfinite(cfg.temperature) || cfg.temperature < 0.f) throw std::invalid_argument("temperature");
  if (cfg.top_k < 0) throw std::invalid_argument("top_k");
  if (!(cfg.top_p > 0.f && cfg.top_p <= 1.f)) throw std::invalid_argument("top_p");
  if (!std::isfinite(cfg.repetition_penalty) || cfg.repetition_penalty <= 0.f) {
    throw std::invalid_argument("repetition_penalty");
  }
}

void apply_repetition(std::vector<float>& logits, float penalty, const int32_t* seen, size_t n_seen) {
  if (penalty == 1.f || seen == nullptr || n_seen == 0) return;
  std::vector<char> used(logits.size(), 0);
  for (size_t i = 0; i < n_seen; ++i) {
    const int32_t id = seen[i];
    if (id < 0 || static_cast<size_t>(id) >= logits.size()) continue;
    if (used[static_cast<size_t>(id)]) continue;
    used[static_cast<size_t>(id)] = 1;
    float& logit = logits[static_cast<size_t>(id)];
    if (logit > 0.f) logit /= penalty;
    else logit *= penalty;
  }
}

int argmax_id(const std::vector<float>& logits) {
  size_t best = 0;
  float best_val = -std::numeric_limits<float>::infinity();
  for (size_t i = 0; i < logits.size(); ++i) {
    if (logits[i] > best_val) {
      best_val = logits[i];
      best = i;
    }
  }
  return static_cast<int>(best);
}

void mask_top_k(std::vector<float>& logits, int top_k) {
  if (top_k <= 0 || top_k >= static_cast<int>(logits.size())) return;
  std::vector<int> order(logits.size());
  std::iota(order.begin(), order.end(), 0);
  std::nth_element(order.begin(), order.begin() + (top_k - 1), order.end(),
                   [&](int a, int b) { return logits[static_cast<size_t>(a)] > logits[static_cast<size_t>(b)]; });
  std::vector<char> keep(logits.size(), 0);
  for (int i = 0; i < top_k; ++i) keep[static_cast<size_t>(order[static_cast<size_t>(i)])] = 1;
  for (size_t i = 0; i < logits.size(); ++i) {
    if (!keep[i]) logits[i] = -std::numeric_limits<float>::infinity();
  }
}

std::vector<double> softmax_scaled(const std::vector<float>& logits, float temperature) {
  float peak = -std::numeric_limits<float>::infinity();
  for (float value : logits) {
    if (std::isfinite(value) && value > peak) peak = value;
  }
  std::vector<double> probs(logits.size(), 0.0);
  if (!std::isfinite(peak)) return probs;
  const double inv_temp = 1.0 / static_cast<double>(temperature);
  const double peak_d = static_cast<double>(peak);
  double sum = 0.0;
  for (size_t i = 0; i < logits.size(); ++i) {
    if (!std::isfinite(logits[i])) continue;
    const double p = std::exp((static_cast<double>(logits[i]) - peak_d) * inv_temp);
    probs[i] = p;
    sum += p;
  }
  if (sum > 0.0) {
    for (double& p : probs) p /= sum;
  }
  return probs;
}

void mask_top_p(std::vector<double>& probs, float top_p) {
  if (!(top_p < 1.f)) return;
  std::vector<int> order;
  order.reserve(probs.size());
  for (size_t i = 0; i < probs.size(); ++i) {
    if (probs[i] > 0.0) order.push_back(static_cast<int>(i));
  }
  if (order.size() <= 1) return;
  std::sort(order.begin(), order.end(),
            [&](int a, int b) { return probs[static_cast<size_t>(a)] > probs[static_cast<size_t>(b)]; });
  double cumulative = 0.0;
  size_t keep = 0;
  for (; keep < order.size(); ++keep) {
    cumulative += probs[static_cast<size_t>(order[keep])];
    if (cumulative >= static_cast<double>(top_p)) {
      ++keep;
      break;
    }
  }
  for (size_t i = keep; i < order.size(); ++i) probs[static_cast<size_t>(order[i])] = 0.0;
  double sum = 0.0;
  for (size_t i = 0; i < keep; ++i) sum += probs[static_cast<size_t>(order[i])];
  if (sum > 0.0) {
    for (size_t i = 0; i < keep; ++i) probs[static_cast<size_t>(order[i])] /= sum;
  }
}

int sample_id(const std::vector<double>& probs, int fallback, std::mt19937& rng) {
  std::uniform_real_distribution<double> dist(0.0, 1.0);
  const double draw = dist(rng);
  double cumulative = 0.0;
  int last = fallback;
  for (size_t i = 0; i < probs.size(); ++i) {
    if (!(probs[i] > 0.0)) continue;
    last = static_cast<int>(i);
    cumulative += probs[i];
    if (draw <= cumulative) return last;
  }
  return last;
}

int pick_id(std::vector<float> logits, const GenerateConfig& cfg, std::mt19937& rng,
           const int32_t* seen, size_t n_seen) {
  if (!std::isfinite(cfg.repetition_penalty) || cfg.repetition_penalty <= 0.f) {
    throw std::invalid_argument("repetition_penalty");
  }
  apply_repetition(logits, cfg.repetition_penalty, seen, n_seen);
  const int best = argmax_id(logits);
  if (cfg.temperature == 0.f) return best;
  mask_top_k(logits, cfg.top_k);
  std::vector<double> probs = softmax_scaled(logits, cfg.temperature);
  mask_top_p(probs, cfg.top_p);
  return sample_id(probs, best, rng);
}

// Bidirectional blocks have no cache. Each new token is the pad id, which is
// the mask this library trains, and forward scores that position.
std::string generate_masked(nn::Context& ctx, nn::Transformer& model, const Tokenizer& tok,
                            const std::vector<int32_t>& encoded, const GenerateConfig& cfg,
                            std::mt19937& rng, const nn::TransformerConfig& model_cfg,
                            const std::vector<int32_t>& unavailable) {
  const int vocab = model_cfg.vocab_size;
  const int32_t mask_id = tok.pad_id();
  if (mask_id < 0 || mask_id >= vocab) throw std::invalid_argument("mask_token");

  std::vector<int64_t> host(encoded.size());
  for (size_t i = 0; i < encoded.size(); ++i) host[i] = int64_t{encoded[i]};

  std::vector<int32_t> generated;
  std::vector<int32_t> seen = encoded;
  generated.reserve(static_cast<size_t>(cfg.max_new_tokens));
  for (int n = 0; n < cfg.max_new_tokens; ++n) {
    host.push_back(int64_t{mask_id});
    nn::IndexTensor tokens(ctx, {1, static_cast<int>(host.size())});
    tokens.copy_from_host(host.data(), tokens.numel());
    ctx.synchronize();
    const std::vector<float> all = model.forward(tokens).to_host();
    if (all.size() != host.size() * static_cast<size_t>(vocab)) {
      throw std::invalid_argument("logits");
    }
    const size_t row = (host.size() - 1) * static_cast<size_t>(vocab);
    std::vector<float> logits(all.begin() + static_cast<std::ptrdiff_t>(row),
                              all.begin() + static_cast<std::ptrdiff_t>(row + static_cast<size_t>(vocab)));
    const int32_t id = static_cast<int32_t>(
        sample_token(std::move(logits), cfg, rng, seen.data(), seen.size(), unavailable));
    host.pop_back();
    if (is_stop_id(cfg, id)) break;
    generated.push_back(id);
    seen.push_back(id);
    host.push_back(int64_t{id});
  }
  return tok.decode(generated);
}

}  // namespace

int sample_token(std::vector<float> logits, const GenerateConfig& cfg, std::mt19937& rng,
                 const int32_t* seen, size_t n_seen, const std::vector<int32_t>& unavailable) {
  for (int32_t id : unavailable) logits.at(static_cast<size_t>(id)) = -std::numeric_limits<float>::infinity();
  if (logits.empty() || unavailable.size() >= logits.size()) throw std::invalid_argument("logits");
  const int id = pick_id(std::move(logits), cfg, rng, seen, n_seen);
  if (std::find(unavailable.begin(), unavailable.end(), id) != unavailable.end()) {
    throw std::invalid_argument("logits");
  }
  return id;
}

Generator::Generator(nn::Context& ctx, nn::Transformer& model, const Tokenizer& tok)
    : ctx_(&ctx), model_(&model), tok_(&tok),
      unavailable_(tok.unavailable_ids(std::get<nn::TransformerConfig>(model.network().config()).vocab_size)) {}

std::string Generator::generate(std::string_view prompt, GenerateConfig cfg, std::mt19937& rng) {
  validate(cfg);
  model_->eval();

  if (cfg.stop_ids.empty() && cfg.eos_id == -1) cfg.stop_ids = tok_->stop_ids();
  const EncodeOptions opt = cfg.encode_options.value_or(
      EncodeOptions{tok_->add_bos_default(), tok_->add_eos_default()});
  const std::vector<int32_t> encoded = tok_->encode(prompt, opt);
  if (encoded.empty()) throw std::invalid_argument("prompt");
  if (encoded.size() > static_cast<size_t>(std::numeric_limits<int>::max())) {
    throw std::invalid_argument("max_seq_len");
  }
  const int prompt_len = static_cast<int>(encoded.size());
  if (cfg.max_new_tokens > std::numeric_limits<int>::max() - prompt_len) {
    throw std::invalid_argument("max_seq_len");
  }
  const int t_max = prompt_len + cfg.max_new_tokens;
  const nn::TransformerConfig& model_cfg = std::get<nn::TransformerConfig>(model_->network().config());
  for (int32_t id : cfg.stop_ids) {
    if (!tok_->has_token(id)) throw std::invalid_argument("stop token id");
  }
  if (cfg.eos_id != -1 && !tok_->has_token(cfg.eos_id)) throw std::invalid_argument("eos_id");
  for (int32_t id : encoded) {
    if (!tok_->has_token(id)) throw std::invalid_argument("prompt token id");
  }
  if (t_max > model_cfg.max_seq_len) throw std::invalid_argument("max_seq_len");
  if (!model_cfg.causal) return generate_masked(*ctx_, *model_, *tok_, encoded, cfg, rng, model_cfg, unavailable_);

  std::vector<int64_t> host(encoded.size());
  for (size_t i = 0; i < encoded.size(); ++i) host[i] = int64_t{encoded[i]};
  nn::IndexTensor prompt_ids(*ctx_, {1, prompt_len});
  prompt_ids.copy_from_host(host.data(), prompt_ids.numel());
  ctx_->synchronize();

  nn::Transformer::GenerateState state;
  const nn::Tensor* logits = &model_->prefill(prompt_ids, state, t_max);

  std::vector<int32_t> generated;
  std::vector<int32_t> seen = encoded;
  generated.reserve(static_cast<size_t>(cfg.max_new_tokens));
  nn::IndexTensor next_ids(*ctx_, {1, 1});
  int64_t one = 0;
  for (int n = 0; n < cfg.max_new_tokens; ++n) {
    const int32_t id = static_cast<int32_t>(
        sample_token(logits->to_host(), cfg, rng, seen.data(), seen.size(), unavailable_));
    if (is_stop_id(cfg, id)) break;
    generated.push_back(id);
    seen.push_back(id);
    if (n + 1 == cfg.max_new_tokens) break;

    one = int64_t{id};
    next_ids.copy_from_host(&one, 1);
    ctx_->synchronize();
    logits = &model_->decode_step(next_ids, state);
  }
  return tok_->decode(generated);
}

}  // namespace llm
