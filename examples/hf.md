# How to convert a Hugging Face snapshot

`hf` reads a Hugging Face model directory and writes a transformer `model.bin`. The source is [`hf.cpp`](hf.cpp). It does not link `llm` or a device backend. Configuring the tree still selects `nn`, the same way as the other targets.

```bash
./build.sh cuda       # or opencl, amd, arc, agx, cpu
cmake --build build -j --target hf
./build/hf import snapshot out
./build/hf import snapshot out --context 2048
./build/hf self-test
```

`import` reads `config.json` and either `model.safetensors` or `model.safetensors.index.json`. F32, F16, BF16, F8_E4M3, and F8_E5M2 tensors are supported: for dense, Whisper, and Qwen3-TTS checkpoints, FP8 tensors (including companion `*_scale_inv` / `*_scale` scalar, per-row, or 2D block-wise scales such as Qwen3-FP8) are dequantized and widened to float32; for Qwen4 (`Q4M1`), raw FP8 weights and their scale tensors are preserved directly. The written checkpoint has no optimizer. `LoadMode::Inference` can load it.

This step accepts six families:

| `model_type` | Checkpoint | What is kept |
|---|---|---|
| `qwen4_moe`, `qwen4_moe_text`, `qwen4_exp`, `qwen4` | `Q4M1` v1 | raw BF16/F16/F32/F8_E4M3/F8_E5M2/I64 language-model weights and companion `*_scale_inv`/`*_scale` tensors (4-stream Gated Residual Hyper-Connections, PLE n-gram shards, Gated DeltaNet linear attention, Qwen Sparse Attention + QSA indexer, Sparse MoE + gated shared expert; skips `model.visual.*` and `mtp.*`), plus `tiktoken.model` / `tokenizer.json` and configs for `chat` and `pipe text` |
| `qwen3` | version 3 | grouped-query attention, a head dim other than `d_model / heads`, QK-norm, the file's RoPE base, and its RMSNorm epsilon |
| `qwen2` | version 7 when QKV bias is present, otherwise version 1 or 3 | the three Q, K, and V biases, and no other linear bias |
| `llama` with no `rope_scaling`, no attention bias, and no sliding window | version 1 when the heads are square and the RoPE base is 10000 | separate Q, K, and V, RMSNorm, SwiGLU |
| `whisper` | `WSP1` v1 | encoder and decoder float32 weights (optional `k_proj.bias` and tied `proj_out.weight`), plus `config.json`, `preprocessor_config.json`, `generation_config.json`, and `tokenizer.json` for `whisper` and `pipe stt` |
| `qwen3_tts` | `Q3T1` v1 | interleaved Qwen3 talker and code predictor weights (BF16), folded 12 Hz RVQ codebooks and vocoder decoder weights (F32), plus `tokenizer.json` (synthesized from `vocab.json` + `merges.txt` when absent) and configs for `speech` and `pipe tts` |

Q and K weights are interleaved per head. Hugging Face stores them for rotate-half RoPE. This runtime rotates adjacent pairs, so the weights are rearranged before they are written. Qwen3 Q/K normalization scales and Qwen2 Q/K biases are interleaved the same way. The V bias is copied as stored. `gate_proj` and `up_proj` are packed into `fc1`, gate in the first `d_ff` rows. A tied token table is copied onto `lm_head`. The file still records `tie_embeddings` as false, because this runtime rejects a tied embedding. A later finetune updates those two matrices separately.

`--context N` sets `max_seq_len`. The default is `max_position_embeddings`.

`qwen4` requires `tiktoken.model`, `tokenizer.json`, or `tokenizer-compat/tokenizer.json`. `qwen3`, `qwen2`, and `whisper` require `tokenizer.json` in the snapshot. `llama` requires `tokenizer.model`. The converter copies those files, plus `tokenizer_config.json`, `generation_config.json`, `special_tokens_map.json`, and `vocab.txt` and `chat_template.jinja` when they are present (and `config.json`, `preprocessor_config.json`, `normalizer.json`, `vocab.json`, `merges.txt`, and `added_tokens.json` for `whisper`). It does not parse them. `chat` loads `tiktoken.model` or `tokenizer.json` from the output directory (or loads an unimported Qwen4 snapshot directly) and keeps the Hugging Face ids. A Llama 2 directory still needs `tokenizer.model`, which `chat` does not read yet.

A float32 checkpoint of a 7B model is about 28 GB plus the KV cache. The converter keeps one tensor in flight, then writes the whole `model.bin`.

## Run Qwen from a pinned snapshot

Run these commands from the `llm` directory. `--context` sets the imported checkpoint's context limit. The C++ converter and runtime use the local files. [`openface pull`](openface.md) writes the same snapshot from the OpenFace catalog.

```bash
hf download Qwen/Qwen3-0.6B --revision c1899de289a04d12100db370d81485cdf75e47ca --local-dir qwen3-hf
hf download Qwen/Qwen2.5-0.5B-Instruct --revision 7ae557604adf67be50417f59c2c2f167def9a775 --local-dir qwen25-hf
./build/hf import qwen3-hf qwen3-run --context 2048
./build/hf import qwen25-hf qwen25-run --context 2048
./build/chat --model qwen3-run --template qwen3 --thinking off --once 'Hello'
./build/chat --model qwen25-run --template qwen2.5 --once 'Hello'
# Qwen4 (either converted with hf import or directly from the HF snapshot directory):
./build/hf import qwen4-hf qwen4-run --context 8192
./build/chat --model qwen4-run --template qwen4 --thinking off --once 'Hello'
./build/chat --model qwen4-hf --template qwen4 --reasoning-effort low --once 'What is 2 + 2?'
```

Use `--plain` for completion. The Qwen templates cover user and assistant text turns. Qwen3 and Qwen4 thinking mode defaults to on; Qwen4 also supports `--reasoning-effort xhigh|high|low|off` and encodes user/assistant text with special-token injection disabled. `finetune` and `reinforce` copy the tokenizer and its metadata into their output. The first finetune starts a fresh AdamW. Subsequent runs can resume from its saved optimizer state. See [finetune](finetune.md), [reinforce](reinforce.md), and [GGUF export](gguf.md#share-a-qwen-gguf-on-hugging-face).

### Compare against Transformers

Build `llm_tests` on an available backend. In a Python environment with PyTorch, NumPy and Transformers 4.51.3, run the comparison with the downloaded snapshots.

```bash
cmake --build build -j --target llm_tests
python tests/verify_qwen.py qwen3-hf qwen3-run
python tests/verify_qwen.py qwen25-hf qwen25-run
```

The comparison checks Unicode and ChatML token IDs, both chat history lengths, generation stop IDs, prefill logits, and three cached decode steps. It uses float32 activations where the backend exposes that setting. Raw logits must match at absolute tolerance `1e-3` and relative tolerance `1e-4`. Greedy predictions must match over tokenizer-defined IDs. The official snapshots are required for this comparison.

## What this step rejects

Errors print `hf: <reason>` on stderr and the process exits 1.

| Reason | Meaning |
|---|---|
| `architecture` | `model_type` is not `qwen4_moe`, `qwen4_moe_text`, `qwen4_exp`, `qwen4`, `qwen3`, `qwen2`, `llama`, `whisper`, or `qwen3_tts` |
| `activation` | `hidden_act` is not `silu` |
| `rope` | `rope_scaling` is set, `partial_rotary_factor` is not 1, or the head dim is odd |
| `bias` | `qwen3` or `llama` has `attention_bias` or any linear bias; `qwen2` has a linear bias other than `q_proj`, `k_proj`, and `v_proj`, or those tensors are present while `attention_bias` is false |
| `window` | a sliding window is on |
| `tokenizer` | the family's tokenizer file is missing |
| `dtype` | a tensor is not F32, F16, BF16, F8_E4M3, or F8_E5M2 |
| `moe` | an expert or router tensor is present |
| `tensor` | a weight is missing, duplicated, or the wrong shape |
| `config` | a required hyperparameter is missing or not a positive integer |
| `context` | `--context` is missing or not a positive integer |
| `read` or `write` | a path could not be opened |
| `json` | `config.json` or a safetensors header is not the JSON this tool reads |

Llama 3 RoPE scaling, Mistral, GPT-2, and BERT stop here. Their graphs are not in the checkpoint this tool writes yet. For Qwen2, the converter detects QKV bias tensors when `attention_bias` is absent. A complete set writes version 7. See [Share a Qwen GGUF on Hugging Face](gguf.md#share-a-qwen-gguf-on-hugging-face) to export the result. A Whisper snapshot can be converted with `hf import` into a `WSP1` `model.bin` directory, or loaded in place from its Hugging Face directory by `whisper` and `pipe stt`.

## Check the converter

`hf self-test` builds a tiny sharded Qwen3 snapshot, a single-file Llama snapshot, a Qwen2 snapshot with QKV bias, a Whisper snapshot, a sharded Qwen4 MoE + PLE + Gated DeltaNet + QSA snapshot, and an FP8 Qwen3 snapshot (`F8_E4M3` with 2D `weight_scale_inv` plus `F8_E5M2`). It checks the Q/K interleave, the gate/up pack, a BF16 widen, an F16 widen, FP8 dequantization, a tied `lm_head` copy, the version byte, `Q4M1` header and skipped visual/MTP tensors, and that the Qwen2 file is version 7 with interleaved Q and K biases and a straight V bias. It also checks that Mixtral, Llama 3 scaling, attention bias on Qwen3 and Llama, a Qwen2 output bias, a missing QKV bias, a sliding window, a missing tokenizer, a bad dtype, and an expert tensor on dense models are rejected. It does not need a GPU or a downloaded model.

```bash
./build/hf self-test
```
