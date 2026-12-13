# Code structure

`llm` is the text, the presets, the training loop, the speech codec, and the Whisper loader. `nn` is the tensors, the layers, the transformer, the loss, and AdamW. Public headers under `include/llm/` do not include CUDA, HIP, OpenCL, Metal, or SYCL headers. The static library `llm` links the CMake target `nn` and pthread.

`./build.sh` selects the sibling that supplies `nn`. The marker is a file in that sibling:

| Command | Sibling | Marker |
|---|---|---|
| `./build.sh cuda [N]` | `../nnCUDA` | none of the files below. `N` is the CUDA architecture, default `86` |
| `./build.sh cuda_cpu [N]` | `../nnCUDA_CPU` | `include/nn/place.hpp`. `N` is the CUDA architecture, default `86` |
| `./build.sh opencl` | `../nnCL` | `src/kernels.cl` |
| `./build.sh amd` | `../nnROCm` | `src/elementwise.hip` |
| `./build.sh arc` | `../nnArc` | `src/elementwise.cpp` |
| `./build.sh agx` | `../nnAGX` | `src/kernels.metal` |
| `./build.sh cpu` | `../nnCPU` | `src/thread_pool.cpp` and not `include/nn/place.hpp` |

`add_subdirectory` builds that sibling as `nn_build` with `EXCLUDE_FROM_ALL`, so its tests stay out of this project's `all`. The code structure of `nn` is in that sibling's `docs/code-structure.md`.

## Modules

```mermaid
graph TD
    Examples["examples/*.cpp"] --> Lib["libllm.a"]
    Lib --> Tok
    Lib --> Train
    Lib --> RL
    Lib --> Gen
    Lib --> Speech
    Lib --> Whisper
    Lib --> NN["libnn.a"]

    subgraph Modules["include/llm and src"]
        Tok["tokenizer.hpp<br/>load"]
        Bpe["bpe.hpp / bpe.cpp<br/>train, encode, LPB1"]
        Data["data.hpp / data.cpp<br/>TextDataset"]
        Presets["presets.hpp / presets.cpp<br/>TransformerConfig"]
        Train["train.hpp / train.cpp<br/>Trainer"]
        RL["rl.hpp / rl.cpp<br/>RlTrainer"]
        Gen["generate.hpp / generate.cpp<br/>Generator"]
        Speech["speech.hpp / speech.cpp<br/>WAV, voice codes, transcribe"]
        Whisper["whisper.hpp / whisper.cpp<br/>log-mel, encoder, decoder"]
    end

    Tok --> Bpe
    Train --> Data
    Train --> NN
    RL --> Gen
    RL --> NN
    Gen --> Tok
    Gen --> NN
    Speech --> Gen
    Speech --> NN
    Whisper --> Tok
    Whisper --> NN
    Presets --> NN
```

`BpeTokenizer` trains and loads `LPB1`. `HfTokenizer` loads a Hugging Face `tokenizer.json` byte-level BPE. `Tokenizer::load` reads an LPB1 file. `Tokenizer::load_directory` reads the selected tokenizer from a model directory. Token ids stay on the host until `TextDataset::next` uploads an `nn::IndexTensor`.

| Header | Source | Owns |
|---|---|---|
| `include/llm/tokenizer.hpp` | `Tokenizer::load` is implemented in `src/bpe.cpp` | The abstract tokenizer and `EncodeOptions` |
| `include/llm/chat_template.hpp` | inline in the header | `ChatWrap` and the dialogue, plain, and ChatML prompt helpers |
| `include/llm/bpe.hpp` | `src/bpe.cpp` | Byte-level BPE, merges, and the `LPB1` file |
| `include/llm/hf_tokenizer.hpp` | `src/hf_tokenizer.cpp` | Hugging Face `tokenizer.json` byte-level BPE |
| `include/llm/data.hpp` | `src/data.cpp` | `tokens.bin`, `tokens.meta`, and next-token batches |
| `include/llm/presets.hpp` | `src/presets.cpp` | Preset `nn::TransformerConfig` values and `adamw_groups` |
| `include/llm/train.hpp` | `src/train.cpp` | `learning_rate_at` and `Trainer::fit` |
| `include/llm/rl.hpp` | `src/rl.cpp` | Host `policy_gradient` and `RlTrainer::fit` |
| `include/llm/generate.hpp` | `src/generate.cpp` | `sample_token` and `Generator::generate` |
| `include/llm/chatml.hpp` | `src/chatml.cpp` | ChatML documents, the user prompt, and the reply cut |
| `include/llm/speech.hpp` | `src/speech.cpp` | PCM WAV, in-memory WAV bytes, voice codes, listen and speak prompts, `transcribe`, and `synthesize` |
| `include/llm/whisper.hpp` | `src/whisper.cpp` | Whisper log-mel, the safetensors loader, the encoder, the decoder, and greedy `transcribe` |

`presets.cpp` fills a config. It does not construct a `Transformer`. The caller passes that config to `nn::Transformer`.

## A training step

`Trainer` borrows a `Context`, a `Transformer`, and an `AdamW`. One step reads a batch, runs the trunk, and steps AdamW.

```mermaid
sequenceDiagram
    participant Data as TextDataset
    participant Train as Trainer
    participant Model as nn::Transformer
    participant Loss as sequence_cross_entropy
    participant Adam as AdamW

    Train->>Data: next(batch, seq_len)
    Train->>Model: zero_grad
    Train->>Model: forward(input_ids)
    Train->>Loss: logits, labels, ignore -100
    Loss-->>Train: LossResult
    Train->>Model: backward(grad_logits)
    Train->>Adam: step
```

`fit` repeats that step for `max_steps`. Micro-batches scale the gradient by `1 / grad_accum_steps` before one clip and one `step`. A positive `early_stop_patience` restores the best step, including AdamW moments. A finite `min_loss` of at least 0 keeps the step that reached it. `checkpoint_path` is `Transformer::save` with the AdamW pointer. When `masked_lm` is set, the labels are the original ids at the chosen positions and `-100` elsewhere.

## Generation

`Generator` borrows the same kind of context and model, plus a `Tokenizer`. A causal config prefills the KV cache and samples with `decode_step`. A bidirectional config appends the pad id and reads that position from `forward`.

```mermaid
sequenceDiagram
    participant Gen as Generator
    participant Tok as Tokenizer
    participant Model as nn::Transformer

    Gen->>Tok: encode(prompt)
    alt causal
        Gen->>Model: prefill
        loop new tokens
            Gen->>Model: decode_step
            Gen->>Gen: sample_token
        end
    else bidirectional
        Gen->>Model: forward(prompt + pad)
        Gen->>Gen: sample_token at the pad position
    end
    Gen->>Tok: decode(new ids)
```

`sample_token` runs on the host. Temperature 0 is the argmax. Otherwise the logits are divided by temperature, cut to `top_k` when that value is positive, softmaxed, and nucleus-filtered when `top_p` is below 1.

## Reinforcement learning

`RlTrainer` samples a group of completions from a causal policy, scores them with the caller's reward function, and applies the host policy gradient. `group_size` above 1 uses the reward minus the group mean as the advantage. `kl_coef` above 0 reads a frozen reference `Transformer` that `fit` does not train. `policy_gradient` matches `sequence_cross_entropy` when every advantage is 1 and `kl_coef` is 0.

## Examples and tests

The examples are separate executables. They are not part of `libllm.a`. The training, chat, voice, pipe, and whisper programs link `llm`. `gguf`, `hf`, and `openface` do not.

| Target | Source | Role |
|---|---|---|
| `llm_tests` | `tests/test_bpe.cpp`, `test_hf_tokenizer.cpp`, `test_chatml.cpp`, `test_data.cpp`, `test_train.cpp`, `test_rl.cpp`, `test_speech.cpp`, `test_whisper.cpp` | Tokenizer, Hugging Face tokenizer, ChatML documents, dataset, presets, trainer, generator, policy gradient, speech codec, Whisper |
| `train_tiny` | `examples/train_tiny.cpp` | Acceptance train of `presets::tiny` |
| `train_bench` | `examples/train_bench.cpp` | Time eight steps of `presets::tiny` |
| `train_chat` | `examples/train_chat.cpp` | Train `tiny` and `bert_tiny` on one dialogue tokenizer |
| `train_bert_chat` | `examples/train_bert_chat.cpp` | Train `bert_tiny` and print one reply |
| `train_data` | `examples/train_data.cpp` | Train a preset from files, a directory, or stdin |
| `chat` | `examples/chat.cpp` | Continue a transcript, a plain prompt, or a ChatML prompt |
| `finetune` | `examples/finetune.cpp` | Keep training a checkpoint on a new file list |
| `reinforce` | `examples/reinforce.cpp` | Update a causal checkpoint from a string reward |
| `gguf` | `examples/gguf.cpp` | Convert `model.bin` and GGUF files |
| `hf` | `examples/hf.cpp` | Convert a Hugging Face snapshot to `model.bin` |
| `openface` | `examples/openface.cpp` | Download a witnessed OpenFace snapshot for `hf import` |
| `voice` | `examples/voice.cpp` | Train `speech::tiny`, then transcribe and speak two tones |
| `whisper` | `examples/whisper.cpp` | Transcribe a WAV file with a Whisper snapshot |
| `pipe` | `examples/pipe.cpp` | Stack `stt`, `text`, and `tts` on stdin and stdout, or over TCP |

`gguf` and `hf` read and write checkpoint bytes themselves. They do not go through `Trainer`. `openface` downloads catalog files over HTTPS and does not go through `Trainer`. On a CUDA or CUDA/CPU build, `llm_tests` defines `LLM_NN_CUDA` and reads an `IndexTensor` with `cudaMemcpy`. The OpenCL, ROCm, Arc, AGX, and CPU builds use `IndexTensor::to_host()`.

See also:

- [README.md](../README.md) — build and the preset table
- [USAGE.md](../USAGE.md) — call sequences and file layouts
- [glossary.md](glossary.md) — names used in these modules
