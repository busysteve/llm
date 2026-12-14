# Usage

Programmer's guide to the tokenizer in namespace `llm`. Terms are defined in [docs/glossary.md](docs/glossary.md). Headers under `include/llm/` are C++17 and do not include CUDA, HIP, OpenCL, or Metal. Link the CMake target `llm`. It links `nn` and pthread publicly, so a program that links `libllm.a` by hand also needs `nn`, pthread, and the backend libraries that tree was built against (CUDA and cuDNN, OpenCL, hipBLAS and rocBLAS, or Metal and Foundation).

`train` throws `std::invalid_argument("vocab_size")` when `vocab_size` is below 259, does not fit in `int32`, or the corpus runs out of pairs before that vocab is full. `decode` throws `std::invalid_argument("id")` for an id outside `0 .. vocab_size-1`. `load` throws `std::runtime_error` for a missing file, a bad magic, or a file that does not match the layout below.

## Train, encode, decode

Header: `llm/bpe.hpp`

```cpp
#include "llm/bpe.hpp"

std::unique_ptr<llm::BpeTokenizer> tok = llm::BpeTokenizer::train(
    {"to be or not to be", "that is the question"}, /*vocab_size=*/300);

std::vector<int32_t> ids = tok->encode("to be");
std::string text = tok->decode(ids);  // "to be"

llm::EncodeOptions opt;
opt.add_bos = true;
opt.add_eos = true;
ids = tok->encode("to be", opt);  // bos, pieces, eos
text = tok->decode(ids);          // specials contribute no bytes
```

`vocab_size()`, `pad_id()`, `bos_id()`, and `eos_id()` follow one layout:

| Ids | Meaning |
|---|---|
| `0 .. 255` | Raw bytes of the string |
| `256 .. vocab_size - 4` | Merges, in the order they were learned |
| `vocab_size - 3` | pad |
| `vocab_size - 2` | bos |
| `vocab_size - 1` | eos |

`encode` never writes pad. Bos and eos are written only when `EncodeOptions` asks for them. Merges are applied in learn order, lowest rank first, left to right, and a pair does not overlap itself. The same rules are used while training. Pre-tokenization splits each string into maximal runs of one class before any merge: word bytes (ASCII letters, ASCII digits, and bytes 128..255), whitespace (` `, `\t`, `\n`, `\r`, `\v`, `\f`), or anything else (punctuation and the remaining control bytes). Pairs are not counted across a run, and they are not counted across string boundaries. Concatenating the runs restores the original bytes. The `LPB1` file has no flag for this split. A file trained before it must be trained again; `load` still accepts the old layout, but `encode` now splits.

`train` counts pairs on `std::thread::hardware_concurrency()` workers. Each merge then rewrites only the pieces that contain the winning pair and updates those counts. Pass a positive `n_threads` to pick the count; `0` or a negative value uses the hardware count. The workers add the same pair counts, and equal counts keep the smaller `(left, right)` pair, so the learned merges depend only on the corpus and `vocab_size`. `encode` splits a long string across those workers by piece.

`decode(encode(text))` equals `text` when both flags are off, including for empty strings and for bytes that are not UTF-8. Pad, bos, and eos in the middle of an id list are skipped.

## Save and load

```cpp
tok->save("tokenizer.bpe");
std::unique_ptr<llm::Tokenizer> loaded = llm::Tokenizer::load("tokenizer.bpe");
```

`load` returns a `BpeTokenizer` when the magic matches. The file is little-endian. `save` writes a temporary file next to the destination and renames it into place.

| Offset | Type | Field |
|---:|---|---|
| 0 | 4 bytes | Magic `LPB1` |
| 4 | uint32 | `vocab_size` |
| 8 | uint32 | `n_merges` (`vocab_size - 259`) |
| 12 | uint32 | `pad_id` |
| 16 | uint32 | `bos_id` |
| 20 | uint32 | `eos_id` |
| 24 | `n_merges` records | `uint32 left`, `uint32 right`, in learn order |

`left` and `right` are ids that already exist when that merge is learned: a byte, or an earlier merge. They are not pad, bos, or eos.

## Hugging Face tokenizer

Header: `llm/hf_tokenizer.hpp`

`HfTokenizer::load(dir)` reads `tokenizer.json`. Ids stay in that file's order. `Tokenizer::load` still reads an `LPB1` file only, and `HfTokenizer::save` throws `std::runtime_error("tokenizer")`. The pre-tokenizer is the GPT-2, Llama 3, Qwen, or Qwen 3.5 regex in the file. Qwen 3.5 keeps a combining mark in the letter run. The tokenizer accepts NFC normalization for ordinary text. An unsupported regex, normalizer, or decoder throws `tokenizer`. Added tokens match before BPE. `add_bos_default()` and `add_eos_default()` come from `tokenizer_config.json`. Both are false when that file is absent. `EncodeOptions` still wins when the caller sets the flags. `stop_ids()` takes one integer or a list from `generation_config.json` and falls back to the tokenizer EOS when defined.

## Token file

Header: `llm/data.hpp`

`tokens.bin` is a raw little-endian `int32` stream. There is no header inside the bin. The sidecar meta file is UTF-8 text, two lines: `numel`, then `vocab_size`. `write_token_file` ends each line with `\n`.

```cpp
#include "llm/data.hpp"

llm::write_token_file(tokens_bin, meta_path, ids, vocab_size);
llm::TextDataset data(tokens_bin, meta_path);
```

`write_token_file` throws `std::invalid_argument("vocab_size")` when `vocab_size < 1`, and `std::invalid_argument("id")` when an id is negative or `>= vocab_size`. Those checks happen before either file is opened, so a rejected call leaves an existing pair untouched.

`TextDataset` reads both files into host memory. `numel()` and `vocab_size()` return the meta values. `ids()` returns those host ids. The constructor throws `std::runtime_error("token meta")` for a missing meta file or a file that is not those two integers (each `>= 0` for `numel`, `vocab_size` in `1 .. 2^31-1`, and no third line). It throws `std::runtime_error("token read")` for a missing bin, a short read, or a byte length that is not a multiple of 4. It throws `std::runtime_error("numel")` when that length is not `numel` int32s, and `std::runtime_error("vocab_size")` when a stored id is negative or `>= vocab_size`.

`TextDataset(ids, vocab_size)` takes host ids and does not touch the files. It throws `std::invalid_argument("vocab_size")` when `vocab_size < 1`, and `std::invalid_argument("id")` when an id is negative or `>= vocab_size`. `numel()` is `ids.size()`. Both constructors take an optional `eos_id`. The default is `-1`. A value below `-1` or at or above `vocab_size` throws `std::invalid_argument("eos_id")`.

## next()

```cpp
nn::Context ctx;
std::mt19937 rng(1);
llm::Batch batch = data.next(ctx, /*batch_size=*/4, /*seq_len=*/16, rng);
```

`batch.input_ids` and `batch.labels` are `nn::IndexTensor` values of shape `(batch_size, seq_len)` and dtype int64. Storage is contiguous and row-major: element `(n, t)` is at `n * seq_len + t`.

`next` throws `std::invalid_argument("batch_size")` when `batch_size < 1`, `std::invalid_argument("seq_len")` when `seq_len < 1`, and `std::invalid_argument("short corpus")` when `numel < seq_len + 1` or when no legal start remains.

One example needs `seq_len + 1` tokens. The input row is `tokens[s, s + seq_len)` and the label row is `tokens[s + 1, s + seq_len + 1)`. Every label is a real next token. Nothing is written as an ignore index, and there is no padding mask.

With `eos_id` left at `-1`, a start `s` is any offset in `[0, numel - seq_len)`. Each `next` call builds one `std::uniform_int_distribution<int64_t>(0, numel - seq_len - 1)` and draws once per row, row 0 first. Copy the `std::mt19937` before the call and replay that same distribution to get each start.

With `eos_id` in `[0, vocab_size)`, each window stays inside one document. A document runs from the token after the previous eos through the next eos, including that eos. A tail with no eos runs through the last token. Eos may be the last label. The input tokens of the window are the ones before it. A document shorter than `seq_len + 1` contributes no starts. The draw is uniform over the starts that remain, still one distribution per call and row 0 first. The drawn value is an index into those starts. `train_data`, `finetune`, `train_chat`, and `train_bert_chat` pass the tokenizer eos id. `train_tiny` and `train_bench` leave the default.

Each id is widened with `int64_t{id}` and uploaded with `IndexTensor::copy_from_host`. `next` synchronizes the context before it returns, so the device values are ready.

## Document holdout

```cpp
llm::TokenHoldout split = llm::holdout_documents(ids, seq_len, /*fraction=*/0.1f, eos_id);
```

`holdout_documents` cuts on whole documents. A document is defined the same way as a bounded window: through the next `eos_id` when that id is present, and through the end of the array when `eos_id < 0` or the tail has no eos. A document is usable when its length is at least `seq_len + 1`. The valid side is a suffix of documents. Both sides need at least one usable document. Among those cuts, the valid token count closest to `llround(n * fraction)` wins, and a tie keeps the smaller valid side. `train` and `valid` are the two id ranges. `train_files` and `valid_files` count every document on that side. The caller's vector is left as it is. `seq_len < 1`, a `fraction` outside `(0, 1)`, and a stream with no such cut throw `std::runtime_error("short valid")`. One document throws that, including a stream whose `eos_id` is negative. A stream with only one usable document throws it too.

## Presets and AdamW groups

Header: `llm/presets.hpp`

```cpp
nn::TransformerConfig config = llm::presets::tiny(vocab_size);
nn::Transformer model(ctx, config, /*seed=*/1);
std::vector<nn::AdamWGroup> groups = llm::adamw_groups(model, /*weight_decay=*/0.1f);
nn::AdamW opt(std::move(groups), 3e-4f, 0.9f, 0.95f, 1e-8f);
```

Usage, benefits, and applications for each preset type are in [docs/preset-default.md](docs/preset-default.md), [docs/preset-llama.md](docs/preset-llama.md), [docs/preset-qwen.md](docs/preset-qwen.md), [docs/preset-gpt2.md](docs/preset-gpt2.md), [docs/preset-gpt3.md](docs/preset-gpt3.md), and [docs/preset-bert.md](docs/preset-bert.md).

`tiny`, `small`, `mid`, `base`, `base_medium`, `base_large`, `medium`, `large`, `llama_tiny`, `llama_small`, `llama_mid`, `llama_base`, `llama_base_medium`, `llama_base_large`, `llama_medium`, `llama_large`, `qwen_tiny`, `qwen_small`, `qwen_mid`, `qwen_base`, `qwen_base_medium`, `qwen_base_large`, `qwen_medium`, `qwen_large`, `gpt2_tiny`, `gpt2_small`, `gpt2_mid`, `gpt2_base`, `gpt2_base_medium`, `gpt2_base_large`, `gpt2_medium`, `gpt2_large`, `gpt3_tiny`, `gpt3_small`, `gpt3_mid`, `gpt3_base`, `gpt3_base_medium`, `gpt3_base_large`, `gpt3_medium`, `gpt3_large`, `bert_tiny`, `bert_small`, `bert_mid`, `bert_base`, `bert_base_medium`, `bert_base_large`, `bert_medium`, and `bert_large` throw `std::invalid_argument("vocab_size")` when `vocab_size < 1`. Dropout is `0` and `tie_embeddings` is false on every preset. `nn` rejects tied embeddings. `tiny`, `small`, `mid`, `base`, `base_medium`, `base_large`, `medium`, and `large` use learned-absolute positions, LayerNorm, bias off, SwiGLU, and `max_seq_len` 1024. The `llama_*` presets set `positional` to RoPE, which selects RMSNorm and adjacent-pair RoPE on Q and K. The `qwen_*` presets use that RoPE block with head dim 128, fewer KV heads than query heads, QK-norm, RoPE base `1e6`, and RMSNorm epsilon `1e-6`. The `gpt2_*` presets are the GPT-2 block: learned absolute positions, LayerNorm epsilon `1e-5`, GELU (the erf form, not the tanh approximation), `d_ff = 4 * d_model`, bias on every linear, and `max_seq_len` 1024. The `gpt3_*` presets are that dense block with `max_seq_len` 2048. The GPT-3 paper's alternating dense and locally banded sparse attention is not implemented. The `bert_*` presets are that GPT-2 block with `max_seq_len` 512, `causal` false, and `type_vocab_size` 2. `forward(tokens)` fills every segment id with 0. `forward(tokens, type_ids)` supplies the ids. There is no next-sentence head. A learned-position checkpoint does not become a llama or qwen block, and a RoPE checkpoint does not become a GPT block. A BERT checkpoint generates by appending the pad id and reading that position from `forward`. `decode_step` and `prefill` still throw `causal`.

| Preset | `num_layers` | `d_model` | `num_heads` | KV heads | Head dim | `d_ff` | Positions |
|---|---:|---:|---:|---:|---:|---:|---|
| tiny | 4 | 256 | 4 | 4 | 64 | 768 | learned absolute |
| small | 6 | 512 | 8 | 8 | 64 | 1536 | learned absolute |
| mid | 9 | 640 | 10 | 10 | 64 | 1792 | learned absolute |
| base | 12 | 768 | 12 | 12 | 64 | 2048 | learned absolute |
| base_medium | 18 | 768 | 12 | 12 | 64 | 2048 | learned absolute |
| base_large | 20 | 768 | 12 | 12 | 64 | 2048 | learned absolute |
| medium | 24 | 1024 | 16 | 16 | 64 | 2816 | learned absolute |
| large | 36 | 1280 | 20 | 20 | 64 | 3584 | learned absolute |
| llama_tiny | 4 | 256 | 4 | 4 | 64 | 768 | RoPE, RMSNorm |
| llama_small | 6 | 512 | 8 | 8 | 64 | 1536 | RoPE, RMSNorm |
| llama_mid | 9 | 640 | 10 | 10 | 64 | 1792 | RoPE, RMSNorm |
| llama_base | 12 | 768 | 12 | 12 | 64 | 2048 | RoPE, RMSNorm |
| llama_base_medium | 18 | 768 | 12 | 12 | 64 | 2048 | RoPE, RMSNorm |
| llama_base_large | 20 | 768 | 12 | 12 | 64 | 2048 | RoPE, RMSNorm |
| llama_medium | 24 | 1024 | 16 | 16 | 64 | 2816 | RoPE, RMSNorm |
| llama_large | 36 | 1280 | 20 | 20 | 64 | 3584 | RoPE, RMSNorm |
| qwen_tiny | 4 | 256 | 4 | 2 | 128 | 768 | Qwen3 |
| qwen_small | 6 | 512 | 8 | 2 | 128 | 1536 | Qwen3 |
| qwen_mid | 9 | 640 | 10 | 2 | 128 | 1792 | Qwen3 |
| qwen_base | 12 | 768 | 12 | 4 | 128 | 2048 | Qwen3 |
| qwen_base_medium | 18 | 768 | 12 | 4 | 128 | 2048 | Qwen3 |
| qwen_base_large | 20 | 768 | 12 | 4 | 128 | 2048 | Qwen3 |
| qwen_medium | 24 | 1024 | 16 | 4 | 128 | 2816 | Qwen3 |
| qwen_large | 36 | 1280 | 20 | 5 | 128 | 3584 | Qwen3 |
| gpt2_tiny | 4 | 256 | 4 | 4 | 64 | 1024 | GPT-2, context 1024 |
| gpt2_small | 6 | 512 | 8 | 8 | 64 | 2048 | GPT-2, context 1024 |
| gpt2_mid | 9 | 640 | 10 | 10 | 64 | 2560 | GPT-2, context 1024 |
| gpt2_base | 12 | 768 | 12 | 12 | 64 | 3072 | GPT-2, context 1024 |
| gpt2_base_medium | 18 | 768 | 12 | 12 | 64 | 3072 | GPT-2, context 1024 |
| gpt2_base_large | 20 | 768 | 12 | 12 | 64 | 3072 | GPT-2, context 1024 |
| gpt2_medium | 24 | 1024 | 16 | 16 | 64 | 4096 | GPT-2, context 1024 |
| gpt2_large | 36 | 1280 | 20 | 20 | 64 | 5120 | GPT-2, context 1024 |
| gpt3_tiny | 4 | 256 | 4 | 4 | 64 | 1024 | GPT-2 block, context 2048 |
| gpt3_small | 6 | 512 | 8 | 8 | 64 | 2048 | GPT-2 block, context 2048 |
| gpt3_mid | 9 | 640 | 10 | 10 | 64 | 2560 | GPT-2 block, context 2048 |
| gpt3_base | 12 | 768 | 12 | 12 | 64 | 3072 | GPT-2 block, context 2048 |
| gpt3_base_medium | 18 | 768 | 12 | 12 | 64 | 3072 | GPT-2 block, context 2048 |
| gpt3_base_large | 20 | 768 | 12 | 12 | 64 | 3072 | GPT-2 block, context 2048 |
| gpt3_medium | 24 | 1024 | 16 | 16 | 64 | 4096 | GPT-2 block, context 2048 |
| gpt3_large | 36 | 1280 | 20 | 20 | 64 | 5120 | GPT-2 block, context 2048 |
| bert_tiny | 4 | 256 | 4 | 4 | 64 | 1024 | BERT, context 512 |
| bert_small | 6 | 512 | 8 | 8 | 64 | 2048 | BERT, context 512 |
| bert_mid | 9 | 640 | 10 | 10 | 64 | 2560 | BERT, context 512 |
| bert_base | 12 | 768 | 12 | 12 | 64 | 3072 | BERT, context 512 |
| bert_base_medium | 18 | 768 | 12 | 12 | 64 | 3072 | BERT, context 512 |
| bert_base_large | 20 | 768 | 12 | 12 | 64 | 3072 | BERT, context 512 |
| bert_medium | 24 | 1024 | 16 | 16 | 64 | 4096 | BERT, context 512 |
| bert_large | 36 | 1280 | 20 | 20 | 64 | 5120 | BERT, context 512 |

Untied parameter counts at vocab 16000 are tiny 11866624 (11.87M), small 37368832 (37.37M), mid 66871040 (66.87M), base 110335488 (110.34M), base_medium 152821248 (152.82M), base_large 166983168 (166.98M), medium 342198272 (342.20M), and large 773839360 (773.84M). The llama presets are llama_tiny 11602176 (11.60M), llama_small 36837888 (36.84M), llama_mid 66203520 (66.20M), llama_base 109529856 (109.53M), llama_base_medium 152006400 (152.01M), llama_base_large 166165248 (166.17M), llama_medium 341099520 (341.10M), and llama_large 772435200 (772.44M). The qwen presets are qwen_tiny 12127488 (12.13M), qwen_small 38412288 (38.41M), qwen_mid 69154944 (69.15M), qwen_base 118970112 (118.97M), qwen_base_medium 166166784 (166.17M), qwen_base_large 181899008 (181.90M), qwen_medium 366271488 (366.27M), and qwen_large 831426816 (831.43M). The GPT-2 presets are gpt2_tiny 11629696 (11.63M), gpt2_small 35839616 (35.84M), gpt2_mid 65464320 (65.46M), gpt2_base 110434432 (110.43M), gpt2_base_medium 152961664 (152.96M), gpt2_base_large 167137408 (167.14M), gpt2_medium 336144000 (336.14M), and gpt2_large 750677120 (750.68M). The GPT-3 presets are gpt3_tiny 11891840 (11.89M), gpt3_small 36363904 (36.36M), gpt3_mid 66119680 (66.12M), gpt3_base 111220864 (111.22M), gpt3_base_medium 153748096 (153.75M), gpt3_base_large 167923840 (167.92M), gpt3_medium 337192576 (337.19M), and gpt3_large 751987840 (751.99M). The BERT presets are bert_tiny 11499136 (11.50M), bert_small 35578496 (35.58M), bert_mid 65137920 (65.14M), bert_base 110042752 (110.04M), bert_base_medium 152569984 (152.57M), bert_base_large 166745728 (166.75M), bert_medium 335621760 (335.62M), and bert_large 750024320 (750.02M). The GPU notes below are one GPU, full attention, and no activation checkpointing. They were sized for float32 activations. On nnCUDA, nnCL, nnROCm, and nnCPU, training stores retained activations as bfloat16 and keeps parameters, Adam state, and checkpoints in float32, so the activation working set is about half of these notes. nnArc keeps activations in float32.

tiny fits in 12 GB. Suggested batches are `(8, 512)` and `(16, 256)`. small is tight in 12 GB at `(4, 512)`; 24 GB is comfortable. mid is 9 layers at width 640, between small and base, and prefers 24 GB. On a 12 GB GPU keep mid at `T=512` or below. base is a 24 GB target, not a 12 GB target at `T=512`. base-medium is 18 layers at the base width, and base-large is 20 layers at the base width. medium is 24 layers at width 1024, and large is 36 layers at width 1280. base-medium, base-large, medium, and large are past these notes. Keep `T <= 1024` for base, and prefer `T <= 512` on a 12 GB GPU. `gpt2_*` matches that memory class. `gpt3_*` allows `T` up to 2048. Prefer `T <= 512` for `gpt3_base` on a 12 GB GPU. The extra cost is attention, not the longer position table. `bert_*` matches the `gpt2_*` memory class, and its context is 512.

`examples/train_tiny.cpp` trains `presets::tiny` at the byte-level BPE vocab, a few million parameters, so that acceptance run fits easily. That preset stays learned absolute. The walkthrough is [examples/train_tiny.md](examples/train_tiny.md). `examples/train_bench.cpp` times eight steps of that preset at vocab 320, batch 4, and sequence 64, after one warmup step, and prints tokens per second. The walkthrough is [examples/train_bench.md](examples/train_bench.md).

`examples/train_chat.cpp` trains `presets::tiny` and `presets::bert_tiny` on one byte-level BPE tokenizer and four `User:` / `Assistant:` exchanges. It samples one reply from the tiny model and scores one masked token on the BERT model. Each model has its own weights. The walkthrough is [examples/train_chat.md](examples/train_chat.md).

`examples/train_bert_chat.cpp` trains `presets::bert_tiny` on those same four exchanges with masked tokens. It writes `tokenizer.bpe` and a version-6 `model.bin`, loads them with `LoadMode::Inference`, and prints one reply. The mask id is the pad id. The walkthrough is [examples/train_bert_chat.md](examples/train_bert_chat.md).

## Train from a list of books

`examples/train_data.cpp` is the file-list example. It is not part of `llm_tests`. The walkthrough is [examples/train_data.md](examples/train_data.md).

```bash
cmake --build build -j --target train_data
./build/train_data --files books.txt --out run
```

`books.txt` is one path per line. Blank lines and lines whose first character is `#` are ignored. A relative path is resolved from the directory that contains the list. Each file is read in full, trained as its own BPE string, and encoded with eos appended so a book boundary is a token. Pairs do not cross from one file into the next. The raw text is released before the network is built. `--dir DIR` recurses `DIR` and reads every regular file, in lexicographic path order, instead of `--files`. Each of those files is one BPE string with eos appended. Directory symlinks are not followed, and a symbolic link to a file is skipped. `--stdin` reads one document from standard input and omits `--files` and `--dir`. That document is one BPE string with one eos token appended. It can feed a training run or `--tokenize-only`. `--chatml` splits each input on a blank line. Each ChatML document is its own BPE string with its own eos. The default continuation prompt is then the first user turn, `<|im_end|>`, and `<|im_start|>assistant`.

The run writes `run/tokenizer.bpe`, `run/tokens.bin`, `run/tokens.meta`, and `run/model.bin`. `model.bin` is a version-2 façade checkpoint, version 4 for a `qwen-*` preset, version 6 for a `bert-*` preset, or version 8 for a projection-bias block. After training a decoder, the process drops the training context, loads the tokenizer and `model.bin` with `LoadMode::Inference`, and prints a continuation. The default prompt is the opening of the first book. Generation stops on eos. A `bert-*` run trains masked tokens, prints `encoder: masked lm, mask token N`, and returns without sampling. `N` is the pad id. `chat` loads that directory and scores the pad id with `forward`.

```bash
./build/train_data --files books.txt --out run \
  --preset tiny --vocab 4096 --seq-len 256 --batch 4 --steps 1000 \
  --prompt "The morning after"
```

`--preset` is `tiny`, `small`, `mid`, `base`, `base-medium`, `base-large`, `medium`, `large`, or the same width with a `llama-`, `qwen-`, `gpt2-`, `gpt3-`, or `bert-` prefix. The `llama-*` names train the RoPE and RMSNorm block from scratch. The `qwen-*` names train the Qwen3 block from scratch. The `gpt2-*` names train the GPT-2 block from scratch. The `gpt3-*` names train that dense block with context 2048. The `bert-*` names train masked tokens on the bidirectional block with context 512. `--seq-len` must be at most that preset's `max_seq_len` (1024, 2048 for `gpt3-*`, or 512 for `bert-*`). `--layers`, `--d-model`, `--heads`, `--d-ff`, `--max-seq`, `--kv-heads`, and `--head-dim` replace those fields of the selected preset. An omitted flag keeps the preset value. `--seq-len` must be at most `--max-seq` when that flag is set. `--vocab` must be at least 259. Tokenizer training updates the pieces a merge touches, so a vocab of 4096 on several long books is much slower than the GPU steps. `--vocab 1024` is a faster first run. Defaults are `--preset tiny`, `--seq-len 256`, `--batch 4`, which fits a 12 GB GPU. `small` prefers 24 GB. `base` is a 24 GB model; keep the sequence at 512 or below on a smaller card. `mid` is 9 layers at width 640, between `small` and `base`. `base-medium` is 18 layers at the base width, and `base-large` is 20 layers at the base width. `medium` is 24 layers at width 1024, and `large` is 36 layers at width 1280. The same limit applies to every base-width preset, including `base-medium`, `base-large`, and the `gpt2-`, `gpt3-`, and `bert-` names at that width. `--temperature 0` is greedy. `--help` prints the flags. A gpt2 or gpt3 checkpoint is version 2. A bert checkpoint saved by this example is version 6. `gguf llama` rejects GELU, linear bias, bidirectional attention, and a segment table.

`--early-stop N` with `N > 0` holds out a suffix of whole files, trains on the files before that cut, and stops after `N` validation evals with no drop in cross-entropy. A file is the tokens up to and including its eos. Both sides need a file of at least `--seq-len + 1` tokens. The held-out token count is the one closest to `round(n * --valid-fraction)` (default fraction `0.1`), and a tie keeps the smaller held-out side. One file, or only one file that long, fails with `short valid`. The saved checkpoint is that best step. `tokens.bin` stays the full stream. A training window stays inside one file. stderr prints `encoded <N> tokens` and `one pass is <K> steps at batch <B> seq <S>`, where `K` is the training token count divided by `batch * seq_len`, rounded up. With `--early-stop` that count is the train side of the cut. The same one-pass line is printed for `--tokenize-only`, `--resume`, and `--reuse-tokens`. `--early-stop 0` trains on the whole stream and does not evaluate. `--min-loss FLOAT` stops when a step's training loss is at or below `FLOAT` and keeps that step on the whole stream. Omitting `--min-loss` leaves the threshold off. When that threshold stops the run, the saved checkpoint is that step even if `--early-stop` had stored an earlier validation best.

SIGINT or SIGTERM finishes the current update, writes `model.bin` with that step's weights and AdamW moments, prints `stop step N`, and exits before the continuation. A second signal aborts. `--resume` continues that directory. It keeps the tokenizer, the token file, the weights, and the AdamW moments, and it does not encode `--files` or `--dir` again. `--steps` is the total update count. The next update is the checkpoint step plus one, and its learning rate is `learning_rate_at` for that step under the `--lr`, `--warmup`, and `--steps` of this command. A checkpoint that has already reached `--steps` is not trained further. `--lr-new` with `--resume` keeps those weights and moments and starts the warmup and cosine at step 1 under this `--lr`, `--warmup`, and `--steps`. The AdamW step is kept, so the next plain `--resume` still counts from it. Batch windows are drawn again from `--seed`. `--early-stop` patience starts again. `finetune --resume` is a new run: it keeps moments and starts its own schedule at step 1. `--tokenize-only` trains the tokenizer, writes `tokenizer.bpe`, `tokens.bin`, and `tokens.meta`, and exits before the model. It does not write `model.bin`. `--stdin` can supply that text. `--reuse-tokens` is a new `train_data` run on the tokenizer and token file already in `--out`. It does not load `model.bin`. The schedule starts at step 1, and the finished run replaces `model.bin`.

## Talk to a trained model

`examples/chat.cpp` loads `tokenizer.bpe` and `model.bin` from a `train_data` directory or from `gguf from`. It is not part of `llm_tests`. Training stays in `train_data`. The walkthrough is [examples/chat.md](examples/chat.md). Put one exchange in each file. `train_data` appends eos after each file, so that token ends the assistant turn:

```
User: What is the harbor bell for?
Assistant: It marks the hour.
```

```bash
cmake --build build -j --target chat
./build/train_data --files dialogues.txt --out chat-run --vocab 1024
./build/chat --model chat-run
```

`chat` prints `you>`, reads a line, and builds a prompt from the transcript plus `User: `, the line, a newline, and `Assistant:`. The space after the colon is part of the reply the model generates. `model>` prints that reply with one leading space removed. The transcript keeps the space. A decoded `\nUser:` ends the turn for both the screen and the transcript. `/reset` clears the transcript. `/quit` or end of input exits. `--once TEXT` prints one reply and exits.

`--plain` leaves those tags off. The prompt is the transcript then the line, which matches a book checkpoint. The reply is printed as generated. A decoded `\nUser:` does not end it. `--chatml` and `--template qwen` wrap each turn as ChatML: `<|im_start|>user`, the line, `<|im_end|>`, then `<|im_start|>assistant`. A directory trained with `train_data --chatml` or `finetune --chatml` uses `--chatml`, and a Qwen directory from `gguf from` uses `--template qwen`. Combining `--plain`, `--chatml`, or `--template` fails with `template`. The wraps are `ChatWrap` in `llm/chat_template.hpp`: `chat_prompt_suffix`, `chat_completed_turn`, `chat_cut_reply`, and `chat_shown_reply`.

Most presets use `max_seq_len` 1024. `gpt3-*` uses 2048. The encoded prompt plus `--max-new-tokens` has to fit. `chat` drops the oldest turn until it does. A line that still does not fit prints `max_seq_len` and leaves the transcript as it was. A causal reply prefills the whole prompt. A bidirectional checkpoint, including `bert-*`, appends the pad id and scores that position with `forward`. There is no cache carried from one turn to the next.

Defaults are `--max-new-tokens 128`, `--temperature 0.8`, `--top-k 40`, `--top-p 0.9`, and `--seed 1`. `--temperature 0` is greedy. `--help` prints the flags.

## Fine-tune an existing checkpoint

`examples/finetune.cpp` loads `model.bin` and its tokenizer from a `train_data`, `hf import`, or `finetune` directory, encodes a new file list with that tokenizer, and keeps training. It is not part of `llm_tests`. The walkthrough is [examples/finetune.md](examples/finetune.md).

```bash
cmake --build build -j --target finetune
./build/finetune --from run --files more.txt --out run-ft --steps 200 --lr 1e-4
```

The tokenizer is not trained again. `--chatml` splits each new file into documents and appends eos after each document. The checkpoint vocab and model shape stay as they are. `--out` must be a different directory from `--from`. The new directory gets the tokenizer files, token file, and `model.bin`. By default the run builds a fresh AdamW. `--resume` keeps the checkpoint moments and optimizer step. In both cases the learning-rate schedule starts at step 1 of this run. The default peak is `1e-4`, warmup is `0`, and the cosine floor is one tenth of `--lr`. After the last step a causal checkpoint is loaded from `--out` with `LoadMode::Inference` and a continuation is printed. A bidirectional checkpoint trains masked tokens, prints `encoder: masked lm, mask token N`, and does not sample.

## Convert a checkpoint to GGUF

`examples/gguf.cpp` converts `model.bin` to a GGUF version 3 file and back, writes a llama.cpp GGUF, and converts a public llama.cpp GGUF into a `chat` directory. It does not link `llm` or a device backend. It is not part of `llm_tests`. The walkthrough is [examples/gguf.md](examples/gguf.md).

```bash
cmake --build build -j --target gguf
./build/gguf export run/model.bin run/model.gguf
./build/gguf import run/model.gguf run/model.bin
./build/gguf llama run/model.bin run/model-llama.gguf
./build/gguf llama run/model.bin run/model-llama.gguf run/tokenizer.bpe
./build/gguf from model.gguf chat-run
./build/chat --model chat-run
```

`export` writes architecture `nnllm` and float32 weights. `import` reads `nnllm` files whose tensors are float32 or float16 and writes a checkpoint with no optimizer. That file is version 1, version 3 when the block is Qwen-style, version 5 when attention is bidirectional or a segment table is present, or version 7 when a projection bias differs from the `bias` flag. `nnllm.positional` is `learned_absolute` or `rope`. `nnllm.causal` is written only when it is false. `nnllm.type_vocab_size` is written only when it is positive. `llama` reads a checkpoint or an `nnllm` GGUF and writes a file llama.cpp can load. A classic block is architecture `llama`. A Qwen-style block is `qwen3` when QK-norm is on, and `qwen2` otherwise. That file uses llama.cpp tensor names and splits SwiGLU `fc1` into `ffn_gate` and `ffn_up`. A learned-position checkpoint omits the position table and the LayerNorm biases, and llama.cpp then applies RoPE and RMSNorm, so those tokens differ. A RoPE checkpoint already uses that block, so the export keeps every tensor and does not print the mismatch warning. A `tokenizer.bpe` or Qwen `tokenizer.json` beside the checkpoint, or a path given after the output, is embedded so `llama-cli` can encode a prompt. The native LPB1 pre-tokenizer is `superbpe`: a merge that crosses a digit boundary can get a different id than this library's encoder. `from` reads a public llama.cpp GGUF whose architecture is `llama`, `qwen2`, `qwen3`, or `mistral`. Any other architecture, including `qwen35`, stops with `architecture` before the weights are read. Pre `qwen2` or `qwen35` keeps the GGUF token ids and writes `tokenizer.json`, `tokenizer_config.json`, and `generation_config.json`, with no `tokenizer.bpe`. `chat --template qwen` is the ChatML wrapper for that directory. Any other pre name is remapped to LPB1 and writes `tokenizer.bpe`, `tokens.bin`, and `tokens.meta`. Quantized tensors expand to float32. Grouped-query attention, a head dim other than `d_model / heads`, QK-norm, the file's RoPE base, and its RMSNorm epsilon are kept. That checkpoint is version 1, version 3 for a Qwen-style block, or version 7 when Q, K, and V have a bias and the other linears do not. `import` rejects a GGUF with another architecture, or with quantized tensors. `llama` supports Qwen2 QKV-only bias and rejects other bias patterns, GELU, bidirectional attention, and a segment table. Qwen export converts Q/K rows and norm scales to split-half RoPE, and `from` converts them back. It rejects a partial set of those three, attention-output bias, MLP bias, an LM-head bias, partial RoPE, MoE, a fused QKV matrix, and GELU. `from` does not load a public BERT GGUF. The metadata keys, tensor names, and dimension order are in [examples/gguf.md](examples/gguf.md).

`adamw_groups` throws `std::invalid_argument("weight_decay")` when `weight_decay` is NaN, infinite, or negative. Decay applies only to rank-2 parameters whose names do not contain `ln` and do not end in `.bias`. Every other parameter, including LayerNorm weight and bias, is decay 0. A new group starts only when that choice changes, so the groups stay in `parameters()` order. `Transformer::save` rejects any other order.

## Convert a Hugging Face snapshot

`examples/hf.cpp` reads a Hugging Face directory and writes `model.bin`. It does not link `llm` or a device backend. It is not part of `llm_tests`. The walkthrough is [examples/hf.md](examples/hf.md).

```bash
cmake --build build -j --target hf
./build/hf import snapshot out
./build/hf self-test
```

This step accepts `model_type` `qwen4_moe`, `qwen4_moe_text`, `qwen4_exp`, `qwen4`, `qwen3`, `qwen2`, `llama` (with no `rope_scaling` and no sliding window), `whisper`, and `qwen3_tts`. Dense `qwen3`, `qwen2`, and `llama` write the standard transformer checkpoints: version 3 when the block is Qwen-style, version 1 for a square Llama 2 shape, and version 7 for a Qwen2 file with QKV bias. That file stores Q, K, and V bias and no other linear bias. Q and K biases are interleaved the same way as the weights. The V bias is copied as stored. `qwen3` and `llama` still reject attention bias. Safetensors F32, F16, and BF16 widen to float32. Q and K are interleaved per head. SwiGLU `gate_proj` and `up_proj` are packed into `fc1`. A tied token table is copied onto `lm_head`, and the checkpoint still records `tie_embeddings` as false. `qwen4` snapshots stream raw BF16/F32/I64 language-model tensors (skipping `model.visual.*` and `mtp.*`) into a `Q4M1` v1 `model.bin` and copy `tiktoken.model`, `tokenizer_config.json`, `generation_config.json`, and `config.json` (or `tokenizer-compat/tokenizer.json` when `tiktoken.model` is absent). `llm::qwen4::Model` (`include/llm/qwen4.hpp`) memory-maps either `Q4M1` `model.bin` or an unimported Qwen4 Hugging Face safetensors directory directly, and `chat` and `pipe text` auto-detect it. `tokenizer.json`, `tiktoken.model`, or `tokenizer.model` must sit beside the weights. The converter copies those files and does not parse them. `chat` loads `tiktoken.model` or `tokenizer.json` when `tokenizer.bpe` is not in the output directory and keeps the Hugging Face ids. A directory that has only `tokenizer.model` is not a chat directory yet.

## Pull an OpenFace snapshot

`examples/openface.cpp` downloads one witnessed model from the OpenFace catalog and writes a Hugging Face snapshot. It does not link `llm` or a device backend. It needs libcurl and OpenSSL, and CMake skips the target when either is missing. It is not part of `llm_tests`. The walkthrough is [examples/openface.md](examples/openface.md).

```bash
cmake --build build -j --target openface
./build/openface pull Qwen/Qwen3-0.6B qwen3-hf
./build/openface self-test
./build/hf import qwen3-hf qwen3-run --context 2048
```

`pull` reads `GET /api/v1/repos/model/org/name` from `openface.co`, then from `us.mirror.openface.co`, `nl.mirror.openface.co`, and `se.mirror.openface.co` if the first gateway does not return a manifest this tool accepts. The witness signature is Ed25519 over the SHA-256 of the manifest's canonical JSON. That JSON is Go's `encoding/json` form: struct field order, HTML escapes, `tier` forced to 0, and attestations omitted. An official gateway must verify against a pinned witness key. Each file is written only after its SHA-256 matches the manifest. `--include` keeps matching paths. A file already present with the right size and SHA-256 is left in place. `--allow-unverified` accepts a manifest with no trusted signature. BitTorrent is not used.

Use `Tokenizer::load_directory` for a model directory with LPB1, Hugging Face ByteLevel BPE (`tokenizer.json`, including `ignore_merges`), or Qwen4 `tiktoken.model` + `tokenizer_config.json`. The HF tokenizer supports NFC normalization and `EncodeOptions::allow_special = false` for anti-injection chat segment encoding (`chat_prompt_ids`). `Generator` and `RlTrainer` validate the imported token IDs and skip unused vocabulary rows while sampling. With default stop settings, `Generator` uses the tokenizer's stop IDs. `GenerateConfig::encode_options` can override the tokenizer defaults for preformatted prompts. See the [pinned Qwen workflow](examples/hf.md#run-qwen-from-a-pinned-snapshot).

## Trainer

Header: `llm/train.hpp`

```cpp
llm::TrainConfig cfg;
cfg.batch_size = 8;
cfg.seq_len = 512;
cfg.max_steps = 10000;
cfg.checkpoint_path = "model.bin";
llm::Trainer trainer(ctx, model, opt, cfg);
trainer.fit(train, &valid, rng);
```

`TrainConfig` defaults are `learning_rate` `3e-4`, `weight_decay` `0.1`, `beta1` `0.9`, `beta2` `0.95`, `batch_size` 8, `seq_len` 512, `max_steps` 10000, `start_step` 1, `grad_accum_steps` 1, `warmup_steps` 100, `min_lr` `3e-5`, `log_every` 50, `eval_every` 500, `eval_batches` 20, `ckpt_every` 1000, `grad_clip_norm` 1, `abort_on_non_finite` true, `early_stop_patience` 0, `early_stop_min_delta` 0, `min_loss` NaN, `masked_lm` false, `mask_prob` `0.15`, `mask_token` `-1`, an empty `checkpoint_path`, and a null `stop_flag`. The constructor throws `std::invalid_argument` with the field name when `batch_size`, `seq_len`, `max_steps`, `start_step`, or `grad_accum_steps` is not positive; when `start_step` is greater than `max_steps`; when `warmup_steps`, `log_every`, `eval_every`, `eval_batches`, `ckpt_every`, or `early_stop_patience` is negative; when `learning_rate` or `min_lr` is NaN, infinite, or negative; when `early_stop_min_delta` is NaN, infinite, or negative; when `min_loss` is infinite or negative; or when `grad_clip_norm` is NaN, infinite, or negative. When `masked_lm` is true, `mask_prob` must be finite and inside `(0, 1]`, and `mask_token` must be at least 0. A `mask_token` at or above the model vocabulary throws `mask_token` on the step that applies it. `min_loss` NaN leaves the threshold off.

`weight_decay`, `beta1`, and `beta2` are the values to use when building `AdamW`. `fit` does not rebuild the optimizer. It calls `set_learning_rate` from `learning_rate_at`.

`learning_rate_at(cfg, step)` uses a 1-based step. While `step <= warmup_steps` and warmup is positive, the rate is `learning_rate * step / warmup_steps`. After that, if `max_steps > warmup_steps`, progress is `(step - warmup_steps) / (max_steps - warmup_steps)` and the rate is `min_lr + 0.5 * (learning_rate - min_lr) * (1 + cos(pi * progress))`. Otherwise the rate stays `learning_rate`. Step `warmup_steps` is exactly `learning_rate`. Step `max_steps` is exactly `min_lr` on the cosine branch.

Each optimizer step calls `train` and `zero_grad` once, then `grad_accum_steps` micro-batches. A micro-batch is `next`, `forward`, and `sequence_cross_entropy` with ignore index `-100`. When `masked_lm` is set, the micro-batch overwrites that next-token pair before `forward`. Positions are chosen with probability `mask_prob`. A chosen position is labeled with its original id. Of those positions, 80% are replaced by `mask_token`, 10% by a random id in `[0, vocab)`, and 10% stay. Every other position is labeled `-100`. Validation uses the same replacement. The logit gradient is scaled in place by `1 / grad_accum_steps` and passed to `backward`. `opt.step` runs after the micro-batches. A non-finite micro-batch loss throws `std::runtime_error("non-finite loss")` before that backward when `abort_on_non_finite` is set. `grad_clip_norm > 0` clips with `clip_grad_norm`. A non-finite norm throws `std::runtime_error("non-finite grad")`. `grad_clip_norm == 0` does not clip.

`log_every > 0` prints step, loss, learning rate, and grad norm when `step % log_every == 0`. Every line `fit` prints starts with the local time `YYYY-MM-DD hh:mm:ss.sss` and one space. The printed loss is the mean of the micro-batch losses. When `valid` is non-null, `eval_every > 0`, and `eval_batches > 0`, the same cadence runs `eval_batches` forwards under `eval`, prints the mean cross-entropy and `exp` of that mean, then returns to `train`. When `ckpt_every > 0` and `checkpoint_path` is non-empty, the same cadence calls `model.save(checkpoint_path, &opt)`. That file is checkpoint version 2, version 4 for a Qwen-style block, version 6 when attention is bidirectional or a segment table is present, or version 8 for a projection-bias block, with AdamW moments and the façade embeddings.

`fit` returns the last step that ran. That is `max_steps` when no stop trips. The loop starts at `start_step` instead of 1, and `learning_rate_at` uses that same step number. When patience trips, the return is the step that exhausted it, which is greater than the restored step. When `min_loss` trips, the return is the step whose training loss reached the threshold, and that step stays loaded. When `stop_flag` is non-null and nonzero after a step, grads are zeroed, a non-empty `checkpoint_path` is saved, `fit` prints `stop step <step>`, and the return is that step. `min_loss`, validation, and that step's `ckpt_every` write do not run. The flag is not cleared.

When `early_stop_patience` is positive, `fit` throws `std::invalid_argument("early_stop_patience")` when `valid` is null, `eval_every` or `eval_batches` is not positive, or `eval_every` is greater than `max_steps`. After each eval, a finite mean cross-entropy that is lower than the best by more than `early_stop_min_delta` becomes the new best. The first finite eval is always the best. The weights, AdamW moments, `step_count`, and learning rate are copied to the host at that step. An eval that does not improve adds one to the wait count. A non-finite eval mean throws `std::runtime_error("non-finite loss")` when `abort_on_non_finite` is set, and otherwise counts as no improvement. When the wait count reaches `early_stop_patience`, `fit` stops. At the end, if a best step was stored, those weights and moments are copied back, grads are zeroed, and a non-empty `checkpoint_path` is saved. A `ckpt_every` write during the loop can still store a later step; the save at the end replaces it with the best step. `fit` prints `early_stop step <last> best_step <best> best_eval_ce <ce>`. `<last>` is the returned step. `<best>` is the restored step.

A finite `min_loss` of at least 0 is checked after each optimizer step, against the same mean of micro-batch losses that `log_every` prints. A finite mean at or below `min_loss` stops the loop before validation and before that step's `ckpt_every` write. Grads are zeroed, a non-empty `checkpoint_path` is saved, and `fit` prints `min_loss step <step> loss <loss>`. An earlier validation snapshot is left unused. A non-finite step loss does not meet the threshold.

## Reinforcement learning

Header: `llm/rl.hpp`

```cpp
llm::RlConfig cfg;
cfg.group_size = 4;
cfg.max_steps = 100;
cfg.kl_coef = 0.02f;
cfg.checkpoint_path = "model.bin";
llm::RlTrainer trainer(ctx, policy, opt, cfg, &reference);
trainer.fit(tok, prompts, reward, rng);
```

`RlConfig` defaults are `learning_rate` `1e-5`, `min_lr` `1e-6`, `warmup_steps` 0, `max_steps` 100, `start_step` 1, `batch_prompts` 1, `group_size` 4, `max_new_tokens` 64, `temperature` 1, `top_k` 0, `top_p` 1, `kl_coef` 0, `log_every` 1, `ckpt_every` 0, `grad_clip_norm` 1, `abort_on_non_finite` true, an empty `checkpoint_path`, and a null `stop_flag`. The constructor throws `std::invalid_argument` with the field name when `max_steps`, `start_step`, `batch_prompts`, `group_size`, or `max_new_tokens` is not positive; when `start_step` is greater than `max_steps`; when `warmup_steps`, `log_every`, or `ckpt_every` is negative; when `learning_rate`, `min_lr`, `kl_coef`, or `grad_clip_norm` is NaN, infinite, or negative; or when `temperature`, `top_k`, or `top_p` fails the same check as `GenerateConfig`. A non-causal policy throws `causal`. `kl_coef > 0` requires a reference, and `kl_coef == 0` rejects one. A reference that differs in `vocab_size`, `d_model`, `num_layers`, `num_heads`, `max_seq_len`, or `causal` throws `reference`. A parameter that is not float32 throws `dtype`.

`fit` throws `prompt` when the prompt list is empty or a prompt encodes empty, `vocab_size` when the tokenizer vocab differs from the policy, `pad_id` or `eos_id` when that id is outside the vocab, and `max_seq_len` when `prompt length + max_new_tokens` exceeds the policy context. A non-finite reward or loss throws `std::runtime_error("non-finite loss")` when `abort_on_non_finite` is set. A non-finite clipped grad norm throws `std::runtime_error("non-finite grad")` on the same flag.

Each step draws `batch_prompts` prompts with replacement. For each prompt it samples `group_size` completions in eval mode through `prefill` and `decode_step`, using `sample_token`. Temperature 0 is greedy. An eos id is stored in `Episode::token_ids` and is a trained label. `Episode::text` is `decode` of those ids with that trailing eos removed. The views in `Episode` are valid only for the reward call.

`group_size == 1` sets the advantage to the reward. `group_size > 1` sets it to the reward minus the mean reward in that group. Equal rewards in the group produce advantage 0. The loss does not divide by the group standard deviation.

The scoring forward is a full sequence, not the cache. For `full = prompt + completion`, the input drops the last token and `labels[t]` is `full[t + 1]`. A target that is still inside the prompt is ignore index `-100`. Shorter rows are right-padded with `pad_id` on the input and `-100` on the label. The loss is the mean over completion labels of `-advantage * log π(token) + kl_coef * KL(π || π_ref)`. The KL is the full-vocabulary categorical KL at that position. The gradient is `(advantage * (softmax - one_hot) + kl_coef * softmax * (log_softmax - log_softmax_ref - KL)) / n_valid`, then scaled by `1 / batch_prompts`. With advantage 1 and `kl_coef` 0 that row matches `sequence_cross_entropy`. `policy_gradient` computes it on the host from `to_host` logits, including bfloat16 activations widened to float. The gradient tensor is float32, the same kind `sequence_cross_entropy` writes. A step with no completion labels skips `backward` and `opt.step`. A zero advantage with `kl_coef` 0 is a real zero gradient, and AdamW still steps, so weight decay still applies.

The learning rate is `learning_rate_at` for a `TrainConfig` that carries `learning_rate`, `min_lr`, `warmup_steps`, and `max_steps`. `log_every` prints `step`, `loss`, `reward`, `kl`, `lr`, and `grad_norm` with the same local-time prefix as `Trainer::fit`. `ckpt_every` and `stop_flag` save `checkpoint_path` with the policy AdamW. A nonzero stop flag saves after the step, prints `stop step <step>`, and returns that step. `fit` returns the last step that ran.

`examples/reinforce.cpp` loads a causal checkpoint, builds a fresh AdamW, and uses a reward that is 1 when the completion contains `--contains`. A positive `--kl` loads a second inference copy as the reference. The walkthrough is [examples/reinforce.md](examples/reinforce.md).

## Generator

Header: `llm/generate.hpp`

```cpp
llm::Generator generator(ctx, model, *tokenizer);
llm::GenerateConfig cfg;
cfg.max_new_tokens = 32;
cfg.temperature = 0.f;
cfg.top_k = 1;
cfg.eos_id = tokenizer->eos_id();
std::string text = generator.generate(prompt, cfg, rng);
```

`generate` throws `std::invalid_argument("max_new_tokens")` when `max_new_tokens < 1`, `("temperature")` when temperature is NaN, infinite, or negative, `("top_k")` when `top_k < 0`, `("top_p")` when `top_p` is outside `(0, 1]`, and `("repetition_penalty")` when that value is NaN, infinite, or not greater than 0. It calls `model.eval()`, encodes the prompt with `add_bos_default()` and `add_eos_default()`, and throws `("prompt")` when that id list is empty. Both defaults are false for an `LPB1` tokenizer. `prompt_len + max_new_tokens` above `max_seq_len` throws `("max_seq_len")`.

The prompt ids are copied into an `IndexTensor` of shape `(1, prompt_len)` on the causal path, and the context is synchronized before that host buffer is destroyed. A causal model then uses `prefill` and `decode_step` only. It does not call `forward`. Each sampled id is fed back as shape `(1, 1)`.

A bidirectional model does not call `prefill` or `decode_step`. Each new token appends `pad_id`, uploads the whole sequence, synchronizes, and calls `forward`. Segment ids stay 0. The logits at the appended position are the row that is sampled. The pad id is then replaced by that sample. `pad_id` outside `[0, vocab)` throws `std::invalid_argument("mask_token")`. A `forward` result whose length is not `seq * vocab` throws `("logits")`.

`sample_token` is the draw. `repetition_penalty` defaults to 1, which leaves the logits unchanged. A value above 1 is applied before temperature, including the greedy pick, once per distinct id in `seen`. `generate` passes the prompt ids and the ids already accepted. A positive logit is divided by the penalty. Any other logit is multiplied by it. Temperature `0` then picks the argmax, and an equal pair keeps the earlier index. Any other temperature divides the logits, keeps the top `top_k` when `top_k > 0` (`top_k == 0` skips top-k), softmaxes, then applies nucleus filtering on those probabilities when `top_p < 1` (`top_p == 1` skips nucleus), and draws with `rng`. `Generator::generate` calls `sample_token`. A sampled id stops the loop when it is in `stop_ids`. An empty `stop_ids` stops on `eos_id` when that id is non-negative. The stopping id is not appended and is not added to `seen`. Other ids are kept until `max_new_tokens`. `decode` is called on the new ids only. `RlTrainer` calls `sample_token` without a `seen` list, so its draws stay on the default penalty.

## Speech

Header: `llm/speech.hpp`

```cpp
llm::speech::Wave wave = llm::speech::read_wav("take.wav");
std::string text = llm::speech::transcribe(ctx, model, wave, {}, rng);
llm::speech::Wave spoken = llm::speech::synthesize(ctx, model, text, {}, rng);
llm::speech::write_wav("out.wav", spoken);
```

The vocabulary is `speech::kVocab` (1285). Ids `0 .. 1023` are voice codes: `pitch * 16 + energy`. Pitch 0 is unvoiced. Pitches 1 through 63 are log-spaced from 60 Hz to 400 Hz. `pitch_hz` returns that center, and 0 for pitch 0. Ids `1024 .. 1279` are the 256 raw text bytes. `1280` is `LISTEN`, `1281` is `SPEAK`, `1282` is `TEXT`, `1283` is `VOICE`, and `1284` is `EOS`.

`read_wav` accepts PCM16 mono or stereo, from a path or from the file bytes. Stereo is averaged. `wav_bytes` returns the PCM16 mono file `write_wav` stores, at the wave's sample rate. A bad header throws `std::invalid_argument("wav")`. A missing file or a failed write throws `std::runtime_error("wav")`. `sample_rate <= 0` throws `("sample_rate")`. A non-finite sample throws `("wave")`.

`encode_voice` resamples to 16 kHz and emits one code per 160 samples (10 ms). A tail shorter than one hop is dropped. Pitch uses a cumulative-mean normalized difference over a 20 ms window. A frame whose window hangs off the clip copies the nearest frame measured in full. A silent hop stays code 0. `decode_voice` writes 16 kHz mono. A voiced frame is a sine at an integer period of that pitch bin, scaled to the bin's RMS. An unvoiced frame with energy is deterministic noise at that RMS. A code outside `0 .. 1023` throws `("code")`. `make_code` throws `("pitch")` or `("energy")` when a bin is out of range.

`listen_prompt` is `LISTEN`, the voice codes, `TEXT`. `speak_prompt` is `SPEAK`, one id per text byte, `VOICE`. `listen_document` appends the text bytes and `EOS`. `speak_document` appends the voice codes and `EOS`. Pass `eos_id = speech::kEos` to `TextDataset` so each window stays inside one document. `Trainer::fit` is unchanged.

`speech::tiny` is 2 layers, `d_model` 64, 4 heads, `d_ff` 128, context 1024, vocabulary 1285, learned positions, and SwiGLU. Context 1024 holds about ten seconds of frames plus the prompt. A wider speech model is that config with more layers or a larger `d_model`.

`transcribe` and `synthesize` require a causal model whose `vocab_size` is at least 1285. A bidirectional model throws `("causal")`. A smaller vocabulary throws `("vocab")`. Both call `model.eval()`, prefill the prompt, and sample with `sample_token`. `transcribe` masks every logit outside the text bytes and `EOS`. `synthesize` masks every logit outside the voice codes and `EOS`. `EOS` stops the loop and is not decoded. `SpeechConfig` defaults are `max_new_tokens` 64, `temperature` 0, `top_k` 0, `top_p` 1, and `repetition_penalty` 1. Temperature 0 is greedy. The penalty is applied to the prompt and the accepted ids; the default leaves a repeated voice code unchanged. The same checks as `GenerateConfig` throw `("max_new_tokens")`, `("temperature")`, `("top_k")`, `("top_p")`, and `("repetition_penalty")`. `prompt length + max_new_tokens` above `max_seq_len` throws `("max_seq_len")`. A logit row whose length is not the model vocabulary throws `("logits")`.

`examples/voice.cpp` trains `speech::tiny` on an 80 ms pair for "hi" and another for "lo", then transcribes and speaks both. The walkthrough is [examples/voice.md](examples/voice.md). `examples/speech.cpp` loads either a converted Qwen3-TTS directory (`llm/qwen3_tts.hpp`, written by `hf import` as `Q3T1` `model.bin` + `tokenizer.json`) or a saved `llm::speech` checkpoint (`model.bin`) and synthesizes text from arguments, stdin lines, `--stream-buffer [N]` fragments, or TCP (`--from HOST PORT`) to raw `s16le` PCM on stdout, TCP (`--to HOST PORT`), or a WAV file (`--out` / `--wav`), with `--keep-open` for persistent TCP connections and automatic reconnection. The walkthrough is [examples/speech.md](examples/speech.md).

## Whisper

Header: `llm/whisper.hpp`

```cpp
std::unique_ptr<llm::whisper::Model> model = llm::whisper::Model::load(ctx, "whisper-tiny");
llm::whisper::Config cfg;
cfg.language = "en";
cfg.task = "transcribe";
std::string text = model->transcribe(llm::speech::read_wav("take.wav"), cfg);
```

`is_whisper_directory` is true when `config.json` parses and `model_type` is `whisper`. `load` reads that file, `tokenizer.json`, and either `model.bin` (`WSP1` format written by `hf import`), `model.safetensors`, or the shards named by `model.safetensors.index.json`. F32, F16, and BF16 weights widen to float32. The context must outlive the model. `activation_function`, when present, must be `gelu` (the erf form). `num_mel_bins` is 80 or 128 in the official snapshots and must be in `1 .. 512`. Encoder and decoder head counts must divide `d_model`. Optional `k_proj.bias` tensors default to zero when absent. `generation_config.json` takes precedence over `config.json` for `suppress_tokens` and `begin_suppress_tokens`.

The front end is 16 kHz. `log_mel` uses a 400-point FFT, hop 160, a periodic Hann window, reflect padding of 200 samples, Slaney mel filters, and `log10` clamped to 8 decades then scaled by `(x + 4) / 4`. Silence is -1.5. `transcribe` resamples to 16 kHz, splits the audio into windows of `kHop * 2 * max_source_positions` samples, and zero-pads each window before the FFT. Each window is decoded on its own and the strings are joined. One leading ASCII space is removed from that text.

Two convolutions (im2col + device `nn::Linear`), kernel 3 and padding 1, map the mel spectrogram to the encoder width. The second convolution has stride 2. Each encoder block is pre-norm LayerNorm, bidirectional attention, and an erf GELU feed-forward. Each decoder block is causal self-attention through the KV cache, cross-attention onto the encoder states, and the same feed-forward. Position vectors are the checkpoint tables. The decoder prompt is `<|startoftranscript|>`, an optional language token, the task token, and `<|notimestamps|>`. Sampling is greedy, and the lowest index wins a tie. `<|endoftext|>` stops the loop and is not decoded. `suppress_tokens` stays masked for the whole loop, with `<|endoftext|>` left available so the loop can stop. `begin_suppress_tokens` is applied to the first sampled token, and that mask keeps `<|endoftext|>` when the config lists it. Timestamp ids from `<|0.00|>` to the end of the vocabulary stay masked. `max_new_tokens` of 0 uses the remaining decoder positions. A larger request is capped at those positions. `language` is `auto` or a lowercase code of two or three letters. `en` with no `<|en|>` token omits the language id. `task` is `transcribe` or `translate`.

A missing directory or weight file throws `std::runtime_error("model")`. A `model_type` other than `whisper`, an activation other than `gelu`, a mel count above 512, or a head count that does not divide `d_model` throws `("architecture")`. A missing or non-positive hyperparameter throws `("config")`. Bad JSON throws `("json")`. A weight of the wrong rank, shape, or finite value throws `("tensor")`. A dtype other than F32, F16, or BF16 throws `("dtype")`. A tokenizer that does not load, or whose vocab size differs from `vocab_size`, throws `("tokenizer")`. A preprocessor FFT, hop, rate, mel count, or chunk length that disagrees with this front end throws `("mel")`. `transcribe` throws `std::invalid_argument("language")`, `("task")`, `("max_new_tokens")`, `("wav")`, `("wave")`, or `("sample_rate")` for those arguments. A logit row of the wrong length throws `std::runtime_error("logits")`.

`self_test` sets the context activation dtype to float32, writes a one-layer snapshot under a temporary directory, and checks that silence transcribes as `hi`. `PauseDetector` (configured by `StreamConfig`) segments streamed mono float samples into `speech::Wave` utterances on silence pauses (`silence_threshold`, `pause_ms`, `min_speech_ms`, `pre_roll_ms`, `max_utterance_ms`). `examples/whisper.cpp` transcribes a WAV file, a raw `s16le` stdin or TCP (`--from HOST PORT`) stream, or a continuous pause-segmented `--stream` running `--task` on each utterance and writing lines to stdout or TCP (`--to HOST PORT`). `examples/chat.cpp` also accepts `--from HOST PORT`, `--to HOST PORT`, and `--keep-open` for persistent raw UTF-8 line streaming and automatic reconnection, allowing `whisper -> chat -> speech` pipelines over TCP. The walkthrough is [examples/whisper.md](examples/whisper.md).

## Pipe

`examples/pipe.cpp` is the stdin and stdout pipeline. Stages exchange frames. A frame is little-endian: four bytes `LMP1`, one kind byte (`1` text, `2` WAV), three zero bytes, a `uint32` payload length, then the payload. The payload is at most 64 MiB. A text payload is UTF-8. A WAV payload is a PCM16 file.

`stt` reads WAV frames and writes text. It loads a Whisper snapshot when `config.json` has `model_type` `whisper`, and it loads `DIR/model.bin` for the speech codec. `--language` and `--task` set the Whisper prompt and default to `en` and `transcribe`. A Whisper snapshot keeps the greedy stt defaults: temperature 0, top-k 0, top-p 1, and repetition penalty 1. `text` reads text and writes text, and keeps the chat transcript for the life of the process. `tts` reads text and writes WAV. `lines`, `cat`, `wav`, `raw`, and `play` convert between frames and ordinary stdin or stdout. `send` and `recv` copy frames over one TCP connection. `--from HOST PORT` listens and reads. `--to HOST PORT` connects and writes. A stage with both listens, connects downstream, then accepts. The walkthrough is [examples/pipe.md](examples/pipe.md).

## WebUI

`examples/webui.hpp` provides a zero-dependency POSIX HTTP/1.1 server and embedded HTML/CSS/JS pages shared across the model-running examples:

- `examples/chat.cpp`, `examples/whisper.cpp`, and `examples/speech.cpp` accept `--webui [HOST:]PORT` (default host `127.0.0.1`) to serve a dedicated browser UI for the loaded model.
- `examples/webui.cpp` (`./build/webui`) is a unified multi-model WebUI that scans `--models-dir` for `qwen4`, `chat`/`bert`, `whisper`, `qwen3_tts`, and `speech` directories, loads or switches models live from the browser, and runs Chat, Speech-to-Text, Text-to-Speech, and full Voice Chat (browser microphone -> Whisper -> Chat -> Speech).

Run `./build/webui self-test` to verify the HTTP server, model discovery, dynamic loading, chat generation, and WAV synthesis over loopback TCP. The walkthrough is [examples/webui.md](examples/webui.md).
