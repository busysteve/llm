# How to run whisper

`whisper` transcribes a PCM16 WAV file with a Hugging Face Whisper snapshot. The transcript is written to stdout. `self-test` builds a one-layer snapshot and checks it. The program links `llm`. It is separate from `llm_tests`.

Build from the repository root. Requirements are in the [README](../README.md).

```bash
./build.sh amd       # or: ./build.sh opencl, ./build.sh cuda, ./build.sh arc, ./build.sh agx, ./build.sh cpu
cmake --build build -j --target whisper
./build/whisper self-test
./build/whisper --model whisper-tiny take.wav
```

For the CUDA backend, the architecture defaults to `86`. Pass the GPU you have as the second argument, as in `./build.sh cuda 75`.

## Snapshot

`--model` is the snapshot directory. It holds `config.json` with `model_type` `whisper`, `tokenizer.json`, and `model.safetensors` or `model.safetensors.index.json`. F32, F16, and BF16 weights are loaded from those files. The directory stays as Hugging Face wrote it. `hf import` leaves it there, and `whisper` reads it in place. `pipe stt --model` on the same directory transcribes WAV frames with this loader.

```bash
./build/whisper --model whisper-tiny take.wav --language en --task transcribe
./build/pipe stt --model whisper-tiny < take.wav
```

`--language` defaults to `en`. `auto` picks a language token after `<|startoftranscript|>`. `--task` is `transcribe` or `translate`. `--max-new-tokens` defaults to 0, which uses the remaining decoder positions. A positive value is also limited by that table.

## Audio

The file is PCM16 mono or stereo, read by `speech::read_wav`. Samples are resampled to 16 kHz. Each window holds `160 * 2 * max_source_positions` samples (480000 for the official 1500-frame encoder) and is zero-padded before a 400-point FFT with hop 160. Decoding is greedy. The window transcripts are joined, and one leading space is removed. Encoder self-attention and decoder self-attention run on the device. Cross-attention scores for each new token run on the host, so a large snapshot spends most of a 30 second window there.

`self-test` sets the context activation dtype to float32, then checks that 640 samples of silence transcribe as `hi`.

## When it fails

A missing command or a missing argument prints the usage and exits 2. A thrown error prints `whisper: <reason>` and exits 1. `self-test` prints `ok`.
