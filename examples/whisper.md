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

`--model` is either a directory converted by `hf import` (`config.json`, `tokenizer.json`, and `model.bin` in `WSP1` format) or a Hugging Face Whisper snapshot directory (`config.json` with `model_type` `whisper`, `tokenizer.json`, and `model.safetensors` or `model.safetensors.index.json`). F32, F16, BF16, F8_E4M3, and F8_E5M2 weights (with optional companion `*_scale_inv`/`*_scale` tensors) widen to float32. Pass `--activation-dtype f32|bf16|fp8-e4m3|fp8-e5m2` to override the activation dtype. `pipe stt --model` on the same directory transcribes WAV frames with this loader.

```bash
./build/hf import openai-whisper-v3-turbo whisper.model
./build/whisper --model whisper.model take.wav --language en --task transcribe
./build/pipe stt --model whisper.model < take.wav
```

You can also pass the Hugging Face snapshot directory directly without converting first:

```bash
./build/whisper --model openai-whisper-v3-turbo take.wav --language en --task transcribe
```

`--language` defaults to `en`. `auto` picks a language token after `<|startoftranscript|>`. `--task` is `transcribe` or `translate`. `--max-new-tokens` defaults to 0, which uses the remaining decoder positions. A positive value is also limited by that table.

## Audio

When `FILE.wav` is omitted (or `-`), `whisper` reads raw signed 16-bit little-endian PCM (`s16le`) from stdin by default (16 kHz mono; override with `--rate N` and `--channels 1|2`). Passing `--raw FILE` reads a raw `s16le` file from disk. A WAV stream piped to stdin with no raw flags is also detected automatically.

```bash
arecord -f S16_LE -r 16000 -c 1 -t raw -d 4 | ./build/whisper --model whisper.model
ffmpeg -i take.wav -f s16le -ac 1 -ar 16000 - 2>/dev/null | ./build/whisper --model whisper.model
```

## Streaming with pause detection

Pass `--stream` (or any pause flag) to keep `whisper` running on a continuous raw `s16le` stream. It buffers incoming speech on a background reader thread, detects pauses when frame RMS stays below `--silence-threshold` for `--pause-ms` milliseconds, triggers the configured `--task` (`transcribe` or `translate`) on each utterance, and flushes one line per utterance to stdout.

```bash
arecord -f S16_LE -r 16000 -c 1 -t raw | ./build/whisper --model whisper.model --stream
arecord -f S16_LE -r 16000 -c 1 -t raw | ./build/whisper --model whisper.model --stream --task translate --language auto --pause-ms 700
```

`--pause-ms` defaults to `800`, `--silence-threshold` defaults to `0.015`, `--min-speech-ms` defaults to `250`, and `--max-utterance-ms` defaults to `30000`. Passing `--raw FILE --stream` runs the same pause detector over a raw `s16le` file.

## TCP/IP streaming (`--from` / `--to` / `--keep-open`)

Pass `--from HOST PORT` to listen on TCP and read raw `s16le` audio (or WAV when not streaming) from one incoming connection instead of stdin, and `--to HOST PORT` to connect over TCP and write newline-delimited UTF-8 transcripts instead of stdout. When both are set, `whisper` loads its model, listens, connects downstream, then accepts. Add `--keep-open` to keep the `--from` listener open across client disconnects and automatically wait/reconnect when `--to` is down or restarts (allowing stages to start or restart in any order):

```bash
# Stream microphone audio into whisper and forward utterances over TCP to chat
arecord -f S16_LE -r 16000 -c 1 -t raw \
  | ./build/whisper --model whisper.model --stream --to 127.0.0.1 9101 --keep-open

# Receive raw s16le over TCP on port 9100 and forward transcripts to port 9101 persistently
./build/whisper --model whisper.model --stream --from 0.0.0.0 9100 --to 127.0.0.1 9101 --keep-open
```

## Browser WebUI (`--webui`)

Pass `--webui PORT` or `--webui HOST:PORT` (incompatible with `--from`, `--to`, `--keep-open`, `--stream`, and input files) to launch a browser Speech-to-Text interface with microphone recording (encoded to 16 kHz mono WAV in the browser) and `.wav` file upload:

```bash
./build/whisper --model openai-whisper-v3-turbo --webui 8081
```

See [webui](webui.md) for the unified multi-model WebUI.

When a file path is given without `--raw`, the file is PCM16 mono or stereo WAV, read by `speech::read_wav`. Samples are resampled to 16 kHz. Each window holds `160 * 2 * max_source_positions` samples (480000 for the official 1500-frame encoder) and is zero-padded before a 400-point FFT with hop 160. Decoding is greedy. The window transcripts are joined, and one leading space is removed. Encoder self-attention and decoder self-attention run on the device. Cross-attention scores for each new token run on the host, so a large snapshot spends most of a 30 second window there.

`self-test` sets the context activation dtype to float32, then checks that 640 samples of silence transcribe as `hi`.

## When it fails

A missing command or a missing argument prints the usage and exits 2. A thrown error prints `whisper: <reason>` and exits 1. `self-test` prints `ok`.
