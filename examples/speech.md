# How to run speech

`speech` synthesizes speech from text using either a converted Qwen3-TTS directory from `hf import` (`config.json` with `model_type` `qwen3_tts`, `model.bin`, `tokenizer.json`, and `speech_tokenizer/config.json`) or a causal `llm::speech` model (`model.bin` with vocabulary at least 1285). By default it writes raw signed 16-bit little-endian PCM mono to stdout (24 kHz for Qwen3-TTS, 16 kHz for `llm::speech`), or a PCM16 WAV file with `--out FILE.wav` or `--wav`. `self-test` trains `speech::tiny` on two tones, saves and reloads `model.bin`, and checks synthesis. The program links `llm`. It is separate from `llm_tests`.

Build from the repository root. Requirements are in the [README](../README.md).

```bash
./build.sh amd       # or: ./build.sh opencl, ./build.sh cuda, ./build.sh arc, ./build.sh agx, ./build.sh cpu
cmake --build build -j --target hf speech
./build/speech self-test
./build/hf import qwen-voice-model voice.model
./build/speech --model voice.model --speaker ryan --language english "Hello world." --out hello.wav
```

For the CUDA backend, the architecture defaults to `86`. Pass the GPU you have as the second argument, as in `./build.sh cuda 75`.

## Usage

`--model` is a converted Qwen3-TTS directory (`config.json` with `model_type` `qwen3_tts` and `Q3T1` `model.bin`), or a directory containing an `llm::speech` `model.bin` (or the `model.bin` file path directly, causal with `vocab_size >= 1285`).

Pass a single string on the command line (or with `--text`), or omit it to read one utterance per line from stdin (`/quit` ends the loop):

```bash
# Qwen3-TTS to WAV file (24 kHz PCM16 mono)
./build/speech --model voice.model --speaker ryan --language english "Hello world." --out hello.wav

# Qwen3-TTS with style instruction and raw 24 kHz s16le output to aplay
echo "Hello world." | ./build/speech --model voice.model --speaker serena --instruct "Speak warmly" | aplay -f S16_LE -r 24000 -c 1

# Stream a very long text file in buffered fragments (up to 200 bytes each) directly to aplay
cat book.txt | ./build/speech --model voice.model --speaker ryan --stream-buffer 200 | aplay -f S16_LE -r 24000 -c 1

# llm::speech codec model to WAV or aplay (16 kHz PCM16 mono)
./build/speech --model speech-run "hi" --out hi.wav
printf "hi\nlo\n" | ./build/speech --model speech-run --pause-ms 200 | aplay -f S16_LE -r 16000 -c 1
```

## Streaming long text (`--stream-buffer`)

Pass `--stream-buffer [N]` (default `N = 200` bytes) to read arbitrarily long stdin streams (or a long `TEXT` argument) incrementally in bounded fragments instead of synthesizing an entire line at once. As input arrives, `speech` buffers up to `N` bytes and splits each fragment at the last sentence boundary (`.`, `!`, `?`, `。`, `！`, `？`), then clause punctuation (`,`, `;`, `:`, `，`, `；`, `：`, `、`), then whitespace, and finally a UTF-8 codepoint boundary so multi-byte characters are never cut mid-character. Newlines flush the current fragment (and `/quit` on its own line stops reading stdin). Each fragment is synthesized and written to stdout immediately, keeping memory bounded regardless of stream length. Combine with `--pause-ms N` to insert silence between fragments.

## TCP/IP streaming (`--from` / `--to` / `--keep-open`)

Pass `--from HOST PORT` to listen on TCP and read UTF-8 text from an incoming connection (line-by-line or incrementally with `--stream-buffer`), and `--to HOST PORT` to connect over TCP and stream raw `s16le` PCM mono (or PCM16 WAV with `--wav`) instead of stdout. With both flags, `speech` loads its model, listens, connects downstream, then accepts. Add `--keep-open` (incompatible with `--out` / `--wav`) to keep listening across client disconnects and automatically wait/reconnect when `--to` drops or restarts:

```bash
# Receive streamed text over TCP persistently and play 24 kHz PCM16 mono locally
./build/speech --model voice.model --speaker ryan --stream-buffer 200 --from 0.0.0.0 9102 --keep-open \
  | aplay -f S16_LE -r 24000 -c 1

# Receive text on port 9102 and stream raw s16le audio persistently to another host on port 9103
./build/speech --model voice.model --speaker ryan --stream-buffer 200 --from 0.0.0.0 9102 --to 192.168.1.40 9103 --keep-open
```

## Browser WebUI (`--webui`)

Pass `--webui PORT` or `--webui HOST:PORT` (incompatible with `--from`, `--to`, `--keep-open`, `--out`, `--wav`, and positional text) to launch a browser Text-to-Speech interface with inline `<audio>` playback, `.wav` downloads, and dynamic Qwen3-TTS speaker/language controls:

```bash
./build/speech --model voice.model --webui 8082
```

See [webui](webui.md) for the unified multi-model WebUI.

## Sampling

For Qwen3-TTS, sampling defaults to `--temperature 0.9`, `--top-k 50`, `--top-p 1`, `--repeat-penalty 1.05`, `--max-new-tokens 2048`, `--language english`, and speaker `ryan` (or the first preset speaker). Passing `--temperature 0` selects greedy decoding.

For `llm::speech` checkpoints, sampling defaults to greedy (`--temperature 0`, `--top-k 0`, `--top-p 1`, `--repeat-penalty 1`, `--seed 1`) and `--max-new-tokens 256` (each voice token is 10 ms at 16 kHz). `--pause-ms` inserts silence (in milliseconds) between synthesized lines or `--stream-buffer` fragments. Pass `--activation-dtype f32|bf16|fp8-e4m3|fp8-e5m2` to override the activation dtype.

## When it fails

A missing argument prints the usage and exits 2. A thrown error prints `speech: <reason>` and exits 1. `self-test` prints `ok`.
