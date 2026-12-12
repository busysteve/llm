# How to run speech

`speech` synthesizes speech from text using a causal `llm::speech` model (`model.bin` with vocabulary at least 1285). By default it writes raw signed 16-bit little-endian PCM (`s16le`, 16 kHz mono) to stdout, or a PCM16 WAV file with `--out FILE.wav` or `--wav`. `self-test` trains `speech::tiny` on two tones, saves and reloads `model.bin`, and checks synthesis. The program links `llm`. It is separate from `llm_tests`.

Build from the repository root. Requirements are in the [README](../README.md).

```bash
./build.sh amd       # or: ./build.sh opencl, ./build.sh cuda, ./build.sh arc, ./build.sh agx, ./build.sh cpu
cmake --build build -j --target speech
./build/speech self-test
./build/speech --model speech-run "hello" --out hello.wav
```

For the CUDA backend, the architecture defaults to `86`. Pass the GPU you have as the second argument, as in `./build.sh cuda 75`.

## Usage

`--model` is a directory containing `model.bin` (or the `model.bin` file path directly). The checkpoint must be causal with `vocab_size >= 1285`.

Pass a single string on the command line (or with `--text`), or omit it to read one utterance per line from stdin (`/quit` ends the loop):

```bash
# Write a WAV file
./build/speech --model speech-run "hi" --out hi.wav

# Write a WAV file to stdout
./build/speech --model speech-run "hi" --wav > hi.wav

# Stream raw s16le 16 kHz mono PCM to aplay from stdin lines
printf "hi\nlo\n" | ./build/speech --model speech-run --pause-ms 200 | aplay -f S16_LE -r 16000 -c 1
```

## Sampling

Sampling defaults to greedy (`--temperature 0`, `--top-k 0`, `--top-p 1`, `--repeat-penalty 1`, `--seed 1`) and `--max-new-tokens 256` (each voice token is 10 ms at 16 kHz). `--pause-ms` inserts silence (in milliseconds) between synthesized lines when reading multiple lines from stdin.

## When it fails

A missing argument prints the usage and exits 2. A thrown error prints `speech: <reason>` and exits 1. `self-test` prints `ok`.
