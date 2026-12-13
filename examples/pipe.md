# How to run pipe

`pipe` stacks model stages on stdin and stdout. Each stage is one process. A shell pipe connects them on one machine. The same bytes can cross TCP, so the stages can run on different machines.

`stt` reads speech and writes text. `text` reads text, keeps a chat transcript, and writes the reply. `tts` reads text and writes speech. `--model` for `text` and `tts` is a directory that holds `model.bin` (and `text` also accepts an unimported Qwen4 Hugging Face snapshot directory). `stt` accepts that speech directory, and it accepts a Whisper snapshot whose `config.json` has `model_type` `whisper`. The text stage also needs the tokenizer `chat` loads from that directory.

Build from the repository root. Requirements are in the [README](../README.md).

```bash
./build.sh amd       # or: ./build.sh opencl, ./build.sh cuda, ./build.sh arc, ./build.sh agx, ./build.sh cpu
cmake --build build -j --target pipe
./build/pipe self-test
```

For the CUDA backend, the architecture defaults to `86`. Pass the GPU you have as the second argument, as in `./build.sh cuda 75`.

## Frames

A frame is 12 bytes, then the payload, little-endian:

| Offset | Bytes | Contents |
|---|---|---|
| 0 | 4 | `LMP1` |
| 4 | 1 | `1` text, or `2` WAV |
| 5 | 3 | zero |
| 8 | 4 | payload length |
| 12 | length | UTF-8 text, or a PCM16 WAV file |

The payload is at most 64 MiB. `stt` reads WAV frames and writes text frames. `text` reads text and writes text. `tts` reads text and writes WAV. A frame whose kind is wrong for that stage stops it.

## One machine

```bash
./build/pipe wav utterance.wav \
  | ./build/pipe stt --model speech-run \
  | ./build/pipe text --model chat-run \
  | ./build/pipe tts --model speech-run \
  | ./build/pipe play > reply.raw
aplay -f S16_LE -r 16000 -c 1 reply.raw
```

`play` writes the PCM16 samples of each WAV frame, one after another. `synthesize` writes 16 kHz mono, so the `aplay` rate is 16000.

Typed lines:

```bash
./build/pipe lines | ./build/pipe text --model chat-run | ./build/pipe cat
```

`/quit` ends `lines` and sends no frame. `/reset` is forwarded. The text stage clears its transcript on `/reset` and writes no frame downstream, so `tts` does not speak that command. An empty text frame produces no reply. A terminal on `text` itself reads lines and prints replies, with the same `/quit` and `/reset` commands as `chat`.

`stt` also accepts one WAV on stdin when the bytes begin with `RIFF`:

```bash
./build/pipe stt --model speech-run < utterance.wav | ./build/pipe text --model chat-run | ./build/pipe cat
```

`raw` wraps raw PCM16 mono:

```bash
arecord -f S16_LE -r 16000 -c 1 -d 4 \
  | ./build/pipe raw --rate 16000 \
  | ./build/pipe stt --model speech-run
```

`--from` is always frames. The RIFF shortcut applies to stdin.

## Three machines

Each stage loads its model, then listens or connects. Start the last listener first, and wait until it is listening. `192.168.1.30` speaks. `192.168.1.20` answers. This machine records.

On 192.168.1.30:

```bash
./build/pipe tts --model speech-run --from 0.0.0.0 9102 | ./build/pipe play | aplay -f S16_LE -r 16000 -c 1
```

On 192.168.1.20:

```bash
./build/pipe text --model chat-run --from 0.0.0.0 9101 --to 192.168.1.30 9102
```

On this machine:

```bash
arecord -f S16_LE -r 16000 -c 1 -d 4 \
  | ./build/pipe raw --rate 16000 \
  | ./build/pipe stt --model speech-run --to 192.168.1.20 9101
```

`--from HOST PORT` listens and reads one connection. `--to HOST PORT` connects and writes. A stage that has both listens, connects downstream, then accepts. The host is one token, so an IPv6 address is written as `::1`. The connection stays open, and each turn is another frame.

`send` and `recv` copy the frames between machines:

```bash
./build/pipe recv 0.0.0.0 9101 | ./build/pipe text --model chat-run | ./build/pipe send 192.168.1.30 9102
```

`recv` with only a port binds `0.0.0.0`.

## Sampling

`text` uses the `chat` defaults: 128 new tokens, temperature 0.8, top-k 40, top-p 0.9, repetition penalty 1, seed 1. `--plain`, `--chatml`, `--template qwen|qwen2.5|qwen3|qwen4`, `--thinking on|off`, and `--reasoning-effort xhigh|high|low|off` match `chat`. Older turns drop off the front while the encoded prompt plus `--max-new-tokens` is above `max_seq_len`.

`stt` and `tts` sample greedily: temperature 0, top-k 0, top-p 1, repetition penalty 1. `stt` allows 128 new tokens. `tts` allows 256. `speech::tiny` has context 1024. The speech model is causal and its vocabulary is at least 1285. A Whisper `stt` reads `--language` (default `en`, or `auto`) and `--task` (`transcribe` or `translate`) and keeps those greedy defaults. `tts` and a speech-codec `stt` reject `--language` and `--task`.

## When it fails

`./build/pipe self-test` checks a text frame, a WAV frame from `wav_bytes`, a bad magic header, and a TCP loopback on `127.0.0.1`. It prints `ok`.

A missing command or a missing argument prints the usage and exits 2. A thrown error prints `pipe: <reason>` and exits 1. A model error on one frame prints that line and the stage reads the next frame. A broken read or write exits 1.
