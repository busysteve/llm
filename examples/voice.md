# How to run voice

`voice` is the speech example in [`voice.cpp`](voice.cpp). It trains `speech::tiny` on two short tones, checks that the loss fell, then transcribes each tone and speaks each word back. It takes no arguments. It is a separate program from `llm_tests`.

Build from the repository root. Requirements are in the [README](../README.md).

```bash
./build.sh amd       # or: ./build.sh opencl, ./build.sh cuda, ./build.sh arc, ./build.sh agx, ./build.sh cpu
cmake --build build -j --target voice
./build/voice
```

For the CUDA backend, the architecture defaults to `86`. Pass the GPU you have as the second argument, as in `./build.sh cuda 75`.

## What it trains on

Two pairs, compiled into the binary. Each clip is 80 ms of a sine at 16 kHz:

| Text | Tone |
|---|---|
| hi | 120 Hz, amplitude 0.25 |
| lo | 250 Hz, amplitude 0.6 |

Each pair is stored twice in the token stream. One document is `LISTEN`, the voice codes, `TEXT`, the bytes, `EOS`. The other is `SPEAK`, the bytes, `VOICE`, the voice codes, `EOS`. `TextDataset` keeps every window inside one document.

A longer recording uses the same documents. `read_wav` loads PCM16 mono or stereo, `encode_voice` turns it into codes, and `listen_document` / `speak_document` build the ids `Trainer::fit` already accepts.

## Training

The run uses `speech::tiny`: 2 layers, width 64, 4 heads, context 1024, vocabulary 1285. The schedule is fixed:

| Setting | Value |
|---|---|
| Steps | 300, or earlier when the loss reaches 0.02 |
| Sequence length | 12 |
| Batch size | 4 |
| Learning rate | 0.01, held constant |
| Warmup | 0 |
| Weight decay | 0 |
| Eval | off |
| Checkpoints | off |

Every step is printed to stdout. After the fit the program prints the first loss, the last loss, both transcriptions, and the pitch of each spoken wave:

```
first_loss <step 1 loss>
last_loss <last step loss>
transcribe hi hi
transcribe lo lo
synthesize hi frames 8 pitch <hz>
synthesize lo frames 8 pitch <hz>
```

Sampling is greedy. A successful run exits 0. The last loss is finite and lower than the first, each transcription matches its word, and each spoken wave encodes back to the tone's voice codes.

The temp directory, including `hi.wav` and `lo.wav`, is removed before the process exits. This example leaves no `model.bin`. `Transformer::save` writes that file the same way the other training examples do.

## When it fails

A non-finite loss, a transcription other than the paired word, or spoken codes that differ from the tone prints `voice did not learn the pairs` and exits 1. A thrown error prints `voice: <reason>` and exits 1.
