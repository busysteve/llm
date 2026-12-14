# How to run the browser WebUI

`webui` serves a self-contained, zero-dependency HTTP/1.1 WebUI from [`webui.cpp`](webui.cpp) (backed by [`webui.hpp`](webui.hpp)) that discovers, loads, switches, and runs `llm` models directly in a browser:

- **Chat / Text**: `nn::Transformer` checkpoints (causal, Qwen2/3, Llama, GPT, BERT) and Qwen4 (`Q4M1` `model.bin` or Hugging Face safetensors snapshot), with collapsible `<think>` / `<|thought|>` display, template switching, thinking toggle, and Qwen4 reasoning effort.
- **Speech-to-Text**: Whisper (`WSP1` `model.bin` or Hugging Face safetensors snapshot) with in-browser 16 kHz WAV microphone recording and `.wav` file upload.
- **Text-to-Speech**: Qwen3-TTS (`Q3T1` `model.bin`, dynamically populating speaker and language dropdowns) and `llm::speech` codec checkpoints, with inline `<audio>` playback and `.wav` download.
- **Voice Chat**: Chains browser microphone recording -> Whisper STT -> Chat LLM -> Speech TTS playback in one tab.

The standalone model examples [`chat`](chat.md), [`whisper`](whisper.md), and [`speech`](speech.md) also include `--webui [HOST:]PORT` for single-model browser serving.

Build from the repository root. Requirements are in the [README](../README.md).

```bash
./build.sh cpu       # or: ./build.sh cuda, opencl, amd, arc, agx
cmake --build build -j --target webui
./build/webui self-test
```

## Quick start

Scan a directory containing model folders and open `http://127.0.0.1:8080/`:

```bash
./build/webui --models-dir .. --port 8080
```

Preload specific models at startup:

```bash
./build/webui \
  --chat qwen4-run --template qwen4 --thinking off \
  --stt openai-whisper-v3-turbo \
  --tts voice.model \
  --host 127.0.0.1 --port 8080
```

Or launch a single example directly in WebUI mode:

```bash
./build/chat --model qwen4-run --template qwen4 --webui 8080
./build/whisper --model openai-whisper-v3-turbo --webui 127.0.0.1:8081
./build/speech --model voice.model --webui 0.0.0.0:8082
```

## Flags

| Flag | Default | Role |
|---|---|---|
| `--host HOST` | `127.0.0.1` | Bind address |
| `--port PORT` | `8080` | Bind port |
| `--listen [HOST:]PORT` | `127.0.0.1:8080` | Shorthand for `--host` and `--port` |
| `--models-dir DIR` | `.` when no model flags are set | Scan `DIR` for loadable model directories (repeatable) |
| `--model DIR` | | Auto-detect `DIR` (`qwen4`, `chat`, `whisper`, `qwen3_tts`, `speech`) and preload (repeatable) |
| `--chat DIR` | | Preload a chat/text model directory |
| `--stt DIR` | | Preload a Whisper STT model directory |
| `--tts DIR` | | Preload a Qwen3-TTS or `llm::speech` model directory |
| `--template NAME` | auto (`qwen4` for Qwen4, else `dialogue`) | `dialogue`, `plain`, `chatml`, `qwen`, `qwen2.5`, `qwen3`, or `qwen4` |
| `--thinking on\|off` | `on` | Default Qwen3/Qwen4 thinking mode |
| `--reasoning-effort LEVEL` | | Default Qwen4 reasoning effort: `xhigh`, `high`, `low`, or `off` |
| `--activation-dtype DTYPE` | backend default | Activation and KV-cache dtype: `f32`, `bf16`, `fp8-e4m3`, or `fp8-e5m2` |

## HTTP API

All pages and assets are embedded directly in the binary (no CDN or external network requests).

| Endpoint | Method | Role |
|---|---|---|
| `/` | `GET` | Embedded HTML/CSS/JS WebUI |
| `/api/info` | `GET` | Loaded slot metadata (`chat`, `stt`, `tts`) |
| `/api/models` | `GET` | Discovered model directories from `--models-dir` |
| `/api/load` | `POST` | JSON `{"path": "...", "slot": ""}` to load or switch a model |
| `/api/unload` | `POST` | JSON `{"slot": "chat\|stt\|tts"}` to unload a model |
| `/api/chat` | `POST` | JSON `{"message": "...", "template": "...", "thinking": true, ...}` -> `{"reply", "thought", "turns", "elapsed_ms"}` |
| `/api/reset` | `POST` | Clear the active chat transcript |
| `/api/transcribe` | `POST` | Raw WAV body with `?language=en&task=transcribe&max_new_tokens=0` -> `{"text", "elapsed_ms"}` |
| `/api/synthesize` | `POST` | JSON `{"text": "...", "speaker": "...", "language": "...", "instruct": "..."}` -> binary `audio/wav` (`X-Elapsed-Ms` header) |

## Self-test

`./build/webui self-test` runs the embedded HTTP server on `127.0.0.1:0`, builds minimal synthetic chat and speech checkpoints under a temporary directory, and verifies `GET /`, `GET /api/models`, `POST /api/load`, `POST /api/chat`, `POST /api/reset`, and `POST /api/synthesize` over loopback TCP before printing `ok`.
