# How to pull a model from OpenFace

`openface` reads an OpenFace catalog manifest and writes a Hugging Face snapshot. The source is [`openface.cpp`](openface.cpp). It does not link `llm` or a device backend. Configuring the tree still selects `nn`, the same way as the other targets. The target is built when libcurl and OpenSSL are installed. CMake skips it when either is missing.

```bash
./build.sh cuda       # or opencl, amd, arc, agx, cpu
cmake --build build -j --target openface
./build/openface pull Qwen/Qwen3-0.6B qwen3-hf
./build/openface resolve Qwen/Qwen3-0.6B
./build/openface self-test
```

`REPO` is `org/name`. `pull` tries `https://openface.co`, then `https://us.mirror.openface.co`, `https://nl.mirror.openface.co`, and `https://se.mirror.openface.co`. `--gateway URL` uses that one host and does not fail over to the public mirrors.

The manifest signature is Ed25519. The signed bytes are the SHA-256 of the manifest in Go `encoding/json` form: field order from the OpenFace struct, HTML escapes for `&`, `<`, and `>`, `tier` written as 0, and the attestation list left out. An official gateway, or any `*.openface.co` host, must have a valid signature from a pinned witness. The pinned keys are `openface-epyc-datasets` and `openface-witness-1`. A v1 attestation displays the pinned name. The unsigned `witness_id` field is not treated as the signer. `--trusted-witnesses HEX,HEX` replaces the pin set. `OPENFACE_TRUSTED_WITNESSES` does the same when the flag is omitted.

Each selected file is downloaded from the manifest WebSeeds, then from `https://huggingface.co/org/name/resolve/revision/path` if that URL is not already listed. A file is renamed into place only after its size and SHA-256 match the manifest. Nothing in the snapshot is executed. A pickle weight or a `.py` file prints `openface: SECURITY WARNING` and is still saved as bytes. `HF_TOKEN` or `--hf-token` is sent only to `huggingface.co`.

`--revision HEX` requires the catalog snapshot to be that 40-digit commit. It does not select an older commit. `--include GLOB` keeps paths that match. `*` matches across slashes. Repeat the flag to keep more than one pattern. A file already in the output directory with the right size and SHA-256 is left in place.

`self-test` checks the canonical JSON, the pinned Qwen3-0.6B signature, path checks, and the WebSeed URL. It does not use the network.

## Run the snapshot

`hf import` reads the directory `pull` writes. From the `llm` directory:

```bash
./build/openface pull Qwen/Qwen3-0.6B qwen3-hf
./build/hf import qwen3-hf qwen3-run --context 2048
./build/chat --model qwen3-run --template qwen3 --thinking off --once 'Hello'
```

To fetch only the tokenizer and config files:

```bash
./build/openface pull Qwen/Qwen3-0.6B qwen3-hf \
  --include config.json \
  --include 'tokenizer*.json' \
  --include generation_config.json
```

The weight file is required before `hf import`. Leave `--include` off to download the whole snapshot.

## What this step rejects

Errors print `openface: <reason>` on stderr and the process exits 1. A usage error exits 2.

| Reason | Meaning |
|---|---|
| `repo` | the id is not `org/name` |
| `revision` | `--revision` is not 40 hex digits, or the catalog commit differs |
| `gateway` | no mirror returned a catalog body |
| `json` | the body is not the JSON this tool reads |
| `manifest` | a required manifest field is missing or not the shape this tool checks |
| `swap` | the signed repo id is not the repo that was requested |
| `witness` | the Ed25519 signature is invalid, or no pinned witness signed it |
| `path` | a file path leaves the output directory |
| `include` | no file matched `--include` |
| `http` | every WebSeed failed |
| `hash` | every completed download had the wrong SHA-256 |
| `size` | a download was not the manifest size |
| `read` or `write` | a local path could not be opened |

`--allow-unverified` accepts a manifest that has no trusted signature. The tool prints `openface: SECURITY WARNING unverified` in that case. BitTorrent, DHT, and dataset pulls are not part of this tool.

## Check the tool

```bash
./build/openface self-test
```
