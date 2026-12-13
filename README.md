# NPU Embedding Server

OpenAI-compatible `/v1/embeddings` server for Intel hardware (NPU, GPU or CPU),
built on OpenVINO. It runs embedding models with **static-shape buckets** so the
NPU does not pay for a 1024-token shape on a 20-token query, compiles lazily, and
releases models when idle.

Default model: `Xenova/nomic-embed-text-v1` (768 dims, mean pooling). BERT-style
ONNX embedding models (`input_ids` + `attention_mask`, optional `token_type_ids`)
can be used by pointing `convert.py` at them and setting `POOLING`/`MODEL_ID`.

## Features

- OpenAI-compatible `POST /v1/embeddings` (string or batch input)
- Optional `input_type` adds the matching Nomic task prefix server-side
- Bucketed static shapes: 128 / 256 / 512 / 1024 tokens
- Lazy compile + idle unload: ~80 MB RSS idle, ~370 MB with one bucket loaded
- Works on NPU, GPU or CPU (`--device` / `DEVICE`)
- No web framework: Python stdlib HTTP server + OpenVINO
- systemd user service included (`npu-embed.service`)

## Requirements

- Linux with an Intel CPU/GPU/NPU supported by OpenVINO
- OpenVINO 2026.5 or newer
- Python 3.10+ and NumPy from the OS

Arch Linux:

```bash
# pulls in openvino, python-numpy, intel-npu-driver and intel-npu-compiler
sudo pacman -S python-openvino openvino-intel-npu-plugin
sudo reboot   # required once after installing the NPU driver/firmware

python3 -c "import openvino as ov; print(ov.Core().available_devices)"
# expected: ['CPU', 'GPU', 'NPU'] (GPU/NPU may be absent on other hardware)
```

Install `openvino-intel-gpu-plugin` too if you want to run with `DEVICE=GPU`.

Other distributions: install the OpenVINO runtime + Python bindings and the NPU
driver/firmware for your kernel (see OpenVINO docs).

## Quick start

Clone the repository, then:

```bash
cd npu-embedding-server

./setup.sh                         # venv + Python deps, checks OpenVINO devices
./.venv/bin/python fetch_model.py  # ONNX + tokenizer from Hugging Face (~550 MB)
./.venv/bin/python convert.py      # ONNX -> models/model_fp16_512.xml
./.venv/bin/python make_buckets.py # 128/256/512/1024 IRs (~1.1 GB total)

./run.sh                           # http://127.0.0.1:8765
```

Check it:

```bash
curl -s http://127.0.0.1:8765/health
curl -s http://127.0.0.1:8765/v1/embeddings \
  -H 'Content-Type: application/json' \
  -d '{"input":"search_query: how do I reset a password?"}'
```

The generated `models/` and `.ov_cache/` are gitignored; model weights are not
part of the repository.

## Layout

| Path                          | Purpose                                                             |
| ----------------------------- | ------------------------------------------------------------------- |
| `server.py`                   | OpenAI-compatible HTTP server (stdlib)                              |
| `embedder.py`                 | tokenizer, bucket routing, OpenVINO inference, pooling, idle unload |
| `fetch_model.py`              | download ONNX + tokenizer from Hugging Face                         |
| `convert.py`                  | ONNX → static FP16 OpenVINO IR                                      |
| `make_buckets.py`             | derive 128/256/512/1024 IRs                                         |
| `run.sh`                      | runtime wrapper (device/port/idle env)                              |
| `setup.sh`                    | venv + Python deps + OpenVINO check                                 |
| `install-service.sh`          | render + install the systemd user unit                              |
| `deploy/npu-embed.service.in` | systemd unit template                                               |
| `examples/opencode-mem/`      | sample config and integration notes                                 |
| `dev/`                        | latency/quality development tools                                   |
| `models/`                     | generated IRs + tokenizer (gitignored)                              |
| `.ov_cache/`                  | OpenVINO compile cache (gitignored)                                 |
| `LICENSE`                     | MIT license                                                         |

### Using an existing ONNX model

If you already have an ONNX file and tokenizer, skip `fetch_model.py`:

```bash
./.venv/bin/python convert.py --onnx /path/to/model.onnx --seq-len 512
./.venv/bin/python make_buckets.py
# put the tokenizer where the server expects it:
cp /path/to/tokenizer.json models/tokenizer.json
```

For a different Hugging Face repo:

```bash
./.venv/bin/python fetch_model.py --repo org/model --onnx-file onnx/model.onnx
./.venv/bin/python convert.py
./.venv/bin/python make_buckets.py
```

Set `POOLING` to match the model: `mean` (nomic, bge-base), `cls` (bge-m3),
`last` (Qwen3-Embedding). Also set `MODEL_ID` if you want the API responses and
the opencode-mem fingerprint to match the new model.

## Configuration

`run.sh` and the systemd unit pass these environment variables:

| Variable          | Default                      | Meaning                                        |
| ----------------- | ---------------------------- | ---------------------------------------------- |
| `DEVICE`          | `NPU`                        | OpenVINO device: `NPU`, `GPU`, `CPU`           |
| `HOST`            | `127.0.0.1`                  | Bind address                                   |
| `PORT`            | `8765`                       | HTTP port                                      |
| `IDLE_UNLOAD_SEC` | `300`                        | Release compiled models after idle (0 = never) |
| `PRELOAD`         | `0`                          | `1` compiles all buckets at startup            |
| `MODELS_DIR`      | `./models`                   | IR + tokenizer directory                       |
| `TOKENIZER_PATH`  | `$MODELS_DIR/tokenizer.json` | tokenizer file                                 |
| `OV_CACHE_DIR`    | `./.ov_cache`                | OpenVINO compile cache                         |
| `BUCKETS`         | `128,256,512,1024`           | must match generated IRs                       |
| `POOLING`         | `mean`                       | `mean`, `cls` or `last`                        |
| `MODEL_ID`        | `Xenova/nomic-embed-text-v1` | API model id / fingerprint string              |

Example:

```bash
DEVICE=GPU PORT=9000 IDLE_UNLOAD_SEC=60 ./run.sh
```

## API

- `POST /v1/embeddings` — `{ "input": "text" | ["a","b"], "model": "...", "input_type": "..." }`
- `GET /health` — status, device, pooling, loaded buckets, RSS
- `GET /v1/models` — model id
- `POST /admin/unload` — release compiled models immediately

By default the input is embedded **verbatim**. Pass the optional `input_type`
field to have the server prepend the matching Nomic task prefix:

| `input_type`                             | prefix              |
| ---------------------------------------- | ------------------- |
| `search_query`, `query`                  | `search_query: `    |
| `search_document`, `document`, `passage` | `search_document: ` |
| `clustering`                             | `clustering: `      |
| `classification`                         | `classification: `  |

Unknown values are ignored (text is embedded verbatim) and logged. Text that
already starts with the prefix is not prefixed twice, so clients such as
opencode-mem that prefix on their side can keep omitting `input_type`.

## systemd user service

```bash
./install-service.sh
systemctl --user status npu-embed
journalctl --user -u npu-embed -f
```

The installer renders `deploy/npu-embed.service.in` with this directory and
writes `~/.config/systemd/user/npu-embed.service`. The unit calls `run.sh`
directly (no long command line in the unit file).

Override settings with a drop-in:

```bash
systemctl --user edit npu-embed.service
```

```ini
[Service]
Environment=DEVICE=GPU PORT=8765 IDLE_UNLOAD_SEC=600
```

Remove the service:

```bash
./install-service.sh --uninstall
```

The unit is a systemd **user** service: it starts automatically when you log in.
Starting it before login (for example on a headless boot) is a separate concern
and is outside the scope of this setup.

## opencode-mem integration

See `examples/opencode-mem/config.jsonc`. The relevant settings:

```jsonc
"embeddingModel": "Xenova/nomic-embed-text-v1",
"embeddingDtype": "fp16",              // fingerprint only for a remote endpoint
"embeddingUseTaskPrefixes": true,      // nomic needs search_query:/search_document:
"embeddingApiUrl": "http://127.0.0.1:8765/v1",
"embeddingApiKey": "local-npu"
```

Changing model, pooling or prefixes changes the embedding fingerprint; re-embed
stored memories (opencode-mem migration/UI). Keep the same `MODEL_ID` and
dimensions to avoid unnecessary migrations.

## OpenViking integration

See `examples/openviking/embedding.json`. Merge this block into `ov.conf`:

```jsonc
"embedding": {
  "dense": {
    "provider": "openai",
    "model": "nomic-embed-text-v1",
    "api_key": "local-npu",          // required by OpenViking, ignored here
    "api_base": "http://127.0.0.1:8765/v1",
    "dimension": 768,
    "input": "text",
    "batch_size": 16,
    "query_param": "search_query",   // sent as input_type -> server prefixes
    "document_param": "search_document"
  }
}
```

## Shapes and limits

- Each bucket is a separate static IR. Inputs longer than the largest bucket are
  truncated. Add/remove lengths with `make_buckets.py --lengths ...` and update
  `BUCKETS`.
- The NPU compiler is slow on first use (~2–20 s per bucket); the OpenVINO cache
  in `.ov_cache/` makes later starts fast.
- Decode/mean-pooling runs outside the IR in NumPy; the IR returns hidden states.

## Performance (reference, Core Ultra 7 255U)

| Path                    | Sequence | Latency    |
| ----------------------- | -------- | ---------- |
| NPU                     | 128      | 15–19 ms   |
| NPU                     | 512      | ~70 ms     |
| NPU                     | 1024     | ~165 ms    |
| Idle (no bucket loaded) | —        | ~80 MB RSS |

First request after an idle unload: ~350 ms (cached recompile + embed).

## Development tools

- `dev/bench.py --device NPU --seq 128` — per-device latency
- `dev/quality.py --device NPU` — 60-pair retrieval benchmark
- `dev/ort_embed.cjs` — optional ORT reference vectors for the quality comparison.
  Requires the transformers.js package used by opencode-mem:
  `TRANSFORMERS_PATH=/path/to/@huggingface/transformers ORT_CACHE_DIR=/path/to/cache node dev/ort_embed.cjs`

## Troubleshooting

- **NPU missing from `available_devices`**: reboot after installing the driver,
  then check `journalctl -k -b | grep -i vpu` and `/dev/accel/accel0`.
- **Permission denied on `/dev/accel`**: the device should be group `render`; add
  your user to that group or fix the udev rule, then re-login.
- **Port already in use**: set `PORT=...`.
- **Stale compile cache**: remove `.ov_cache/` and restart.
- **Model mismatch in opencode-mem**: re-embed after changing model/pooling/
  prefixes (the fingerprint changes).

## License

MIT. See [LICENSE](LICENSE).
