#!/usr/bin/env python3
"""Minimal OpenAI-compatible embeddings server backed by OpenVINO (NPU/GPU/CPU).

Endpoint: POST /v1/embeddings
  { "input": str | [str], "model": "...", "input_type": "..." }
Response:  { "object": "list", "data": [{ "object": "embedding", "index": i, "embedding": [...] }], ... }

Models compile lazily and are released after --idle-unload-sec of inactivity, so
an idle server uses ~80 MB instead of ~1.2 GB. The OpenVINO cache makes reloads
~0.3 s per bucket.

Input text is embedded verbatim unless the optional "input_type" body field is
supplied, in which case the matching Nomic task prefix is prepended:
search_query:, search_document:, clustering: or classification:. Clients that
already prefix the text themselves (opencode-mem) can keep omitting it.
"""
import argparse
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from embedder import Encoder, MODEL_ID

# Nomic task prefixes. "query"/"document"/"passage" are the aliases other
# OpenAI-compatible embedding clients use for the same two task types.
TASK_PREFIXES = {
    "search_query": "search_query: ",
    "query": "search_query: ",
    "search_document": "search_document: ",
    "document": "search_document: ",
    "passage": "search_document: ",
    "clustering": "clustering: ",
    "classification": "classification: ",
}


class Handler(BaseHTTPRequestHandler):
    encoder: Encoder = None
    model_id: str = MODEL_ID

    def log_message(self, fmt, *args):
        print(f"{self.address_string()} - {fmt % args}", flush=True)

    def _send(self, code: int, payload: dict):
        body = json.dumps(payload).encode()
        try:
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            # The client hung up before reading the response (timeout, cancelled
            # request, aborted process). Nothing left to deliver, so drop it.
            self.close_connection = True

    def do_GET(self):
        if self.path in ("/health", "/v1/health", "/admin/status"):
            return self._send(200, {"status": "ok", **self.encoder.stats()})
        if self.path in ("/v1/models", "/models"):
            return self._send(
                200,
                {
                    "object": "list",
                    "data": [
                        {"id": self.model_id, "object": "model", "owned_by": "local"}
                    ],
                },
            )
        return self._send(404, {"error": "not found"})

    def do_POST(self):
        if self.path in ("/admin/unload", "/v1/admin/unload"):
            return self._send(200, {"released": self.encoder.unload_all(), **self.encoder.stats()})
        if self.path not in ("/v1/embeddings", "/embeddings"):
            return self._send(404, {"error": "not found"})

        try:
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length) or b"{}")
        except ValueError:
            return self._send(400, {"error": "invalid JSON body"})
        if not isinstance(body, dict):
            return self._send(400, {"error": "body must be a JSON object"})

        inp = body.get("input")
        if isinstance(inp, str):
            texts = [inp]
        elif isinstance(inp, list) and all(isinstance(x, str) for x in inp):
            texts = inp
        else:
            return self._send(400, {"error": "input must be a string or list of strings"})

        input_type = body.get("input_type")
        if input_type is not None and not isinstance(input_type, str):
            return self._send(400, {"error": "input_type must be a string"})
        task = (input_type or "").strip().lower()
        prefix = TASK_PREFIXES.get(task)
        if task and prefix is None:
            print(f"ignoring unknown input_type={task!r}", flush=True)
        if prefix:
            texts = [t if t.startswith(prefix) else prefix + t for t in texts]

        try:
            data = []
            for i, text in enumerate(texts):
                vec = self.encoder.embed_raw(text)
                data.append(
                    {
                        "object": "embedding",
                        "index": i,
                        "embedding": [float(x) for x in vec],
                    }
                )
        except Exception as e:  # noqa: BLE001
            return self._send(500, {"error": f"{type(e).__name__}: {e}"})

        model = body.get("model") or self.model_id
        return self._send(
            200,
            {
                "object": "list",
                "data": data,
                "model": model,
                "usage": {"prompt_tokens": 0, "total_tokens": 0},
            },
        )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="NPU", choices=["NPU", "GPU", "CPU"])
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument(
        "--idle-unload-sec",
        type=int,
        default=300,
        help="release compiled models after this many idle seconds (0 = never)",
    )
    ap.add_argument("--preload", action="store_true", help="compile all buckets at startup")
    args = ap.parse_args()

    print(
        f"loading OpenVINO nomic-embed on {args.device} "
        f"(idle unload {args.idle_unload_sec}s) ...",
        flush=True,
    )
    enc = Encoder(args.device, idle_unload_sec=args.idle_unload_sec)
    if args.preload:
        enc.warmup()
        print("all buckets compiled", flush=True)

    Handler.encoder = enc
    Handler.model_id = MODEL_ID
    srv = ThreadingHTTPServer((args.host, args.port), Handler)
    srv.daemon_threads = True
    print(f"listening on http://{args.host}:{args.port}/v1/embeddings (device={args.device})", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        enc.stop()
        srv.server_close()


if __name__ == "__main__":
    main()
