"""OpenVINO encoder with static-shape buckets (NPU-friendly).

Models compile lazily and are released after an idle period. OpenVINO's on-disk
cache makes a later recompile cheap (~0.3 s per bucket), so an idle-heavy server
can sit at ~80 MB RSS instead of keeping every bucket resident.

Environment:
  MODELS_DIR    directory containing model_fp16_<len>.xml/.bin (default: ./models)
  TOKENIZER_PATH tokenizer.json (default: $MODELS_DIR/tokenizer.json)
  OV_CACHE_DIR  OpenVINO compile cache (default: ./.ov_cache)
  MODEL_ID      model name reported by the API (default: Xenova/nomic-embed-text-v1)
  BUCKETS       comma-separated bucket lengths (default: 128,256,512,1024)
  POOLING       mean | cls | last (default: mean)
"""
import gc
import os
import threading
import time

import numpy as np
import openvino as ov
from tokenizers import Tokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
MODELS = os.environ.get("MODELS_DIR", os.path.join(HERE, "models"))
OV_CACHE = os.environ.get("OV_CACHE_DIR", os.path.join(HERE, ".ov_cache"))
TOKENIZER = os.environ.get("TOKENIZER_PATH", os.path.join(MODELS, "tokenizer.json"))
MODEL_ID = os.environ.get("MODEL_ID", "Xenova/nomic-embed-text-v1")
BUCKETS = sorted({int(x) for x in os.environ.get("BUCKETS", "128,256,512,1024").split(",") if x.strip()})
MAX_LEN = BUCKETS[-1]
POOLING = os.environ.get("POOLING", "mean").strip().lower()

if POOLING not in ("mean", "cls", "last"):
    raise ValueError(f"POOLING must be mean, cls or last, got {POOLING!r}")


def rss_mb() -> float:
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) / 1024
    except OSError:
        pass
    return -1.0


class Encoder:
    def __init__(self, device: str = "NPU", idle_unload_sec: int = 300):
        self.device = device
        self.idle_unload_sec = idle_unload_sec
        self.tok = Tokenizer.from_file(TOKENIZER)
        self.tok.enable_truncation(max_length=MAX_LEN, strategy="longest_first")
        self.core = ov.Core()
        try:
            self.core.set_property({"CACHE_DIR": OV_CACHE})
        except Exception:
            pass
        self.reqs = {}
        self.input_names = {}
        self.last_used = {}
        self.lock = threading.Lock()
        self._stop = threading.Event()
        self._reaper = None
        if idle_unload_sec > 0:
            self._reaper = threading.Thread(target=self._reap_loop, daemon=True)
            self._reaper.start()

    # --- lifecycle -------------------------------------------------------
    def _reap_loop(self) -> None:
        interval = max(5.0, min(30.0, self.idle_unload_sec / 2))
        while not self._stop.wait(interval):
            now = time.monotonic()
            with self.lock:
                stale = [
                    b for b, t in self.last_used.items() if now - t >= self.idle_unload_sec
                ]
                for b in stale:
                    self.reqs.pop(b, None)
                    self.last_used.pop(b, None)
            if stale:
                gc.collect()
                print(
                    f"idle unload: released buckets {stale} "
                    f"(idle {self.idle_unload_sec}s) RSS={rss_mb():.0f} MB",
                    flush=True,
                )

    def unload_all(self) -> list:
        with self.lock:
            released = sorted(self.reqs)
            self.reqs.clear()
            self.last_used.clear()
        gc.collect()
        print(f"unloaded buckets {released} RSS={rss_mb():.0f} MB", flush=True)
        return released

    def stop(self) -> None:
        self._stop.set()

    def stats(self) -> dict:
        with self.lock:
            return {
                "device": self.device,
                "pooling": POOLING,
                "model": MODEL_ID,
                "rss_mb": round(rss_mb(), 1),
                "loaded_buckets": sorted(self.reqs),
                "idle_unload_sec": self.idle_unload_sec,
            }

    # --- inference -------------------------------------------------------
    def _bucket(self, n: int) -> int:
        return next((b for b in BUCKETS if b >= n), MAX_LEN)

    def _req(self, bucket: int):
        if bucket not in self.reqs:
            path = os.path.join(MODELS, f"model_fp16_{bucket}.xml")
            model = self.core.read_model(path)
            self.input_names[bucket] = [i.get_any_name() for i in model.inputs]
            compiled = self.core.compile_model(model, self.device)
            self.reqs[bucket] = compiled.create_infer_request()
        return self.reqs[bucket]

    def warmup(self) -> None:
        with self.lock:
            for b in BUCKETS:
                self._req(b)
                self.last_used[b] = time.monotonic()

    def embed_raw(self, text: str) -> np.ndarray:
        """Embed text verbatim. The caller is responsible for task prefixes."""
        with self.lock:
            enc = self.tok.encode(text)
            ids = enc.ids[:MAX_LEN]
            n = len(ids)
            bucket = self._bucket(n)
            pad = bucket - n
            input_ids = np.array([ids + [0] * pad], dtype=np.int64)
            type_ids = np.array([enc.type_ids[:n] + [0] * pad], dtype=np.int64)
            mask = np.array([[1] * n + [0] * pad], dtype=np.int64)
            req = self._req(bucket)
            feeds = {}
            for name in self.input_names[bucket]:
                if name == "input_ids":
                    feeds[name] = input_ids
                elif name == "attention_mask":
                    feeds[name] = mask
                elif name == "token_type_ids":
                    feeds[name] = type_ids
                else:
                    raise ValueError(
                        f"unsupported model input {name!r}; expected "
                        "input_ids/attention_mask/token_type_ids"
                    )
            req.infer(feeds)
            self.last_used[bucket] = time.monotonic()
            hidden = req.get_output_tensor(0).data

            if POOLING == "cls":
                pooled = hidden[:, 0]
            elif POOLING == "last":
                pooled = hidden[:, n - 1]
            else:
                m = mask.astype(np.float32)[..., None]
                pooled = (hidden * m).sum(axis=1) / np.clip(m.sum(axis=1), 1e-9, None)

            return (pooled / np.linalg.norm(pooled, axis=1, keepdims=True))[0]

    def embed(self, text: str, task: str) -> np.ndarray:
        prefix = "search_document: " if task == "document" else "search_query: "
        return self.embed_raw(prefix + text)
