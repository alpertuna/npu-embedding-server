#!/usr/bin/env python3
"""Compile and benchmark the OpenVINO IR on CPU/GPU/NPU, and check tokenizer output."""
import argparse
import os
import time

import numpy as np
import openvino as ov
from tokenizers import Tokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
MODELS = os.environ.get("MODELS_DIR", os.path.join(ROOT, "models"))
TOKENIZER = os.environ.get("TOKENIZER_PATH", os.path.join(MODELS, "tokenizer.json"))
SEQ_LEN = 512

SAMPLE = "The API rate limit is 100 requests per minute per user."


def build_tokenizer(seq_len: int = SEQ_LEN) -> Tokenizer:
    tok = Tokenizer.from_file(TOKENIZER)
    tok.enable_truncation(max_length=seq_len, strategy="longest_first")
    tok.enable_padding(length=seq_len, pad_id=0, pad_token="[PAD]")
    return tok


def encode(tok: Tokenizer, text: str):
    enc = tok.encode(text)
    return (
        np.array([enc.ids], dtype=np.int64),
        np.array([enc.type_ids], dtype=np.int64),
        np.array([enc.attention_mask], dtype=np.int64),
    )


def mean_pooling(hidden: np.ndarray, mask: np.ndarray) -> np.ndarray:
    m = mask.astype(np.float32)[..., None]
    pooled = (hidden * m).sum(axis=1) / np.clip(m.sum(axis=1), 1e-9, None)
    return pooled / np.linalg.norm(pooled, axis=1, keepdims=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="NPU")
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--seq", type=int, default=512)
    args = ap.parse_args()

    model_path = os.path.join(MODELS, f"model_fp16_{args.seq}.xml")
    tok = build_tokenizer(args.seq)
    ids, ttype, mask = encode(tok, SAMPLE)
    print(f"token count (incl specials): {int(mask.sum())}", flush=True)

    core = ov.Core()
    model = core.read_model(model_path)
    print(f"compiling on {args.device} ...", flush=True)
    t0 = time.perf_counter()
    compiled = core.compile_model(model, args.device)
    compile_s = time.perf_counter() - t0
    print(f"compile: {compile_s:.1f}s", flush=True)

    infer = compiled.create_infer_request()

    def run():
        infer.infer({"input_ids": ids, "token_type_ids": ttype, "attention_mask": mask})
        return infer.get_output_tensor(0).data

    out = run()  # warm
    emb = mean_pooling(out, mask)
    print(f"embedding dim: {emb.shape[1]}  norm: {np.linalg.norm(emb[0]):.4f}", flush=True)
    print(f"first5: {np.round(emb[0][:5], 5).tolist()}", flush=True)

    lat = []
    for _ in range(args.runs):
        t = time.perf_counter()
        run()
        lat.append((time.perf_counter() - t) * 1000)
    print(
        f"{args.device} latency ms: min={min(lat):.1f} med={sorted(lat)[len(lat)//2]:.1f} "
        f"max={max(lat):.1f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
