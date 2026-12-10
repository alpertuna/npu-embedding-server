#!/usr/bin/env python3
"""Download the source ONNX model + tokenizer from Hugging Face.

Default: Xenova/nomic-embed-text-v1 (ONNX is fp32, ~550 MB). Files land in
models/source/ and the tokenizer is copied to models/tokenizer.json.
"""
import argparse
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--repo", default=os.environ.get("HF_REPO", "Xenova/nomic-embed-text-v1")
    )
    ap.add_argument(
        "--onnx-file", default="onnx/model.onnx", help="path inside the HF repo"
    )
    ap.add_argument(
        "--dest", default=os.path.join(HERE, "models", "source"), help="download dir"
    )
    ap.add_argument(
        "--tokenizer-out",
        default=os.path.join(HERE, "models", "tokenizer.json"),
        help="where the server expects tokenizer.json",
    )
    args = ap.parse_args()

    try:
        from huggingface_hub import hf_hub_download
    except ImportError:
        sys.exit("huggingface_hub is missing. Run ./setup.sh first.")

    os.makedirs(args.dest, exist_ok=True)
    files = ["config.json", "tokenizer.json", "tokenizer_config.json", args.onnx_file]
    for filename in files:
        path = hf_hub_download(
            repo_id=args.repo, filename=filename, local_dir=args.dest
        )
        size_mb = os.path.getsize(path) / 1024 / 1024
        print(f"downloaded {filename} ({size_mb:.1f} MB) -> {path}", flush=True)

    src_tokenizer = os.path.join(args.dest, "tokenizer.json")
    if not os.path.exists(src_tokenizer):
        sys.exit(f"tokenizer.json not found in {args.dest}")
    os.makedirs(os.path.dirname(args.tokenizer_out), exist_ok=True)
    shutil.copy2(src_tokenizer, args.tokenizer_out)
    print(f"tokenizer copied to {args.tokenizer_out}", flush=True)
    print("Next: ./.venv/bin/python convert.py && ./.venv/bin/python make_buckets.py")


if __name__ == "__main__":
    main()
