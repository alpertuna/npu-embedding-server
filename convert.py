#!/usr/bin/env python3
"""Convert an ONNX embedding model to a static-shape FP16 OpenVINO IR.

By default reads models/source/onnx/model.onnx (as downloaded by fetch_model.py)
and writes models/model_fp16_<seq_len>.xml. Use --onnx to point at another file.
"""
import argparse
import os

import openvino as ov

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_ONNX = os.environ.get(
    "ONNX_PATH", os.path.join(HERE, "models", "source", "onnx", "model.onnx")
)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--onnx", default=DEFAULT_ONNX, help="source ONNX model")
    ap.add_argument("--seq-len", type=int, default=512, help="static sequence length")
    ap.add_argument(
        "--out-dir", default=os.path.join(HERE, "models"), help="output directory"
    )
    args = ap.parse_args()

    if not os.path.exists(args.onnx):
        raise SystemExit(
            f"ONNX model not found: {args.onnx}\n"
            "Run ./fetch_model.py first, or pass --onnx /path/to/model.onnx"
        )

    os.makedirs(args.out_dir, exist_ok=True)
    print(f"converting {args.onnx} (seq_len={args.seq_len})", flush=True)
    model = ov.convert_model(args.onnx)
    print("inputs:", flush=True)
    for i in model.inputs:
        print("  ", i.get_any_name(), i.get_partial_shape(), i.get_element_type(), flush=True)
    print("outputs:", flush=True)
    for o in model.outputs:
        print("  ", o.get_any_name(), o.get_partial_shape(), o.get_element_type(), flush=True)

    # NPU requires static shapes.
    model.reshape({i.get_any_name(): [1, args.seq_len] for i in model.inputs})
    out = os.path.join(args.out_dir, f"model_fp16_{args.seq_len}.xml")
    ov.save_model(model, out, compress_to_fp16=True)
    size_mb = os.path.getsize(out.replace(".xml", ".bin")) / 1024 / 1024
    print(f"saved {out} ({size_mb:.0f} MB weights)", flush=True)


if __name__ == "__main__":
    main()
