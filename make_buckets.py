#!/usr/bin/env python3
"""Derive additional static-shape IRs from one base model for NPU length bucketing."""
import argparse
import os

import openvino as ov

HERE = os.path.dirname(os.path.abspath(__file__))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--base",
        default=os.path.join(HERE, "models", "model_fp16_512.xml"),
        help="base IR (usually the 512 model produced by convert.py)",
    )
    ap.add_argument(
        "--lengths", default="128,256,512,1024", help="comma-separated bucket lengths"
    )
    ap.add_argument(
        "--out-dir", default=os.path.join(HERE, "models"), help="output directory"
    )
    args = ap.parse_args()

    if not os.path.exists(args.base):
        raise SystemExit(f"base model not found: {args.base}\nRun ./convert.py first")

    lengths = sorted({int(x) for x in args.lengths.split(",") if x.strip()})
    core = ov.Core()
    for length in lengths:
        out = os.path.join(args.out_dir, f"model_fp16_{length}.xml")
        if os.path.abspath(out) == os.path.abspath(args.base):
            print(f"skip {out} (base)", flush=True)
            continue
        model = core.read_model(args.base)
        model.reshape({i.get_any_name(): [1, length] for i in model.inputs})
        ov.save_model(model, out)
        print(f"saved {out}", flush=True)


if __name__ == "__main__":
    main()
