#!/usr/bin/env python3
"""Retrieval-quality + cross-runtime comparison for the OpenVINO embeddings."""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

from embedder import Encoder


def cos(a, b):
    a = np.asarray(a, dtype=np.float32)
    b = np.asarray(b, dtype=np.float32)
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


def metrics(doc_vecs, query_vecs):
    ranks = []
    for qi, qv in enumerate(query_vecs):
        scores = [cos(qv, dv) for dv in doc_vecs]
        order = np.argsort(scores)[::-1]
        ranks.append(int(np.where(order == qi)[0][0]) + 1)
    ranks = np.array(ranks)
    return {
        "top1": round(float((ranks == 1).mean()), 3),
        "top3": round(float((ranks <= 3).mean()), 3),
        "mrr": round(float((1.0 / ranks).mean()), 3),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="NPU")
    args = ap.parse_args()

    ds = json.load(open(os.path.join(HERE, "dataset.json")))
    enc = Encoder(args.device)
    docs = np.array([enc.embed(t, "document") for t in ds["docs"]])
    queries = np.array([enc.embed(t, "query") for t in ds["queries"]])
    print(f"{args.device}: {json.dumps(metrics(docs, queries))}")

    ort_path = os.path.join(HERE, "ort_vectors.json")
    if os.path.exists(ort_path):
        ort = json.load(open(ort_path))
        od, oq = np.array(ort["docs"]), np.array(ort["queries"])
        doc_c = [cos(docs[i], od[i]) for i in range(len(docs))]
        q_c = [cos(queries[i], oq[i]) for i in range(len(queries))]
        allc = doc_c + q_c
        print(f"ORT q8: {json.dumps(metrics(od, oq))}")
        print(
            f"cross-runtime cosine vs ORT q8: mean={np.mean(allc):.5f} "
            f"min={np.min(allc):.5f} (docs mean={np.mean(doc_c):.5f}, queries mean={np.mean(q_c):.5f})"
        )


if __name__ == "__main__":
    main()
