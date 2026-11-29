#!/usr/bin/env python3
"""Precompute LLM embeddings for every sample and cache to .pt.

Since the LLM is frozen, its output for each (user, history, candidates)
triple is a constant. Compute once, save tensors, and let training load
from disk instead of re-running the LLM every epoch.

Output format::

    torch.save({
        "meta":    {...},
        "samples": [
            {
                "user_emb":      [d_user] or None,
                "item_embs":     [N, d_item],
                "relevance":     [N],
                "history_embs":  [H, d_item] or None,
                "candidate_ids": [N],
            },
            ...
        ],
    }, path)

Use ``--dtype float16`` to halve the disk footprint
(~2.7 GB instead of ~5.2 GB for ml-1m).
"""
import argparse
import json
import time
from pathlib import Path

import torch

from llm4rerank.llm_encoder import LLMEncoder
from llm4rerank.llm_client import LLMClient


def parse_features(v):
    return [x.strip() for x in v.split(",") if x.strip()] if v else []


def load_json(path):
    with open(path, encoding="utf-8") as f:
        try:
            return json.load(f)
        except json.JSONDecodeError:
            f.seek(0)
            return [json.loads(l) for l in f if l.strip()]


def to_cpu(t, dtype):
    if t is None:
        return None
    return t.detach().to("cpu", dtype=dtype)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--dataset", default="ml-1m")
    ap.add_argument("--model", default="./models/llama-3.1-8b-instruct")
    ap.add_argument("--user-features", default="user_id,age,occupation")
    ap.add_argument("--history-features", default="item_id,title,genre,year")
    ap.add_argument("--item-features", default="item_id,title,genre,year,score")
    ap.add_argument("--history-max", type=int, default=20)
    ap.add_argument("--dtype", choices=["float32", "float16"], default="float16",
                    help="Storage dtype. float16 halves disk use (~2.7 GB for ml-1m).")
    ap.add_argument("--limit", type=int, default=None,
                    help="Only encode the first N samples (debug).")
    args = ap.parse_args()

    samples = load_json(args.input)
    if isinstance(samples, dict):
        samples = [samples]
    if args.limit is not None and args.limit < len(samples):
        samples = samples[:args.limit]
    print(f"[precompute] {len(samples)} samples", flush=True)

    dtype = torch.float16 if args.dtype == "float16" else torch.float32

    llm = LLMClient(model=args.model, temperature=0.0, max_tokens=2048)
    encoder = LLMEncoder(
        llm_client=llm,
        user_features=parse_features(args.user_features),
        history_features=parse_features(args.history_features),
        item_features=parse_features(args.item_features),
        dataset_name=args.dataset,
        history_max=args.history_max,
    )

    cached = []
    n_ok = n_fail = 0
    t0 = time.time()

    for i, sample in enumerate(samples):
        try:
            out = encoder.encode_sample(
                sample["user_info"],
                sample["history_items"],
                sample["candidate_items"],
            )
            if isinstance(out, (tuple, list)) and len(out) == 4:
                user_emb, item_embs, relevance, history_embs = out
            else:
                user_emb, item_embs, relevance = out
                history_embs = None

            cached.append({
                "user_emb":      to_cpu(user_emb, dtype),
                "item_embs":     to_cpu(item_embs, dtype),
                "relevance":     to_cpu(relevance, dtype),
                "history_embs":  to_cpu(history_embs, dtype),
                "candidate_ids": [x["item_id"] for x in sample["candidate_items"]],
            })
            n_ok += 1
        except Exception as exc:
            print(f"[precompute] sample {i} failed: {exc}", flush=True)
            cached.append(None)
            n_fail += 1

        if (i + 1) % 100 == 0 or (i + 1) == len(samples):
            elapsed = time.time() - t0
            rate = (i + 1) / elapsed if elapsed > 0 else 0
            eta = (len(samples) - i - 1) / rate if rate > 0 else 0
            print(
                f"[precompute] {i+1}/{len(samples)}  "
                f"{rate:.1f}/s  elapsed={elapsed:.1f}s  eta={eta:.0f}s",
                flush=True,
            )

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "meta": {
            "n_samples":   len(samples),
            "n_ok":        n_ok,
            "n_fail":      n_fail,
            "dataset":     args.dataset,
            "history_max": args.history_max,
            "dtype":       args.dtype,
            "source":      str(Path(args.input).resolve()),
        },
        "samples": cached,
    }
    torch.save(payload, out_path)
    size_mb = out_path.stat().st_size / (1024 * 1024)
    print(f"[save] -> {out_path.resolve()}  ({size_mb:.1f} MB)", flush=True)
    print(f"[summary] ok={n_ok} fail={n_fail} dtype={args.dtype}", flush=True)


if __name__ == "__main__":
    main()