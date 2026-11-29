#!/usr/bin/env python3
"""Train the GNN/SA/MLP reranker with ListNet + full per-epoch evaluation."""
import argparse
import ast
import json
import math
from pathlib import Path

import torch

from llm4rerank import Reranking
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


# ---------- metrics ----------
def _dcg(rels):
    return sum((2 ** r - 1) / math.log2(i + 2) for i, r in enumerate(rels))


def _ndcg_at_k(ranking, id2score, k):
    rels = [id2score.get(x, 0.0) for x in ranking[:k]]
    ideal = sorted(id2score.values(), reverse=True)[:k]
    idcg = _dcg(ideal)
    return _dcg(rels) / idcg if idcg > 0 else 0.0


def _mrr_at_k(ranking, id2score, k, pos_threshold=4):
    for i, x in enumerate(ranking[:k]):
        if id2score.get(x, 0.0) >= pos_threshold:
            return 1.0 / (i + 1)
    return 0.0


def _hit_at_k(ranking, id2score, k, pos_threshold=4):
    return 1.0 if any(id2score.get(x, 0) >= pos_threshold for x in ranking[:k]) else 0.0


def _div_at_k(ranking, id2genres, k):
    genres = []
    for x in ranking[:k]:
        genres.extend(id2genres.get(x, []))
    if not genres:
        return 0.0
    return len(set(genres)) / len(genres)


def _normalize_genre(v):
    """统一解析 genre 字段（list / list 字符串 / | 分隔 / 单值）。"""
    if isinstance(v, list):
        return [str(x) for x in v]
    if isinstance(v, str):
        s = v.strip()
        if s.startswith("[") and s.endswith("]"):
            try:
                val = ast.literal_eval(s)
                if isinstance(val, list):
                    return [str(x) for x in val]
            except (ValueError, SyntaxError):
                pass
        return [t.strip() for t in s.split("|") if t.strip()]
    return []


def compute_all_metrics(ranks):
    """一次性算 ndcg@10, ndcg@5, mrr@10, hit@10, div@10。"""
    acc = {k: 0.0 for k in ("ndcg10", "ndcg5", "mrr", "hit", "div")}
    n = 0
    for sample, ranking in ranks:
        cands = sample["candidate_items"]
        id2score = {c["item_id"]: float(c.get("score", 0)) for c in cands}
        id2genres = {c["item_id"]: _normalize_genre(c.get("genre")) for c in cands}

        acc["ndcg10"] += _ndcg_at_k(ranking, id2score, 10)
        acc["ndcg5"]  += _ndcg_at_k(ranking, id2score, 5)
        acc["mrr"]    += _mrr_at_k(ranking, id2score, 10)
        acc["hit"]    += _hit_at_k(ranking, id2score, 10)
        acc["div"]    += _div_at_k(ranking, id2genres, 10)
        n += 1
    if n == 0:
        return acc
    return {k: v / n for k, v in acc.items()}


def main():
    ap = argparse.ArgumentParser(description="Train an End-to-End LTR Reranker.")

    # Data and model
    ap.add_argument("--train-input", required=True)
    ap.add_argument("--val-input", default=None)
    ap.add_argument("--output-ckpt", required=True)
    ap.add_argument("--dataset", default="ml-1m")
    ap.add_argument("--model", default="./models/llama-3.1-8b-instruct")

    # Features
    ap.add_argument("--user-features", default="user_id,age,occupation")
    ap.add_argument("--history-features", default="item_id,title,genre,year")
    ap.add_argument("--item-features", default="item_id,title,genre,year,score")

    # Reranking
    ap.add_argument("--history-max", type=int, default=20)
    ap.add_argument("--top-k", type=int, default=10)

    # Backbone
    ap.add_argument("--mlp-hidden", type=int, default=128)
    ap.add_argument("--mlp-layers", type=int, default=2)
    ap.add_argument("--mlp-lr", type=float, default=1e-3)
    ap.add_argument("--model-type", choices=["mlp", "selfattn", "gnn"], default="gnn")
    ap.add_argument("--attn-heads", type=int, default=4)
    ap.add_argument("--gnn-neighbors", type=int, default=8)

    # Training target
    ap.add_argument("--label-mode", choices=["graded", "binary"], default="graded")
    ap.add_argument("--loss-type", choices=["listnet", "bce"], default="listnet")
    ap.add_argument("--listnet-temperature", type=float, default=1.0)

    # Diversity (log only, not in loss)
    ap.add_argument("--lambda-div", type=float, default=0.0)
    ap.add_argument("--diversity-type",
                    choices=["genre", "genre_topk", "embedding"], default="genre")
    ap.add_argument("--diversity-temperature", type=float, default=0.2)

    # Epochs / Log / Eval
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--log-every", type=int, default=1)
    ap.add_argument("--eval-every-epoch", action="store_true",
                    help="Evaluate after every epoch and save best checkpoint.")
    ap.add_argument("--eval-every", type=int, default=1,
                    help="Only evaluate when epoch %% eval_every == 0 (final epoch always eval).")

    # Fast-iteration limits
    ap.add_argument("--train-limit", type=int, default=None,
                    help="Only use first N training samples (for fast iteration).")
    ap.add_argument("--val-limit", type=int, default=None,
                    help="Only use first N validation samples (for fast eval).")

    args = ap.parse_args()

    # ---------- data ----------
    train = load_json(args.train_input)
    if isinstance(train, dict):
        train = [train]
    if args.train_limit is not None and args.train_limit < len(train):
        train = train[:args.train_limit]
        print(f"[data] LIMIT train to {len(train)} samples", flush=True)
    print(f"[data] train samples = {len(train)}", flush=True)

    val = None
    if args.val_input:
        val = load_json(args.val_input)
        if isinstance(val, dict):
            val = [val]
        if args.val_limit is not None and args.val_limit < len(val):
            val = val[:args.val_limit]
            print(f"[data] LIMIT val to {len(val)} samples", flush=True)
        print(f"[data] val samples   = {len(val)}", flush=True)

    # ---------- LLM + reranker ----------
    llm = LLMClient(model=args.model, temperature=0.0, max_tokens=2048)

    reranker = Reranking(
        dataset_name=args.dataset,
        llm=llm,
        user_fea=parse_features(args.user_features),
        his_item_fea=parse_features(args.history_features),
        item_fea=parse_features(args.item_features),
        top_k=args.top_k,
        history_max=args.history_max,
        mlp_hidden=args.mlp_hidden,
        mlp_layers=args.mlp_layers,
        mlp_lr=args.mlp_lr,
        lambda_div=args.lambda_div,
        diversity_temperature=args.diversity_temperature,
        diversity_type=args.diversity_type,
        label_mode=args.label_mode,
        loss_type=args.loss_type,
        listnet_temperature=args.listnet_temperature,
        model_type=args.model_type,
        attn_heads=args.attn_heads,
        gnn_neighbors=args.gnn_neighbors,
    )

    print(
        f"[train] backbone={args.model_type} loss={args.loss_type} "
        f"epochs={args.epochs} train_n={len(train)} "
        f"{'val_n=' + str(len(val)) if val else 'no-val'} "
        f"gnn_k={args.gnn_neighbors} T_listnet={args.listnet_temperature}",
        flush=True,
    )

    # ---------- evaluation helpers ----------
    def evaluate_full(rk, val_data):
        rk.mlp.model.eval()
        ranks = []
        for s in val_data:
            try:
                ranking, _, _ = rk.rerank(s)
                ranks.append((s, ranking))
            except Exception as e:
                print(f"[val] skip: {e}", flush=True)
        return compute_all_metrics(ranks)

    best = {"ndcg10": -1.0, "state": None}
    on_epoch_end = None

    if args.eval_every_epoch and val is not None:
        def on_epoch_end(ep, rk):
            # 控制评估频率（final epoch 一定评估）
            if ep % args.eval_every != 0 and ep != args.epochs:
                return
            m = evaluate_full(rk, val)
            print(
                f"[val] epoch {ep} "
                f"ndcg@10={m['ndcg10']:.4f} "
                f"ndcg@5={m['ndcg5']:.4f} "
                f"mrr@10={m['mrr']:.4f} "
                f"hit@10={m['hit']:.4f} "
                f"div@10={m['div']:.4f}",
                flush=True,
            )
            if m["ndcg10"] > best["ndcg10"]:
                best["ndcg10"] = m["ndcg10"]
                best["state"] = {
                    k: v.detach().clone()
                    for k, v in rk.mlp.model.state_dict().items()
                }

    # ---------- train ----------
    reranker.fit(
        train,
        epochs=args.epochs,
        log_every=args.log_every,
        on_epoch_end=on_epoch_end,
    )

    # ---------- save ----------
    ckpt = Path(args.output_ckpt)
    ckpt.parent.mkdir(parents=True, exist_ok=True)

    if best["state"] is not None:
        payload = best["state"]
        print(
            f"[save] saving BEST checkpoint (ndcg@10={best['ndcg10']:.4f})",
            flush=True,
        )
    else:
        payload = reranker.mlp.model.state_dict()
        print(f"[save] saving FINAL checkpoint", flush=True)

    torch.save(payload, ckpt)
    print(f"[save] model -> {ckpt.resolve()}", flush=True)

    # ---------- final eval if not run per-epoch ----------
    if val is not None and not args.eval_every_epoch:
        m = evaluate_full(reranker, val)
        print(
            f"[val] final "
            f"ndcg@10={m['ndcg10']:.4f} "
            f"ndcg@5={m['ndcg5']:.4f} "
            f"mrr@10={m['mrr']:.4f} "
            f"hit@10={m['hit']:.4f} "
            f"div@10={m['div']:.4f}",
            flush=True,
        )


if __name__ == "__main__":
    main()