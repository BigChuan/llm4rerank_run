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


def load_emb_cache(path):
    """Load precomputed sample embeddings; return list (may contain None)."""
    if path is None:
        return None
    payload = torch.load(path, map_location="cpu", weights_only=False)
    samples = payload["samples"]
    meta = payload.get("meta", {})
    print(
        f"[cache] loaded {len(samples)} entries from {path} "
        f"(dtype={meta.get('dtype','?')}, ok={meta.get('n_ok','?')})",
        flush=True,
    )
    return samples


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

    # ---------- data ----------
    ap.add_argument("--train-input", required=True)
    ap.add_argument("--val-input", default=None)
    ap.add_argument("--output-ckpt", required=True)
    ap.add_argument("--dataset", default="ml-1m")
    ap.add_argument("--model", default="./models/llama-3.1-8b-instruct")

    # ---------- **embedding cache** ----------
    ap.add_argument("--train-emb-cache", default=None,
                    help=".pt file produced by precompute_embeddings.py (train).")
    ap.add_argument("--val-emb-cache", default=None,
                    help=".pt file produced by precompute_embeddings.py (val).")

    # ---------- features ----------
    ap.add_argument("--user-features", default="user_id,age,occupation")
    ap.add_argument("--history-features", default="item_id,title,genre,year")
    ap.add_argument("--item-features", default="item_id,title,genre,year,score")
    ap.add_argument("--history-max", type=int, default=20)
    ap.add_argument("--top-k", type=int, default=10)

    # ---------- backbone ----------
    ap.add_argument("--model-type", choices=["mlp", "selfattn", "gnn"], default="gnn")
    ap.add_argument("--gnn-hidden", type=int, default=128)
    ap.add_argument("--gnn-layers", type=int, default=2)
    ap.add_argument("--gnn-lr", type=float, default=1e-3)
    ap.add_argument("--attn-heads", type=int, default=4)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--llm-feat-dim", type=int, default=10)

    # ---------- loss ----------
    ap.add_argument("--label-mode", choices=["graded", "binary"], default="graded")
    ap.add_argument("--loss-type", choices=["listnet", "bce"], default="listnet")
    ap.add_argument("--listnet-temperature", type=float, default=1.0)

    # ---------- diversity ----------
    ap.add_argument("--lambda-div", type=float, default=0.0)
    ap.add_argument("--lambda-mmr", type=float, default=1.0)
    ap.add_argument("--diversity-type", choices=["genre", "embedding"], default="genre")
    ap.add_argument("--diversity-temperature", type=float, default=0.2)

    # ---------- training loop ----------
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--log-every", type=int, default=1)
    ap.add_argument("--eval-every-epoch", action="store_true")
    ap.add_argument("--eval-every", type=int, default=1)
    ap.add_argument("--train-limit", type=int, default=None)
    ap.add_argument("--val-limit", type=int, default=None)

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

    # ---------- embedding caches ----------
    train_cached_full = load_emb_cache(args.train_emb_cache)
    if train_cached_full is not None and len(train_cached_full) < len(train):
        print(
            f"[cache] WARNING: train cache ({len(train_cached_full)}) < "
            f"train samples ({len(train)}); disabling cache",
            flush=True,
        )
        train_cached_full = None
    train_cached = train_cached_full[:len(train)] if train_cached_full is not None else None

    val_cached_full = load_emb_cache(args.val_emb_cache) if val is not None else None
    if val is not None and val_cached_full is not None and len(val_cached_full) < len(val):
        print(
            f"[cache] WARNING: val cache ({len(val_cached_full)}) < "
            f"val samples ({len(val)}); disabling cache",
            flush=True,
        )
        val_cached_full = None
    val_cached = val_cached_full[:len(val)] if (val is not None and val_cached_full is not None) else None

    # ---------- LLM + reranker ----------
    # When caches are fully populated we can skip loading the LLM entirely
    # — but the Reranking constructor still expects an llm_client. Pass a
    # dummy client with temperature 0 that will simply never be called.
    if train_cached is not None and (val is None or val_cached is not None):
        print("[cache] using cached embeddings; LLM calls skipped", flush=True)
        try:
            from llm4rerank.llm_client import NoopLLMClient
            llm = NoopLLMClient()
        except Exception:
            # Fallback: still instantiate the real client (LLM weights will
            # be loaded but never queried).
            llm = LLMClient(model=args.model, temperature=0.0, max_tokens=2048)
    else:
        llm = LLMClient(model=args.model, temperature=0.0, max_tokens=2048)

    reranker = Reranking(
        dataset_name=args.dataset,
        llm=llm,
        user_fea=parse_features(args.user_features),
        his_item_fea=parse_features(args.history_features),
        item_fea=parse_features(args.item_features),
        top_k=args.top_k,
        history_max=args.history_max,
        gnn_hidden=args.gnn_hidden,
        gnn_layers=args.gnn_layers,
        gnn_lr=args.gnn_lr,
        dropout=args.dropout,
        weight_decay=args.weight_decay,
        llm_feat_dim=args.llm_feat_dim,
        lambda_div=args.lambda_div,
        lambda_mmr=args.lambda_mmr,
        diversity_temperature=args.diversity_temperature,
        diversity_type=args.diversity_type,
        label_mode=args.label_mode,
        loss_type=args.loss_type,
        listnet_temperature=args.listnet_temperature,
        model_type=args.model_type,
        attn_heads=args.attn_heads,
    )

    print(
        f"[train] backbone={args.model_type} loss={args.loss_type} "
        f"epochs={args.epochs} train_n={len(train)} "
        f"{'val_n=' + str(len(val)) if val else 'no-val'} "
        f"T_listnet={args.listnet_temperature} "
        f"llm_feat_dim={args.llm_feat_dim} "
        f"lambda_div={args.lambda_div} lambda_mmr={args.lambda_mmr} "
        f"train_cache={'yes' if train_cached else 'no'} "
        f"val_cache={'yes' if val_cached else 'no'}",
        flush=True,
    )

    # ---------- evaluation ----------
    def evaluate_full(rk, val_data, val_cached_list=None):
        rk.reranker.model.eval()
        ranks = []
        for i, s in enumerate(val_data):
            c = val_cached_list[i] if val_cached_list is not None else None
            try:
                ranking, _, _ = rk.rerank(s, cached_emb=c)
                ranks.append((s, ranking))
            except Exception as e:
                print(f"[val] skip: {e}", flush=True)
        return compute_all_metrics(ranks)

    best = {"ndcg10": -1.0, "state": None}
    on_epoch_end = None

    if args.eval_every_epoch and val is not None:
        def on_epoch_end(ep, rk):
            if ep % args.eval_every != 0 and ep != args.epochs:
                return
            m = evaluate_full(rk, val, val_cached)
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
                    for k, v in rk.reranker.model.state_dict().items()
                }

    # ---------- train ----------
    reranker.fit(
        train,
        epochs=args.epochs,
        log_every=args.log_every,
        on_epoch_end=on_epoch_end,
        cached_embs=train_cached,
    )

    # ---------- save ----------
    ckpt = Path(args.output_ckpt)
    ckpt.parent.mkdir(parents=True, exist_ok=True)

    if best["state"] is not None:
        payload = best["state"]
        print(f"[save] saving BEST checkpoint (ndcg@10={best['ndcg10']:.4f})", flush=True)
    else:
        payload = reranker.reranker.model.state_dict()
        print(f"[save] saving FINAL checkpoint", flush=True)

    # ---------- save ----------
    ckpt = Path(args.output_ckpt)
    ckpt.parent.mkdir(parents=True, exist_ok=True)

    if best["state"] is not None:
        state = best["state"]
        print(f"[save] saving BEST checkpoint (ndcg@10={best['ndcg10']:.4f})", flush=True)
    else:
        state = reranker.reranker.model.state_dict()
        print(f"[save] saving FINAL checkpoint", flush=True)

    # ★ 同时保存 genre_to_idx 和关键超参，eval 时精确恢复
    payload = {
        "state_dict":   state,
        "genre_to_idx": reranker.genre_to_idx,     # dict[str, int]
        "model_config": {
            "model_type":   args.model_type,
            "gnn_hidden":   args.gnn_hidden,
            "gnn_layers":   args.gnn_layers,
            "attn_heads":   args.attn_heads,
            "llm_feat_dim": args.llm_feat_dim,
            "dropout":      args.dropout,
            "weight_decay": args.weight_decay,
            "top_k":        args.top_k,
            "history_max":  args.history_max,
        },
        "train_config": {
            "dataset":          args.dataset,
            "listnet_temp":     args.listnet_temperature,
            "label_mode":       args.label_mode,
            "loss_type":        args.loss_type,
            "ndcg@10":          best.get("ndcg10", None),
        },
    }
    torch.save(payload, ckpt)
    print(f"[save] model + meta -> {ckpt.resolve()}", flush=True)

    if val is not None and not args.eval_every_epoch:
        m = evaluate_full(reranker, val, val_cached)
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