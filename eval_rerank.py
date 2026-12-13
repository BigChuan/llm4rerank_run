#!/usr/bin/env python3
"""Evaluate a trained reranker checkpoint on a validation split.

Loads the checkpoint into the same Reranking class used for training,
runs rerank() over the val set, and reports NDCG / MRR / Hit / Div.
"""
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
    if path is None:
        return None
    if not Path(path).exists():
        print(f"[cache] WARNING: {path} not found; live LLM encoding will be used", flush=True)
        return None
    payload = torch.load(path, map_location="cpu", weights_only=False)
    samples = payload.get("samples")
    meta = payload.get("meta", {})
    print(f"[cache] loaded {len(samples)} entries from {path} "
          f"(dtype={meta.get('dtype','?')})", flush=True)
    return samples


# ---------- metrics ----------
def _dcg(rels):
    return sum((2 ** r - 1) / math.log2(i + 2) for i, r in enumerate(rels))


def _ndcg_at_k(ranking, id2score, k):
    rels = [id2score.get(x, 0.0) for x in ranking[:k]]
    ideal = sorted(id2score.values(), reverse=True)[:k]
    idcg = _dcg(ideal)
    return _dcg(rels) / idcg if idcg > 0 else 0.0


def _mrr_at_k(ranking, id2score, k, pos_threshold):
    for i, x in enumerate(ranking[:k]):
        if id2score.get(x, 0.0) >= pos_threshold:
            return 1.0 / (i + 1)
    return 0.0

def _hit_at_k(ranking, id2score, k, pos_threshold):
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


def compute_all_metrics(ranks, pos_threshold):
    acc = {k: 0.0 for k in ("ndcg10", "ndcg5", "mrr", "hit", "div")}
    n = 0
    for sample, ranking in ranks:
        cands = sample["candidate_items"]
        
        # 兼容获取 score 和 genre/tag
        id2score = {}
        id2genres = {}
        for c in cands:
            iid = c["item_id"]
            if "score" in c:
                id2score[iid] = float(c["score"])
            else:
                id2score[iid] = float(c.get("is_click", 0) + c.get("is_like", 0))
            id2genres[iid] = _normalize_genre(c.get("genre", c.get("tag", [])))

        acc["ndcg10"] += _ndcg_at_k(ranking, id2score, 10)
        acc["ndcg5"]  += _ndcg_at_k(ranking, id2score, 5)
        acc["mrr"]    += _mrr_at_k(ranking, id2score, 10, pos_threshold)
        acc["hit"]    += _hit_at_k(ranking, id2score, 10, pos_threshold)
        acc["div"]    += _div_at_k(ranking, id2genres, 10)
        n += 1
    if n == 0:
        return acc
    return {k: v / n for k, v in acc.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", default=None)
    ap.add_argument("--mlp-ckpt", required=True)   # keep name for run.sh compat
    ap.add_argument("--dataset", default="ml-1m")
    ap.add_argument("--model", default="./models/llama-3.1-8b-instruct")

    ap.add_argument("--user-features", default="user_id,age,occupation")
    ap.add_argument("--history-features", default="item_id,title,genre,year")
    ap.add_argument("--item-features", default="item_id,title,genre,year,score")
    ap.add_argument("--history-max", type=int, default=20)
    ap.add_argument("--top-k", type=int, default=10)

    ap.add_argument("--model-type", choices=["mlp", "selfattn", "gnn"], default="gnn")
    ap.add_argument("--gnn-hidden", type=int, default=128)
    ap.add_argument("--gnn-layers", type=int, default=2)
    ap.add_argument("--attn-heads", type=int, default=4)
    ap.add_argument("--llm-feat-dim", type=int, default=10)

    ap.add_argument("--lambda-div", type=float, default=0.0)
    ap.add_argument("--lambda-mmr", type=float, default=1.0)
    ap.add_argument("--diversity-type", choices=["genre", "embedding"], default="genre")
    ap.add_argument("--diversity-temperature", type=float, default=0.2)
    ap.add_argument("--label-mode", choices=["graded", "binary"], default="graded")
    ap.add_argument("--loss-type", choices=["listnet", "bce"], default="listnet")
    ap.add_argument("--listnet-temperature", type=float, default=1.0)

    ap.add_argument("--emb-cache", default=None,
                    help="Optional precomputed embeddings .pt (speeds up eval).")
    ap.add_argument("--val-limit", type=int, default=None)
    args = ap.parse_args()
    # 自动判断正样本阈值
    pos_threshold = 1 if "kuairand" in args.dataset.lower() else 4

    samples = load_json(args.input)
    if isinstance(samples, dict):
        samples = [samples]
    if args.val_limit is not None and args.val_limit < len(samples):
        samples = samples[:args.val_limit]
    print(f"[data] samples = {len(samples)}", flush=True)

    cached_list = load_emb_cache(args.emb_cache)
    if cached_list is not None and len(cached_list) < len(samples):
        print(f"[cache] WARNING: cache ({len(cached_list)}) < samples ({len(samples)}); "
              f"disabling cache", flush=True)
        cached_list = None
    if cached_list is not None:
        cached_list = cached_list[:len(samples)]

    if cached_list is not None:
        try:
            from llm4rerank.llm_client import NoopLLMClient
            llm = NoopLLMClient()
        except Exception:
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
        gnn_lr=1e-3,
        dropout=0.1,
        weight_decay=1e-4,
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

    # ★ 关键修复：新版 Reranking 属性是 self.reranker
    ckpt_path = Path(args.mlp_ckpt)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"checkpoint not found: {ckpt_path}")

    # ★ 支持新格式（dict with meta）和旧格式（纯 state_dict）
    raw = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if isinstance(raw, dict) and "state_dict" in raw:
        state = raw["state_dict"]
        saved_genre_to_idx = raw.get("genre_to_idx")
        saved_cfg = raw.get("model_config", {})
        print(
            f"[load] checkpoint meta: "
            f"genres={len(saved_genre_to_idx) if saved_genre_to_idx else '?'} "
            f"cfg={saved_cfg}",
            flush=True,
        )
    else:
        # 旧 checkpoint：只有 state_dict，尝试从 --emb-cache 同目录找 .vocab.json
        state = raw
        saved_genre_to_idx = None
        saved_cfg = {}
        print("[load] old checkpoint format (no meta)", flush=True)

    # ★ 用 checkpoint 里的超参覆盖命令行（保证结构匹配）
    if saved_cfg:
        if "gnn_hidden"   in saved_cfg: reranker.gnn_hidden   = saved_cfg["gnn_hidden"]
        if "gnn_layers"   in saved_cfg: reranker.gnn_layers   = saved_cfg["gnn_layers"]
        if "attn_heads"   in saved_cfg: reranker.attn_heads   = saved_cfg["attn_heads"]
        if "llm_feat_dim" in saved_cfg: reranker.llm_feat_dim = saved_cfg["llm_feat_dim"]
        if "dropout"      in saved_cfg: reranker.dropout      = saved_cfg["dropout"]
        if "weight_decay" in saved_cfg: reranker.weight_decay = saved_cfg["weight_decay"]
        if "top_k"        in saved_cfg: reranker.top_k        = saved_cfg["top_k"]
        if "history_max"  in saved_cfg: reranker.history_max  = saved_cfg["history_max"]

    # ★ 关键：用 checkpoint 的 genre_to_idx 覆盖，避免用单样本重建
    if saved_genre_to_idx is not None:
        reranker.genre_to_idx = saved_genre_to_idx
        print(f"[load] genre_to_idx restored: |G| = {len(saved_genre_to_idx)}", flush=True)
    else:
        # 退路：用完整 val 集的 genre 建表（不如 checkpoint 精确，但比单样本强）
        print("[load] WARNING: checkpoint has no genre_to_idx; "
              "building from full val set (may not match train)", flush=True)
        reranker._build_genre_vocab(samples)

    # ★ 现在再触发 _encode_sample，reranker 会用正确的 |G| 建 model
    if len(samples) == 0:
        raise ValueError("empty samples")
    _ = reranker.rerank(samples[0], cached_emb=cached_list[0] if cached_list else None)
    reranker.reranker.model.load_state_dict(state)
    reranker._gnn_trained = True
    reranker.reranker.model.eval()
    print(f"[load] state_dict loaded from {ckpt_path}", flush=True)

    # ---------- evaluate ----------
    ranks = []
    for i, s in enumerate(samples):
        c = cached_list[i] if cached_list is not None else None
        try:
            ranking, _, _ = reranker.rerank(s, cached_emb=c)
            ranks.append((s, ranking))
        except Exception as e:
            print(f"[eval] sample {i} failed: {e}", flush=True)

    m = compute_all_metrics(ranks, pos_threshold)
    print(
        f"[val] final "
        f"ndcg@10={m['ndcg10']:.4f} "
        f"ndcg@5={m['ndcg5']:.4f} "
        f"mrr@10={m['mrr']:.4f} "
        f"hit@10={m['hit']:.4f} "
        f"div@10={m['div']:.4f}",
        flush=True,
    )

    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump({
                "ndcg@10":  m["ndcg10"],
                "ndcg@5":   m["ndcg5"],
                "mrr@10":   m["mrr"],
                "hit@10":   m["hit"],
                "div@10":   m["div"],
                "n_samples": len(ranks),
                "ckpt":     str(ckpt_path),
            }, f, indent=2)
        print(f"[save] -> {out_path.resolve()}", flush=True)


if __name__ == "__main__":
    main()