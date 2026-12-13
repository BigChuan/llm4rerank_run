#!/usr/bin/env python3
"""Train the GNN/SA/MLP reranker with ListNet + full per-epoch evaluation.

Supports both ML-1M (movie ratings) and KuaiRand-1K (short-video clicks/likes).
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
    """Load precomputed sample embeddings; return list (may contain None)."""
    if path is None:
        return None
    if not Path(path).exists():
        print(f"[cache] WARNING: {path} not found — falling back to live LLM encoding", flush=True)
        return None
    payload = torch.load(path, map_location="cpu", weights_only=False)
    samples = payload.get("samples")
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


# 替换原有的 compute_all_metrics 函数
def compute_all_metrics(ranks, pos_threshold=4, k=10, alpha=0.5, binary_relevance=False):
    acc = {key: 0.0 for key in ("ndcg10", "ndcg5", "alpha_ndcg10", "ild10", "eild10", "rs_recall10", "s_recall10", "mrr", "hit", "div")}
    n = 0
    
    total_hits = 0
    total_relevant = 0
    
    for sample, ranking in ranks:
        cands = sample["candidate_items"]
        id2score = {}
        id2genres = {}
        for c in cands:
            iid = c["item_id"]
            # 提取原始分数
            if "score" in c:
                raw_score = float(c["score"])
            else:
                raw_score = float(c.get("is_click", 0) + c.get("is_like", 0))
            id2score[iid] = raw_score
            id2genres[iid] = _normalize_genre(c.get("genre", c.get("tag", [])))
            
        # ★ 核心修改：如果开启了二值化评测，将分数转为 0 或 1，用于计算 NDCG
        if binary_relevance:
            id2score_eval = {iid: 1.0 if s >= pos_threshold else 0.0 for iid, s in id2score.items()}
        else:
            id2score_eval = id2score

        # 1. 基础指标
        # NDCG 依赖于相关性分数（这里使用 id2score_eval）
        acc["ndcg10"] += _ndcg_at_k(ranking, id2score_eval, 10)
        acc["ndcg5"]  += _ndcg_at_k(ranking, id2score_eval, 5)
        
        # MRR / Hit / Recall 的判定，必须始终基于【原始分数】和 pos_threshold
        # 防止二值化后 (0/1) 被错误地与 pos_threshold(4.0) 比较
        acc["mrr"]    += _mrr_at_k(ranking, id2score, 10, pos_threshold)
        acc["hit"]    += _hit_at_k(ranking, id2score, 10, pos_threshold)
        
        acc["div"]    += _div_at_k(ranking, id2genres, 10)

        # 2. Alpha-NDCG
        seen_genres = set()
        alpha_rels = []
        for x in ranking[:k]:
            genres = id2genres.get(x, [])
            is_novel = len(set(genres) - seen_genres) > 0
            # 这里使用 id2score_eval，确保开启二值化时 Alpha-NDCG 也受控
            rel = id2score_eval.get(x, 0.0) 
            alpha_rels.append(rel if is_novel else rel * (1 - alpha))
            seen_genres.update(genres)
        
        dcg_alpha = _dcg(alpha_rels)
        # 理想情况的 NDCG 也要用 id2score_eval 排序
        ideal = sorted(id2score_eval.values(), reverse=True)[:k]
        idcg = _dcg(ideal)
        acc["alpha_ndcg10"] += (dcg_alpha / idcg) if idcg > 0 else 0.0

        # 3. ILD (Intra-List Diversity)
        items = ranking[:k]
        if len(items) > 1:
            dist_sum, pairs = 0.0, 0
            for i in range(len(items)):
                for j in range(i + 1, len(items)):
                    g1 = set(id2genres.get(items[i], []))
                    g2 = set(id2genres.get(items[j], []))
                    union = len(g1 | g2)
                    inter = len(g1 & g2)
                    jaccard = inter / union if union > 0 else 0.0
                    dist_sum += (1.0 - jaccard)
                    pairs += 1
            acc["ild10"] += dist_sum / pairs if pairs > 0 else 0.0
        
        # 4. Recall 累加（同样基于原始分数）
        user_hits = sum(1 for x in ranking[:k] if id2score.get(x, 0) >= pos_threshold)
        user_rels = sum(1 for s in id2score.values() if s >= pos_threshold)
        
        total_hits += user_hits
        total_relevant += user_rels
        
        acc["rs_recall10"] += (user_hits / user_rels) if user_rels > 0 else 0.0
        
        n += 1

    if n == 0:
        return acc
        
    # 聚合指标
    acc = {key: val / n for key, val in acc.items()}
    acc["eild10"] = acc["ild10"]  # EILD 即所有用户 ILD 的宏观平均
    acc["s_recall10"] = total_hits / total_relevant if total_relevant > 0 else 0.0
    
    return acc

# 另外，确保在文件顶部或附近有标准的 _dcg 函数
# def _dcg(rels):
#     return sum((2 ** r - 1) / math.log2(i + 2) for i, r in enumerate(rels))


def main():
    ap = argparse.ArgumentParser(description="Train an End-to-End LTR Reranker.")

    # ---------- data ----------
    ap.add_argument("--train-input", required=True)
    ap.add_argument("--val-input", default=None)
    ap.add_argument("--output-ckpt", required=True)
    ap.add_argument("--dataset", default="ml-1m", help="ml-1m, kuairand-1k, or anime")
    ap.add_argument("--model", default="./models/llama-3.1-8b-instruct")
    ap.add_argument("--binary-relevance", action="store_true", help="Binarize relevance scores for evaluation.")

    # ---------- embedding cache ----------
    ap.add_argument("--train-emb-cache", default=None)
    ap.add_argument("--val-emb-cache", default=None)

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
    ap.add_argument("--pos-threshold", type=int, default=None,
                    help="Threshold for hit/mrr. Auto-detected if None (ml-1m: 4, kuairand: 1)")

    args = ap.parse_args()

    # 自动检测 hit/mrr 的阈值
    pos_threshold = args.pos_threshold
    if pos_threshold is None:
        if "kuairand" in args.dataset.lower():
            pos_threshold = 1
        elif "anime" in args.dataset.lower():
            pos_threshold = 7  # Anime 是 1-10 分，通常 >= 7 视为正样本
        else:
            pos_threshold = 4

    # ---------- data ----------
    train = load_json(args.train_input)
    if isinstance(train, dict): train = [train]
    if args.train_limit is not None and args.train_limit < len(train):
        train = train[:args.train_limit]
        print(f"[data] LIMIT train to {len(train)} samples", flush=True)
    print(f"[data] train samples = {len(train)}", flush=True)

    val = None
    if args.val_input:
        val = load_json(args.val_input)
        if isinstance(val, dict): val = [val]
        if args.val_limit is not None and args.val_limit < len(val):
            val = val[:args.val_limit]
            print(f"[data] LIMIT val to {len(val)} samples", flush=True)
        print(f"[data] val samples   = {len(val)}", flush=True)

    # ---------- embedding caches ----------
    train_cached_full = load_emb_cache(args.train_emb_cache)
    if train_cached_full is not None and len(train_cached_full) < len(train):
        print(f"[cache] WARNING: train cache ({len(train_cached_full)}) < train samples ({len(train)}); disabling cache", flush=True)
        train_cached_full = None
    train_cached = train_cached_full[:len(train)] if train_cached_full is not None else None

    val_cached_full = load_emb_cache(args.val_emb_cache) if val is not None else None
    if val is not None and val_cached_full is not None and len(val_cached_full) < len(val):
        print(f"[cache] WARNING: val cache ({len(val_cached_full)}) < val samples ({len(val)}); disabling cache", flush=True)
        val_cached_full = None
    val_cached = val_cached_full[:len(val)] if (val is not None and val_cached_full is not None) else None

    # ---------- LLM + reranker ----------
    if train_cached is not None and (val is None or val_cached is not None):
        print("[cache] using cached embeddings; LLM calls skipped", flush=True)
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
        f"[train] dataset={args.dataset} backbone={args.model_type} loss={args.loss_type} "
        f"epochs={args.epochs} train_n={len(train)} "
        f"{'val_n=' + str(len(val)) if val else 'no-val'} "
        f"T_listnet={args.listnet_temperature} llm_feat_dim={args.llm_feat_dim} "
        f"lambda_div={args.lambda_div} lambda_mmr={args.lambda_mmr} "
        f"pos_thresh={pos_threshold} binary_rel={args.binary_relevance} "
        f"train_cache={'yes' if train_cached else 'no'} val_cache={'yes' if val_cached else 'no'}",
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
        
        # ★ 传入 binary_relevance 参数
        return compute_all_metrics(
            ranks, 
            pos_threshold=pos_threshold, 
            binary_relevance=args.binary_relevance
        )

    best = {"ndcg10": -1.0, "state": None}
    on_epoch_end = None

    if args.eval_every_epoch and val is not None:
        def on_epoch_end(ep, rk):
            if ep % args.eval_every != 0 and ep != args.epochs:
                return
            m = evaluate_full(rk, val, val_cached)
            print(
                f"[val] epoch {ep} "
                f"ndcg@10={m['ndcg10']:.4f} ndcg@5={m['ndcg5']:.4f} "
                f"a-ndcg={m['alpha_ndcg10']:.4f} ild={m['ild10']:.4f} "
                f"rsR={m['rs_recall10']:.4f} sR={m['s_recall10']:.4f} "
                f"mrr={m['mrr']:.4f} hit={m['hit']:.4f} div={m['div']:.4f}",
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
        state = best["state"]
        print(f"[save] saving BEST checkpoint (ndcg@10={best['ndcg10']:.4f})", flush=True)
    else:
        state = reranker.reranker.model.state_dict()
        print(f"[save] saving FINAL checkpoint", flush=True)

    payload = {
        "state_dict":   state,
        "genre_to_idx": reranker.genre_to_idx,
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
            f"ndcg@10={m['ndcg10']:.4f} ndcg@5={m['ndcg5']:.4f} "
            f"a-ndcg={m['alpha_ndcg10']:.4f} ild={m['ild10']:.4f} "
            f"rsR={m['rs_recall10']:.4f} sR={m['s_recall10']:.4f} "
            f"mrr={m['mrr']:.4f} hit={m['hit']:.4f} div={m['div']:.4f}",
            flush=True,
        )


if __name__ == "__main__":
    main()