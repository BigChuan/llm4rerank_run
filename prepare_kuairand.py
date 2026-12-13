#!/usr/bin/env python3
"""Convert KuaiRand-1K CSV files to llm4rerank JSON format.

Limits the number of generated samples to match the paper's scale (~1-2万).
"""
import json
import pandas as pd
from pathlib import Path
from collections import defaultdict

DATA_DIR = Path("data/KuaiRand-1K/data")
OUT_TRAIN = Path("data/kuairand-train.json")
OUT_TEST = Path("data/kuairand-test.json")

# 限制生成的样本数量，防止生成几十GB的缓存和过拟合
MAX_TRAIN_SAMPLES = 15000
MAX_TEST_SAMPLES = 3000

def main():
    print("[prepare] loading csv files...")
    users = pd.read_csv(DATA_DIR / "user_features_1k.csv").set_index("user_id")
    videos = pd.read_csv(DATA_DIR / "video_features_basic_1k.csv").set_index("video_id")
    logs = pd.read_csv(DATA_DIR / "log_standard_4_08_to_4_21_1k.csv")

    # 自适应提取分类字段
    if "genre" in videos.columns:
        pass
    elif "tag" in videos.columns:
        videos["genre"] = videos["tag"].astype(str)
    else:
        videos["genre"] = "unknown"

    # 自适应时间列排序
    time_candidates = ["date", "hourmin", "time", "time_ms", "timestamp"]
    sort_cols = ["user_id"] + [c for c in time_candidates if c in logs.columns]
    logs = logs.sort_values(by=sort_cols)
    
    user_logs = defaultdict(list)
    for _, row in logs.iterrows():
        user_logs[row["user_id"]].append(row.to_dict())

    train_samples = []
    test_samples = []

    print(f"[prepare] building candidate sets (max train={MAX_TRAIN_SAMPLES}, max test={MAX_TEST_SAMPLES})...")
    
    # 打乱用户顺序，保证采样均匀
    user_items = list(user_logs.items())
    import random
    random.seed(42)
    random.shuffle(user_items)

    for uid, ulogs in user_items:
        if len(ulogs) < 30:
            continue
            
        split_idx = int(len(ulogs) * 0.7)
        train_logs = ulogs[:split_idx]
        test_logs = ulogs[split_idx:]
        
        # 构造训练样本
        if len(train_samples) < MAX_TRAIN_SAMPLES:
            chunk_size = 20
            for i in range(10, len(train_logs), chunk_size):
                history = train_logs[:i]
                candidates = train_logs[i:i+chunk_size]
                if not candidates: continue
                
                sample = build_sample(uid, users, videos, history, candidates)
                if sample: train_samples.append(sample)
                if len(train_samples) >= MAX_TRAIN_SAMPLES:
                    break
                    
        # 构造测试样本
        if len(test_samples) < MAX_TEST_SAMPLES:
            # 构造测试样本 (取最后一段，但最多只取 20 个作为候选集)
            history = train_logs
            candidates = test_logs[:20]  # ★ 关键修复：只取 20 个，和训练集保持一致！
            if len(candidates) < 5: continue # 太少的跳过
            sample = build_sample(uid, users, videos, history, candidates)
            if sample: test_samples.append(sample)
            
        # 都达到上限则退出
        if len(train_samples) >= MAX_TRAIN_SAMPLES and len(test_samples) >= MAX_TEST_SAMPLES:
            break

    print(f"[prepare] generated train: {len(train_samples)}, test: {len(test_samples)}")
    
    with open(OUT_TRAIN, "w", encoding="utf-8") as f:
        json.dump(train_samples, f, indent=2, ensure_ascii=False)
    with open(OUT_TEST, "w", encoding="utf-8") as f:
        json.dump(test_samples, f, indent=2, ensure_ascii=False)
    print(f"[prepare] saved to {OUT_TRAIN} and {OUT_TEST}")

def build_sample(uid, users, videos, history_logs, cand_logs):
    try:
        u_info = users.loc[uid].to_dict()
        u_info["user_id"] = str(uid)
    except KeyError:
        return None

    def fmt_item(log):
        vid = log["video_id"]
        if vid not in videos.index:
            return None
        v_info = videos.loc[vid].to_dict()
        
        duration = v_info.get("video_duration", 0)
        if pd.isna(duration): duration = 0
        duration = int(duration)

        tag = v_info.get("genre", "unknown")
        if pd.isna(tag): tag = "unknown"
        tag = str(tag)

        # 注意：这里保留了真实的 label 用于评测，但在 run.sh 中不会喂给 LLM
        is_click = log.get("is_click", 0)
        is_like = log.get("is_like", 0)
        
        if pd.isna(is_click): is_click = 0
        if pd.isna(is_like): is_like = 0
        
        is_click = int(is_click)
        is_like = int(is_like)
        score = is_click + is_like

        return {
            "item_id": str(vid),
            "tag": tag,
            "video_duration": duration,
            "score": score,            # 供 metric 计算
            "is_click": is_click,      # 供 metric 计算
            "is_like": is_like,        # 供 metric 计算
        }

    hist_items = [fmt_item(l) for l in history_logs[-20:]]
    hist_items = [x for x in hist_items if x is not None]
    
    cand_items = [fmt_item(l) for l in cand_logs]
    cand_items = [x for x in cand_items if x is not None]
    
    if not cand_items:
        return None

    return {
        "user_info": u_info,
        "history_items": hist_items,
        "candidate_items": cand_items
    }

if __name__ == "__main__":
    main()