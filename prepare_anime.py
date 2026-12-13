import json
import pandas as pd
from pathlib import Path
import random

def main():
    data_dir = Path("data")
    out_train = data_dir / "anime-train.json"
    out_test = data_dir / "anime-test.json"

    print("[prepare] loading anime metadata...")
    anime = pd.read_csv(data_dir / "anime.csv")
    # 统一列名
    anime.columns = [c.lower().strip() for c in anime.columns]
    anime = anime.rename(columns={'mal_id': 'anime_id', 'name': 'title', 'genres': 'genre'})
    if 'anime_id' not in anime.columns: anime['anime_id'] = anime.index
    if 'genre' not in anime.columns: anime['genre'] = "Unknown"
    if 'title' not in anime.columns: anime['title'] = "Unknown"
    
    anime = anime.set_index("anime_id")
    anime["title"] = anime["title"].fillna("Unknown")
    anime["genre"] = anime["genre"].fillna("Unknown").astype(str).str.replace(", ", "|")

    print("[prepare] loading ratings...")
    ratings = pd.read_csv(data_dir / "rating_complete.csv", usecols=["user_id", "anime_id", "rating"])
    ratings['is_positive'] = (ratings['rating'] >= 7).astype(int)

    grouped = ratings.groupby("user_id")
    users = list(grouped.groups.keys())
    random.seed(42)
    random.shuffle(users)
    
    all_anime_ids = list(anime.index)
    train_samples = []
    test_samples = []
    
    for i, uid in enumerate(users):
        if len(train_samples) >= 4000 and len(test_samples) >= 1000:
            break
            
        group = grouped.get_group(uid)
        pos_items = group[group['is_positive'] == 1]['anime_id'].tolist()
        
        if len(pos_items) < 5:
            continue
            
        target_pos = random.choice(pos_items)
        
        # 19个全局随机负样本
        user_seen = set(group['anime_id'].tolist())
        neg_pool = [aid for aid in all_anime_ids if aid not in user_seen]
        neg_items = random.sample(neg_pool, 19)
        
        cand_ids = [target_pos] + neg_items
        random.shuffle(cand_ids)
        
        candidates = []
        for aid in cand_ids:
            a_info = anime.loc[aid]
            is_pos = 1 if aid == target_pos else 0
            
            # 查找该物品的真实评分
            rating = group[group['anime_id'] == aid]['rating'].values
            real_score = float(rating[0]) if len(rating) > 0 else (8.0 if is_pos else 0.0)
            
            candidates.append({
                "item_id": str(aid),
                "title": str(a_info.get("title", "Unknown")),
                "genre": str(a_info.get("genre", "Unknown")),
                "score": real_score,           # 恢复真实的 1-10 分
                "is_positive": is_pos          # 保留 1/0 标签
            })
            
        history_ids = [str(aid) for aid in random.sample(pos_items, min(10, len(pos_items))) if aid != target_pos]
        
        sample = {
            "user_info": {"user_id": str(uid)},
            "history_items": [{"item_id": str(h)} for h in history_ids],
            "candidate_items": candidates
        }
        
        # 按 4:1 划分
        if i % 5 == 0:
            test_samples.append(sample)
        else:
            train_samples.append(sample)

    with open(out_train, "w", encoding="utf-8") as f:
        json.dump(train_samples, f)
    with open(out_test, "w", encoding="utf-8") as f:
        json.dump(test_samples, f)

    print(f"✅ Train: {len(train_samples)}, Test: {len(test_samples)}")

if __name__ == "__main__":
    main()