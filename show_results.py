import json, glob, os

print("### Table 1: Performance across different LLM Backbones (KuaiRand)\n")
print("| Backbone | MMR Weight | NDCG@10 | NDCG@5 | Hit@10 | Div@10 |")
print("|---|---|---|---|---|---|")

# 收集所有结果
results = []
for file in glob.glob("results/eval_kuairand_*_full_gnn.json"):
    with open(file) as f:
        data = json.load(f)
        # 文件名里没存 MMR 参数，我们通过配置里有没有记录来判断，或者直接读文件内容
        # 为了整齐，我们把 lambda_mmr 也打印出来
        cfg = data.get("_config", {})
        mmr = cfg.get("lambda_mmr", 1.0) # 默认如果没写就是 1.0 (纯精度)
        results.append({
            "backbone": cfg.get("backbone", "Unknown"),
            "mmr": mmr,
            "ndcg10": data["ndcg@10"],
            "ndcg5": data["ndcg@5"],
            "hit10": data["hit@10"],
            "div10": data["div@10"]
        })

# 按 Backbone 排序
results.sort(key=lambda x: (x["backbone"], x["mmr"]))

for r in results:
    print(f"| {r['backbone']} | {r['mmr']} | {r['ndcg10']:.4f} | {r['ndcg5']:.4f} | {r['hit10']:.4f} | {r['div10']:.4f} |")