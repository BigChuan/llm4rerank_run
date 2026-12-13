import subprocess
import json
import os
import shutil

# 确保 results 存在
os.makedirs("results", exist_ok=True)

for dim in range(0, 11):
    print(f"\n{'='*50}")
    print(f"🚀 开始测试 LLM_FEAT_DIM = {dim}")
    print(f"{'='*50}")

    # 构造环境变量
    env = os.environ.copy()
    env.update({
        "LOSS_TYPE": "listnet",
        "GNN_HIDDEN": "64",
        "DROPOUT": "0.2",
        "GNN_LR": "5e-5",
        "LAMBDA_MMR": "1.0",
        "CACHE_LIMIT": "2000",
        "BINARY_REL": "false",
        "LLM_FEAT_DIM": str(dim),
        "EPOCHS": "5",
        "DATASET": "ml-1m",
        "BACKBONE": "Llama3.1-8B"
    })

    # 执行 run.sh，把输出实时打印出来
    result = subprocess.run(
        ["bash", "run.sh", "full"],
        env=env,
        capture_output=False,
        text=True
    )

    if result.returncode != 0:
        print(f"❌ Dim {dim} 运行失败，退出码: {result.returncode}")
        continue

    # 找到刚刚生成的 JSON 并重命名
    base_name = "ml-1m_Llama3-1-8B_full_gnn"
    src_json = f"results/eval_{base_name}.json"
    dst_json = f"results/ablation_dim_{dim}.json"

    if os.path.exists(src_json):
        shutil.copy(src_json, dst_json)
        with open(dst_json, "r") as f:
            data = json.load(f)
            ndcg = data.get("ndcg@10", -1)
            print(f"\n✅ Dim {dim} 完成，NDCG@10 = {ndcg:.4f}")
    else:
        print(f"\n⚠️ 未找到 {src_json}")

print("\n🎉 所有消融实验完成！请查看 results/ablation_dim_*.json")