实验运行与复现指南 (Experiments Commands)

数据放在data目录下
📂 一、 数据准备 (Data Preparation)
1. 生成 llm4rerank 所需的数据格式 (ML-1M, KuaiRand, Anime)
bash
cd ~/llm4rerank_genre
# 生成 ml-1m 和 kuairand（依赖原有的 json）
python prepare_kuairand.py
# 生成 anime 数据集（严格 1 正 19 负采样）
python prepare_anime.py
2. 生成 chat-reranking (Baseline) 所需的数据格式
bash
cd ~/chat-reranking
python prepare_benchmark_data.py

模型放在models目录下
🏆 二、 Baseline 运行 (chat-reranking)
模型: Llama-2-7b-chat (零样本，无训练)
注意: 每次跑之前，确保 run.sh 里没有加 --max_samples。

bash
cd ~/chat-reranking

# 1. ML-1M
bash run.sh ml1m

# 2. KuaiRand
bash run.sh kuairand

# 3. Anime
bash run.sh anime
🚀 三、 Ours (llm4rerank_genre) 全量 Cache 生成
⚠️ 重要前提: 所有下面的全量 Cache 生成命令只需要跑一次。生成后，后续无论怎么调 MMR 或 Epoch，都会直接秒读缓存（train_cache=yes）。
环境变量: FORCE_PRECOMPUTE=1 强制生成缓存。

1. # ML-1M 缓存
bash
cd ~/llm4rerank_genre

# Llama3.1-8B
FORCE_PRECOMPUTE=1 CACHE_LIMIT=2000 DATASET=ml-1m BACKBONE=Llama3.1-8B bash run.sh full

# Qwen2.5-7B
FORCE_PRECOMPUTE=1 CACHE_LIMIT=2000 DATASET=ml-1m BACKBONE=Qwen2.5-7B bash run.sh full

2. # KuaiRand 缓存
bash
# Llama3.1-8B
FORCE_PRECOMPUTE=1 CACHE_LIMIT=2000 DATASET=kuairand BACKBONE=Llama3.1-8B bash run.sh full

# Qwen2.5-7B
FORCE_PRECOMPUTE=1 CACHE_LIMIT=2000 DATASET=kuairand BACKBONE=Qwen2.5-7B bash run.sh full

# Gemma4-4B
FORCE_PRECOMPUTE=1 CACHE_LIMIT=2000 DATASET=kuairand BACKBONE=Gemma4-4B bash run.sh full

# Qwen3-14B
FORCE_PRECOMPUTE=1 CACHE_LIMIT=2000 DATASET=kuairand BACKBONE=Qwen3-14B bash run.sh full

# Llama3.2-1B
FORCE_PRECOMPUTE=1 CACHE_LIMIT=2000 DATASET=kuairand BACKBONE=Llama3.2-1B bash run.sh full

3. # Anime 缓存
bash
# Llama3.1-8B
FORCE_PRECOMPUTE=1 CACHE_LIMIT=2000 DATASET=anime BACKBONE=Llama3.1-8B bash run.sh full

🔬 四 Ours 模型训练与评估 (全量数据)
基础超参数: GNN_HIDDEN=64 DROPOUT=0.2 GNN_LR=5e-5
(注：Anime 数据集的 loss type 也可以用 bce 或者 listnet，下面以 bce 为主)

1. # ML-1M 实验 (推荐 Backbone: Llama3.1-8B)
bash
cd ~/llm4rerank_genre

# [纯精度] Loss=BCE, MMR=1.0
LOSS_TYPE=listnet GNN_HIDDEN=64 DROPOUT=0.2 GNN_LR=5e-5 LAMBDA_MMR=1.0 CACHE_LIMIT=2000 EPOCHS=5 DATASET=ml-1m BACKBONE=Llama3.1-8B bash run.sh full

LOSS_TYPE=listnet GNN_HIDDEN=64 DROPOUT=0.2 GNN_LR=5e-5 LAMBDA_MMR=1.0 CACHE_LIMIT=2000 BINARY_REL=true EPOCHS=5 DATASET=ml-1m BACKBONE=Llama3.1-8B bash run.sh full

# [高多样] Loss=BCE, MMR=0.7
LOSS_TYPE=listnet GNN_HIDDEN=64 DROPOUT=0.2 GNN_LR=5e-5 LAMBDA_MMR=0.7 CACHE_LIMIT=2000 BINARY_REL=true EPOCHS=5 DATASET=ml-1m BACKBONE=Llama3.1-8B bash run.sh full

# [对比实验] Qwen2.5-7B, Loss=BCE, MMR=1.0 (用来证明 ListNet 更好)
LOSS_TYPE=bce GNN_HIDDEN=64 DROPOUT=0.2 GNN_LR=5e-5 LAMBDA_MMR=1.0 CACHE_LIMIT=2000 BINARY_REL=true EPOCHS=5 DATASET=ml-1m BACKBONE=Qwen2.5-7B bash run.sh full

2. # KuaiRand 实验 (推荐 Backbone: Llama3.1-8B / Gemma4-4B)
bash
# [纯精度] Llama3.1-8B, Loss=BCE, MMR=1.0
LOSS_TYPE=bce GNN_HIDDEN=64 DROPOUT=0.2 GNN_LR=5e-5 LAMBDA_MMR=1.0 CACHE_LIMIT=2000 BINARY_REL=true EPOCHS=5 DATASET=kuairand BACKBONE=Llama3.1-8B bash run.sh full

# [高多样] Llama3.1-8B, Loss=BCE, MMR=0.7
LOSS_TYPE=bce GNN_HIDDEN=64 DROPOUT=0.2 GNN_LR=5e-5 LAMBDA_MMR=0.7 CACHE_LIMIT=2000 BINARY_REL=true EPOCHS=5 DATASET=kuairand BACKBONE=Llama3.1-8B bash run.sh full

# [对比实验] Gemma4-4B, Loss=BCE, MMR=1.0
LOSS_TYPE=bce GNN_HIDDEN=64 DROPOUT=0.2 GNN_LR=5e-5 LAMBDA_MMR=1.0 CACHE_LIMIT=2000 BINARY_REL=true EPOCHS=5 DATASET=kuairand BACKBONE=Gemma4-4B bash run.sh full

# [消融实验] 证明 ListNet 在正样本率高的数据集上不如 BCE
LOSS_TYPE=listnet GNN_HIDDEN=64 DROPOUT=0.2 GNN_LR=5e-5 LAMBDA_MMR=1.0 CACHE_LIMIT=2000 BINARY_REL=true EPOCHS=5 DATASET=kuairand BACKBONE=Llama3.1-8B bash run.sh full

3. # Anime 实验 (推荐 Backbone: Llama3.1-8B)
bash
# [纯精度] Loss=BCE, MMR=1.0
LOSS_TYPE=bce GNN_HIDDEN=64 DROPOUT=0.2 GNN_LR=5e-5 LAMBDA_MMR=1.0 CACHE_LIMIT=2000 LLM_FEAT_DIM=8 EPOCHS=5 DATASET=anime BACKBONE=Llama3.1-8B bash run.sh full

# [纯精度] 二值化
LOSS_TYPE=bce GNN_HIDDEN=64 DROPOUT=0.2 GNN_LR=5e-5 LAMBDA_MMR=1.0 CACHE_LIMIT=2000 BINARY_REL=true LLM_FEAT_DIM=8 EPOCHS=5 DATASET=anime BACKBONE=Llama3.1-8B bash run.sh full

# [高多样] Loss=BCE, MMR=0.7
LOSS_TYPE=bce GNN_HIDDEN=64 DROPOUT=0.2 GNN_LR=5e-5 LAMBDA_MMR=0.7 CACHE_LIMIT=2000 BINARY_REL=true EPOCHS=5 DATASET=anime BACKBONE=Llama3.1-8B bash run.sh full
📊 五、 快速测试 (开发/调试时用)
如果在修改了代码，想先测试一下不要报错，可以用 CACHE_LIMIT=500 跑快速验证。注意：加了这个会重新生成一份只有 500 条的临时 Cache，千万不要全量跑完再用这个，会导致 Cache 不匹配。

bash
# 快速验证 ML-1M
LOSS_TYPE=bce CACHE_LIMIT=500 DATASET=ml-1m BACKBONE=Llama3.1-8B bash run.sh quick
📈 六、 结果汇总与查看
所有 Ours 模型的结果都会被自动保存在 ~/llm4rerank_genre/results/ 下（包含 .json 和 .txt）。
直接运行之前的 Python 脚本即可查看：

bash
cd ~/llm4rerank_genre
python show_results.py
(注：Baseline chat-reranking 的结果保存在 ~/chat-reranking/results/baseline/ 下，可直接读取 JSON 对比)。