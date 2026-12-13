#!/bin/bash
# run.sh — quick / mid / full training modes with embedding cache
# Usage: bash run.sh [quick|mid|full]
# 
# 环境变量支持:
# BACKBONE: Llama3.1-8B (默认), Qwen2.5-7B, Gemma4-4B, etc.
# BINARY_REL: true | false (是否在评测时进行二值化)

MODE=${1:-full}

DATASET=${DATASET:-ml-1m}
MT=${MT:-gnn}
BACKBONE=${BACKBONE:-"Qwen2.5-7B"}
GNN_HIDDEN=${GNN_HIDDEN:-64}
GNN_LAYERS=${GNN_LAYERS:-2}
GNN_LR=${GNN_LR:-5e-5}
ATTN_HEADS=${ATTN_HEADS:-1}
DROPOUT=${DROPOUT:-0.2}
LOSS_TYPE=${LOSS_TYPE:-listnet}
EPOCHS=${EPOCHS:-5}
WEIGHT_DECAY=${WEIGHT_DECAY:-1e-5}
LLM_FEAT_DIM=${LLM_FEAT_DIM:-10}
LISTNET_T=${LISTNET_T:-1.0}
LAMBDA_DIV=${LAMBDA_DIV:-0.0}
LAMBDA_MMR=${LAMBDA_MMR:-1.0}
EMB_CACHE_DIR=${EMB_CACHE_DIR:-./emb_cache}
FORCE_PRECOMPUTE=${FORCE_PRECOMPUTE:-0}
CACHE_DTYPE=${CACHE_DTYPE:-float16}
CACHE_LIMIT=${CACHE_LIMIT:-""}

# ★ 新增：二值化评测开关 (默认 false)
BINARY_REL=${BINARY_REL:-"false"}

HISTORY_MAX=20

# 动态拼接二值化参数
BINARY_ARGS=""
if [ "$BINARY_REL" == "true" ]; then
    BINARY_ARGS="--binary-relevance"
fi

# ---------- 动态配置 Backbone ----------
case "$BACKBONE" in
  "Llama3.1-8B") MODEL_PATH="./models/llama-3.1-8b-instruct" ;;
  "Llama3.2-1B") MODEL_PATH="./models/Llama-3.2-1B-Instruct" ;;
  "Qwen3.5-7B")  MODEL_PATH="./models/qwen--Qwen3.5-7B-Instruct" ;;
  "Gemma4-4B")   MODEL_PATH="./models/google--gemma-4-E4B-it" ;;
  "Qwen3.5-9B")  MODEL_PATH="./models/qwen--Qwen3.5-9B" ;;
  "Qwen2.5-7B")  MODEL_PATH="./models/qwen2.5-7b" ;;
  "Qwen3-14B")   MODEL_PATH="./models/Qwen3-14B" ;;
  *)             echo "Unknown BACKBONE: $BACKBONE"; exit 1 ;;
esac

SAFE_BB=$(echo "$BACKBONE" | tr '.' '-' | tr ' ' '_')

# ---------- 动态配置不同数据集 ----------
case "$DATASET" in
  ml-1m)
    TRAIN_JSON="data/ml-1m-pool-train.json"
    VAL_JSON="data/ml-1m-pool-test.json"
    USER_FEATURES="user_id,age,occupation"
    HISTORY_FEATURES="item_id,title,genre,year"
    ITEM_FEATURES="item_id,title,genre,year"
    ;;
  kuairand)
    TRAIN_JSON="data/kuairand-train.json"
    VAL_JSON="data/kuairand-test.json"
    USER_FEATURES="user_id,user_active_degree,is_lowactive_period,onehot_feat0,onehot_feat1,onehot_feat2,onehot_feat3,onehot_feat4,onehot_feat5,onehot_feat6,onehot_feat7,onehot_feat8,onehot_feat9,onehot_feat10,onehot_feat11,onehot_feat12"
    HISTORY_FEATURES="video_id,tag,video_duration,video_type"
    ITEM_FEATURES="video_id,tag,video_duration,video_type"
    ;;
  anime)
    TRAIN_JSON="data/anime-train.json"
    VAL_JSON="data/anime-test.json"
    USER_FEATURES="user_id"
    HISTORY_FEATURES="item_id,title,genre"
    ITEM_FEATURES="item_id,title,genre"
    ;;
  *)
    echo "Unknown DATASET: $DATASET"
    exit 1
    ;;
esac

TRAIN_CACHE="$EMB_CACHE_DIR/train_${DATASET}_${SAFE_BB}.pt"
VAL_CACHE="$EMB_CACHE_DIR/val_${DATASET}_${SAFE_BB}.pt"

case "$MODE" in
  quick) TRAIN_N=500;  VAL_N=100 ;;
  mid)   TRAIN_N=1500; VAL_N=300 ;;
  full)  TRAIN_N="";   VAL_N=""  ;;
  *)     echo "usage: bash run.sh quick|mid|full"; exit 1 ;;
esac

if [ -n "$CACHE_LIMIT" ]; then
    TRAIN_N=$CACHE_LIMIT
    VAL_N=$CACHE_LIMIT
fi

# ---------- embedding cache ----------
mkdir -p "$EMB_CACHE_DIR"

precompute_one() {
    local IN_JSON="$1"
    local OUT_PT="$2"
    local TAG="$3"
    local LIMIT_ARG=""

    if [ -n "$CACHE_LIMIT" ]; then
        LIMIT_ARG="--limit $CACHE_LIMIT"
    fi

    if [ -f "$OUT_PT" ] && [ "$FORCE_PRECOMPUTE" != "1" ]; then
        echo "[cache] $TAG already cached at $OUT_PT (skip)"
        return 0
    fi
    echo "[cache] precomputing $TAG -> $OUT_PT (limit=${CACHE_LIMIT:-all})"
    python precompute_embeddings.py \
        --input "$IN_JSON" \
        --output "$OUT_PT" \
        --dataset "$DATASET" \
        --model "$MODEL_PATH" \
        --user-features "$USER_FEATURES" \
        --history-features "$HISTORY_FEATURES" \
        --item-features "$ITEM_FEATURES" \
        --history-max "$HISTORY_MAX" \
        --dtype "$CACHE_DTYPE" \
        $LIMIT_ARG
}

if [ -f "$TRAIN_JSON" ] && [ -f "$VAL_JSON" ]; then
    precompute_one "$TRAIN_JSON" "$TRAIN_CACHE" "train"
    precompute_one "$VAL_JSON"   "$VAL_CACHE"   "val"
else
    echo "[WARNING] Data files not found!"
    exit 1
fi

LIMIT_ARGS=""
[ -n "$TRAIN_N" ] && LIMIT_ARGS="$LIMIT_ARGS --train-limit $TRAIN_N"
[ -n "$VAL_N" ]   && LIMIT_ARGS="$LIMIT_ARGS --val-limit $VAL_N"

# ---------- 创建 results 目录 ----------
RESULT_DIR="results"
mkdir -p "$RESULT_DIR"

SAFE_MT=$(echo "$MT" | tr ' ' '_')
SAFE_MODE=$(echo "$MODE" | tr ' ' '_')
BASE_NAME="${DATASET}_${SAFE_BB}_${SAFE_MODE}_${SAFE_MT}"
LOG_FILE="$RESULT_DIR/log_${BASE_NAME}.txt"

echo "======================================"
echo "Dataset: $DATASET | Backbone: $BACKBONE | Mode: $MODE | epochs: $EPOCHS"
echo "  gnn_hidden=$GNN_HIDDEN gnn_layers=$GNN_LAYERS gnn_lr=$GNN_LR"
echo "  attn_heads=$ATTN_HEADS dropout=$DROPOUT wd=$WEIGHT_DECAY"
echo "  llm_feat_dim=$LLM_FEAT_DIM T_listnet=$LISTNET_T"
echo "  lambda_div=$LAMBDA_DIV lambda_mmr=$LAMBDA_MMR binary_rel=$BINARY_REL"
echo "  cache: $TRAIN_CACHE (limit=${CACHE_LIMIT:-all})"
echo "======================================"

# 执行训练，并将终端输出同时打印并保存到日志文件
python train_gnn.py \
    --train-input "$TRAIN_JSON" \
    --val-input "$VAL_JSON" \
    --dataset "$DATASET" \
    --model "$MODEL_PATH" \
    --output-ckpt "checkpoints/ltr_${BASE_NAME}.pt" \
    --train-emb-cache "$TRAIN_CACHE" \
    --val-emb-cache   "$VAL_CACHE" \
    --user-features "$USER_FEATURES" \
    --history-features "$HISTORY_FEATURES" \
    --item-features "$ITEM_FEATURES" \
    --history-max "$HISTORY_MAX" \
    --model-type "$MT" \
    --gnn-hidden "$GNN_HIDDEN" \
    --gnn-layers "$GNN_LAYERS" \
    --gnn-lr "$GNN_LR" \
    --attn-heads "$ATTN_HEADS" \
    --dropout "$DROPOUT" \
    --weight-decay "$WEIGHT_DECAY" \
    --llm-feat-dim "$LLM_FEAT_DIM" \
    --loss-type ${LOSS_TYPE:-listnet} \
    --label-mode graded \
    --listnet-temperature "$LISTNET_T" \
    --lambda-div "$LAMBDA_DIV" \
    --lambda-mmr "$LAMBDA_MMR" \
    --epochs "$EPOCHS" \
    $BINARY_ARGS \
    --eval-every-epoch \
    $LIMIT_ARGS 2>&1 | tee "$LOG_FILE"

# ==========================================
# 训练结束后：自动提取最优指标并格式化保存
# ==========================================
echo "======================================"
echo "Extracting best metrics from logs..."
echo "======================================"

# 利用一小段 Python 逻辑，从日志中找 ndcg@10 最高的行
python -c "
import re, json

log_file = '$LOG_FILE'
best_line = ''
best_ndcg = -1.0

with open(log_file, 'r', encoding='utf-8') as f:
    for line in f:
        if '[val] epoch' in line and 'ndcg@10=' in line:
            m_ndcg = re.search(r'ndcg@10=([0-9\.]+)', line)
            if m_ndcg:
                val = float(m_ndcg.group(1))
                if val > best_ndcg:
                    best_ndcg = val
                    best_line = line.strip()

if best_line:
    # 1. 保存极易阅读的 summary txt
    summary_file = '$RESULT_DIR/summary_${BASE_NAME}.txt'
    with open(summary_file, 'w') as f:
        f.write(best_line + '\n')
    
    # 2. 提取各项指标存入 JSON (完美对齐 train_gnn.py 的打印格式)
    metrics = {}
    for k, pattern in {
        'ndcg@10': r'ndcg@10=([0-9\.]+)',
        'ndcg@5': r'ndcg@5=([0-9\.]+)',
        'alpha_ndcg@10': r'a-ndcg=([0-9\.]+)',
        'ild@10': r'ild=([0-9\.]+)',
        'rs_recall@10': r'rsR=([0-9\.]+)',
        's_recall@10': r'sR=([0-9\.]+)',
        'mrr@10': r'mrr=([0-9\.]+)',
        'hit@10': r'hit=([0-9\.]+)',
        'div@10': r'div=([0-9\.]+)'
    }.items():
        match = re.search(pattern, best_line)
        if match:
            metrics[k] = float(match.group(1))
    
    # 附加超参数信息
    metrics['_config'] = {
        'dataset': '$DATASET',
        'backbone': '$BACKBONE',
        'mode': '$MODE',
        'gnn_hidden': int('$GNN_HIDDEN'),
        'dropout': float('$DROPOUT'),
        'loss_type': '$LOSS_TYPE',
        'lambda_mmr': float('$LAMBDA_MMR'),
        'binary_rel': '$BINARY_REL',
        'epochs': int('$EPOCHS')
    }
    
    json_file = '$RESULT_DIR/eval_${BASE_NAME}.json'
    with open(json_file, 'w') as f:
        json.dump(metrics, f, indent=4)

    print(f'✅ Best Metric: {best_line}')
    print(f'📁 Saved to: {summary_file}')
    print(f'📁 Saved to: {json_file}')
else:
    print('❌ Could not find any [val] epoch logs.')
"

echo "Done."