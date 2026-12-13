#!/bin/bash
# run.sh — quick / mid / full training modes with embedding cache
# Usage: bash run.sh [quick|mid|full]
# Env overrides:
#   DATASET          ml-1m | kuairand (default ml-1m)

MODE=${1:-quick}

DATASET=${DATASET:kuairand}
MT=${MT:-gnn}
GNN_HIDDEN=${GNN_HIDDEN:-128}
GNN_LAYERS=${GNN_LAYERS:-2}
GNN_LR=${GNN_LR:-1e-3}
ATTN_HEADS=${ATTN_HEADS:-4}
DROPOUT=${DROPOUT:-0.1}
WEIGHT_DECAY=${WEIGHT_DECAY:-1e-4}
LLM_FEAT_DIM=${LLM_FEAT_DIM:-10}
LISTNET_T=${LISTNET_T:-1.0}
LAMBDA_DIV=${LAMBDA_DIV:-0.0}
LAMBDA_MMR=${LAMBDA_MMR:-1.0}
EMB_CACHE_DIR=${EMB_CACHE_DIR:-./emb_cache}
FORCE_PRECOMPUTE=${FORCE_PRECOMPUTE:-0}
CACHE_DTYPE=${CACHE_DTYPE:-float16}

MODEL_PATH="./models/llama-3.1-8b-instruct"
HISTORY_MAX=20

# ---------- 动态配置不同数据集 ----------
case "$DATASET" in
  ml-1m)
    TRAIN_JSON="data/ml-1m-pool-train.json"
    VAL_JSON="data/ml-1m-pool-test.json"
    TRAIN_CACHE="$EMB_CACHE_DIR/train_ml1m.pt"
    VAL_CACHE="$EMB_CACHE_DIR/val_ml1m.pt"
    USER_FEATURES="user_id,age,occupation"
    HISTORY_FEATURES="item_id,title,genre,year"
    ITEM_FEATURES="item_id,title,genre,year,score"
    ;;
  kuairand)
    TRAIN_JSON="data/kuairand-train.json"
    VAL_JSON="data/kuairand-test.json"
    TRAIN_CACHE="$EMB_CACHE_DIR/train_kuairand.pt"
    VAL_CACHE="$EMB_CACHE_DIR/val_kuairand.pt"
    USER_FEATURES="user_id,user_active_degree,is_lowactive_period"
    HISTORY_FEATURES="item_id,tag,video_duration"
    ITEM_FEATURES="item_id,tag,video_duration,is_click,is_like"
    ;;
  *)
    echo "Unknown DATASET: $DATASET (use 'ml-1m' or 'kuairand')"
    exit 1
    ;;
esac

case "$MODE" in
  quick) TRAIN_N=500;  VAL_N=100;  EPOCHS=2 ;;
  mid)   TRAIN_N=1500; VAL_N=300;  EPOCHS=3 ;;
  full)  TRAIN_N="";   VAL_N="";   EPOCHS=3 ;;
  *)     echo "usage: bash run.sh quick|mid|full"; exit 1 ;;
esac

# ---------- embedding cache ----------
mkdir -p "$EMB_CACHE_DIR"

precompute_one() {
    local IN_JSON="$1"
    local OUT_PT="$2"
    local TAG="$3"

    if [ -f "$OUT_PT" ] && [ "$FORCE_PRECOMPUTE" != "1" ]; then
        echo "[cache] $TAG already cached at $OUT_PT (skip)"
        return 0
    fi
    echo "[cache] precomputing $TAG -> $OUT_PT"
    python precompute_embeddings.py \
        --input "$IN_JSON" \
        --output "$OUT_PT" \
        --dataset "$DATASET" \
        --model "$MODEL_PATH" \
        --user-features "$USER_FEATURES" \
        --history-features "$HISTORY_FEATURES" \
        --item-features "$ITEM_FEATURES" \
        --history-max "$HISTORY_MAX" \
        --dtype "$CACHE_DTYPE"
}

# 自动检查并预计算 (前提是 JSON 已存在)
if [ -f "$TRAIN_JSON" ] && [ -f "$VAL_JSON" ]; then
    precompute_one "$TRAIN_JSON" "$TRAIN_CACHE" "train"
    precompute_one "$VAL_JSON"   "$VAL_CACHE"   "val"
else
    echo "[WARNING] Data files not found: $TRAIN_JSON or $VAL_JSON"
    echo "[WARNING] Skipping precompute. Run prepare_kuairand.py first."
    exit 1
fi

LIMIT_ARGS=""
[ -n "$TRAIN_N" ] && LIMIT_ARGS="$LIMIT_ARGS --train-limit $TRAIN_N"
[ -n "$VAL_N" ]   && LIMIT_ARGS="$LIMIT_ARGS --val-limit $VAL_N"

echo "======================================"
echo "Dataset: $DATASET | Mode: $MODE | backbone: $MT | epochs: $EPOCHS"
echo "  gnn_hidden=$GNN_HIDDEN gnn_layers=$GNN_LAYERS gnn_lr=$GNN_LR"
echo "  attn_heads=$ATTN_HEADS dropout=$DROPOUT wd=$WEIGHT_DECAY"
echo "  llm_feat_dim=$LLM_FEAT_DIM T_listnet=$LISTNET_T"
echo "  lambda_div=$LAMBDA_DIV lambda_mmr=$LAMBDA_MMR"
echo "  cache: train=$TRAIN_CACHE val=$VAL_CACHE"
echo "======================================"

python train_gnn.py \
    --train-input "$TRAIN_JSON" \
    --val-input "$VAL_JSON" \
    --dataset "$DATASET" \
    --output-ckpt "checkpoints/ltr_${DATASET}_${MODE}_${MT}.pt" \
    --train-emb-cache "$TRAIN_CACHE" \
    --val-emb-cache   "$VAL_CACHE" \
    --user-features "$USER_FEATURES" \
    --history-features "$HISTORY_FEATURES" \
    --item-features "$ITEM_FEATURES" \
    --model-type "$MT" \
    --gnn-hidden "$GNN_HIDDEN" \
    --gnn-layers "$GNN_LAYERS" \
    --gnn-lr "$GNN_LR" \
    --attn-heads "$ATTN_HEADS" \
    --dropout "$DROPOUT" \
    --weight-decay "$WEIGHT_DECAY" \
    --llm-feat-dim "$LLM_FEAT_DIM" \
    --loss-type listnet \
    --label-mode graded \
    --listnet-temperature "$LISTNET_T" \
    --lambda-div "$LAMBDA_DIV" \
    --lambda-mmr "$LAMBDA_MMR" \
    --epochs "$EPOCHS" \
    --eval-every-epoch \
    $LIMIT_ARGS

# 若需要独立复评
if [ "$MODE" = "full" ]; then
    python eval_rerank.py \
        --input "$VAL_JSON" \
        --output "results/eval_${DATASET}_${MODE}_${MT}.json" \
        --dataset "$DATASET" \
        --model-type "$MT" \
        --mlp-ckpt "checkpoints/ltr_${DATASET}_${MODE}_${MT}.pt" \
        --emb-cache "$VAL_CACHE" \
        --user-features "$USER_FEATURES" \
        --history-features "$HISTORY_FEATURES" \
        --item-features "$ITEM_FEATURES" \
        --gnn-hidden "$GNN_HIDDEN" \
        --gnn-layers "$GNN_LAYERS" \
        --attn-heads "$ATTN_HEADS" \
        --llm-feat-dim "$LLM_FEAT_DIM" \
        --lambda-mmr "$LAMBDA_MMR"
fi