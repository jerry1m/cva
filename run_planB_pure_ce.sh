#!/bin/bash
# ============================================================
# 方案B: 纯 CE 基线 (entity_type=0, CVA=0, KAD=0, Mixup=0)
# 目的: 验证当前代码下纯 CE 是否接近原版 ET-B (0.8745)
# ============================================================
# 用法: bash run_planB_pure_ce.sh [gpu_id]
# ============================================================

GPU_ID=${1:-0}
export CUDA_VISIBLE_DEVICES=$GPU_ID
export TRANSFORMERS_OFFLINE=1
export HF_HUB_OFFLINE=1

source /opt/miniconda3/bin/activate TMR

BASE_DIR="/home/luguanghui/PRNet/TMR-main/TMR-RE"
cd "$BASE_DIR"
mkdir -p ckpt results/test

BERT_PATH="/home/luguanghui/PRNet/TMR/bert-base-uncased"

COMMON="\
    --pretrain_path "$BERT_PATH" \
    --batch_size 8 \
    --max_epoch 15 \
    --lr 2e-5 \
    --max_length 128"

echo "=========================================="
echo "方案B: 纯 CE 基线 (entity_type=0, 所有辅助模块关闭)"
echo "GPU: $GPU_ID  |  Seed: 47"
echo "=========================================="

TIMESTAMP=$(date +%Y%m%d_%H%M%S)

python run.py \
    $COMMON \
    --ckpt "planB_pure_ce_entity0" \
    --entity_type 0 \
    --seed 47 \
    --kad_alpha 0.0 --kad_beta 0.0 \
    --cva_alpha 0.0 \
    --attnmixup_gamma 0.0 2>&1 | tee "log_planB_pure_ce_entity0_${TIMESTAMP}.txt"

echo ""
echo "=========================================="
echo "方案B 完成!"
echo "Log: log_planB_pure_ce_entity0_${TIMESTAMP}.txt"
echo "=========================================="
