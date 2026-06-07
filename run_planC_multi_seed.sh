#!/bin/bash
# ============================================================
# 方案C: 多种子 CVA 实验 (entity_type=0, CVA=0.1)
# 目的: 检查不同随机种子下的结果方差
# 种子: 42, 47(原始), 123, 456, 789
# ============================================================
# 用法: bash run_planC_multi_seed.sh [gpu_id]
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
    --max_length 128 \
    --entity_type 0 \
    --kad_alpha 0.0 --kad_beta 0.0 \
    --cva_alpha 0.1 \
    --attnmixup_gamma 0.0"

# 种子列表
SEEDS=(42 47 123 456 789)

echo "=========================================="
echo "方案C: 多种子 CVA 实验 (共 ${#SEEDS[@]} 组)"
echo "GPU: $GPU_ID  |  种子列表: ${SEEDS[*]}"
echo "=========================================="

for SEED in "${SEEDS[@]}"; do
    echo ""
    echo "=========================================="
    echo "▶ 运行 seed=${SEED}"
    echo "=========================================="

    TIMESTAMP=$(date +%Y%m%d_%H%M%S)

    python run.py \
        $COMMON \
        --ckpt "planC_cva_seed${SEED}" \
        --seed ${SEED} 2>&1 | tee "log_planC_cva_seed${SEED}_${TIMESTAMP}.txt"

    echo ""
    echo "✅ Seed ${SEED} 完成! Log: log_planC_cva_seed${SEED}_${TIMESTAMP}.txt"
done

echo ""
echo "=========================================="
echo "✅ 方案C 全部完成! 共 ${#SEEDS[@]} 组实验"
echo "种子: ${SEEDS[*]}"
echo "=========================================="
