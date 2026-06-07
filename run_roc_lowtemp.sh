#!/bin/bash
# ROC 低温度实验
# 对比 roc_temperature=1.0 与 5.0，看温度降低能否改善性能
# GPU: ${1:-0}

GPU_ID=${1:-0}
export CUDA_VISIBLE_DEVICES=$GPU_ID

export TRANSFORMERS_OFFLINE=1
export HF_HUB_OFFLINE=1

source /opt/miniconda3/bin/activate TMR

cd /home/luguanghui/PRNet/TMR-main/TMR-RE

mkdir -p ckpt results/test

BERT_PATH="/home/luguanghui/PRNet/TMR/bert-base-uncased"

# # ── Exp 1: ROC 基线 + temperature=1.0 ──
# echo ""
# echo "=========================================="
# echo "ROC baseline + temperature=1.0"
# echo "=========================================="

# TIMESTAMP=$(date +%Y%m%d_%H%M%S)
# python run.py \
#     --pretrain_path "$BERT_PATH" \
#     --batch_size 8 \
#     --max_epoch 20 \
#     --lr 2e-5 \
#     --ckpt "roc_t1" \
#     --mask_entity \
#     --kad_alpha 0.0 \
#     --kad_beta 0.0 \
#     --cva_alpha 0.0 \
#     --attnmixup_gamma 0.0 \
#     --roc_temperature 1.0 2>&1 | tee "log_roc_t1_${TIMESTAMP}.txt"

# echo "Done: roc_temperature=1.0"

# ── Exp 2: ROC baseline + temperature=5.0 ──
echo ""
echo "=========================================="
echo "ROC baseline + temperature=5.0"
echo "=========================================="

TIMESTAMP=$(date +%Y%m%d_%H%M%S)
python run.py \
    --pretrain_path "$BERT_PATH" \
    --batch_size 8 \
    --max_epoch 20 \
    --lr 2e-5 \
    --ckpt "roc_t5" \
    --mask_entity \
    --kad_alpha 0.0 \
    --kad_beta 0.0 \
    --cva_alpha 0.0 \
    --attnmixup_gamma 0.0 \
    --roc_temperature 5.0 2>&1 | tee "log_roc_t5_${TIMESTAMP}.txt"

echo "Done: roc_temperature=5.0"

echo ""
echo "=========================================="
echo "All experiments done!"
echo "=========================================="
