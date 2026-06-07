#!/bin/bash
# VG + bbox修复后的消融实验
# 用法: bash run_vg_ablation.sh [gpu_id]，默认 GPU 0
GPU_ID=${1:-0}
export CUDA_VISIBLE_DEVICES=$GPU_ID

export TRANSFORMERS_OFFLINE=1
export HF_HUB_OFFLINE=1

source /opt/miniconda3/bin/activate TMR

cd /home/luguanghui/PRNet/TMR-main/TMR-RE

mkdir -p ckpt results/test

BERT_PATH="/home/luguanghui/PRNet/TMR/bert-base-uncased"

echo "=========================================="
echo "GPU: $GPU_ID"
echo "BERT: $BERT_PATH"
echo "=========================================="
echo ""
echo "=========================================="
echo "Run 1: VG + attnmixup_gamma=0.0 (纯VG效果)"
echo "=========================================="

TIMESTAMP1=$(date +%Y%m%d_%H%M%S)
python run.py \
    --pretrain_path "$BERT_PATH" \
    --batch_size 8 \
    --max_epoch 30 \
    --lr 2e-5 \
    --ckpt tmr_re_vg_no_mixup \
    --mask_entity \
    --kad_alpha 0.05 \
    --kad_beta 0.05 \
    --cva_alpha 0.0 \
    --attnmixup_gamma 0.0 2>&1 | tee "training_log_vg_no_mixup_${TIMESTAMP1}.txt"

echo ""
echo "=========================================="
echo "Run 2: VG + attnmixup_gamma=0.05 (减弱Mixup)"
echo "=========================================="

TIMESTAMP2=$(date +%Y%m%d_%H%M%S)
python run.py \
    --pretrain_path "$BERT_PATH" \
    --batch_size 8 \
    --max_epoch 30 \
    --lr 2e-5 \
    --ckpt tmr_re_vg_mixup_005 \
    --mask_entity \
    --kad_alpha 0.05 \
    --kad_beta 0.05 \
    --cva_alpha 0.0 \
    --attnmixup_gamma 0.05 2>&1 | tee "training_log_vg_mixup_005_${TIMESTAMP2}.txt"

echo ""
echo "=========================================="
echo "全部完成！"
echo "  Run 1 log: training_log_vg_no_mixup_${TIMESTAMP1}.txt"
echo "  Run 2 log: training_log_vg_mixup_005_${TIMESTAMP2}.txt"
echo "=========================================="
