#!/bin/bash
# Phase 3: 启用 diffusion + VG + CVA 加权
# 完整 4 视角: FineGrained_ori / FineGrained_dif / CoarseGrained_ori / CoarseGrained_dif
# 用法: bash run_with_vg_diffusion.sh [gpu_id]，默认 GPU 0
GPU_ID=${1:-0}
export CUDA_VISIBLE_DEVICES=$GPU_ID

export TRANSFORMERS_OFFLINE=1
export HF_HUB_OFFLINE=1

source /opt/miniconda3/bin/activate TMR

cd /home/luguanghui/PRNet/TMR-main/TMR-RE

mkdir -p ckpt results/test

BERT_PATH="/home/luguanghui/PRNet/TMR/bert-base-uncased"

echo "=========================================="
echo "Phase 3: diffusion + VG + CVA"
echo "GPU: $GPU_ID"
echo "=========================================="

TIMESTAMP=$(date +%Y%m%d_%H%M%S)
python run.py \
    --pretrain_path "$BERT_PATH" \
    --batch_size 8 \
    --max_epoch 20 \
    --lr 2e-5 \
    --ckpt tmr_re_vg_diff_cva \
    --mask_entity \
    --kad_alpha 0.0 \
    --kad_beta 0.0 \
    --cva_alpha 0.0 \
    --attnmixup_gamma 0.0 2>&1 | tee "training_log_vg_diff_cva_${TIMESTAMP}.txt"

echo ""
echo "Done! Log: training_log_vg_diff_cva_${TIMESTAMP}.txt"
