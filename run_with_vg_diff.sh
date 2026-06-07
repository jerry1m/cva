#!/bin/bash
# 使用正确 VG + diffusion 数据运行 TMR-RE
# VG 裁剪图(Grounded-SAM-2) + diffusion 扩散图 + CVA 加权
# 用法: bash run_with_vg_diff.sh [gpu_id]，默认 GPU 0
GPU_ID=${1:-0}
export CUDA_VISIBLE_DEVICES=$GPU_ID

export TRANSFORMERS_OFFLINE=1
export HF_HUB_OFFLINE=1

source /opt/miniconda3/bin/activate TMR

cd /home/luguanghui/PRNet/TMR-main/TMR-RE
mkdir -p ckpt results/test

echo "Using GPU: $GPU_ID"
echo "Config: VG(Grounded-SAM-2) + diffusion + CVA, no AttnMixup"

BERT_PATH="/home/luguanghui/PRNet/TMR/bert-base-uncased"

TIMESTAMP=$(date +%Y%m%d_%H%M%S)
python run.py \
    --pretrain_path "$BERT_PATH" \
    --batch_size 8 \
    --max_epoch 20 \
    --lr 2e-5 \
    --ckpt tmr_re_vg_diff \
    --mask_entity \
    --kad_alpha 0.05 \
    --kad_beta 0.05 \
    --cva_alpha 0.1 \
    --attnmixup_gamma 0.05 2>&1 | tee "training_log_vg_diff_cva_${TIMESTAMP}.txt"


TIMESTAMP=$(date +%Y%m%d_%H%M%S)
python run.py \
    --pretrain_path "$BERT_PATH" \
    --batch_size 8 \
    --max_epoch 20 \
    --lr 2e-5 \
    --ckpt tmr_re_vg_diff \
    --mask_entity \
    --kad_alpha 0.0 \
    --kad_beta 0.0 \
    --cva_alpha 0.1 \
    --attnmixup_gamma 0.05 2>&1 | tee "training_log_vg_diff_cva_${TIMESTAMP}.txt"


echo "Done!"