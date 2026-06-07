#!/bin/bash
# TMR-main: VG + diffusion + CVA + AttnMixup (关掉 KAD)
# 用法: bash run_vg_attnmixup.sh [gpu_id] [attnmixup_gamma]
#       默认 GPU 0, attnmixup_gamma=0.1
GPU_ID=${1:-0}
MIXUP_GAMMA=${2:-0.1}
export CUDA_VISIBLE_DEVICES=$GPU_ID

export TRANSFORMERS_OFFLINE=1
export HF_HUB_OFFLINE=1

source /opt/miniconda3/bin/activate TMR

cd /home/luguanghui/PRNet/TMR-main/TMR-RE
mkdir -p ckpt results/test

echo "Using GPU: $GPU_ID"
echo "Config: VG(Grounded-SAM-2) + diffusion + CVA(0.1) + AttnMixup($MIXUP_GAMMA), KAD=OFF"

BERT_PATH="/home/luguanghui/PRNet/TMR/bert-base-uncased"
CKPT="tmr_re_vg_mixup_${MIXUP_GAMMA//./}"

TIMESTAMP=$(date +%Y%m%d_%H%M%S)
python run.py \
    --pretrain_path "$BERT_PATH" \
    --batch_size 8 \
    --max_epoch 15 \
    --lr 2e-5 \
    --ckpt $CKPT \
    --mask_entity \
    --kad_alpha 0 \
    --kad_beta 0 \
    --cva_alpha 0.1 \
    --attnmixup_gamma $MIXUP_GAMMA 2>&1 | tee "training_log_vg_mixup_${MIXUP_GAMMA//./}_${TIMESTAMP}.txt"

echo "Done!"
