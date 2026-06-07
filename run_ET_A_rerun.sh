#!/bin/bash
# ET-A rerun: entity_type=1, cva=0, epoch=8, seed=47
export CUDA_VISIBLE_DEVICES=0
export TRANSFORMERS_OFFLINE=1
export HF_HUB_OFFLINE=1

source /opt/miniconda3/bin/activate TMR

BASE_DIR="/home/luguanghui/PRNet/TMR-main/TMR-RE"
cd "$BASE_DIR"
mkdir -p ckpt

BERT_PATH="/home/luguanghui/PRNet/TMR/bert-base-uncased"

python -u run.py \
    --pretrain_path "$BERT_PATH" \
    --ckpt et_a_rerun \
    --batch_size 8 \
    --max_epoch 8 \
    --kad_alpha 0.0 --kad_beta 0.0 \
    --seed 47 \
    --entity_type 1 \
    --cva_alpha 0.0 \
    --attnmixup_gamma 0.0 2>&1 | tee log_et_A_rerun_$(date +%Y%m%d_%H%M%S).txt
