#!/bin/bash
# ROC MLP 实验: 投影层升级为 2 层 MLP + t=5.0 + CVA
# 对比之前的单层 Linear，看 MLP 投影能否提升 ROC 到接近/超越 CE
# GPU: ${1:-0}

GPU_ID=${1:-0}
export CUDA_VISIBLE_DEVICES=$GPU_ID

export TRANSFORMERS_OFFLINE=1
export HF_HUB_OFFLINE=1

source /opt/miniconda3/bin/activate TMR

cd /home/luguanghui/PRNet/TMR-main/TMR-RE

mkdir -p ckpt results/test

BERT_PATH="/home/luguanghui/PRNet/TMR/bert-base-uncased"

# ── Exp 1: ROC MLP + temperature=5.0 (纯 ROC，对比旧投影) ──
echo ""
echo "=========================================="
echo "ROC MLP + temperature=5.0 (纯 ROC 对比)"
echo "=========================================="

TIMESTAMP=$(date +%Y%m%d_%H%M%S)
python run.py \
    --pretrain_path "$BERT_PATH" \
    --batch_size 8 \
    --max_epoch 20 \
    --lr 2e-5 \
    --ckpt "roc_mlp" \
    --mask_entity \
    --kad_alpha 0.0 \
    --kad_beta 0.0 \
    --cva_alpha 0.0 \
    --attnmixup_gamma 0.0 \
    --roc_temperature 5.0 2>&1 | tee "log_roc_mlp_t5_${TIMESTAMP}.txt"

echo "Done: roc_mlp t=5.0"

# ── Exp 2: ROC MLP + temperature=5.0 + CVA (最优组合) ──
echo ""
echo "=========================================="
echo "ROC MLP + t=5.0 + CVA (cva=0.1)"
echo "=========================================="

TIMESTAMP=$(date +%Y%m%d_%H%M%S)
python run.py \
    --pretrain_path "$BERT_PATH" \
    --batch_size 8 \
    --max_epoch 20 \
    --lr 2e-5 \
    --ckpt "roc_mlp_cva" \
    --mask_entity \
    --kad_alpha 0.0 \
    --kad_beta 0.0 \
    --cva_alpha 0.1 \
    --attnmixup_gamma 0.0 \
    --roc_temperature 5.0 2>&1 | tee "log_roc_mlp_cva_${TIMESTAMP}.txt"

echo "Done: roc_mlp t=5.0 + CVA"

echo ""
echo "=========================================="
echo "All experiments done!"
echo "=========================================="
