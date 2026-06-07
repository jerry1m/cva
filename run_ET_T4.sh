#!/bin/bash
# ============================================================
# ET-T4 消融实验 — GPU0 顺序执行
# 纯 additive embedding (entity_type=1, 无 entity_type_token)
# 对照 T1 (token injection) / T3 (无注入)
# ============================================================
# 用法: bash run_ET_T4.sh
# ============================================================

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
    --max_epoch 20 \
    --lr 2e-5 \
    --max_length 128 \
    --kad_alpha 0.0 --kad_beta 0.0 \
    --attnmixup_gamma 0.0"

TIMESTAMP=$(date +%Y%m%d_%H%M%S)

echo "=========================================="
echo "ET-T4 消融实验 (GPU0 顺序执行)"
echo "=========================================="

# ==========================================
# 实验 1: ET-T4 — 纯 additive embedding，无CVA
# ==========================================
echo ""
echo "【ET-T4】纯 additive embedding (entity_type=1, 无 token, cva=0.0)"
echo "------------------------------------------"
CUDA_VISIBLE_DEVICES=0 python run.py \
    $COMMON \
    --ckpt et_t4_additive \
    --entity_type 1 \
    --cva_alpha 0.0 2>&1 | tee "log_et_T4_additive_${TIMESTAMP}.txt"

echo "✅ ET-T4 完成"

# ==========================================
# 实验 2: ET-T4-CVA — additive embedding + CVA
# ==========================================
echo ""
echo "【ET-T4-CVA】additive embedding + CVA (entity_type=1, 无 token, cva=0.1)"
echo "------------------------------------------"
CUDA_VISIBLE_DEVICES=0 python run.py \
    $COMMON \
    --ckpt et_t4_cva \
    --entity_type 1 \
    --cva_alpha 0.1 2>&1 | tee "log_et_T4_cva_${TIMESTAMP}.txt"

echo "✅ ET-T4-CVA 完成"

echo ""
echo "=========================================="
echo "全部 2 组实验完成！"
echo "=========================================="
echo "实验 1 (纯加法):    log_et_T4_additive_${TIMESTAMP}.txt"
echo "实验 2 (加法+CVA):  log_et_T4_cva_${TIMESTAMP}.txt"
echo "=========================================="
