#!/bin/bash
# ============================================================
# ROC Token Injection 实验 — GPU0 顺序执行
# 6 组实验，评估 entity_type_token + skip_unknown_type + CVA
# ============================================================
# 用法: bash run_ROC_token.sh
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
    --max_length 128"

TIMESTAMP=$(date +%Y%m%d_%H%M%S)

echo "=========================================="
echo "ROC Token Injection 实验 (GPU0 顺序执行)"
echo "=========================================="

# ==========================================
# 实验 1: ET-T1 — 全量注入，无CVA
# ==========================================
echo ""
echo "【ET-T1】全量注入 (entity_type_token, skip=no, cva=0.0)"
echo "------------------------------------------"
CUDA_VISIBLE_DEVICES=0 python run.py \
    $COMMON \
    --ckpt roc_t1_all \
    --kad_alpha 0.0 --kad_beta 0.0 \
    --entity_type 1 \
    --entity_type_token \
    --cva_alpha 0.0 \
    --attnmixup_gamma 0.0 2>&1 | tee "log_roc_T1_all_${TIMESTAMP}.txt"

echo "✅ ET-T1 完成"

# ==========================================
# 实验 2: ET-T1-CVA — 全量注入 + CVA
# ==========================================
echo ""
echo "【ET-T1-CVA】全量注入 + CVA (entity_type_token, skip=no, cva=0.1)"
echo "------------------------------------------"
CUDA_VISIBLE_DEVICES=0 python run.py \
    $COMMON \
    --ckpt roc_t1_cva \
    --kad_alpha 0.0 --kad_beta 0.0 \
    --entity_type 1 \
    --entity_type_token \
    --cva_alpha 0.1 \
    --attnmixup_gamma 0.0 2>&1 | tee "log_roc_T1_cva_${TIMESTAMP}.txt"

echo "✅ ET-T1-CVA 完成"

# ==========================================
# 实验 3: ET-T2 — 跳过 unknown，无CVA
# ==========================================
echo ""
echo "【ET-T2】跳过 unknown (entity_type_token, skip=yes, cva=0.0)"
echo "------------------------------------------"
CUDA_VISIBLE_DEVICES=0 python run.py \
    $COMMON \
    --ckpt roc_t2_skip \
    --kad_alpha 0.0 --kad_beta 0.0 \
    --entity_type 1 \
    --entity_type_token \
    --skip_unknown_type \
    --cva_alpha 0.0 \
    --attnmixup_gamma 0.0 2>&1 | tee "log_roc_T2_skip_${TIMESTAMP}.txt"

echo "✅ ET-T2 完成"

# ==========================================
# 实验 4: ET-T2-CVA — 跳过 unknown + CVA
# ==========================================
echo ""
echo "【ET-T2-CVA】跳过 unknown + CVA (entity_type_token, skip=yes, cva=0.1)"
echo "------------------------------------------"
CUDA_VISIBLE_DEVICES=0 python run.py \
    $COMMON \
    --ckpt roc_t2_cva \
    --kad_alpha 0.0 --kad_beta 0.0 \
    --entity_type 1 \
    --entity_type_token \
    --skip_unknown_type \
    --cva_alpha 0.1 \
    --attnmixup_gamma 0.0 2>&1 | tee "log_roc_T2_cva_${TIMESTAMP}.txt"

echo "✅ ET-T2-CVA 完成"

# ==========================================
# 实验 5: ET-T3 — 无注入，无CVA（对照）
# ==========================================
echo ""
echo "【ET-T3】对照 (no entity_type_token, entity_type=0, cva=0.0)"
echo "------------------------------------------"
CUDA_VISIBLE_DEVICES=0 python run.py \
    $COMMON \
    --ckpt roc_t3_baseline \
    --kad_alpha 0.0 --kad_beta 0.0 \
    --entity_type 0 \
    --cva_alpha 0.0 \
    --attnmixup_gamma 0.0 2>&1 | tee "log_roc_T3_baseline_${TIMESTAMP}.txt"

echo "✅ ET-T3 完成"

# ==========================================
# 实验 6: ET-T3-CVA — 纯CVA（对照，复现实验C）
# ==========================================
echo ""
echo "【ET-T3-CVA】纯CVA对照 (no entity_type_token, entity_type=0, cva=0.1)"
echo "------------------------------------------"
CUDA_VISIBLE_DEVICES=0 python run.py \
    $COMMON \
    --ckpt roc_t3_cva \
    --kad_alpha 0.0 --kad_beta 0.0 \
    --entity_type 0 \
    --cva_alpha 0.1 \
    --attnmixup_gamma 0.0 2>&1 | tee "log_roc_T3_cva_${TIMESTAMP}.txt"

echo "✅ ET-T3-CVA 完成"

echo ""
echo "=========================================="
echo "全部 6 组实验完成！"
echo "=========================================="
