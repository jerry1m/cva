#!/bin/bash
# ============================================================
# Entity Type Injection 实验
# 在实体表示中加入可学习的实体类型嵌入 (per/org/loc/misc/unknown)
# 5 类 × 768 维，加到 head_hidden 和 tail_hidden 上
#
# 实验设计:
#   ET-A: 纯基线 + 实体类型 (对照 ET-B)
#   ET-B: 纯基线 无实体类型 (对照)
#   ET-C: 实体类型 + CVA (对照 ET-D)
#   ET-D: CVA 无实体类型 (对照)
# ============================================================
# 用法: bash run_entity_type.sh [gpu_id]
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

# 公共参数
COMMON="\
    --pretrain_path "$BERT_PATH" \
    --batch_size 8 \
    --max_epoch 8 \
    --lr 2e-5 \
    --max_length 128"

echo "=========================================="
echo "Entity Type Injection 实验"
echo "GPU: $GPU_ID"
echo "=========================================="

# ==========================================
# ET-A: 纯基线 + 实体类型
# ==========================================
echo ""
echo "【ET-A】基线 + 实体类型 (KAD=0, CVA=0, Mixup=0)"
echo "------------------------------------------"
TIMESTAMP_A=$(date +%Y%m%d_%H%M%S)
python run.py \
    $COMMON \
    --ckpt et_baseline \
    --entity_type 1 \
    --kad_alpha 0.0 --kad_beta 0.0 \
    --cva_alpha 0.0 \
    --attnmixup_gamma 0.0 2>&1 | tee "log_et_A_baseline_${TIMESTAMP_A}.txt"

echo ""

# ==========================================
# ET-B: 纯基线(无类型) 对照
# ==========================================
echo ""
echo "【ET-B】纯基线对照 (无实体类型, KAD=0, CVA=0)"
echo "------------------------------------------"
TIMESTAMP_B=$(date +%Y%m%d_%H%M%S)
python run.py \
    $COMMON \
    --ckpt et_baseline_ref \
    --entity_type 0 \
    --kad_alpha 0.0 --kad_beta 0.0 \
    --cva_alpha 0.0 \
    --attnmixup_gamma 0.0 2>&1 | tee "log_et_B_ref_${TIMESTAMP_B}.txt"

echo ""

# ==========================================
# ET-C: 实体类型 + CVA (最优搭配)
# ==========================================
echo ""
echo "【ET-C】实体类型 + CVA (cva=0.1)"
echo "------------------------------------------"
TIMESTAMP_C=$(date +%Y%m%d_%H%M%S)
python run.py \
    $COMMON \
    --ckpt et_cva \
    --entity_type 1 \
    --kad_alpha 0.0 --kad_beta 0.0 \
    --cva_alpha 0.1 \
    --attnmixup_gamma 0.0 2>&1 | tee "log_et_C_cva_${TIMESTAMP_C}.txt"

echo ""

# ==========================================
# ET-D: 对照 — 无实体类型 + CVA
# ==========================================
echo ""
echo "【ET-D】CVA 对照 (无实体类型, cva=0.1)"
echo "------------------------------------------"
TIMESTAMP_D=$(date +%Y%m%d_%H%M%S)
python run.py \
    $COMMON \
    --ckpt et_cva_ref \
    --entity_type 0 \
    --kad_alpha 0.0 --kad_beta 0.0 \
    --cva_alpha 0.1 \
    --attnmixup_gamma 0.0 2>&1 | tee "log_et_D_cva_ref_${TIMESTAMP_D}.txt"

echo ""

echo "=========================================="
echo "Entity Type 实验全部提交完成!"
echo "日志文件:"
echo "  ET-A: log_et_A_baseline_*.txt"
echo "  ET-B: log_et_B_ref_*.txt"
echo "  ET-C: log_et_C_cva_*.txt"
echo "  ET-D: log_et_D_cva_ref_*.txt"
echo "=========================================="
