#!/bin/bash
# ============================================================
# 消融实验 — 并行版 (2 GPU × 2 任务 = 4 个实验)
# ============================================================
# GPU0: 实验 A (基线) + 实验 B (纯AttnMixup)
# GPU1: 实验 C (纯CVA)  + 实验 D (全开)
# ============================================================
# 用法: bash run_ablation_parallel.sh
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

echo "=========================================="
echo "消融实验 (mask_entity=False + 默认 ResNet)"
echo "GPU0: A(基线) + B(Mixup)  |  GPU1: C(CVA) + D(全开)"
echo "=========================================="

TIMESTAMP=$(date +%Y%m%d_%H%M%S)

# ==========================================
# GPU0: 实验 A — 纯基线
# ==========================================
echo ""
echo "【A】纯基线 (KAD=0, CVA=0, Mixup=0) → GPU0"
echo "------------------------------------------"
CUDA_VISIBLE_DEVICES=0 python run.py \
    $COMMON \
    --ckpt ablation_baseline \
    --kad_alpha 0.0 --kad_beta 0.0 \
    --cva_alpha 0.0 \
    --attnmixup_gamma 0.0 2>&1 | tee "log_ablation_A_baseline_${TIMESTAMP}.txt" &
PID_A=$!

# ==========================================
# GPU1: 实验 C — 纯 CVA
# ==========================================
echo ""
echo "【C】纯 CVA (KAD=0, CVA=0.1, Mixup=0) → GPU1"
echo "------------------------------------------"
CUDA_VISIBLE_DEVICES=1 python run.py \
    $COMMON \
    --ckpt ablation_cva \
    --kad_alpha 0.0 --kad_beta 0.0 \
    --cva_alpha 0.1 \
    --attnmixup_gamma 0.0 2>&1 | tee "log_ablation_C_cva_${TIMESTAMP}.txt" &
PID_C=$!

# 等待 A 和 C 完成
echo ""
echo "⏳ 等待实验 A (PID=$PID_A) 和 实验 C (PID=$PID_C) 完成..."
wait $PID_A $PID_C
echo "✅ 实验 A 和 实验 C 已完成！"

# ==========================================
# GPU0: 实验 B — 纯 AttnMixup
# ==========================================
echo ""
echo "【B】纯 AttnMixup (KAD=0, CVA=0, Mixup=0.05) → GPU0"
echo "------------------------------------------"
CUDA_VISIBLE_DEVICES=0 python run.py \
    $COMMON \
    --ckpt ablation_attnmixup \
    --kad_alpha 0.0 --kad_beta 0.0 \
    --cva_alpha 0.0 \
    --attnmixup_gamma 0.05 2>&1 | tee "log_ablation_B_attnmixup_${TIMESTAMP}.txt" &
PID_B=$!

# ==========================================
# GPU1: 实验 D — 全开
# ==========================================
echo ""
echo "【D】全开 (KAD=0.05, CVA=0.1, Mixup=0.05) → GPU1"
echo "------------------------------------------"
CUDA_VISIBLE_DEVICES=1 python run.py \
    $COMMON \
    --ckpt ablation_all \
    --kad_alpha 0.05 --kad_beta 0.05 \
    --cva_alpha 0.1 \
    --attnmixup_gamma 0.05 2>&1 | tee "log_ablation_D_all_${TIMESTAMP}.txt" &
PID_D=$!

# 等待 B 和 D 完成
echo ""
echo "⏳ 等待实验 B (PID=$PID_B) 和 实验 D (PID=$PID_D) 完成..."
wait $PID_B $PID_D
echo "✅ 实验 B 和 实验 D 已完成！"

# ==========================================
echo ""
echo "=========================================="
echo "所有消融实验已完成！"
echo "=========================================="
echo "实验 A (基线):  log_ablation_A_baseline_${TIMESTAMP}.txt"
echo "实验 B (Mixup): log_ablation_B_attnmixup_${TIMESTAMP}.txt"
echo "实验 C (CVA):   log_ablation_C_cva_${TIMESTAMP}.txt"
echo "实验 D (全开):  log_ablation_D_all_${TIMESTAMP}.txt"
echo "=========================================="
