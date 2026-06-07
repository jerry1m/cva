#!/bin/bash
# ============================================================
# 消融实验 — 干净的基线 (mask_entity=False + 默认 ResNet 预训练权重)
# 对比: TMR-ori baseline vs 纯 AttnMixup vs 纯 CVA vs 全开
# ============================================================
# 用法: bash run_ablation.sh [gpu_id]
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
    --max_epoch 20 \
    --lr 2e-5 \
    --max_length 128"

echo "=========================================="
echo "消融实验 (mask_entity=False + 默认 ResNet)"
echo "GPU: $GPU_ID"
echo "=========================================="

# ==========================================
# 实验 A: 纯基线（所有辅助模块关闭）
# 预期: 接近 TMR-ori 的 0.8878
# ==========================================
echo ""
echo "【A】纯基线 (KAD=0, CVA=0, Mixup=0)"
echo "------------------------------------------"
TIMESTAMP_A=$(date +%Y%m%d_%H%M%S)
python run.py \
    $COMMON \
    --ckpt ablation_baseline \
    --kad_alpha 0.0 --kad_beta 0.0 \
    --cva_alpha 0.0 \
    --attnmixup_gamma 0.0 2>&1 | tee "log_ablation_A_baseline_${TIMESTAMP_A}.txt"

echo ""
echo "【A】Done! Log: log_ablation_A_baseline_${TIMESTAMP_A}.txt"

# ==========================================
# 实验 B: 纯 AttnMixup（仅开 mixup）
# 预期: 如果 AttnMixup 有效，应 > 实验 A
# ==========================================
echo ""
echo "【B】纯 AttnMixup (KAD=0, CVA=0, Mixup=0.05)"
echo "------------------------------------------"
TIMESTAMP_B=$(date +%Y%m%d_%H%M%S)
python run.py \
    $COMMON \
    --ckpt ablation_attnmixup \
    --kad_alpha 0.0 --kad_beta 0.0 \
    --cva_alpha 0.0 \
    --attnmixup_gamma 0.05 2>&1 | tee "log_ablation_B_attnmixup_${TIMESTAMP_B}.txt"

echo ""
echo "【B】Done! Log: log_ablation_B_attnmixup_${TIMESTAMP_B}.txt"

# ==========================================
# 实验 C: 纯 CVA（仅开 CVA 加权）
# 预期: 如果 CVA 有效，应 > 实验 A
# ==========================================
echo ""
echo "【C】纯 CVA (KAD=0, CVA=0.1, Mixup=0)"
echo "------------------------------------------"
TIMESTAMP_C=$(date +%Y%m%d_%H%M%S)
python run.py \
    $COMMON \
    --ckpt ablation_cva \
    --kad_alpha 0.0 --kad_beta 0.0 \
    --cva_alpha 0.1 \
    --attnmixup_gamma 0.0 2>&1 | tee "log_ablation_C_cva_${TIMESTAMP_C}.txt"

echo ""
echo "【C】Done! Log: log_ablation_C_cva_${TIMESTAMP_C}.txt"

# ==========================================
# 实验 D: 全开 (KAD + CVA + AttnMixup)
# 预期: 如果三个模块各自有独立贡献，应 > 所有单项
# ==========================================
echo ""
echo "【D】全开 (KAD=0.05, CVA=0.1, Mixup=0.05)"
echo "------------------------------------------"
TIMESTAMP_D=$(date +%Y%m%d_%H%M%S)
python run.py \
    $COMMON \
    --ckpt ablation_all \
    --kad_alpha 0.05 --kad_beta 0.05 \
    --cva_alpha 0.1 \
    --attnmixup_gamma 0.05 2>&1 | tee "log_ablation_D_all_${TIMESTAMP_D}.txt"

echo ""
echo "【D】Done! Log: log_ablation_D_all_${TIMESTAMP_D}.txt"

# ==========================================
echo ""
echo "=========================================="
echo "所有消融实验已完成！"
echo "=========================================="
echo "实验 A (基线):  log_ablation_A_baseline_${TIMESTAMP_A}.txt"
echo "实验 B (Mixup): log_ablation_B_attnmixup_${TIMESTAMP_B}.txt"
echo "实验 C (CVA):   log_ablation_C_cva_${TIMESTAMP_C}.txt"
echo "实验 D (全开):  log_ablation_D_all_${TIMESTAMP_D}.txt"
echo "=========================================="
