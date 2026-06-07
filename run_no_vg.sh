#!/bin/bash
# 无需 img_vg 数据运行 TMR-RE
# 用法: bash run_no_vg.sh [gpu_id]，默认 GPU 0
GPU_ID=${1:-0}
export CUDA_VISIBLE_DEVICES=$GPU_ID

# 强制离线模式，避免 tokenizer 尝试连接 huggingface.co
export TRANSFORMERS_OFFLINE=1
export HF_HUB_OFFLINE=1

# 激活 TMR conda 环境 (Python 3.10 + torch 2.12.0 + CUDA 13.0)
source /opt/miniconda3/bin/activate TMR

cd /home/luguanghui/PRNet/TMR-main/TMR-RE

# 创建必要目录
mkdir -p ckpt results/test

echo "Using GPU: $GPU_ID"

# 本地 bert-base-uncased 权重路径
BERT_PATH="/home/luguanghui/PRNet/TMR/bert-base-uncased"

# 运行训练+测试 (RUN_ID 由 run.py 内部生成，日志文件名带上时间戳避免覆盖)
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
python run.py \
    --pretrain_path "$BERT_PATH" \
    --batch_size 8 \
    --max_epoch 30 \
    --lr 2e-5 \
    --ckpt tmr_re_no_vg \
    --mask_entity \
    --kad_alpha 0.05 \
    --kad_beta 0.05 \
    --cva_alpha 0.0 \
    --attnmixup_gamma 0.1 2>&1 | tee "training_log_mixup_${TIMESTAMP}.txt"
echo "Done! Run ID embedded in checkpoint filename."
