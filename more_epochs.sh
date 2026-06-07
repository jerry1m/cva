source /opt/miniconda3/bin/activate TMR
export CUDA_VISIBLE_DEVICES=1
export TRANSFORMERS_OFFLINE=1
export HF_HUB_OFFLINE=1
BERT_PATH="/home/luguanghui/PRNet/TMR/bert-base-uncased"
COMMON="--pretrain_path $BERT_PATH --batch_size 8 --max_epoch 50 --lr 2e-5 --max_length 128"

echo "=========================================="
echo "ROC 实验组 (mask_entity=False)"
echo "=========================================="

# ===== Exp 1: ROC only =====
echo ""
echo "【1/3】ROC only (temp=10, CVA=0, Mixup=0, KAD=0)"
echo "=========================================="
TIMESTAMP1=$(date +%Y%m%d_%H%M%S)
python run.py $COMMON \
    --ckpt roc_baseline \
    --kad_alpha 0.0 --kad_beta 0.0 --cva_alpha 0.0 --attnmixup_gamma 0.0 \
    --roc_temperature 10.0 2>&1 | tee "log_roc_baseline_${TIMESTAMP1}.txt"
echo "【1/3】ROC only done"

# ===== Exp 2: ROC + CVA =====
echo ""
echo "【2/3】ROC + CVA (temp=10, cva=0.1)"
echo "=========================================="
TIMESTAMP2=$(date +%Y%m%d_%H%M%S)
python run.py $COMMON \
    --ckpt roc_cva \
    --kad_alpha 0.0 --kad_beta 0.0 --cva_alpha 0.1 --attnmixup_gamma 0.0 \
    --roc_temperature 10.0 2>&1 | tee "log_roc_cva_${TIMESTAMP2}.txt"
echo "【2/3】ROC + CVA done"

# ===== Exp 3: ROC + CVA + AttnMixup =====
echo ""
echo "【3/3】ROC + CVA + AttnMixup (temp=10, cva=0.1, mixup=0.05)"
echo "=========================================="
TIMESTAMP3=$(date +%Y%m%d_%H%M%S)
python run.py $COMMON \
    --ckpt roc_cva_mixup \
    --kad_alpha 0.0 --kad_beta 0.0 --cva_alpha 0.1 --attnmixup_gamma 0.05 \
    --roc_temperature 10.0 2>&1 | tee "log_roc_cva_mixup_${TIMESTAMP3}.txt"
echo "【3/3】ROC + CVA + AttnMixup done"

echo ""
echo "=========================================="
echo "All 3 ROC experiments complete!"
echo "=========================================="
' && echo "3 experiments started in screen session 'roc_all'"