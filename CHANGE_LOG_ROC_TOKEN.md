# ROC-Style Entity Type Token Injection — 变更记录

## 时间: 2026-06-05

### 修改目的
将实体类型注入方式从「加法注入 (additive embedding)」改为「ROC式 token 注入」。
实体类型作为特殊 token 插入 BERT 输入序列，让 attention 所有层都能感知类型信息。

### 修改文件

#### 1. `opennre/encoder/bert_encoder.py`
- **`__init__`**: 新增 `entity_type_token=False` 参数
- **`tokenize()`**: 当 `entity_type_token=True` 时，在实体 marker token 前插入类型 marker
  - 类型 → token 映射: `{0: '[unused6]', 1: '[unused7]', 2: '[unused8]', 3: '[unused9]', 4: '[unused10]'}`
  - 输入示例: `[CLS] [unused7] [unused0] Apple [unused1] is ... [SEP]`
  - 当 `entity_type_token=False` 时行为无变化
- **`forward()`**: 当 `entity_type_token=True` 时跳过加法注入（此时 entity_types 参数为 None）

#### 2. `opennre/framework/data_loader.py`
- **`__init__`**: 新增 `entity_type_token=False` 参数
- **`__getitem__()`**: 当 `entity_type_token=True` 时，将实体类型信息预取到 item dict 中，在 tokenize 之前注入

#### 3. `run.py`
- 新增 `--entity_type_token 0/1` 命令行参数
- 当 `entity_type_token=1` 时，传参到 encoder 和 data_loader

### 运行方式
```bash
# ROC token 注入 (无 CVA)
CUDA_VISIBLE_DEVICES=0 python run.py \
    --pretrain_path /path/to/bert \
    --ckpt et_token_baseline \
    --batch_size 8 \
    --max_epoch 8 \
    --seed 47 \
    --entity_type_token 1 \
    --entity_type 0 \
    --cva_alpha 0.0

# ROC token + CVA
CUDA_VISIBLE_DEVICES=0 python run.py \
    --pretrain_path /path/to/bert \
    --ckpt et_token_cva \
    --batch_size 8 \
    --max_epoch 8 \
    --seed 47 \
    --entity_type_token 1 \
    --entity_type 0 \
    --cva_alpha 0.1
```

### 回退方式
1. `git checkout` 或手动撤销以下修改:
   - `bert_encoder.py`: 删除 `entity_type_token` 参数和相关逻辑
   - `data_loader.py`: 删除 `entity_type_token` 参数和预取逻辑
   - `run.py`: 删除 `--entity_type_token` 参数
2. 或直接使用 `--entity_type_token 0` 即可恢复原始加法注入行为
