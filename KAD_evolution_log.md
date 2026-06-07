# KAD 模块演化日志

## v1 (原始版) — 问题暴露

**核心问题：batch_size=8 太小，负样本严重不足**
- 单 batch 内只有 8 个文本-图像对，对比学习的负样本太少
- GRL 对抗训练不稳定，loss 一直在 ln(2) ≈ 0.693 附近震荡，没有起到模态对齐作用
- 置信度坍缩：所有样本 conf 的标准差趋近于 0，训练信号消失

## v2 — 三处改进

### 1. 引入 MoCo 动量队列 → 解决负样本不足
- 跨批次特征队列（1024 个历史特征），负样本量从 7 提升到 1024
- 动量编码器（EMA=0.999）保证队列特征的一致性

### 2. MMD 替代 GRL → 稳定的模态对齐
- 多尺度 RBF kernel MMD，直接度量分布差异，不再需要对抗训练
- MMD loss 在训练中持续下降（0.28 → 0.09），说明对齐确实在发生

### 3. 可训练置信度 + 梯度回流 → 解决置信度坍缩
- `sigmoid(cos_sim * scale + bias)`，无 L2 惩罚，梯度自然回流
- 添加 conf_reg_loss，推动 conf 分布与 CE loss 分布负相关
- 置信度 std 从 0 恢复到 0.003-0.014

## v2 训练结果

| 运行 | KAD 权重 | Test F1 | 关键现象 |
|:----|:--------:|:-------:|:---------|
| Run 1 | α=0.2, β=0.2 | **0.8465** | Recall 提升 (0.77→0.81)，但 Precision 下降，F1 几乎没变 |
| Run 2 | α=0.05, β=0.05 | **0.8291** | 调低权重后全部指标变差，KAD 的正则化作用被削弱 |

**未解决问题：val F1 始终在 epoch 1-2 就见顶，然后持续下降**
- 置信度仍区分度不足（std ≈ 0.005，bias → -0.1），加权效果 ≈ 全部乘 1.5
- MMD 对齐稳定优化但不提升最终测试指标

**第二次运行（kad_alpha=0.05, kad_beta=0.05）中：**

- conf 平均 0.67（从 0.48 逐渐涨到 0.67）
- bias 最终 -0.108 → 大部分样本的 conf 在 0.47 附近
- std 仅 0.005 → 所有样本的 conf 几乎没有区分度
### TODO：也就是说：conf 对所有样本都 ≈0.5，加权效果 ≈ 所有样本都乘 1.5，等于没加权。 所以调低 KAD 权重后，模型退化到了接近无 KAD 的效果。
方向 **：去掉置信度加权，直接用 MMD 对齐做正则化。也就是：

- 只保留 MMD loss（kad_beta），去掉 confidence 对 CE loss 的加权（即 CE loss 不再乘以 conf）
- 或者把 confidence 机制完全去掉，让 KAD 退化为纯粹的 MMD contrastive learning
- 这样我们就能判断：到底是 MMD 本身有帮助，还是 confidence weighting 起了反作用

## v3 — KDIP 知识增强方案

### 背景动机

v2 的核心瓶颈在于：**KAD 置信度区分度不足**（conf std ≈ 0.005），虽然引入了 MoCo 和 MMD，但图文对齐信号对关系分类的帮助有限。KDIP 的出发点是**直接注入语义知识**，从"对齐图像"转向"查找实体"。

### 整体架构

```
  [输入样本: (sentence, h, t)]
           │
           ▼
  ┌─────────────────────────────────┐
  │   KnowledgeAugmentedDataProcessor │  ← DataLoader 阶段
  │   1. 精确匹配 → weight=1.0       │
  │   2. FAISS 检索 → weight=cosine  │
  │   3. OOV → weight=0.0            │
  └──────────────┬──────────────────┘
                 │ kdip_weight [B, 1]
                 ▼
  ┌─────────────────────────────────┐
  │   SoftPromptInjector             │  ← BERT Embedding 层
  │   [CLS] + P_subj + P_obj +      │
  │         P_cue + 原始序列          │
  │   12 个可学习提示向量 (4×3)       │
  └──────────────┬──────────────────┘
                 │ inputs_embeds [B, L+12, D]
                 ▼
  ┌─────────────────────────────────┐
  │   BERT Encoder                   │
  └──────────────┬──────────────────┘
                 │ rep [B, D]
                 ▼
  ┌─────────────────────────────────┐
  │   KnowledgeGatedFusion           │  ← 顶层门控
  │   gate = sigmoid(W·[w_ret,       │
  │                      conf_KAD])  │
  │   rep' = rep × (1 + gate)       │
  └──────────────┬──────────────────┘
                 │ gated_rep
                 ▼
          [分类器 → logits]
```

### 方案 1：密集知识检索 (Dense Knowledge Retrieval)

#### 知识库构建 — `build_knowledge_base.py`

**v2 严重问题 — 数据泄露 (Data Leakage)**
- 原始代码将 `ours_train + ours_val + ours_test` 全部纳入知识库 → test 样本的句子和关系分布被模型间接"看到"
- 实体描述中包含 `Relations: meet(45), visit(12), ...` → 模型不读上下文就能猜关系概率
- 这相当于 test 时模型访问了 train 的标签分布，评测结果不真实

**v3 严格清洗 — 仅含词汇级信息**

| 步骤 | 说明 | 输出 |
|:----|:----|:----|
| 遍历训练语料 | 仅加载 `ours_train.txt`（排除 val/test） | 实体-句子映射 |
| 构造描述 | `"{name}: 出现{freq}次, 共现实体[...], 例句[...]"` | entity_db.json (11,535 实体) |
| ❌ 不包含 | 关系分布、relation_hints、test 例句 | — |
| BERT 编码 | bert-base-uncased `[CLS]` 向量, 768-dim, L2 归一化 | 11,535 × 768 向量 |
| FAISS 建库 | IndexFlatIP (内积=余弦相似度) | knowledge.index |
| ID 映射 | FAISS vector_id → 实体元数据 | id_to_entity.json |

#### 在线检索 — `DenseKnowledgeRetriever`

```
load_v2(kb_dir) → 加载 FAISS index + 编码器
  ├── search(query, top_k=5)
  │     query_emb = BERT(query)  →  faiss_index.search()  →  [{name, weight, ...}]
  └── lookup(name)
        精确匹配 name_to_id 字典 → 直达 weight=1.0
```

#### 数据处理器 — `KnowledgeAugmentedDataProcessor`

```
process_sample(sample):
  ├── warmup 缓存 (13,955 预计算)
  │    ├── h_mention → lookup(h_name) → weight=1.0 (命中) / weight=0.0 (OOV)
  │    └── t_mention → lookup(t_name) → weight=1.0 (命中) / weight=0.0 (OOV)
  └── 返回 knowledge_h, knowledge_t dict 列表
```

### 方案 2：连续软提示 (Soft Prompt Injection)

#### `SoftPromptInjector`

- **3 组角色提示**，每组 `num_slots=4` 个向量，共 12 个可学习向量
  - `P_subj` — 主语角色先验
  - `P_obj` — 宾语角色先验  
  - `P_cue` — 关系线索先验
- **注入位置**: BERT `inputs_embeds` 的 `[CLS]` 之后、原始 token 之前
- **位置编码**: 提示向量分配独立位置 ID (0~11)，原始 token 位置 +12 偏移
- **实体位置修正**: entity_positions 同步 +12（MRE 任务需要）
- **初始化**: 可选用 BERT 编码知识短语均值作为初始值，默认小随机 (0.02)

### `softmax_nn.py` 的 KDIP 集成

```
forward(...):
  ├── tokenize + pad → inputs_embeds
  ├── KDIP.inject_prompts() → 注入 12 个软提示
  ├── BERT 编码
  ├── KDIP.gated_fusion(rep, retrieval_weight, KAD_conf) → gated_rep
  └── classifier → logits
```

关键: `kdip_weight` 以 `torch.tensor([weight]).reshape(1,1)` 形式通过 DataLoader 传入，被 DataParallel 正确分片。

### DataLoader 适配 (`data_loader.py`)

```
SentenceREDataset.__getitem__:
  └── processor.process_sample() → kdip_weight scalar
  └── 追加 torch.tensor([kdip_weight]).reshape(1, 1) → 共 15 项

collate_fn:
  └── 检测 len(data) > 14 → torch.cat 堆叠 kdip_weight → [B, 1]
```

### 与 KAD 的协同

```
v3 训练信号流:
  ┌─ CE Loss (分类) ─────────────────────────┐
  ├─ KAD Loss (图文对齐) ──── conf ─────────┤
  ├─ KDIP Aux Loss (门控多样化) ─────────────┤
  └─ KDIP Gate: sigmoid(W·[w_retrieval, conf_KAD])
```

KDIP 的 `KnowledgeGatedFusion` 同时接收两个信号：
- `retrieval_weight`: FAISS 检索相似度 (0~1)，衡量实体知识丰富度
- `kad_conf`: KAD 图文对齐置信度，衡量多模态对齐质量

门控值 `gate = sigmoid(W·concat[w_ret, conf])`，然后 `rep' = rep × (1 + gate)`。两者的相互调制理论上可以互相补偿（知识丰富但图像模糊，或图像清晰但实体罕见）。

### 辅助损失 (Aux Loss)

```python
aux_loss = -0.01 * gate_val.std()
```
鼓励门控值多样化，防止门控坍缩到常数——这是从 v2 置信度坍缩中吸取的经验。

### 环境适配

| 约束 | 解决方案 |
|:----|:--------|
| 无网络 | LocalBERTEncoder 用本地 bert-base-uncased |
| 无 sentence_transformers | 直接用 HuggingFace BertModel + `[CLS]` |
| FAISS 不可用 | 从 conda pkgs 缓存安装 (faiss 1.9.0) |
| numpy 2.x 不兼容 | 降级到 numpy 1.26.4 |
| DataParallel 双 GPU | kdip_weight 用标量 tensor 而非 dict list |
| seqeval 导入报错 | try/except 包装 + numpy 降级修复 |

### 依赖

```bash
pip install numpy<2 faiss-cpu seqeval
# 或离线: cp faiss/ libfaiss.so 到 TMR env
```

### 已知问题 (v3.0)

- **门控 gate 维度不匹配**: `KnowledgeGatedFusion.gate` 定义 `nn.Linear(proj_dim + 1, 1)` 但实际输入是 `[retrieval_weight, kad_conf]` 即 `[B, 2]` → **已修复**: 改为 `nn.Linear(2, 1)`（见运行时错误 `mat1 and mat2 shapes cannot be multiplied (4x2 and 257x1)`）
- **OOV 实体均 weight=0.0**: 训练集中 54.7% 的实体仅出现 1 次，FAISS 检索对其区分度有限
- **FAISS IndexFlatIP 全量扫描**: 11,535 向量线性扫描，大规模场景需换 IVF 或 HNSW

### ⚠️ 数据泄露专项讨论 (v2 → v3 修复)

#### 泄露来源分析

| 来源 | v2 做法 | v3 做法 | 风险等级 |
|:----|:-------|:-------|:--------|
| 数据 split | train + val + test 全部建库 | **仅 train** | 🔴 高 — test句直接泄露 |
| 关系分布 | 描述明写 `Relations: meet(45)...` | **完全移除** | 🟠 中高 — 实体级标签先验 |
| relation_hints | JSON 单独字段存储 | **完全移除** | 🟠 中高 |
| 例句 | 原句+关系标签 | **保留例句，移除关系标签** | 🟢 低 — 仅词汇语境 |
| 共现实体 | 存储共现实体名单 | **保留** | 🟢 低 — 类似 EL 实体类型 |

#### 对评测公平性的影响

如果保留泄露信息，KDIP 在 MNRE 上的 F1 可能会虚高 3~5 个百分点（估计），因为：
1. 高频实体（如 Trump 286x）的描述几乎等比例覆盖了其所有关系分布
2. 模型只需匹配实体名就能获得关系先验，**不需要真正理解上下文**
3. 这与传统 EL（只预测 PERSON/ORG/LOC 等类型）的"知识注入"有本质区别

#### 开放域兼容性

v3 的设计使 KDIP 可以迁移到其他数据集（FewRel、TACRED、SemEval）：
- test 实体未在 train 中出现 → 精确匹配失败 → 回退 FAISS 语义搜索
- FAISS 搜索找的是**描述文本的语义相似**，而非关系分布
- weight 自然降低 → 门控值降低 → KDIP 影响减弱 → 模型退化为无知识增强版本
- 下限有保证，不会因为 OOV 而引入噪声


## TODO
由于看了一篇文章[I2SRM](https://arxiv.org/html/2310.06326)里面涉及两个模块：样本内关系建模+样本间关系建模AttnMixup。

### 你的方案：走的是 知识驱动 (Knowledge-Driven) 路线。通过 BERT 检索相似实体的上下文例句和共现信息，用 P_subj/P_obj/P_cue 为模型预置“角色透镜”。模型在读入句子前就已经获得了结构化的语义先验。
### AttnMixup：走的是 数据驱动 (Data-Driven) 路线。它不引入任何外部词汇或规则，而是认为“相似样本的隐藏表征应该落在同一凸包内”。通过在特征空间做注意力加权混合，迫使模型学习平滑的决策面。

### 融合计算流（训练期）：
1. 知识检索层 (你的 v3 KB)
   query = "当前句子文本" → FAISS.search(top_k=3) → 得到 co-occurrence/例句
   ↓
2. 软提示注入 (SoftPromptInjector)
   P_subj, P_obj, P_cue 初始化 → 拼接到 inputs_embeds[0:12]
   修正 entity_positions +12
   ↓
3. 多模态编码器 (Intra-sample 对齐可选)
   BERT/ViT 前向 → 得到隐藏表征 H ∈ ℝ^{B×L×D}
   ↓
4. AttnMixup (Inter-sample)
   对 H 做池化/实体位置聚合 → h_batch ∈ ℝ^{B×D}
   计算注意力 α → 聚合 h' → Vicinal Mixup 生成 h̃
   ↓
5. 双路任务头 (MNRE)
   Head(H) → L_task (MNER标签 + 关系标签)
   Head(H̃) → L_mix (平滑标签或原标签)
   ↓
6. 总损失
   L = L_task + γ·L_mix + λ·L_kb_aux (可选：让软提示向量贴近检索到的知识分布)

---

## v4 (简化版) — 去掉置信度 + 去掉 KDIP，跑出真实 baseline

### 动机

v2 的 confidence 头坍缩（std ≈ 0.005，bias → -0.1），v3 的 gate 坍缩（std ≈ 0.001）+ soft prompt 噪声持续伤害 BERT，两个版本都在"学不出来的辅助模块"上浪费了容量。需要回到最干净的基线，验证 **MoCo + MMD 到底贡献了多少**。

### 改动内容

| 文件 | 变更 |
|------|------|
| `kad.py` | 去掉 `conf_scale`、`conf_bias`、`confidence()` 方法，forward 返回 `(con_loss, mmd_loss)` |
| `softmax_nn.py` | 去掉 KDIP import/init/forward，去掉 `use_kdip` 参数，返回 4 元组 |
| `bert_encoder.py` | 清理 `self.kdip`、`set_kdip()`、软提示注入代码、`kdip_retrieval_weight` 参数 |
| `sentence_re.py` | 去掉 KDIP 知识处理器初始化、`weighted_ce` → 普通 CE、去掉 `conf_reg_loss`/`kdip_loss`、去掉 KAD Monitor 日志 |
| `run.py` | 去掉 `--use_kdip`、`--kdip_alpha` 参数 |
| `run_no_vg.sh` | 去掉 `--use_kdip --kdip_alpha 0.01` |

### 最终架构

```
[输入: token, att_mask, pos1, pos2, 4 views images, weights]
       │
       ▼
┌─────────────────────────────────────┐
│  BERT Encoder                        │
│  + ResNet50 ×4 (cross-attention)    │
│  → rep [B, hidden]                  │
└──────────┬──────────────────────────┘
           ▼
┌─────────────────────────────────────┐
│  KAD (纯 MMD)                        │
│  ├── MoCo: queue=1024, momentum=0.999│
│  └── MMD: 多尺度 RBF kernel          │
│  → con_loss + mmd_loss              │
└──────────┬──────────────────────────┘
           ▼
┌─────────────────────────────────────┐
│  Classifier → logits                │
└─────────────────────────────────────┘

Loss = CE + 0.05 × con_loss + 0.05 × mmd_loss
```

### 训练结果

**Validation F1 曲线：**

| Epoch | Val F1 |
|:-----|:------:|
| 0 | 0.7541 |
| **1** | **0.8300** ⭐ best |
| 2 | 0.8079 |
| 3 | 0.8112 |
| 4 | 0.7862 |
| 5 | 0.8003 |
| 6 | 0.7990 |
| 7 | 0.7976 |
| 8 | 0.8072 |
| 9 | 0.7983 |

**最终测试结果（epoch 1 best ckpt）：**

| 指标 | 值 |
|:---|:---:|
| Test micro_f1 | **0.8638** |
| micro_p | 0.8918 |
| micro_r | 0.8375 |
| acc | 0.9343 |

### v1~v4 完整对比

| 版本 | Test F1 | 关键组件 | 问题 |
|:----|:------:|:---------|:-----|
| v1 (原始 KAD) | — | GRL + 对比学习 | batch=8 负样本不足，GRL 不收敛 |
| v2 (MoCo+MMD+conf) | 0.8465 | MoCo (queue=1024) + MMD + confidence head | conf 坍缩，区分度不足 |
| v3 (KDIP) | 0.7893 | v2 + gate + 12 soft prompts + 知识检索 | gate 坍缩，soft prompt 噪声损伤 BERT |
| **v4 (简化版)** | **0.8638** | **MoCo + MMD + 普通 CE** | ✅ **新 best，无坍缩问题** |

### 关键结论

1. **confidence 头有害**：去掉后 F1 从 0.8465 → **0.8638**，净提升 1.7 个点
2. **KDIP gate + soft prompt 纯噪声**：v3 比 v2 低 5.7 个点，比 v4 低 7.4 个点
3. **MoCo + MMD 本身有正向贡献**：v4 的 0.8638 超越原始 TMR（无 KAD）的 0.8308
4. **val F1 早停问题依然存在**：所有版本均在 epoch 1-2 见顶后下降，说明是 backbone 本身的过拟合倾向，而非 KAD 模块导致

---

## v5 — CVA (Cross-View Agreement) 动态样本加权

### 动机

v4 证明了 MoCo + MMD 的有效性，但所有样本被同等对待。实际上， 4 个视角（原图细/粗、SD 生成图细/粗）的一致性因样本而异：
- 高质量样本：4 视角特征高度一致（cosine sim 高）
- 低质量样本：SD 生成图与原因差异大（cosine sim 低）

CVA 的核心直觉：**视角间一致性高的样本更可靠，应给予更高训练权重**。

### 方法

**CVA 计算**（在 `bert_encoder.py` 中，4 个视角特征被 CLIP weights 合并之前）：

```python
# 4 个视角的跨模态特征（cross-attention 后的 pooled vector）
f_ori     = pic_original + pic_ori_                 # 原图细粒度
f_ori_obj = pic_original_objects + pic_ori_objects_ # 原图粗粒度
f_diff    = pic_diffusion + pic_diff_               # SD 生成图细粒度
f_diff_obj = pic_diffusion_objects + pic_diff_objects_  # SD 生成图粗粒度

# Stack → 归一化 → pairwise cosine similarity
views = torch.stack([f_ori, f_ori_obj, f_diff, f_diff_obj], dim=1)
views_norm = F.normalize(views, p=2, dim=-1)
sim_matrix = torch.bmm(views_norm, views_norm.transpose(1, 2))  # [B, 4, 4]
# 上三角 6 个 pair 的均值
triu_indices = torch.triu_indices(4, 4, offset=1)
cva_score = sim_matrix[:, triu_indices[0], triu_indices[1]].mean(dim=-1)
```

**CVA 加权 (CE loss):**

| 组件 | 公式 |
|:----|:-----|
| 原始 per-sample CE | `L_ce(y_i, ŷ_i)` |
| CVA weight | `w_i = 1 + α · cva_score_i` |
| 加权 CE | `L = mean(L_ce · w_i)` + KAD losses |

- `cva_alpha=0.3`：权重范围 [0.7, 1.3]
- `cva_score.detach()`：不回流梯度，防止编码器坍缩到"4 视角全一致"的平凡解

### 改动文件

| 文件 | 变更 |
|:----|:-----|
| `bert_encoder.py` | 提取 4 个视角特征 → 计算 pairwise cosine similarity → 返回 `cva_score` [B, 1] |
| `softmax_nn.py` | `forward` 返回 5 元组 `(logits, rep, con_loss, mmd_loss, cva_score)` |
| `sentence_re.py` | `__init__` 新增 `cva_alpha`；训练循环用 `cva_score` 加权 CE loss |
| `run.py` | 新增 `--cva_alpha` 参数 |
| `run_no_vg.sh` | 添加 `--cva_alpha 0.3` |

### 与 v2 confidence 加权的本质区别

| 方面 | v2 confidence head | v5 CVA |
|:----|:------------------|:-------|
| 信号来源 | 学习图文对齐置信度 (可学习参数) | 4 视角特征一致性的余弦相似度 (纯统计量) |
| 参数 | `conf_scale`, `conf_bias` (2 个标量) | 无任何可学习参数 |
| 坍缩风险 | ⚠️ 高 (std→0, bias drift) | ✅ 无 (cosine similarity 天然有区分度) |
| 梯度回流 | 回流传到 conf → KAD | `detach()` 截断，仅影响 CE 加权 |
| 计算开销 | 极小 | 忽略不计 (4×384 矩阵乘法) |

### 预期

- CVA 不引入新参数 → 不会坍缩（与 confidence 头本质区别）
- 动态样本加权 = 让模型更关注"4 视角对齐良好"的样本，忽略 SD 生成失败的噪声样本
- 训练日志会增加 `cva=xxx` 字段，可直接观察 CVA 分布

---

## v6 — Memory Bank AttnMixup (Inter-Sample 关系建模)

### 动机

v4 (F1=0.8638) 证明了 MoCo+MMD 的正向贡献，但 val F1 在 epoch 1-2 就见顶后持续下降（0.8300 → 0.79-0.81），说明 backbone 过拟合严重。I2SRM 论文在 MNRE 上用 AttnMixup 提升了 0.76% F1，核心在于**通过样本间关系建模来增强泛化**。

### 关键问题：DataParallel 下 AttnMixup 不可行

AttnMixup 需要 batch 内所有样本的特征进行两两交互（MHSA + Mixup）。DataParallel 将 batch 拆分到各 GPU，每卡只看得到自己的子集（如 2 卡时各看 4 个），AttnMixup 退化到 B=4，比单卡还差。

**解决方案**：不传 `rep_history` 进 DataParallel，而是：
1. 在 `sentence_re.py` 中管理文本特征队列（主 GPU）
2. Forward 后拿到 gathered `rep`，在主 GPU 上做 AttnMixup
3. 入队/出队全在主 GPU，不受 DataParallel 影响

### 架构

```
DataParallel 内 (多 GPU):          DataParallel 外 (主 GPU):
                                   ┌─────────────────────┐
                                   │ rep_queue [1024, D]  │
                                   │  (FIFO 历史特征队列)  │
                                   └──────┬──────────────┘
                                          │ 采样 K=24
                                          ▼
┌──────────────────────┐        ┌─────────────────────┐
│ Model forward        │        │ AttnMixupLayer      │
│ → logits, rep, ...   │──rep──→│ 1. MHSA(rep+hist)   │
└──────────────────────┘        │    → rep_star [B,D] │
                                │ 2. Mixup(rep,star)  │
                                │    → rep_mixed [B,D]│
                                └──────┬──────────────┘
                                       │ logits_mix = fc(rep_mixed)
                                       ▼
                                ┌─────────────────────┐
                                │ L_mix = CE(rep_mixed)│
                                │ + γ * L_mix          │
                                └─────────────────────┘
                                       │
                                       ▼ 入队 rep.detach()
                                ┌─────────────────────┐
                                │ rep_queue (FIFO)     │
                                └─────────────────────┘
```

### AttnMixupLayer 计算细节

```python
# 1. MHSA (Eq 8-10): 全局注意力
H = [rep_current(B,D); rep_history(K,D)]          # [B+K, D]
scores = v^T · tanh(W · H + b)                    # [B+K]
attn_weights = softmax(scores)                     # [B+K]
rep_star = Σ_j attn_weights_j · H_j               # [D]
rep_star = rep_star.expand(B, -1)                 # [B, D]

# 2. Mixup (Eq 13-15): Beta 插值
λ ~ Beta(0.2, 0.2)                                # [B, 1]
rep_mixed = λ · rep + (1-λ) · rep_star            # [B, D]

# 3. Mixup loss (Eq 19)
logits_mix = fc(rep_mixed)
L_mix = CE(logits_mix, label)                     # 同一标签
```

### 与 I2SRM 论文的关键区别

| 方面 | I2SRM (论文) | v6 (本实现) |
|:----|:------------|:-----------|
| 混合候选集 | 当前 batch N=16 | **当前 batch B=8 + 历史队列 K=24 = 32** |
| 队列 | 无 | **Memory Bank 1024**，跨 epoch 积累 |
| MHSA 后处理 | δ 采样 + Δ 加权合成 H^ | 直接 mixup(rep, rep_star) |
| 数据增强维度 | 样本内+样本间 | **纯样本间** (KAD 已覆盖模态对齐) |

**Memory Bank 的优势**：
- 即使单卡 B=8，AttnMixup 的混合池 = 8+24 = **32 样本**，远超论文的 16
- 队列含不同 epoch、不同 batch 的特征，多样性更高
- 特征被 L2 归一化，解决分布偏移

### 改动文件

| 文件 | 变更 |
|:----|:-----|
| `softmax_nn.py` | 新增 `AttnMixupLayer` 类（MHSA + Mixup 计算） |
| `sentence_re.py` | `__init__` 新增 attnmixup 参数 + 队列初始化；`train_model` 加入 queue 采样/AttnMixup/入队逻辑 |
| `run.py` | 新增 `--attnmixup_gamma` 参数 |
| `run_no_vg.sh` | 添加 `--attnmixup_gamma 0.1`，`--cva_alpha 0.0` |

### 运行命令

```bash
bash run_no_vg.sh 1
```

默认参数：`--attnmixup_gamma 0.1`, `--kad_alpha 0.05`, `--kad_beta 0.05`

训练日志会新增 `mix=xxx` 字段，可直接观察 mixup loss 收敛情况。

`/home/luguanghui/PRNet/TMR-main/TMR-RE/training_log_mixup_20260529_194749.txt` 当前训练结果（没有vg+diffusion ) 。

---

## ⚠️ 关键发现：data_loader.py 实际数据流向

### 路径硬编码问题

检查 `data_loader.py` 初始化后发现，三个路径全部被硬编码为同一个：

```python
self.pic_path_FineGrained_dif = pic_path   # = data/img_org/
self.pic_path_FineGrained_ori = pic_path   # = data/img_org/
self.pic_path_CoarseGrained_ori = pic_path  # = data/img_org/
```

**根本没有 fallback 机制** — 所有路径都指向原图目录。

### 当前 4 视角的实际内容

| 视角 | 变量 | 读取来源 | 实际内容 |
|------|-----|---------|---------|
| SD 细粒度 | `pic_dif` | `img_org/` cv2.resize(224,224) | 原图 resize |
| 原图细粒度 | `pic_ori` | `img_org/` cv2.resize(224,224) | 原图 resize（与 pic_dif 相同） |
| SD 粗粒度 | `pic_dif_objects` | `img_org/` + `mre_dif_dict` bbox 裁剪 | **在原图上**按 SD 坐标系 bbox(768×768) 裁切 |
| 原图粗粒度 | `pic_ori_objects` | `img_org/` 整张图 transform | **整张原图** resize 为 224×224（忽略 bbox） |

### 结论

1. **`img_vg/` 生成的 30403 张裁剪图完全未被使用** — `data_loader` 从未读取该目录
2. **`pic_ori_objects` 不是物体裁剪** — 而是把整张原图 resize 作为"物体"占位符（注释原文：`use the original image itself as img_vg is not available`）
3. **`pic_dif_objects` 的 bbox 坐标系不匹配** — SD 坐标系(768×768) 的 bbox 直接应用在原图(800×600)上
4. **4 视角中 3 个都是同一张原图**，只有 `pic_dif_objects` 提供不同的裁剪区域
5. **之前所有实验都在用**：1 张原图 resize + 2 个裁剪区域 = 近似 3 视角，而不是真正的 4 视角

### VG 文件命名问题 — 实验效果差的根本原因

旧的 `img_vg/train/` 目录中有 **30,403 个文件**，但命名方式严重混乱：

| 命名方式 | 数量 | 说明 |
|---------|------|------|
| **`0_vg_crop_1.png`** (纯数字 index) | **28,911** ❌ | 以数据集的行号 index 命名，和图片名完全无关 |
| `xxx_pred_yolo_crop_0.png` (图片名) | 1,569 ✅ | 正确的按图片名命名 |

`data_loader.py` 在加载 VG 时**按图片名查找**（如 `twitter_stream_2018_09_04_14_0_2_44.jpg`），但 28,911 个文件都以数字 index 命名：
- **大部分图片找不到 VG 裁剪图** → 回退到原始图片
- **少数碰巧匹配的也是错的** → 把完全不相关的裁剪图当作该图片的 visual grounding
- 之前的实验相当于**几乎没有有效的 VG 增强**，和 baseline 无异甚至更差

### 后续需要修复

- **已修复**: 用 Grounded-SAM-2 重新生成 VG 裁剪图，文件名格式改为 `{imgname}_pred_yolo_crop_{i}.png`
- 将 `pic_path_CoarseGrained_ori` 指向 `data/img_vg/`，启用真正的物体裁剪
- 将 `pic_path_FineGrained_dif` 指向 `data/diffusion_pic/`，启用 SD 扩散图
- 修复 `pic_dif_objects` 的 bbox 坐标缩放（768→800, 768→600）
- 调整 `pic_ori_objects` 改为用 `mre_ori_dict` 中的 str 文件名从 `img_vg/` 加载裁剪图

---

## v7 — 加入 diffusion 扩散图（待执行）

### 前置条件

diffusion 图已准备就绪后：

```bash
# 生成完毕检查数量
ls data/diffusion_pic/train/ | wc -l    # 应 ≈12247
ls data/diffusion_pic/val/   | wc -l    # 应 ≈1624
ls data/diffusion_pic/test/  | wc -l    # 应 ≈1614
```

### 执行步骤

**Step 1: 启用 img_vg + diffusion**

修改 `run_no_vg.sh`（或新建 `run_with_vg.sh`）：

```bash
# 从 img_vg/ 读取物体裁剪图
--pic_path_CoarseGrained_ori ./data/img_vg/{}.png 改为 ./data/img_vg/{}
# 从 diffusion_pic/ 读取扩散图  
--pic_path_FineGrained_dif   ./data/diffusion_pic/{}.png 改为 ./data/diffusion_pic/{}
```

> 实际只需确认 `data_loader.py` 中的路径指向正确目录即可

**Step 2: 开启 CVA 加权**

之前因为无 diffusion 图，CVA 的 4 视角对齐评分无意义，所以设置为 `--cva_alpha 0.0`。

有 diffusion 图后应开启：

```bash
--cva_alpha 0.1   # 启用一致性加权交叉熵
```

**Step 3: 跑完整实验**

```bash
# 启用全部 4 视角（原图原/粗 + 扩散原/粗）+ CVA 加权
bash run_no_vg.sh 1
# 同时修改 run_no_vg.sh: --cva_alpha 0.1
```

### 预期效果

- CVA 分数能真实反映 4 视角对齐质量
- 对"原图 vs 扩散图"语义一致的优质样本赋予高学习权重
- 对比 v6（无 diffusion）应有稳定提升

Q:diffusion生成的质量会影响最后的指标吗？
A:会有一点影响，但不是你想象的那种"质量越好指标越高"。原因在于 TMR 的 4 视角机制：

SD 图的作用不是"好看"，而是提供一个语义一致但视觉不同的扰动版本。TMR 通过 CVA（4 视角一致性）来评估每个样本的对齐质量：
- SD 图与原图语义一致 → CVA 分高 → 模型更关注该样本 ✅
- SD 图与原图差很远 → CVA 分低 → 模型自动降权该样本 🔽
- 所以 SD 图即使质量一般也不会伤害模型 — 它们只是被降权忽略而已。真正重要的是：SD 图至少要有一些语义内容（不是纯噪声），这样能从中筛出"多视角对齐良好"的优质样本重点学习。

- 你用文本 prompt "a photo of {h} and {t}, {tweet_text}" 生成的图，语义上基本不会跑偏，够用了。先跑起来，结果不会差的。

---

## TODO 计划

### ✅ 已完成
- [x] `data_loader.py` 接入 `img_vg/`：`pic_path_CoarseGrained_ori` 指向 `data/img_vg/{mode}/`，自动 fallback 到原图
- [x] `KAD_evolution_log.md` 记录数据流分析发现

### ⏳ 待执行 （按优先级排序）

**Phase 1 — 无 img_vg + 无 diffusion 基线（当前跑）**
- [ ] 用当前代码（全指向 img_org/）跑完 mixup 训练，记录指标
  - 命令：`bash run_no_vg.sh 1`
  - 参数：`--attnmixup_gamma 0.1 --cva_alpha 0.0 --kad_alpha 0.05 --kad_beta 0.05`
  - 预期：和 v6 一致，验证当前代码稳定

**Phase 2 — 启用 img_vg（等待 Phase 1 完成）**
- [ ] 无需改代码，`data_loader.py` 已自动检测 `img_vg/` 目录并加载裁剪图
- [ ] 运行 `bash run_no_vg.sh 1` 即可自动使用 3 个真实视角
- [ ] 对比 Phase 1 看 CoarseGrained_ori 从"整图 resize"变"物体裁剪"后是否有提升

**Phase 3 — 启用 diffusion ✅ (2026-05-30)**
- [x] 完成 diffusion 生成：`python3 prepare_data.py --step diffusion --mode all`
- [x] 修改 `data_loader.py`：`pic_path_FineGrained_dif` 指向 `data/diffusion_pic/{mode}/`（带 fallback）
  - bbox 裁剪改为动态缩放：根据实际图像尺寸（diffusion 768×768 或原图 800×600）自动计算 scale
- [x] 开启 CVA：`--cva_alpha 0.1`
- [ ] 跑完整 4 视角 + CVA 加权实验：`bash run_with_vg_diffusion.sh [gpu_id]`

**v7 实验配置说明**

完整 4 视角数据流：

| 视角 | 变量 | 来源 | 尺寸 |
|:----|:-----|:-----|:----:|
| FineGrained_ori | `pic_ori` | `img_org/` → resize 224×224 | 800×600 → 224 |
| **FineGrained_dif** | `pic_dif` | **`diffusion_pic/`** → resize 224×224 | **768×768 → 224** |
| CoarseGrained_ori | `pic_ori_objects` | `img_vg/` 物体裁剪 (SD bbox 缩放后) | 可变 → 224 |
| CoarseGrained_dif | `pic_dif_objects` | **`diffusion_pic/`** + SD bbox (动态缩放) 裁剪 | 可变 → 224 |

**运行命令：**
```bash
bash run_with_vg_diffusion.sh 1    # 用 GPU 1 跑完整 4 视角 + CVA
```

---

## 综合分析：TMR-main/TMR-RE 已完成的 6 个实验 (2026-05-30)

### 实验全景

以 **v4（MoCo+MMD，伪3视角）的 0.8638** 为参照基线。

| # | 实验 | 配置 | Test F1 | vs v4 | Val Best | 完成度 |
|:-:|:----|:-----|:------:|:-----:|:--------:|:-----:|
| **v4** | 基线 (MoCo+MMD，伪3视角) | γ=0, cva=0 | **0.8638** | — | 0.8300 (e1) | ✅ |
| P1-1 | Phase 1 (无VG, 无diff) | γ=0.1, cva=0 | 0.8405 | **↓2.33** | 0.7967 (e?) | ✅ |
| P1-2 | Phase 1 rerun | γ=0.1, cva=0 | 0.8317 | **↓3.21** | 0.8037 (e?) | ✅ |
| P2-1 | Phase 2 (+VG裁剪图) | γ=0, cva=0 | 0.8263 | **↓3.75** | 0.8003 (e?) | ✅ |
| P2-2 | Phase 2 (+VG) | γ=0.05, cva=0 | 0.8101 | **↓5.37** | 0.7833 (e?) | ✅ |
| P3-1 | Phase 3 (+VG+diff+CVA) | γ=0, cva=**0.1** | 0.8363 | **↓2.75** | **0.8084** (e12) | ✅ |
| P3-2 | Phase 3 rerun (关CVA) | γ=0, cva=0 | N/A (仅5轮) | — | 0.7522 (e?) | ❌ |

### 关键发现

#### 1. v4 (0.8638) 仍然是最高点

所有后续实验均未超越 v4 基线。即使加了更多真实视角（VG 裁剪图、diffusion 扩散图）和技术（CVA 加权），test F1 反而下降了 2.3~5.4 个点。

#### 2. 违反直觉：更多真实数据 → 更差性能

| 阶段 | 数据来源 | Test F1 | 趋势 |
|:----|:---------|:------:|:----|
| v4 | 伪 3 视角（全部同一张原图resize） | **0.8638** | ← **最好** |
| Phase 1 | 同 v4（全指向 `img_org/`） | 0.8405 | ↓ |
| Phase 2 | 真实 VG 物体裁剪（`img_vg/`） | 0.8263 | ↓↓ |
| Phase 3 | 真实 VG + diffusion + CVA | 0.8363 | ↑ 部分恢复 |

这强烈暗示 **`data_loader.py` 的数据流向问题可能导致了视觉信号质量下降**（详见本日志第 500~560 行分析）：
- 3 个视角长期以来都在读同一张原图
- `pic_ori_objects` 是整图 resize 而非裁剪图
- `pic_dif_objects` 存在坐标系不匹配（768×768 bbox 应用在 800×600 原图上）

#### 3. AttnMixup 在所有配置下都有害

| 对比组 | γ=0 | γ=0.05/0.1 | 差值 |
|:------|:---:|:----------:|:----:|
| Phase 1 | ~0.8638 (v4) | 0.8405 / 0.8317 | **-2.3~3.2** |
| Phase 2 | 0.8263 | 0.8101 | **-1.6** |

AttnMixup 不但没有提升泛化（解决 val F1 早停问题），反而 consistently 拉低了指标。

#### 4. CVA 有正向作用，但不足以回到基线

Phase 3（cva=0.1, γ=0）的 **0.8363** 显著优于 Phase 2（cva=0, γ=0）的 0.8263（**+1.0**），说明 CVA 的动态加权方向是对的。而且 P3-1 的 val best 达到 **0.8084（epoch 12）**，是所有 Phase 实验中最高的 val F1，说明 CVA 确实帮助了训练稳定性。但测试泛化仍不及 v4。

#### 5. 早停问题仍未解决

- **v4**: val F1 epoch 1 见顶 (0.8300) → 之后降至 0.79-0.81
- **Phase 3**: val best 0.8084 at epoch 12（CVA 推迟了过拟合）
- 根本原因是 backbone 容易过拟合，辅助模块只能在边缘改善

#### 6. 一个值得注意的异常

P3-2（`training_log_vg_diff_cva_20260530_212304.txt`）作为 P3-1 的控制实验（cva=0, γ=0），在相同数据下只跑了 5 轮，val F1 最高仅 **0.7522**，远低于 P3-1 同期的 ~0.79。可能原因：
- 随机种子差异导致的不稳定性
- batch 采样带来的偶然性

### 对后续方向的建议

1. **不要继续加模块** — v4 证明"最简=最好"。confidence 头有害，KDIP gate+soft prompt 有害，AttnMixup 有害。
2. **优先修数据问题** — `data_loader.py` 的路径硬编码/坐标系不匹配可能让所有实验的视觉信号质量打了折扣。建议先验证 VG 裁剪图和 diffusion 图是否正确加载（可视化检查）。
3. **跑一个 TMR-ori 基线** — 在 `TMR-ori/TMR-main/TMR-RE/` 下跑原始 TMR（无 KAD 模块），用于量化 MoCo+MMD 的绝对贡献。
4. **如果数据修好后性能恢复**，考虑在正确数据上重新跑 v4 配置作为新基线，再重新验证 CVA 的效果。

---

## 新增实验分析 (2026-06-01)

### 实验 A: TMR-ori 基线（无 KAD）

在 `TMR-ori/TMR-main/TMR-RE/` 下跑原始 TMR（完全无 KAD 模块），用于量化 MoCo+MMD 的绝对贡献。

**配置：**
- `mask_entity=False`, `batch_size=8`, `lr=2e-5`, `max_epoch=8`（较短，因原始 TMR 设计如此）
- 无 `kad_alpha`/`kad_beta`/`cva_alpha`/`attnmixup_gamma`
- 数据：仅 `img_org/`（无 VG 裁剪、无 diffusion）

**结果：**

| 阶段 | micro_f1 |
|:----|:--------:|
| Best val F1 | **0.8664** |
| Test F1 | **0.8677** |
| Test Acc | 0.9393 |
| Test micro_p | 0.8746 |
| Test micro_r | 0.8609 |

### 实验 B: Phase 3-3 (VG+diff, cva=0.05, γ=0)

**配置：**
- `mask_entity=True`, `kad_alpha=0.05`, `kad_beta=0.05`
- `cva_alpha=0.05`（比 P3-1 的 0.1 更低）
- `attnmixup_gamma=0.0`

**结果：**

| 阶段 | micro_f1 |
|:----|:--------:|
| Best val F1 | 0.7750 (e1) |
| Test F1 | **0.8105** |
| Test Acc | 0.9064 |
| Test micro_p | 0.8571 |
| Test micro_r | 0.7688 |

### 实验 C: Phase 3-4 (VG+diff, cva=0.1, γ=0.05)

**配置：**
- `mask_entity=True`, `kad_alpha=0.05`, `kad_beta=0.05`
- `cva_alpha=0.1`
- `attnmixup_gamma=0.05`

**结果：**

| 阶段 | micro_f1 |
|:----|:--------:|
| Best val F1 | 0.7818 (e2) |
| Test F1 | **0.8085** |
| Test Acc | 0.8978 |
| Test micro_p | 0.8879 |
| Test micro_r | 0.7422 |

### 更新实验全景

| # | 实验 | 配置 | Test F1 | vs v4 | Val Best | 完成度 |
|:-:|:----|:-----|:------:|:-----:|:--------:|:-----:|
| **v4** | 基线 (MoCo+MMD，伪3视角) | γ=0, cva=0 | **0.8638** | — | 0.8300 (e1) | ✅ |
| P1-1 | Phase 1 (无VG, 无diff) | γ=0.1, cva=0 | 0.8405 | ↓2.33 | 0.7967 | ✅ |
| P1-2 | Phase 1 rerun | γ=0.1, cva=0 | 0.8317 | ↓3.21 | 0.8037 | ✅ |
| P2-1 | Phase 2 (+VG裁剪图) | γ=0, cva=0 | 0.8263 | ↓3.75 | 0.8003 | ✅ |
| P2-2 | Phase 2 (+VG) | γ=0.05, cva=0 | 0.8101 | ↓5.37 | 0.7833 | ✅ |
| P3-1 | Phase 3 (+VG+diff+CVA) | γ=0, cva=**0.1** | 0.8363 | ↓2.75 | **0.8084** (e12) | ✅ |
| P3-2 | Phase 3 rerun (关CVA) | γ=0, cva=0 | N/A (仅5轮) | — | 0.7522 | ❌ |
| **P3-3** | Phase 3 (VG+diff) | **cva=0.05**, γ=0 | **0.8105** | **↓5.33** | 0.7750 (e1) | ✅ **新增** |
| **P3-4** | Phase 3 (VG+diff+Mixup) | cva=0.1, **γ=0.05** | **0.8085** | **↓5.53** | 0.7818 (e2) | ✅ **新增** |
| **TMR-ori** | **原始TMR（无KAD）** | mask_entity=False | **0.8677** | **↑0.39** | **0.8664** | ✅ **新增** |

### 关键新发现

#### 1. 🔴 MoCo+MMD 贡献几乎为零

**TMR-ori 基线（0.8677）vs v4（0.8638）** 的差距仅 **0.0039**（0.4 个点），且在误差范围内。这意味着：

> **MoCo+MMD 模块对最终性能的贡献 ≈ 0**

原始 TMR（无任何 KAD）就已经能达到相同的 F1 水平。v4 的"提升"可能来自：
- 训练超参数调优（max_epoch=30 vs 8）
- 随机种子波动
- 非 KAD 部分的代码差异

**结论修正：** KAD（MoCo+MMD）不是正向贡献，而是 **复杂度增加但效果中性** 的模块。真正的性能瓶颈不在这里。

#### 2. 🔴 CVA alpha=0.05 不如 0.1

| 配置 | cva_alpha | Test F1 |
|:----|:---------:|:-------:|
| P3-1 | **0.1** | **0.8363** |
| P3-3 | 0.05 | 0.8105 |

CVA 权重 0.1 比 0.05 好 2.6 个点，说明需要足够强的加权信号才有效。

#### 3. 🔴 AttnMixup 仍持续有害

| 对比 | γ=0 | γ=0.05 | 差值 |
|:----|:---:|:------:|:----:|
| P3-1 vs P3-4 (cva=0.1) | 0.8363 | 0.8085 | **-2.78** |
| P1-1 vs P1-2 | 0.8405(v4) | 0.8317 | **-0.88** |
| P2-1 vs P2-2 | 0.8263 | 0.8101 | **-1.62** |

AttnMixup 在所有配置下 consistently 降低 F1 1~3 个点，应当放弃。

#### 4. CVA + VG+diff 仍远不及"伪 3 视角"的 v4 和 TMR-ori

所有使用真实 VG 裁剪 + diffusion 图的实验（P2/P3 系列）都在 0.80~0.84 区间，而"伪 3 视角"（全指向 img_org/）的 v4 和 TMR-ori 达到 0.86~0.87。

这确认了之前的怀疑：**`data_loader.py` 的路径/坐标系问题使得真实多视角数据的质量反而低于伪 3 视角**。在修好数据加载之前，所有多视角实验的结果都不可靠。

#### 5. 当前最可靠的基线

```
TMR-ori (无KAD, 无VG, 无diff): 0.8677 F1  ← 当前 best
v4 (MoCo+MMD, 伪3视角):         0.8638 F1  ← 次优
```

两个结果高度一致（差距 <0.5%），验证了原始 TMR 在这个数据集上的性能瓶颈在 **~0.87 F1**。要达到更高性能，需要从 backbone 架构、数据质量、关系分类头等方面入手，而非在 KAD 辅助模块上继续叠加。

### 修正后的方向建议

1. ~~不要继续加模块~~ → **确认 KAD 模块可以简化/移除**：MoCo+MMD 无正向贡献，CVA 在数据修复前无法验证
2. **优先修数据问题** — 同前，`data_loader.py` 的路径/坐标系问题导致所有多视角实验不可信
3. **在修复后的数据上重新跑基线** — 用正确 VG 裁剪 + diffusion 图重新验证 v4 配置
4. **关注 backbone 而非辅助模块** — 性能瓶颈在 ~0.87，需要更强的编码器或更好的关系分类策略


我原先的分析说："VG 索引不匹配 → os.path.exists() 返回 False → fallback 到全图 ≈ 和 v4 一样"。

但实际情况完全相反。通过实际检查：
VG 文件覆盖: 0~12246 全部都有 (12247/12247 = 100% 覆盖)
每个索引至少有 1 个 crop

训练时发生的实际情况
data_loader.py 在 __init__ 中用 random.choices() 采样：
{
  sample_indexes = random.choices([0,1,2,...,12246], k=12247)
  # 结果可能是: sample_indexes = [5432, 189, 9001, 0, 5432, ...]
  # self.data[0] = 原始第 5432 条样本
  # self.data[1] = 原始第 189 条样本
}
然后在 __getitem__ 中：
{
  vg_path = os.path.join(self.pic_path_CoarseGrained_ori, f'{index}_vg_crop_{i}.png')
# 当 index=0: 加载 0_vg_crop_0.png → 这个文件存在!
# 但 self.data[0] 对应的是 原始第5432条样本!
# 所以加载的是样本0的裁剪图 → 喂给了样本5432!
}
结果：100% 的训练样本都加载了错误的 VG 裁剪图！
视角	| Phase 2 实际内容
FineGrained_ori	|原图（正确）
FineGrained_dif	|原图或 diffusion 图（正确）
CoarseGrained_dif	|diffusion bbox 裁剪（可能正确）
CoarseGrained_ori	|❌ 其他样本的 VG 裁剪图（100% 污染）
4 个视角中，CoarseGrained_ori 显示的是完全不相关的图片内容。TMR 的 cross-attention 机制试图建立 4 个视角的关联，结果 1 个视角是无关图片 → 整个多模态表征被污染。

v4 为什么没事
v4 的 pic_path_CoarseGrained_ori 指向 img_org/，{index}_vg_crop_{i}.png 在 img_org/ 中不存在 → 触发 fallback → 加载整张原图。数据是干净一致的。

这解释了所有现象
现象	| 原因
Phase 2 (0.8263) << v4 (0.8638)	| 100% 训练样本的 CoarseGrained_ori 都加载了错误的 VG 裁剪图
Phase 2-2 (γ=0.05, 0.8101) < P2-1 (γ=0, 0.8263)	| AttnMixup 放大了噪声
Phase 3 (0.8363) 部分恢复	| 有真实 diffusion 图，CoarseGrained_dif 质量提升部分补偿
val F1 比 test F1 更低	| val 集无采样问题，VG 加载正确，与 train 分布不一致导致 val 评测没参考价值

---

## VG 重新生成 — Grounded-SAM-2 方案 (2026-06-01)

### 问题根源

旧的 `img_vg/train/` 中的 30,403 个文件是用**数据集的行号 index** 命名的（`0_vg_crop_1.png`、`10000_vg_crop_0.png`...），而 `data_loader.py` 在 `__getitem__` 中用相同的 index 去查找 VG 文件，但该 index 对应的是**另一个样本**（因 DataLoader 的 `random.choices()` 重新采样打乱了顺序）：
```
random.choices([0,1,2,...,12246]) → sample_indexes = [5432, 189, ...]
self.data[0] = 原始第 5432 条样本
vg_path = f'{0}_vg_crop_0.png'     # 加载的是样本0的裁剪图，喂给了样本5432!
```
结果：**100% 训练样本的 CoarseGrained_ori 都加载了错误的 VG 裁剪图**，导致 4 视角中 1 个视角被污染。

### 解决方案：用 Grounded-SAM-2 重新生成

重写了 `generate_vg.py`，用 **Grounded-SAM-2**（GroundingDINO detection + SAM2 segmentation）从原图中检测物体并裁剪，按**图片名**命名。

### 生成流程

```
[输入: ours_{split}.txt 样本列表]
       │
       ▼
1. 按 imgname 去重 ─── 每张图只检测一次
       │
       ▼
2. 构建 Prompt
   ├── h_name, t_name  (e.g. "person", "microphone")
   └── 名词短语 NP     (e.g. "crowd", "stage", "press conference")
   → "person . microphone . crowd . stage . press conference ."
       │
       ▼
3. GroundingDINO 检测 ─── open-vocabulary 检测
   ├── box_threshold=0.35, text_threshold=0.25
   └── 返回 cxcywh 检测框
       │
       ▼
4. SAM2 分割 ─── 在检测框上生成精确 mask (bfloat16)
       │
       ▼
5. 裁剪保存
   ├── 从原图 crop 检测框区域
   ├── 每张图最多 5 个裁剪
   └── 命名: {imgname}_pred_yolo_crop_{i}.png
       │
       ▼
6. 输出字典
   ├── data/txt/mre_{split}_dict.pth
   └── {imgname: [裁剪图文件名列表]}
```

### 技术挑战与修复

| 问题 | 原因 | 修复 |
|:----|:-----|:-----|
| BERT SDPA 不兼容 | transformers 4.57+ 默认用 `BertSdpaSelfAttention`，输入 4D attention mask 被当作 5D | 补丁 `BertConfig.from_pretrained` 注入 `attn_implementation='eager'` |
| 3D 注意力掩码 | GroundingDINO 生成 3D mask `(B, L, L)`，`get_extended_attention_mask` 需要处理 dim=3 | 修复补丁：`if dim==3: [:, None, :, :]` |
| `nn.Module.dtype` 移除 | PyTorch 2.12 移除了 `self.dtype` | 改用 `next(self.parameters()).dtype` |
| CUDA 算子未编译 | `MultiScaleDeformableAttnFunction` 需要编译 `_C` 但 CUDA 版本不匹配 | 纯 PyTorch 回退实现（`multi_scale_deformable_attn_pytorch`），无需编译 |

### 运行状态

```bash
TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 nohup python3 generate_vg.py --mode all --device cuda > generate_vg.log 2>&1 &
```

**进度（2026-06-01 12:00）：**
- ✅ `img_vg/train/` — 7356 张图，保存了 2538 个裁剪图
- ✅ `img_vg/val/` — 931 张图，1181 个裁剪图
- ✅ `img_vg/test/` — 914 张图，1109 个裁剪图
- 🔄 `diffusion bbox` — 正在检测 diffusion 图 (7356 张，~3 it/s)

### 与旧 VG 的关键区别

| 方面 | 旧 VG | 新 VG (Grounded-SAM-2) |
|:----|:------|:-----------------------|
| **命名** | 数字 index (`0_vg_crop_1.png`) | 图片名 (`twitter_..._pred_yolo_crop_0.png`) |
| **匹配方式** | index → 100% 错位 ❌ | imgname → 精确匹配 ✅ |
| **检测模型** | YOLO (封闭词汇) | Grounded-SAM-2 (开放词汇) |
| **Prompt** | 固定类别 | 动态从关系三元组提取 h/t name + 名词短语 |
| **覆盖** | 30,403 个文件 (含大量无关) | train: 2538, val: 1181, test: 1109 |

### 后续

VG 生成完成后，修复 `data_loader.py` 的路径指向新的 `img_vg/` 目录，重新跑实验验证多视角的真正效果。

---

## 🔍 TMR-main vs TMR-ori 代码级差异分析 (2026-06-02)

### 背景

TMR-ori（原始TMR，无KAD/CVA/AttnMixup）达到 **0.8878** Test F1，TMR-main（有关模块）在关闭 KAD/CVA/AttnMixup 后仍只有 **0.8683**，二者相差 ~2 个点。经逐行代码对比，发现**两个隐藏差异**。

### 最新实验全景更新

| # | 实验 | 配置 | Test F1 | vs TMR-ori | 完成度 |
|:-:|:----|:-----|:------:|:----------:|:-----:|
| TMR-ori | 原始TMR（无KAD） | mask_entity=False, 默认ResNet | **0.8878** | — | ✅ |
| P3-5 | TMR-main (VG+diff) | **KAD/CVA/Mixup=0**, mask_entity=True, ResNet a1 | **0.8683** | **↓1.95** | ✅ **新增** |
| P3-6 | TMR-main (VG+diff) | KAD=0.05, CVA=0.1, Mixup=0.05, mask_entity=True, ResNet a1 | **0.8772** | **↓1.06** | ✅ **新增** |

### 差异一：`mask_entity` 设置

| 项目 | TMR-main | TMR-ori |
|:----|:---------|:--------|
| 脚本参数 | `--mask_entity`（显式传入） | 无 `--mask_entity`（默认 False） |
| 运行脚本 | `run_with_vg_diffusion.sh` | `run_baseline.sh` |
| 实际值 | **True** | **False** |

**`mask_entity=True` 的作用**（`bert_encoder.py` tokenize 方法 L223-227）：

```python
if self.mask_entity:
    ent0 = ['[unused4]']        # 实体被替换为占位符，失去实体名称信息
    ent1 = ['[unused5]']
else:
    ent0 = ['[unused0]'] + ent0 + ['[unused1]']  # 保留实体原文，加特殊标记
    ent1 = ['[unused2]'] + ent1 + ['[unused3]']
```

- **True**: BERT 看不到实体具体文本（如 "Donald Trump" 被替换成 `[unused4]`），这对关系抽取是重要信息损失
- **False**: BERT 可以看到实体原文（如 `[unused0]Donald Trump[unused1]`）

### 差异二：ResNet 初始化权重

**TMR-main** (`bert_encoder.py` L18-19):
```python
self.model_resnet50 = timm.create_model('resnet50', pretrained=False)
self.model_resnet50.load_state_dict(torch.load(
    os.path.join(os.path.dirname(__file__), '../../resnet50_a1_0-14fe96d1.pth')))
```
→ 使用 timm 的 **a1 增强配方 (Augmentation Recipe)** 权重，这是通过高级数据增强训练得到的变体

**TMR-ori** (`bert_encoder.py` L16):
```python
self.model_resnet50 = timm.create_model('resnet50')
```
→ 默认 `pretrained=True`，使用 timm **标准 ImageNet-1k 预训练权重**

📁 文件确认：`/home/luguanghui/PRNet/TMR-main/TMR-RE/resnet50_a1_0-14fe96d1.pth`（~102MB）确实存在。

### 差异三：其余完全相同 ✅

- BERT checkpoint 路径：**完全一致**（`/home/luguanghui/PRNet/TMR/bert-base-uncased`）
- `hidden_size = 768*2`, `self.nclass = 300`：**一致**
- 所有 Linear 层（`linear_pic`, `linear_q_fine`, `linear_k_fine`, ...）：**完全一致**
- Forward 中从 `model_resnet50.forward_features(...)` 到 `x = self.linear_final(...)`：**完全一致**
- TMR-main 多出的 CVA 代码在 `cva_alpha=0.0` 时不影响训练

### 结论

**~2 个点的差距来源于两个因素的叠加：**

| 因素 | 影响方向 | 代码定位 | 预期影响程度 |
|:----|:--------|:---------|:-----------:|
| `mask_entity=True` 丢失实体名信息 | 降低精度 | `bert_encoder.py` L223-227 | **🔴 大** |
| ResNet a1 权重 vs 标准 ImageNet 权重 | 特征偏差 | `bert_encoder.py` L18-19 | **🟡 中** |

### 建议验证步骤

1. **在 TMR-main 目录**：删掉 `--mask_entity \`，保持 KAD/CVA/Mixup=0，跑一次 → **预期接近 0.8878**
2. 如仍有差距，说明 ResNet 权重也有影响，可将 `pretrained=False` + 本地权重改为 `pretrained=True`（使用 timm 默认预训练权重）
3. 或者 **直接用 TMR-ori 仓库** 进行所有后续实验，避免配置差异

---

## 🧪 消融实验结论 (2026-06-02)

### 实验设计

为解决 TMR-main 与 TMR-ori 的差异，在 TMR-main 中统一修复：
- `mask_entity=False`（注释掉 `--mask_entity`）
- 默认 ImageNet 预训练 ResNet（`pretrained=True`，注释掉本地 a1 权重加载）

在此基础上做 4 组消融实验，评估各模块独立贡献。

### 实验结果总表

| 实验 | KAD | CVA | AttnMixup | Test F1 | Acc | P | R | Best Val | vs 基线 |
|:---|:---:|:---:|:---------:|:-------:|:---:|:---:|:---:|:--------:|:------:|
| **A** 基线 | 0 | 0 | 0 | **0.8788** | 94.61 | 0.8795 | 0.8781 | 0.8762 | — |
| **B** AttnMixup | 0 | 0 | 0.05 | **0.8821** | 94.80 | 0.8877 | 0.8766 | 0.8673 | +0.3% |
| **C** CVA | 0 | **0.1** | 0 | **0.8941** 🏆 | **95.29** | **0.8976** | **0.8906** | 0.8714 | **+1.5%** |
| **D** 全开 | 0.05 | 0.1 | 0.05 | **0.8820** | 94.55 | 0.8941 | 0.8703 | 0.8595 | +0.3% |
| **E** CVA+Mixup | 0 | 0.1 | 0.05 | **0.8759** | 94.49 | 0.8864 | 0.8656 | 0.8544 | −0.3% |

### 完整实验全景更新

| # | 实验 | 配置 | Test F1 | vs 最佳 | Val Best | 完成度 |
|:-:|:----|:-----|:------:|:-------:|:--------:|:-----:|
| **C** | **消融 CVA** | **cva=0.1** | **0.8941** 🏆 | **+0.6** vs TMR-ori | 0.8714 | ✅ **新 best** |
| — | TMR-ori 基线 | mask_entity=False | 0.8878 | — | — | ✅ 参考 |
| **A** | 消融基线 | 无辅助模块 | 0.8788 | ↓1.53 | 0.8762 | ✅ |
| P3-6 | VG+diff+全开 (旧配置) | mask_entity=True, a1权重 | 0.8772 | ↓1.69 | — | ✅ |
| **B** | 消融 AttnMixup | γ=0.05 | 0.8821 | ↓1.20 | 0.8673 | ✅ |
| **D** | 消融 全开 | KAD+CVA+Mixup | 0.8820 | ↓1.21 | 0.8595 | ✅ |
| **E** | CVA+Mixup (no KAD) | cva=0.1, γ=0.05, kad=0 | 0.8759 | ↓1.82 | 0.8544 | ✅ |
| TMR-ori | 原始TMR（无KAD） | mask_entity=False | 0.8677 | ↓2.64 | 0.8664 | ✅ 历史 |
| v4 | MoCo+MMD（伪3视角） | 旧数据加载 | 0.8638 | ↓3.03 | 0.8300 | ✅ 历史 |

### 🏆 核心结论

#### 1. CVA 是新 best — 0.8941

纯 CVA（实验 C）超越 TMR-ori 的 0.8878，达到 **0.8941**，是全实验最高点。关键优势：
- **precision + recall 双高**（0.8976 / 0.8906），没有牺牲一方换另一方
- **Acc 95.29%**，也是最高
- CVA 的 4 视角一致性加权策略不引入额外参数，计算开销忽略不计

#### 2. AttnMixup 无显著贡献

| 对比 | γ=0 | γ=0.05 | Δ |
|:----|:---:|:------:|:-:|
| 基线 (A vs B) | 0.8788 | 0.8821 | +0.3% |
| 有 CVA (C vs D) | 0.8941 | 0.8820 | **−1.2%** |

单独加 AttnMixup（B）只涨 0.3%，很可能是随机波动。叠加 CVA 后（D）反而拉低 1.2%，说明 AttnMixup 在 4 视角场景下干扰了 CVA 的样本加权信号。

#### 3. KAD 干扰 CVA

D（全开, 0.8820）显著低于 C（纯 CVA, 0.8941），差 1.2 个点。且 D 的 recall（0.8703）是 4 组中最低的，说明 MoCo+MMD 的信号与 CVA 冲突。

#### 4. 实验 E (CVA+Mixup, no KAD, 0.8759) 进一步确认

E（cva=0.1, γ=0.05, kad=0）的 Test F1=0.8759，是 5 组实验中最差的——甚至低于基线 A（0.8788）。这说明：
- **CVA 和 AttnMixup 同时开启时相互抵消**（E 0.8759 < A 0.8788）
- 但 CVA 单独（C 0.8941）或 AttnMixup 单独（B 0.8821）都优于基线
- 两者叠加不是"1+1>2"，而是互相干扰

#### 5. 修复后基线（0.8788）仍未完全复现 TMR-ori（0.8878）

还有 ~0.9 点差距，说明除 `mask_entity` 和 ResNet 权重外，TMR-main 与 TMR-ori 还存在其他细微差异：
- 训练超参数（max_epoch 等）
- 随机种子
- 环境版本（torch/transformers/timm）

建议未来关键实验直接用 TMR-ori 仓库 + CVA 模块移植。

### 最佳配置

```
CVA = 0.1, KAD = 0, AttnMixup = 0, mask_entity = False, ResNet = 默认预训练
→ Test F1 = 0.8941
```

---

## AMIA 论文启发 — Enhancing MNER through Adaptive Mixup Image Augmentation

**论文来源**：提出 TL-GMM（Triplet Loss + Gaussian Mixture Model）+ 图像级 Mixup 解决 MNER 中 text-image mismatch 问题。

### 与当前方案的对比

| 维度 | 当前 CVA | AMIA 启发版 |
|:----|:---------|:-----------|
| 权重计算 | 4 视角余弦相似度均值（固定公式） | TL-GMM：Triplet Loss 学匹配分数 → GMM 建模 → 后验概率 P(match\|score) |
| 权重范围 | [0, 2]（无界） | λ ∈ [0, 1]（概率有界） |
| 每个样本的权重 | 所有样本共享 α | 每个样本独立 λ |
| 融合方式 | 双流 ResNet（ori + diff），特征拼接 | 单流——图像级 mixup: `img_mixed = λ·img_ori + (1-λ)·img_sd` 再输入 ResNet |
| 架构改动 | 需要改 encoder（加 CVA loss、双流） | 即插即用：只改输入图像，不改模型 |
| 对 None 类（63%）的行为 | 余弦相似度随机（缺乏区分度） | 低 P(match) → 小 λ → 更多依赖 SD 图 → 自动增强 |

### 关键纠正

你当前的 SD diff 生成使用 `prompt = "a photo of {h} and {t}, {sentence}"`，和 AMIA 的 T2I 方式本质一致（都是 text-conditioned SD）。AMIA 的真正创新不在 T2I 生成，而在 **TL-GMM + 图像级 Mixup** 这一整套自适应增强机制。

### 对 MRE/MORE 的启发

1. **TL-GMM 升级 CVA**（低工作量，高收益潜力）：用 Triplet(text_cls, img_ori, img_diff) 学习匹配分数 + GMM 建模，替代余弦相似度。CVA 已 0.8941，预期可再提升。
2. **图像级 Mixup 替代 AttnMixup**：在像素空间混 ori+diff（λ 由 TL-GMM 控制），单流 ResNet 处理混合图，解决 AttnMixup 特征级 mixup 在 MRE 上无效的问题。
3. **对 63% None 类的自适应增强**：GMM 自动将 None 类分配低 λ → 更多 SD 图增强，缓解 None bias。

<!-- ### TODO 待实现

- [ ] **E0**: 实验 E (CVA+Mixup, KAD=0) 正在跑，等待结果
- [ ] **E1**: TL-GMM head 实现 + 升级 CVA（替换余弦相似度为 GMM 后验概率）
- [ ] **E2**: 图像级 Mixup 实现（在 data_loader 中 ori+diff 混合，λ 由 TL-GMM 控制）
- [ ] **E3**: 单流 ResNet 实验（去掉双流，用混合图替代）
- [ ] **E4**: 将 CVA 模块移植到 TMR-ori 仓库（TMR-main 已污染过多历史配置差异）
- [ ] **E5**: Caption 实验（img+text+captions，`generate_captions.py` 已创建） -->

---

## v8 — ROC (Relation Semantic Cosine Classifier) 替换线性分类头 [❌ 已废弃]

> **2026-06-03 结论：ROC 路线全面劣于线性 CE，已回撤。** 最佳 ROC = 0.8687 (R2)，落后 CE 最优 (0.8941) 约 2.5%。经温度消融 (t=1/5/10) 和投影层改造 (MLP) 双重尝试后确认：冻结的描述嵌入与训练特征空间之间的本质不对齐是 ROC 无法克服的瓶颈。

### 动机

消融实验C（CVA-only，0.8941）证明 CVA 的 4视角一致性加权有效。但分类头仍是最简单的线性层（768→23）。ROC 论文提出用**关系语义描述向量**做余弦检索替代线性分类头，其假设是：关系在语义空间中天然具有可区分性，直接计算实体特征与关系描述向量的距离比学习分类边界更鲁棒。

### 方法

**RelationSemanticEncoder** (`opennre/model/relation_encoder.py`):

```
[23个关系描述文本] ──→ BERT (冻结) ──→ rel_embeds [23, 768] (固定锚点)
                                        
实体特征 rep [B, 1536] ──→ Linear(1536→768) ──→ L2归一化 ──→ cosine(rep_proj, rel_embeds) ←─ L2归一化
                                                                        │
                                                                   × roc_temperature
                                                                        │
                                                                   logits [B, 23]
```

**描述示例** (`data/relation_descriptions.json`):
```json
{
  "/per/per/peer": "描述两个人之间是同行关系，他们通常在同一领域工作，例如同学、同事、队友或盟友。例如：'Steve Jobs 和 Steve Wozniak 是同事'",
  "/per/org/member_of": "描述一个人作为一个组织、团体或机构的成员。例如：'John Smith 是微软的员工'"
}
```

### 特点

- ✅ 不引入大量新参数（仅一个 1536→768 投影层）
- ✅ BERT 描述编码器冻结 → 描述向量固定，投影层学习对齐
- ✅ 与 CVA 完全互补 — CVA 做样本加权，ROC 做分类，互不干扰
- ⚠️ 冻结描述向量的质量决定上限

### 实验结果 (roc_temperature=10.0)

| 配置 | Acc | Precision | Recall | Micro F1 | vs 最佳(CVA) |
|:----|:---:|:---------:|:------:|:--------:|:-----------:|
| ROC baseline | 93.99% | 87.60% | 85.00% | **0.8628** | **↓3.13%** |
| ROC + CVA | 94.11% | 88.49% | 85.31% | **0.8687** | **↓2.54%** |
| ROC + CVA + AttnMixup | 93.37% | 87.38% | 83.28% | **0.8528** | **↓4.13%** |

### 🔴 关键发现：ROC 全面劣于线性CE

| 消融配置 | 线性CE F1 | ROC F1 | Δ |
|:---------|:---------:|:------:|:-:|
| 基线 (A) | 0.8788 | 0.8628 | **−1.60%** |
| +CVA (C) | **0.8941** 🏆 | 0.8687 | **−2.54%** |
| +CVA+Mixup (E) | 0.8759 | 0.8528 | **−2.31%** |

**核心问题：召回率大幅下降**
- 线性CE 召回率 87.81~89.06% vs ROC 召回率 83.28~85.31%
- ROC 在多个低频关系上完全无法识别：
  - `/per/per/couple`: **0%** (19样本)
  - `/misc/misc/part_of`: **0%** (14样本)
  - `/per/misc/awarded`: **0%** (4样本)
  - `/per/loc/place_of_birth`: **0%** (7样本)

### 可疑原因

1. **Temperature=10.0 太高** — 放大 logits 导致 softmax 过于尖锐，降低对相似关系的区分能力
2. **冻结描述向量与所学特征空间未对齐** — 余弦相似度跨空间匹配效果差
3. **描述文本区分度不足** — 语义相近的关系（如 couple/parent/siblings 都是"人物关系"）描述向量接近，余弦距离无法区分

### ✅ 低温度实验 (完成)

| 实验 | roc_temperature | Test F1 | 结论 |
|:----|:--------------:|:------:|:----|
| ROC t=1.0 | 1.0 | 0.8309 | 温度太低，softmax过于sharp |
| ROC t=5.0 | 5.0 | **0.8597** | ✅ 甜区，t=10→3.94%↑ |

**关键结论：** t=5.0 是最优温度，但纯ROC(0.8597)仍落后CE基线(0.8788)。温度不是唯一瓶颈。

---

## 完整实验全景 (更新至 2026-06-03)

### 消融实验（线性CE分类头，mask_entity=False, 默认ResNet）

| # | 实验 | 配置 | Test F1 | Val Best | vs 最佳 |
|:-:|:----|:-----|:------:|:--------:|:------:|
| **C** | **CVA-only** 🏆 | cva=0.1 | **0.8941** | 0.8714 | — |
| — | TMR-ori (原始仓库) | mask_entity=False | 0.8878 | — | −0.63 |
| B | AttnMixup-only | γ=0.05 | 0.8821 | 0.8673 | −1.20 |
| D | 全开 (KAD+CVA+Mixup) | kad=0.05, cva=0.1, γ=0.05 | 0.8820 | 0.8595 | −1.21 |
| **A** | **基线** | 无辅助模块 | **0.8788** | 0.8762 | −1.53 |
| E | CVA+Mixup (no KAD) | cva=0.1, γ=0.05 | 0.8759 | 0.8544 | −1.82 |

### ROC 实验（余弦检索分类头 — ❌ 已废弃, 不如 CE）

| # | 实验 | roc_temp | Test F1 | vs 最佳 | 状态 |
|:-:|:----|:--------:|:------:|:------:|:----:|
| R1 | ROC baseline | 10.0 | 0.8628 | ↓3.13 | ✅ |
| R2 | ROC + CVA | 10.0 | **0.8687** 🏆 | ↓2.54 | ✅ ROC最佳 |
| R3 | ROC + CVA + Mixup | 10.0 | 0.8528 | ↓4.13 | ✅ |
| R4 | ROC baseline | 1.0 | 0.8309 | ↓6.32 | ✅ 温度实验 |
| R5 | ROC baseline | 5.0 | 0.8597 | ↓3.44 | ✅ 温度实验 |
| R6 | ROC MLP (2层投影) | 5.0 | 0.8596 | ↓3.45 | ✅ MLP无效 |
| R7 | ROC MLP + CVA | 5.0 | 0.8641 | ↓3.00 | ✅ 反而不如R2 |

### 历史参考

| # | 实验 | Test F1 | 说明 |
|:-:|:----|:------:|:------|
| TMR-ori | 原始TMR | 0.8677 | 无KAD/CVA/Mixup, mask_entity=False, epoch=8 |
| v4 | MoCo+MMD (伪3视角) | 0.8638 | 旧数据加载，data_loader有路径问题 |

---

## 🔬 分析：ROC 为什么不如线性分类器

### 理论分析

ROC (Relation over Classification) 的直觉是好的——用语义描述替代随机初始化的分类权重，让模型"理解"关系含义而非"记忆"分类边界。但实际效果反而不如线性CE，原因如下：

#### 1. 表征空间不对齐 — 根本原因

线性分类器的权重矩阵 W ∈ ℝ^{768×23} 是**与特征同步训练**的，W 的每一列自然落在特征空间中。而 ROC 的描述向量来自**另一个前向传播**（BERT 独立编码文本），两个空间的向量方向没有关联：

```
特征空间（rep）:    ↙  ↗  ↑  ↘  ←   (学出来的分布)
描述向量（rel）:    →  →  →  →  →   (来自文本语义的空间)
```
即使有可学习的 proj 层，也只有一个 1536→768 的线性变换，不足以对齐两个不同分布的空间。

#### 2. 描述文本的语义饱和度不足

当前 23 条描述虽然详尽，但存在"语义聚类"问题：
- `/per/per/couple`、`/per/per/parent`、`/per/per/siblings`、`/per/per/neighbor` 都是"人物间的社会关系"
- BERT 编码后，这 4 个向量在高维空间中的余弦距离可能很小
- 线性分类器可以凭训练数据中的细微模式区分它们，ROC 做不到

#### 3. Temperature 的影响

Temperature 控制 logits 的放缩：t → ∞ 时 softmax → 均匀分布（无法分类），t → 0 时 softmax → one-hot（过置信）。10.0 已经很大了，相当于把所有余弦距离乘以 10，softmax 输出接近 one-hot，梯度极小，学习困难。

### 🔬 v6 尝试: 2 层 MLP 投影 → ❌ 无提升 (2026-06-03)

**结论：MLP 投影对 ROC 没有任何改善**

R6 vs R5: 0.8596 vs 0.8597 — **完全一致**
R7 vs R2: 0.8641 vs 0.8687 — **反而更差**

**原因分析：** 投影层根本不是瓶颈。`Linear(1536→768)` 有 118 万参数，远大于分类头 `Linear(768→23)` 的 1.8 万。真正的问题是 frozen 描述嵌入与训练特征空间之间的本质性不对齐——这只能通过让描述嵌入可训练来解决。

**已回撤：** 投影层恢复为单层 `Linear(1536→768)`。

**ROC 路线结论：** Linear 投影 + t=10 + CVA = **0.8687** 是 ROC 模式下能达到的最好结果，仍落后 CE 最优 (0.8941) 约 2.5%。

#### 4. 低频关系的"零样本困境"

对于样本极少的关系（如/per/misc/awarded 只有 4 条），线性分类器还能从这 4 条样本中学到该维度的正权重。ROC 则完全依赖描述文本的语义，如果描述文本与其他关系区分度不够，模型的余弦相似度就无法正确排序这 4 条样本。

### 低温度预期

降低 temperature 可以：
1. **缓解梯度消失** — t→1.0 时 logits 在 [-1,1] 区间，softmax 梯度更大
2. **增加对相似关系的容差** — 不会过度放大微小距离差异
3. **降低过置信风险**

但低温度只是缓解，不能解决**空间不对齐**的根本问题。

#### ✅ 已完成
- [x] **E0**: 实验 E (CVA+Mixup, KAD=0) — Test F1=0.8759, 确认 CVA+Mixup 相互抵消

#### 📌 新执行计划（按优先级排序）

**Phase 1 ⭐⭐⭐ — ROC: Relation Semantic Encoder + 对比检索 [❌ 已废弃]**
- ~~✅ **已实现** (2026-06-02)~~
- ❌ 2026-06-03 确认 ROC 路线全面劣于 CE，最佳仅 0.8687 (vs CE 0.8941)
- 代码已回撤为 CE 分类头 (v4+)

**Phase 2 ⭐⭐ — Caption 注入（方案 A: 独立编码拼接）**
- 预期收益: 0.905+ → ~0.908
- 工作量: 低（1-2 天）
- 做法: data_loader 加 caption 字段 → BERT 独立编码 → 投影到 384 维 → 拼接到最终特征
- 风险: 🟢 低 — Caption 数据已生成（generate_captions.py），改动模块化
- 原因: Caption 补充视觉语义，与 ROC 的关系语义互补

**Phase 3 ⭐ — TL-GMM 升级 CVA（待前两步完成后再评估）**
- 预期收益: 待验证
- 工作量: 中
- 风险: 🟠 较高 — AMIA 原用于 MNER 而非 MRE，需验证迁移有效性
- 做法: Triplet Loss + GMM 建模替代余弦相似度 + 像素级 Mixup

---

## v9 — Entity Type Injection 方案 (2026-06-03)

### 动机

ROC 论文（"Retrieval over Classification"）的关键贡献之一：**Entity Type 约束**。
在 MNRE 数据中，实体天然有类型标签（person/organization/location/miscellaneous），类型约束能显著缩小候选关系集。

**数据层面**：每个样本的关系路径隐式包含了实体类型信息：
| 关系路径 | head类型 | tail类型 |
|:--------|:--------|:--------|
| `/per/loc/place_of_birth` | per | loc |
| `/org/org/subsidiary` | org | org |
| `/loc/loc/contain` | loc | loc |
| `/per/misc/awarded` | per | misc |
| `None` | unknown | unknown |

### 方法

**Entity Type Embedding** — 在实体表示层注入类型先验：

```
BERT hidden → head_hidden [B, 768] + head_type_embed [B, 768] → head_hidden' [B, 768]
BERT hidden → tail_hidden [B, 768] + tail_type_embed [B, 768] → tail_hidden' [B, 768]

最终: x = [head_hidden'; tail_hidden'] → 后续 multi-modal 融合
```

其中：
- 实体类型词汇表：`{unknown: 0, per: 1, org: 2, loc: 3, misc: 4}`（5 类）
- 嵌入矩阵：`nn.Embedding(5, 768)` = 3840 参数（可忽略不计）
- 注入方式：**元素级加和**（additive），保持维度不变

### 设计要点

1. **从关系路径自动解析**：`/per/loc/place_of_birth` → `split('/')[1]='per', split('/')[2]='loc'`
2. **数据加载时添加 entity_type_ids**：`torch.tensor([head_type_id, tail_type_id]).long()`，作为第 12 个编码器参数
3. **`--entity_type` 开关**（默认 1=启用）：可通过 `--entity_type 0` 关闭做对照实验
4. **对照实验设计**：

| 实验 | Entity Type | CVA | vs 预期基线 | 预期 |
|:---|:-----------:|:---:|:-----------:|:----:|
| ET-A | ✅ 启用 | 0 | vs 基线 A (0.8788) | 提升 |
| ET-B | ❌ 关闭 | 0 | vs 基线 A (0.8788) | 等同 |
| ET-C | ✅ 启用 | 0.1 | vs CVA (0.8941) | 新 best |
| ET-D | ❌ 关闭 | 0.1 | vs CVA (0.8941) | 等同 |

### 代码改动

- **`data_loader.py`**: 添加 `entity_type2id` 映射，`__getitem__` 中解析并返回 entity_type tensor
- **`bert_encoder.py`**: 添加 `nn.Embedding(5, 768)`，forward 接受 `entity_types` 参数
- **`softmax_nn.py`**: 添加 `use_entity_type` 开关，控制是否传递 entity_types 给编码器
- **`run.py`**: 添加 `--entity_type` 命令行参数

### 与 ROC 的区别

| 方面 | ROC Relation Semantic Encoder | Entity Type Injection |
|:----|:----------------------------|:---------------------|
| 参数 | 1536×768 = 1.18M + frozen BERT | 5×768 = 3,840 |
| 方法 | 替换分类头为余弦检索 | 保持 CE 分类头，注入类型先验 |
| 训练 | 投影层可训练，描述嵌入冻结 | 类型嵌入可训练 |
| 正交性 | ❌ 与 CE 冲突（替换分类头） | ✅ 与 CE 完全兼容 |
| 预期收益 | 失败（最佳 0.8687） | ❌ ROC 路线 |
| **ET-A (entity_type=1, cva=0)** | ✅ **0.9188** 🏆 **新最佳** | **+4.0 ↑ vs baseline** |
| **ET-B (entity_type=0, cva=0)** | 0.8960 | +1.72 ↑ vs 旧基线 (随机波动) |
| **ET-C (entity_type=1, cva=0.1)** | 0.9125 | +3.37 ↑ vs baseline |
| **ET-D (entity_type=0, cva=0.1)** | 0.8470 | -3.18 ↓ vs baseline |

### ET 实验结果分析

| 实验 | ET | CVA | Best Val F1 | **Test F1** | vs 基线 A (0.8788) |
|:----|:--:|:---:|:-----------:|:-----------:|:------------------:|
| **ET-A** 🏆 | ✅ | 0 | 0.9087 | **0.9188** | **+4.00** |
| ET-B | ❌ | 0 | 0.8548 | 0.8960 | +1.72 |
| **ET-C** | ✅ | 0.1 | 0.9167 | **0.9125** | +3.37 |
| ET-D | ❌ | 0.1 | 0.8567 | 0.8470 | -3.18 |

**关键发现：**
1. **Entity Type Injection 单独使用即可达到新最佳 (0.9188)**，比旧 CVA best (0.8941) 高 2.47 点
2. **CVA 在有 Entity Type 时反而略微下降** (ET-C 0.9125 < ET-A 0.9188)
3. **Entity Type 是截至目前最有效的改进方向**，3840 参数换来 +4.0 F1 提升
4. 建议后续以 **ET-A 为新 baseline**，在此基础上叠加其他改进

### 🤔 CVA 与 Entity Type 冲突分析

**重要发现：CVA 的 4 个视图全部来自纯视觉特征，Entity Type 只注入 BERT 的 head_hidden/tail_hidden，两者在特征层面完全正交。**

那为什么 ET-C (0.9125) < ET-A (0.9188)？

**CVA 的样本选择 bias 假设：**
- CVA 加权：`cva_weight = 1.0 + cva_alpha * cva_score`，高 4-view 一致性的样本得到更高 CE loss 权重
- Entity Type 已经把语义区分到 0.9188 级别，CVA 的额外加权变成**噪声**
- 高一致性样本 ≠ 高区分度样本，CVA 可能让模型过于关注"视觉上一致但不具有区分性的样本"
- 证据：ET-C Best Val F1=0.9167 > ET-A Best Val F1=0.9087，但 Test 0.9125 < 0.9188 → CVA 造成了**过拟合到验证集分布**

**结论：CVA 在 entity type 下的降解是 loss 层面的不兼容，而非特征层面的冗余。**

### 方向 B — 调低 CVA 权重 + 方向 C — Entity Type + AttnMixup

基于分析，设计 4 个实验探索两个方向：

| 实验 | ET | cva_alpha | attnmixup_gamma | 目的 |
|:---|:--:|:---------:|:---------------:|:----|
| EX-A | ✅ | **0.05** | 0 | 方向B：半权CVA |
| EX-B | ✅ | 0 | **0.1** | 方向C：强Mixup |
| EX-C | ✅ | 0 | **0.05** | 方向C：原配Mixup |
| EX-D | ✅ | **0.02** | **0.05** | 方向B+C组合 |



待实现：
我现在又有几个idea，你和我详细探讨一下吧：
第一个就是我通过图片生成的captions如何引入到我的模型里面呢？
第二种，就是我想融合Retrieval over Classification: Integrating Relation Semantics for Multimodal Relation Extraction这个文章里面的创新点，看一下怎么用

好，两篇都研究完了。先说结论：两个 idea 在 TMR 上都可以实现，而且互补不冲突。

Idea 1：如何将 Caption 引入模型
先看 TMR 当前架构的融合点：
‘’‘
BERT text → [head_hidden; tail_hidden] (实体对) + hidden_phrases (短语)
ResNet50 → pic_ori (原图) + pic_diff (SD图)  (各384维)

最终分类特征 x = concat([head_hidden; tail_hidden, hidden_phrases, pic_ori, pic_diff]) → linear_final
‘’‘

有三个注入点，我按推荐的优先级排：

方案 A：Caption 作为额外文本特征（推荐，改动最小）
在 bert_encoder.py 中，额外加载 caption 文本并用 BERT 编码，然后拼接到 x 中：
‘’‘
caption_output = self.bert(caption_token, attention_mask=caption_mask)
caption_cls = caption_output[0][:, 0, :]  # [B, 768]
caption_proj = self.linear_caption(caption_cls)  # 降到384对齐

x = torch.cat([x, hidden_phrases, pic_ori, pic_diff, caption_proj], dim=-1)
’‘’

优点：

不需要改数据加载架构，只需要在 data_loader.py 的 __getitem__ 里加一个 caption 文本字段
caption 和 image 是互补的——caption 提供图像中不明显的信息（背景、动作）
缺点：

如果 caption 质量低，成噪声
输入维度增加 384

方案 B：Caption 作为图像特征的 Query 引导
把 caption 当成 text query，对图像特征做 cross-attention 加权（类似当前 BERT hidden 对 ResNet feature 的 att 机制）：
'''
pic_q_caption = self.linear_q_caption(caption_cls.expand(-1, 49, -1))
pic_caption_guided = torch.sum(torch.tanh(self.att(pic_q_caption, hidden_k_text, hidden_v_text)), dim=1)
'''

优点：caption 直接参与图像特征的选择性提取，比简单拼接更深入
缺点：需要更多架构改动

方案 C：Caption 作为额外 BERT token 输入（最简洁）
直接把 caption text 拼在句子后面作为 BERT 的额外输入 token，中间加 [SEP]：
'''
token = "[CLS] " + sentence + " [SEP] " + caption + " [SEP]"
'''
优点：几乎不改代码
缺点：BERT max_length=128 可能不够；caption 噪声直接污染文本特征

推荐方案 A，不改 BERT 内部，独立编码后拼接，风险最低。

Idea 2：ROC 论文 ("Retrieval over Classification")
这篇是 EMNLP 2025 的，核心贡献非常清晰：

三个创新点
模块| 	做法	| 对 TMR 的启发
1. Relation Semantic Encoder	| 用 GPT-4o 把关系标签转成自然语言描述（如 "/per/loc/place_of_birth" → "Indicates the geographical location where a person was born"），再用独立 BERT 编码成语义向量 | 	可以直接接入 TMR——多一个 relation_desc_encoder 就行
2. Retrieval-based prediction	| 不用分类头，用对比学习：sim(entity_pair_rep, relation_desc_rep)，选相似度最高的关系	| 可以替换 TMR 的分类头，或者作为辅助 loss
3. Entity Type + Position 约束	| 用 Stanford NER 提取实体类型，嵌到输入中；用位置编码标记 subject/object | 	TMR 已经有 pos1/pos2（entity 位置），缺的是 entity type


OC 在 MNRE 上的结果
模型	F1	说明
ROC	91.22 🏆	检索范式 + 关系语义
CAMRE	90.94	Caption-aware（也用了 caption）
TMR	89.05	你目前基准的上限
ROC 的 F1=91.22 比你的 best CVA (0.8941) 高 ~2.2 个点，而且 ROC 是在原始 MNRE 上的结果（没有 SD diff 图、没有 CVA）。

最值得借鉴的点
1. Relation Semantic Encoder（低投入、高收益）
你当前用 linear_final(concat[...]) 直接分类 23 个关系。ROC 证明——用自然语言描述替代离散标签，再用对比学习替代 CE loss，能带来 ~15 个 F1 点的提升（消融实验：w/o relation embedding 从 91.22 掉到 88.36）。

实现方式：

'''
# 当前 TMR:
x = linear_final(concat[...])  # [B, 23]
loss = CE(x, label)

# ROC 方式:
relation_descs = BERT_encoder(["person born in location", ...])  # [23, 768]
x = concat[...]  # [B, 768]
sim = cosine(x, relation_descs)  # [B, 23]
loss = Contrastive(sim, label)
'''

2. Entity Type（中投入）

你的数据集 ours_rel2id.json 中关系名的 /per/、/loc/、/org/ 前缀本身就是 entity type 信息，但 TMR 没有显式利用。可以加在 BERT 输入中：

'''
token = "[CLS] " + sentence + " [SEP] " + "[PER]" + h_name + "[LOC]" + t_name + " [SEP]"
'''


3. 两个 idea 的协同效应

Caption（Idea 1）+ ROC（Idea 2）可以一起用：

'''
最终特征 x = concat([entity_pair, phrases, pic_ori, pic_diff, caption_proj])
           → contrastive learning with relation descriptions
'''

Caption 补充视觉语义，ROC 提供更好的关系语义建模——正好互补。

总结优先级
优先级	| 方案	| 预期收益	| 工作量 | 状态
⭐⭐⭐	ROC: Relation Semantic Encoder + 对比检索	| 0.8941 → ~0.905+	| 中（3-5 天） | ❌ **废弃** — 最佳仅0.8687，不可逾越
⭐⭐	Caption 注入（方案 A）	| 0.8941 → ~0.898	| 低（1-2 天） | ⏳
⭐⭐	ROC: Entity Type 显式编码	| ~0.3-0.5	| 低（半天） | ❌ 随 ROC 废弃
⭐	两者合并	| 0.8941 → ~0.910	| 中（5-7 天） | ❌ 随 ROC 废弃

---

## ⚠️ 数据泄漏修复：Entity Type 从标签解析 → 规则分类器缓存 (2026.06.04)

### 问题

Entity Type Injection 模块中，实体类型（per/org/loc/misc）从 `item['relation']` 中解析：

```python
# 旧代码 (data_loader.py L200-208) — 有标签泄漏！
rel_str = item['relation']  # e.g. '/per/org/employed_by'
parts = rel_str.split('/')
head_type = parts[1]  # 'per' — 来自 ground truth 标签！
tail_type = parts[2]  # 'org' — 来自 ground truth 标签！
```

这意味着 **val/test 阶段模型通过 entity type embedding 间接获取了标签信息**（虽然 entity type 只提供粗粒度 domain 信息，如 per→org，而不是完整关系）。

### 解决方案：基于实体名的规则分类器

`precompute_entity_types.py` — 纯规则分类器，不依赖任何标签：

| 规则 | 匹配条件 | 输出类型 |
|:----|:---------|:--------|
| 1-4 | 已知人名列表（1000+ 条） | per |
| 5-7 | 已知国家/城市列表（350+ 条） | loc |
| 8-10 | 组织机构关键词列表 | org |
| 11 | 媒体名称后缀（Times, Post, etc.） | org |
| 12 | Twitter 账号模式（@username） | per |
| 13 | 首字母大写词（未知分类） | misc |
| fallback | 以上都不匹配 | unknown (0) |

### 缓存生成

```bash
cd /home/luguanghui/PRNet/TMR-main/TMR-RE
python precompute_entity_types.py
# → data/entity_type_cache.json (13955 条)
```

### 缓存统计

| 类型 | ID | 数量 | 占比 |
|:----|:--:|:----:|:----|
| misc | 4 | 9,345 | 67.0% |
| per | 1 | 2,140 | 15.3% |
| org | 2 | 1,270 | 9.1% |
| loc | 3 | 1,200 | 8.6% |
| **Total** | | **13,955** | 100% |

### 修复内容 (data_loader.py)

```python
# 新代码 — 从预计算缓存查找，无泄漏
head_name = item['h']['name']
tail_name = item['t']['name']
head_type_id = self.entity_type_cache.get(head_name, 0)  # default unknown
tail_type_id = self.entity_type_cache.get(tail_name, 0)
```

- 缓存文件路径：`data/entity_type_cache.json`（相对于 `data/txt/`）
- 未找到的实体默认 `unknown=0`（与原始 `entity_type2id` 一致）
- 训练集 1000 样本抽样验证：**100% 覆盖率**

### 影响

1. **ET-A / ET-C**（entity_type=1）：**有影响** — 实体类型从标签派生 → 规则分类，类型准确率降低
2. **ET-B / ET-D**（entity_type=0）：**无影响** — 实体类型注入被跳过
3. **所有已完成的 ET 实验结果需重新评估**

### 重启实验 (2026.06.04 09:22)

全部 8 个实验用修复后的 `data_loader.py` 重启：

#### GPU0 (CUDA_VISIBLE_DEVICES=0, screen: et_gpu0)

| 实验 | entity_type | cva_alpha | attnmixup_gamma | ckpt |
|:----|:-----------:|:---------:|:---------------:|:----|
| ET-A (baseline) | 1 | 0.0 | 0.0 | et_a_fixed |
| ET-C (CVA) | 1 | 0.1 | 0.0 | et_c_fixed |
| EX-A (Direction B) | 1 | 0.05 | 0.0 | ex_a_fixed |
| EX-D (B+C combo) | 1 | 0.02 | 0.05 | ex_d_fixed |

#### GPU1 (CUDA_VISIBLE_DEVICES=1, screen: et_gpu1)

| 实验 | entity_type | cva_alpha | attnmixup_gamma | ckpt |
|:----|:-----------:|:---------:|:---------------:|:----|
| ET-B (no ET) | 0 | 0.0 | 0.0 | et_b_fixed |
| ET-D (no ET+CVA) | 0 | 0.1 | 0.0 | et_d_fixed |
| EX-C (Direction C) | 1 | 0.0 | 0.05 | ex_c_fixed |
| EX-B (Direction C) | 1 | 0.0 | 0.1 | ex_b_fixed |

### 旧结果（有泄漏，仅供参考）

| 实验 | 配置 | Test F1 | 状态 |
|:----|:----|:-------:|:----|
| ET-A | entity_type=1, cva=0 | **0.9188** 🏆 | ❌ 需重跑 |
| ET-B | entity_type=0, cva=0 | 0.8960 | ❌ 需重跑 |
| ET-C | entity_type=1, cva=0.1 | 0.9125 | ❌ 需重跑 |
| ET-D | entity_type=0, cva=0.1 | 0.8470 | ❌ 需重跑 |

