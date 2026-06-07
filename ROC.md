# ROC: Retrieval over Classification — Integrating Relation Semantics for Multimodal Relation Extraction

> **arXiv:** 2509.21151 | **会议:** EMNLP 2025 Main Conference
> **作者:** Lei Hei, Tingjing Liao, Yingxin Pei, Yiyang Qi, Jiaqi Wang, Ruiting Li, Feiliang Ren (东北大学)

---

## 1. 核心思路

ROC **将多模态关系抽取从分类任务重新定义为检索任务**：

- **分类范式（传统）**：`f(多模态特征) → argmax(W·h + b)` → 离散标签
- **检索范式（ROC）**：`max_sim(多模态实体对表示, 关系描述嵌入)` → 语义匹配

---

## 2. 三大组件

### 2.1 类型感知多模态编码器 (Type-aware Multimodal Encoder)

**Entity Type 处理** — 使用 Stanford NER（Stanza）识别实体类型，**以文本 prompt 形式插入输入序列**：

```
原始文本:  "Apple is located in Cupertino."
NER 标注:  [ORG]Apple[/ORG] ... [LOC]Cupertino[/LOC]

输入 BERT:  [CLS] [ORG] Apple [/ORG] is located in [LOC] Cupertino [/LOC] [SEP]
                                          ↑ 类型标签作为显式文本 token 插入
```

> ⚠️ **关键理解**：这里的 `[ORG]`、`[/ORG]` 是 **纯文本特殊 token**，不是额外参数。BERT 的 token embedding 层已经包含了这些特殊 token 的嵌入向量。所以注入 entity type **不需要新增任何可学习参数**，0 参数开销。

**Entity Type 是否只在训练时使用？** — **不，全程使用。** 原因：
- NER 是 **数据预处理步骤**，在输入模型之前就对文本做了标注
- **训练时**：文本 → NER → `[ORG] Apple [/ORG]` → BERT
- **测试/推理时**：文本 → NER → `[ORG] Apple [/ORG]` → BERT
- **AL（主动学习）时**：同上
- 因为 entity type token 已经嵌入在 BERT 的输入序列中了，所以 **attention 每一层都能天然感知**，不需要像开关参数一样手动控制

> 这与我们的 Embedding 方案不同（我们的通过 `--entity_type 0/1` 控制是否注入），ROC 的 prompt 式注入是 **数据本身的一部分**，无法也无需关闭。

**Entity Position** — 同时标注实体位置，提取中心化表示。

**跨模态融合** — 文本特征 (BERT) + 图像特征 (ViT) → 沿序列维度拼接 → 多层 Transformer Encoder → 多头自注意力融合。

```
H_X = Encoder(X W_Q, X W_K, X W_V)   // X = [X_T; X_I]
H_s = H_X[s~],  H_o = H_X[o~]         // 提取主体/客体 hidden
H_E = σ(W_e [H_s; H_o] + b_e)         // 实体对融合表示
```

### 2.2 关系语义编码器 (Relation Semantic Encoder)

**流程**：
1. **GPT-4o** 将每个关系标签扩展为自然语言描述（人工校验）
2. **独立 BERT**（RelEncoder）编码描述文本
3. **均值池化** 得到全局语义向量 H_r

**描述示例**：
```json
{
  "/per/loc/place_of_birth": "Indicates the geographical location where a person was born (e.g., a city or country).",
  "/org/org/subsidiary": "Describes a parent-subsidiary relationship between two organizations, with the subject being the parent and the object being the subsidiary (e.g., a corporation and its owned companies).",
  "/loc/loc/contain": "Describes a containment relationship where both the subject and object are geographical locations, with the subject containing the object (e.g., a country containing a city)."
}
```

与 TMR 中 `relation_encoder.py` 的实现一致（frozen BERT [CLS] → 余弦检索）。

### 2.3 对比语义检索策略 (Contrastive Semantic Retrieval)

**损失函数**（SimCLR 风格）：

$$\mathcal{L} = -\frac{1}{N}\sum_{i=1}^N \log \frac{\exp(\text{sim}(H_{E_i}, H_{r_i}) / \tau)}{\sum_{j=1}^N \exp(\text{sim}(H_{E_i}, H_{r_j}) / \tau)}$$

- 正样本：实体对表示 H_E 与其对应关系描述 H_r 的余弦相似度
- 负样本：同一 batch 内其他关系描述
- 推理：选择与实体对表示相似度最高的关系描述

---

## 3. 消融实验关键数据

### 各组件贡献 (F1 值)

| 消融 | MNRE F1 | ΔMNRE | MORE F1 | ΔMORE |
|:----|:-------:|:-----:|:-------:|:-----:|
| **完整 ROC** | **91.22** | — | **71.97** | — |
| w/o entity encoder | 90.62 | -0.60 | 67.69 | -4.28 |
| w/o entity position | 90.56 | -0.66 | 69.59 | -2.38 |
| **w/o entity type** | **89.26** | **-1.96** | **68.57** | **-3.40** |
| w/o relation embedding | 88.36 | -2.86 | 64.36 | -7.61 |

> **结论：** Entity type 贡献 1.96~3.40 F1，仅次于 relation semantic embedding。且 entity type 在实体类型信息更丰富的 MORE 数据集上贡献更大。

### 与 SOTA 对比

| 模型 | MNRE F1 | MORE F1 |
|:----|:-------:|:-------:|
| HVPNeT | 81.25 | — |
| TMR | 89.05 | — |
| CAMRE | 90.94 | — |
| **ROC** | **91.22** | **71.97** |
| ROC (classification head) | 76.25 | 48.43 |

> Retrieval-based 比 Classification-based 在 MNRE 上高 14.97 F1，在 MORE 上高 23.54 F1。

---

## 4. 实验设置

| 参数 | 值 |
|:----|:----|
| 文本编码器 | BERT-base-uncased (109M) |
| 图像编码器 | ViT-base-patch32-384 (88M) |
| 关系编码器 | BERT-base-uncased (109M) |
| 总参数量 | ~342M |
| Encoder 层数 | 6 (最优，MORE 受益更深) |
| batch_size | 32 |
| max_epoch | 50 |
| 优化器 | AdamW |
| hidden_dim | 768 |
| GPU | NVIDIA RTX 8000 (48GB) |
| 随机种子 | 648 |

### 推理阶段 (Section 3.6)

推理时，模型计算实体对表示与所有关系描述嵌入的相似度，选择最高相似度的关系：

> *"During inference phase, the model calculates the similarity between the multimodal entity pair representation and all relation semantic embeddings, and selects the relation with the highest similarity as the final prediction."*

**Entity type 在推理时仍然存在**（NER token 已在输入序列中），不需要移除。

---

## 5. 与我们的 Entity Type Injection 对比

| 方面 | ROC (文本 prompt 式) | 我们的方法 (可学习 Embedding 式) |
|:----|:-------------------|:-----------------------------|
| **实现** | `[ORG]`/`[LOC]` 等特殊 token 插入文本序列 | `nn.Embedding(5, 768)` 加和到 hidden |
| **参数** | 0 新增（依赖 BERT token embedding） | 3840 可学习参数 |
| **影响范围** | BERT 各个 attention head 都能感知 | 仅影响 head/tail hidden |
| **训练方式** | BERT 微调时隐式学习类型语义 | 类型嵌入通过梯度直接学习 |
| **使用阶段** | train/val/test/AL **全程自动生效**（无法关闭） | 通过 `--entity_type 0/1` 控制 |
| **与 CE 兼容性** | ✅ 完全兼容 | ✅ 完全兼容 |
| **与 ROC 兼容性** | ✅ 自身就是 ROC 的一部分 | ✅ 可额外叠加 |

**关键差异**：
- ROC 的 entity type 在 **BERT 输入层**生效，影响 attention 分布
- 我们的 entity type 在 **BERT 输出层**生效，直接增强实体表示
- 两者**理论上可以叠加**：先用 `[ORG]` prompt 让 BERT 感知类型；再在输出层用 Embedding 加强

> **重要**：ROC 的 entity type 是 **数据预处理** 步骤（NER → 插入 token），不是模型层面的开关。所以 train/test/AL 全部天然覆盖，不需要额外配置。我们的 Embedding 方案通过 DataLoader 统一返回 entity type 向量，也是 train/val/test 全程生效的。

---

## 6. TMR 复现 ROC 的结论

> 记录时间: 2026-06-03

在我们自己的 TMR 数据集上尝试 ROC 路线（Relation Semantic Encoder 替换线性分类头）：

| 实验 | 配置 | Test F1 | vs 最佳 CE |
|:----|:----|:-------:|:----------:|
| R1 | ROC baseline (t=10) | 0.8628 | ↓3.13% |
| R2 | ROC + CVA (t=10) | **0.8687** 🏆 | ↓2.54% |
| R3 | ROC + CVA + Mixup (t=10) | 0.8528 | ↓4.13% |
| R4 | ROC baseline (t=1) | 0.8309 | ↓6.32% |
| R5 | ROC baseline (t=5) | 0.8597 | ↓3.44% |
| R6 | ROC + MLP proj (t=5) | 0.8596 | ↓3.45% |
| R7 | ROC + MLP + CVA (t=5) | 0.8641 | ↓3.00% |

**CE 基线对比**：

| 消融 | CE F1 | ROC F1 | Δ |
|:----|:----:|:------:|:-:|
| Baseline | 0.8788 | 0.8628 | -1.60 |
| +CVA | 0.8941 | 0.8687 | -2.54 |
| +CVA+Mixup | 0.8887 | 0.8528 | -3.59 |

**失败原因分析**：
1. **空间不对齐**：冻结的描述嵌入 vs 训练的特征空间不在同一流形
2. **低频关系**：描述语义区分度不足，模型无法用 4 条样本学习到正确排序
3. **描述质量**：GPT 生成的关系描述可能过于泛化

---

## 7. 与我们的 Entity Type 实验关系

- ✅ **ROC 论文的 entity type 处理方式** — 我们间接参考了其核心思想（利用关系路径中的实体类型信息）
- ❌ **ROC 的关系语义编码器** — 在我们数据集上复现失败（最佳 0.8687 vs CE 0.8941）
- ✅ **当前实验** — 可学习 Entity Type Embedding (`nn.Embedding(5, 768)`) 使用 **句子级 Stanza NER** 预计算类型

### 注入方式对比

| 方面 | ROC 论文 | 我们的实现 |
|:----|:--------|:----------|
| **注入方式** | 文本 prompt 式：`[ORG] Apple [/ORG]` 插入 BERT 输入 | Embedding 加和式：`nn.Embedding(5, 768)` 加到 head/tail hidden |
| **NER 方式** | Stanford NER（Stanza）对 **整句** 做 NER | Stanza 对 **整句** 做 NER ✅ 与 ROC 一致 |
| **使用阶段** | **全程**（train/val/test/AL）— NER token 是输入的一部分 | **全程** — DataLoader 统一返回 entity_type 向量 |
| **参数开销** | 0 新增 | 3840 参数 |
| **数据泄漏** | ❌ 无 | ❌ 无（Stanza 预计算，不依赖标签） |

### 当前实验结果（更新中）

> ⚠️ 此前结果（ET-A 0.9188, ET-B 0.8960, ET-C 0.9125, ET-D 0.8470）因数据泄漏已作废。
>
> 泄漏原因：entity type 从 `item['relation']` 标签解析（如 `/per/org/employed_by` → per, org），val/test 阶段通过 entity type 间接获取了标签信息。
>
> 修复后改用 **句子级 Stanza NER** 预计算，与 ROC 论文完全一致。

**新实验正在运行中（句子级 Stanza NER 缓存）：**

| 实验 | GPU | Entity Type | CVA | 状态 |
|:----|:---:|:-----------:|:---:|:----|
| **ET-A** | GPU0 | ✅ | 0 | 🔄 运行中 |
| **ET-C** | GPU0 | ✅ | 0.1 | ⏳ 排队中 |
| **ET-B** (基线) | GPU1 | ❌ | 0 | 🔄 运行中 |
| **ET-D** | GPU1 | ❌ | 0.1 | ⏳ 排队中 |

NER 缓存：`data/entity_type_cache.json`（13,955 条，unknown=27.3%，句子级 NER）
启动时间：2026.06.04 13:51

---

## 8. ViT 实验 (2026-06-04)

> 将图像编码器从 ResNet50 替换为 **ViT-base-patch32-384**（ROC 论文使用的图像编码器）

### 配置

| 参数 | ResNet50 (原版) | ViT-base-patch32-384 |
|:----|:--------------:|:--------------------:|
| backbone 输出维度 | [B, 2048, 7, 7] → 49 patches × 2048 | [B, 145, 768] (1 cls + 144 patches) |
| linear_pic | 2048 → 384 | 768 → 384 |
| 图像输入尺寸 | 224 | 384 |
| 参数量 | ~25.6M | ~88M |

### 实验结果

| 实验 | 配置 | Test F1 |
|:----|:----|:-------:|
| **ViT-CVA** | ViT + CVA=0.1 + entity_type=0 + epoch=20 | 🔄 运行中 (GPU0) |
| **R-CVA (rerun)** | ResNet50 + CVA=0.1 + entity_type=0 + epoch=20 | 🔄 运行中 (GPU1) |

### 代码修改

ViT 实验在独立目录 `TMR-RE-vit/` 中进行（软链接数据/缓存，代码文件为独立副本）。

**`bert_encoder.py` 改动：**
- 模型：`timm.create_model('vit_base_patch32_384', pretrained=True)`
- `linear_pic`：`nn.Linear(768, self.hidden_size//2)`（原 2048→384）
- ViT `forward_features` 输出 `[B, 145, 768]`，无需 reshape/transpose
- 粗粒度 objects：`[B*3, 145, 768]` → `reshape(-1, 3, 145, 768)` → `sum(dim=2)` → `[B, 3, 768]`

**`data_loader.py` 改动：**
- 所有图像尺寸 224 → 384
