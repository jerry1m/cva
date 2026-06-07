# Modality Gap Aware Fusion (MGAF) — 设计方案

## 1️⃣ 背景：什么是 Modality Gap？

Liang et al. (NeurIPS 2023 "Mind the Gap") 证明 CLIP/BERT 等预训练模型的文本特征和图像特征落在特征空间中**不同的锥形区域**——这是多模态对比学习的固有产物，因为对比学习只要求 text-image 对的相似度 > 无关对的相似度，但不需要 pair 的特征在绝对位置上对齐。

这个 gap 导致两个问题：
- **跨模态相似度不可比**：text-image 的余弦相似度不能直接反映语义对齐程度，因为两者不在同一分布空间
- **融合策略不灵活**：TMR 当前用预计算的 weight 加权融合，但 weight 是固定的，不能根据每样本的模态差异动态调整

## 2️⃣ 现有模块回顾

### AttnMixup (现有模块)

来自 I2SRM 论文，由 **MHSA + Mixup** 两步组成。

**Step 1 — MHSA (多头自注意力):**
```
H = [rep_batch; rep_history]      # 当前 batch 特征 + 历史队列采样特征
scores = v^T tanh(W·H)            # 每个样本的注意力分数
attn = softmax(scores)            # 归一化
rep_global = Σ(attn_i · H_i)     # 全局加权和 → 一条"理想"特征
rep_star = rep_global → [B, D]    # 广播到所有当前样本
```

**Step 2 — Mixup (特征插值):**
```
λ ~ Beta(α, α)                    # 从 Beta 分布采样插值系数
rep_mixed = λ · rep + (1-λ) · rep_star
logits_mix = fc(rep_mixed)
loss += γ · CE(logits_mix, label)
```

**作用**：从历史样本中"总结"一条最典型的特征，让当前样本向它做软性插值，相当于**特征级别的数据增强**，提升泛化能力。

**参数**：
| 参数 | 默认值 | 说明 |
|------|--------|------|
| `attnmixup_gamma` | 0.0 | mixup loss 权重，0=关闭 |
| `attnmixup_queue_size` | 1024 | 历史特征队列容量 |
| `attnmixup_sample_k` | 24 | 每次从队列采样的样本数 |
| `mixup_alpha` | 0.2 | Beta 分布参数 |

---

### CVA: Cross-View Agreement (现有模块)

TMR-main 在 encoder 末尾已实现。4 个视角（原图细/粗粒度 + SD图细/粗粒度）的**两两余弦相似度均值**作为 cva_score，用于 CE 加权：

```
cva_weight = 1.0 + cva_alpha × cva_score
```

**问题**：CVA 衡量的是 image **4-view 内部**的一致性，不涉及 text-image 跨模态的一致性。

---

## 3️⃣ MGAF — Modality Gap Aware Fusion

### 核心思路

在 TMR encoder 末尾（CVA 计算的同一位置），添加一个**跨模态 gap 感知的融合门控**：

```
gap = ||f_text - f_img||₂          # 欧几里得距离 (或余弦距离)
gate = σ(W_g · [gap, cva_score])   # 门控值，结合 gap + cva 共同决策
f_fused = gate · f_text + (1-gate) · f_img
```

- gap 大 → text-image 语义不一致 → gate→1 → 偏向文本特征
- gap 小 → text-image 语义一致 → gate→0 → 偏向图像特征

### 实现细节

**输入特征**（TMR encoder 中已有）：
```python
text_cls = hidden_text[:, 0, :]     # BERT [CLS], [B, 768]
img_global = (pic_ori_ + pic_diff_) / 2.0  # 图像全局, [B, 768]
```

**MGAF 模块**：
```python
class ModalityGatedFusion(nn.Module):
    def __init__(self, dim=768):
        super().__init__()
        self.gate_net = nn.Sequential(
            nn.Linear(dim + 1, dim // 4),  # [gap(1) + cva(1)] → 隐层
            nn.ReLU(),
            nn.Linear(dim // 4, 1),
            nn.Sigmoid()                    # gate ∈ (0, 1)
        )

    def forward(self, text_feat, img_feat, cva_score):
        # 计算 gap
        text_norm = F.normalize(text_feat, p=2, dim=-1)
        img_norm = F.normalize(img_feat, p=2, dim=-1)
        cos_sim = (text_norm * img_norm).sum(dim=-1, keepdim=True)  # [B, 1]
        gap = 1.0 - cos_sim  # [0, 2], 越大表示模态差异越大

        # 门控: 结合 gap + cva
        gate_input = torch.cat([gap, cva_score], dim=-1)  # [B, 2]
        gate = self.gate_net(gate_input)

        # 门控融合
        fused = gate * text_feat + (1 - gate) * img_feat
        return fused, gate
```

### 与现有架构的集成

```
BERT encoder → text_cls [B,768]
ResNet encoder → img_global [B,768]
                    │
                    ▼
         ┌─────────────────────┐
         │ CVA (已有)           │ → cva_score [B,1]
         │ 4 视角余弦相似度均值  │
         └─────────┬───────────┘
                   │
         ┌─────────▼───────────┐
         │ MGAF (新增)          │ → gate [B,1], fused [B,768]
         │ gap + cva → gate    │
         │ gate × 融合特征      │
         └─────────┬───────────┘
                   │
                   ▼
          (送入 classifier)
```

### 实验配置建议

```
# 基准: TMR-main (VG+Diff+CVA+AttnMixup), KAD=OFF
bash run_vg_attnmixup.sh 0 0.1

# 实验: +MGAF
python run.py --mgaf_alpha 1.0 \
    --kad_alpha 0 --kad_beta 0 \
    --cva_alpha 0.1 --attnmixup_gamma 0.1 \
    ...
```

### 预期收益

1. **动态融合**：不再用固定 weight，而是根据每样本的跨模态 gap 动态调整 text/image 占比
2. **可解释性强**：gate 值可以直接分析——高 gate = 文本主导（图没用），低 gate = 图像主导（图有用）
3. **与 CVA 互补**：CVA 关注 image 4-view 一致性，MGAF 关注 text-image 跨模态距离

---

## 4️⃣ MGCA — Multi-Granularity Contrastive Alignment

### 思路

TMR 的 fine/coarse 双路架构天然支持多粒度对比，但目前 KAD 只在**全局** `text_cls ↔ img_global` 做对比。可以扩展到更多粒度：

| 粒度 | 文本特征 | 图像特征 | 对比 loss |
|------|---------|---------|-----------|
| **全局** | text_cls [B, 768] | img_global [B, 768] | InfoNCE (已有) |
| **实体** | head/tail hidden [B, 768] | VG crop 细粒度 [B, 384] | InfoNCE |
| **短语** | phrase hidden [B, 768] | coarse object 粗粒度 [B, 384] | InfoNCE |

### 实现

```python
# 实体级对比: head_hidden ↔ pic_original_objects_
entity_loss = contrastive_loss(head_hidden, pic_original_objects_)

# 短语级对比: hidden_phrases ↔ pic_original_objects_
phrase_loss = contrastive_loss(hidden_phrases, pic_original_objects_)

# 总 loss
mgca_loss = con_loss + 0.5 * entity_loss + 0.3 * phrase_loss
```

### 优势

TMR 的 VG crops 就是为实体级对齐准备的——用 Grounded-SAM-2 裁剪出的实体区域天然对应文本中的 head/tail entity。这个对齐信号现在完全是浪费的。

### ⚠️ 局限性

**GSAM-2 裁剪本身已经做了一次实体级的图文对齐**。GroundingDINO 用 `"head entity . tail entity ."` 作为 text prompt 在图像中定位实体区域，这本质上就是一次显式的跨模态对齐。裁剪出的 VG crops 已经是对齐后的结果。

在这个基础上，MGCA 再用对比学习让 BERT hidden 和 VG crop 特征对齐，相当于把 GSAM-2 已经做完的对齐在特征层面再做一遍：

| 层面 | GSAM-2 对齐 | MGCA 额外做 |
|------|------------|-------------|
| **何时做** | 数据预处理（一次） | 每个训练 epoch |
| **对齐对象** | 文本 entity name ↔ 图像像素区域 | BERT hidden ↔ VG crop 特征 |
| **是否可以学习** | ❌ 静态裁剪 | ✅ 可以影响 encoder 参数 |

理论上 MGCA 能让 BERT 的 entity hidden state "主动向视觉特征靠拢"，但边际收益被大幅压缩：
1. GSAM-2 已经保证了 VG crops 和 entity 是配对的 — 不像 CLIP 那种海量噪声数据需要对比学习来清洗
2. TMR 主 loss 已经在用 VG crops 做分类了 — 模型已经间接学到了 entity 和 VG crop 的关联
3. **对比信号被严重稀释** — 对比学习擅长从噪声中找匹配，但 GSAM-2 已经把最难的 "找到 entity 在哪" 做掉了

**结论**：MGCA 不是无效，但效率不高。相比之下 MGAF 解决的是 GSAM-2 **做不了**的事情（训练后动态融合），推荐优先实现 MGAF。

---

## 5️⃣ MGDC — Modality Gap Disentanglement for Calibration

### 思路

不同关系对视觉的依赖程度不同：
- **视觉依赖高**：`/people/person/place_lived`（需要看图判断地点类型）
- **视觉依赖低**：`/people/person/place_of_birth`（文本隐含了出生地）

### 实现

对每个关系 r，统计训练集中 text-image 的模态 gap：
```
text_proto_r = mean({text_cls_i | relation=r})
img_proto_r = mean({img_global_i | relation=r})
gap_r = ||text_proto_r - img_proto_r||₂

# 测试时校准
confidence_r = 1 / (1 + gap_r)  # gap 大 → 置信度低
pred = logits * confidence_r    # 重新校准
```

### 与其他方案对比

| 方案 | 复杂度 | 预期收益 | 创新性 | 实现难度 |
|------|--------|---------|--------|---------|
| MGAF | ⭐⭐ | ⭐⭐⭐ | ⭐⭐⭐ | ⭐ |
| MGCA | ⭐⭐⭐ | ⭐⭐ | ⭐⭐ | ⭐⭐ |
| MGDC | ⭐ | ⭐⭐ | ⭐⭐⭐⭐ | ⭐ |

---

## 6️⃣ 实验计划

### Phase 1: Baseline (已跑完)
- TMR-ori + VG + Diff → **0.8878** ✅

### Phase 2: TMR-main ablation（进行中）
- TMR-main + VG+Diff+CVA + AttnMixup(0.1) + KAD=OFF → 待运行

### Phase 3: MGAF
- TMR-main + VG+Diff+CVA + AttnMixup + MGAF
- 预期：高于 Phase 2

### Phase 4: MGCA
- Phase 3 + 多粒度对比对齐
- 预期：进一步提升

### Phase 5: 消融分析
- 分别去掉每个模块，验证各自贡献
- 分析 gate 值 vs. 关系类型分布
