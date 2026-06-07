"""
KDIP: Knowledge-aware Dense retrieval + Integrated Prompts (方案1+方案2)
========================================================================
融合密集知识检索与连续软提示的知识注入模块。

核心组件:
1. SoftPromptInjector — 可学习的连续提示向量，注入 BERT Embedding 层
2. KDIP — 顶层模块: 知识检索权重门控 + 软提示调制 + 与 KAD 的协同
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import logging
from typing import Optional, List, Dict

logger = logging.getLogger(__name__)


class SoftPromptInjector(nn.Module):
    """
    连续软提示注入器 (方案2)
    ===========================
    在 BERT 的 inputs_embeds 层插入可学习的提示向量。
    
    设计:
    - P_subj:  主语角色提示 [num_slots, hidden_dim]
    - P_obj:   宾语角色提示 [num_slots, hidden_dim]
    - P_cue:   关系先验提示 [num_slots, hidden_dim]
    
    初始化策略: 用 BERT 编码典型知识短语的均值作为初始值，
    方差控制在 1e-3 防止初期梯度爆炸。
    """
    def __init__(self, hidden_dim: int = 768, num_slots: int = 4,
                 init_phrase_ids: Optional[torch.Tensor] = None,
                 bert_tokenizer=None, bert_model=None,
                 dropout: float = 0.1):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_slots = num_slots
        self.total_prompts = num_slots * 3  # subj + obj + cue
        
        # 创建可学习的提示向量
        if init_phrase_ids is not None and bert_model is not None:
            # 用 BERT 编码典型短语作为初始化
            with torch.no_grad():
                outputs = bert_model(input_ids=init_phrase_ids)
                init_embeds = outputs.last_hidden_state.mean(dim=1)  # [3, hidden_dim]
            init_val = init_embeds.unsqueeze(1).expand(-1, num_slots, -1).reshape(-1, hidden_dim)
            init_val = init_val + 0.001 * torch.randn_like(init_val)  # 加小噪声
        else:
            # 默认: 小随机初始化
            init_val = 0.02 * torch.randn(self.total_prompts, hidden_dim)
        
        self.prompt_vectors = nn.Parameter(init_val)
        self.prompt_dropout = nn.Dropout(dropout)
        
        # 位置编码偏移 (与原始序列的位置编码不同)
        self.register_buffer('position_offset', torch.zeros(1))
        
        logger.info(f"SoftPromptInjector: {self.total_prompts} prompts, "
                    f"hidden_dim={hidden_dim}, dropout={dropout}")
    
    def forward(self, inputs_embeds: torch.Tensor,
                attention_mask: torch.Tensor,
                position_ids: Optional[torch.Tensor] = None,
                entity_positions: Optional[torch.Tensor] = None
                ) -> tuple:
        """
        在 inputs_embeds 中注入软提示
        Args:
            inputs_embeds: [B, L, D] BERT 输入嵌入
            attention_mask: [B, L] 注意力掩码
            position_ids: [B, L] 位置 ID (可选)
            entity_positions: [B, 2] 实体位置 (pos1, pos2) — MRE 专属修正
        Returns:
            new_embeds: [B, L+prompt_slots, D] 注入后的嵌入
            new_mask: [B, L+prompt_slots] 扩展后的掩码
            new_positions: [B, L+prompt_slots] 修正后的位置 ID
            entity_positions_corrected: [B, 2] 修正后的实体位置
        """
        B, L, D = inputs_embeds.shape
        prompts = self.prompt_dropout(self.prompt_vectors)  # [3*ns, D]
        
        # 展平提示向量并扩展 batch
        # prompts shape: [total_prompts, D] -> [B, total_prompts, D]
        prompt_embeds = prompts.unsqueeze(0).expand(B, -1, -1)
        
        # 拼接: [CLS] + prompts + 原始序列
        new_embeds = torch.cat([inputs_embeds[:, :1, :],   # [CLS]
                                 prompt_embeds,              # 提示向量
                                 inputs_embeds[:, 1:, :]],   # 原始序列其余部分
                                dim=1)  # [B, 1+total_prompts+L-1, D]
        
        # 扩展 attention_mask: 提示槽位全置 1
        prompt_mask = torch.ones(B, self.total_prompts, device=attention_mask.device)
        new_mask = torch.cat([attention_mask[:, :1],   # [CLS]
                               prompt_mask,             # 提示
                               attention_mask[:, 1:]],  # 原始序列
                              dim=1)  # [B, 1+total_prompts+L-1]
        
        # 位置编码修正
        if position_ids is not None:
            # 提示槽位分配独立位置编码 (从 0 开始)
            prompt_pos = torch.arange(self.total_prompts, device=position_ids.device)
            prompt_pos = prompt_pos.unsqueeze(0).expand(B, -1)
            # 原始文本位置从 total_prompts 开始顺延
            shifted_pos = position_ids[:, 1:] + self.total_prompts
            new_positions = torch.cat([position_ids[:, :1],   # [CLS] 位置不变
                                        prompt_pos,            # 提示位置
                                        shifted_pos],          # 序列偏移
                                       dim=1)
        else:
            new_positions = None
        
        # 实体位置修正 (MRE 专属)
        corrected_entity_pos = None
        if entity_positions is not None:
            # pos1, pos2 各加 total_prompts (因为提示插入在 [CLS] 之后)
            corrected_entity_pos = entity_positions + self.total_prompts
        
        return new_embeds, new_mask, new_positions, corrected_entity_pos


class KnowledgeGatedFusion(nn.Module):
    """
    知识感知门控融合
    将 FAISS 检索权重与 KAD 图文对齐置信度做加权融合。
    检索权重是连续值，避免了传统 EL 的 0/1 硬截断。
    """
    def __init__(self, hidden_dim: int = 768, proj_dim: int = 256):
        super().__init__()
        # 检索权重 → 调制系数 α
        self.retrieval_proj = nn.Sequential(
            nn.Linear(proj_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1),
            nn.Sigmoid(),
        )
        # KAD 置信度 → 调制系数 β
        self.confidence_proj = nn.Sequential(
            nn.Linear(1, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1),
            nn.Sigmoid(),
        )
        # 融合门控: 输入是 [retrieval_weight, kad_conf] → [B, 2]
        self.gate = nn.Linear(2, 1)
    
    def forward(self, rep: torch.Tensor,
                retrieval_weight: torch.Tensor,
                kad_conf: torch.Tensor) -> torch.Tensor:
        """
        门控融合
        Args:
            rep: [B, D] 融合特征
            retrieval_weight: [B, 1] 检索权重 (FAISS 相似度聚合)
            kad_conf: [B, 1] KAD 图文对齐置信度
        Returns:
            gated_rep: [B, D] 门控调制后的特征
        """
        # 融合门控值
        gate_input = torch.cat([retrieval_weight, kad_conf], dim=-1)  # [B, 2]
        gate_val = torch.sigmoid(self.gate(gate_input))  # [B, 1]
        
        # 特征调制
        gated_rep = rep * (1.0 + gate_val)
        
        return gated_rep


class KDIP(nn.Module):
    """
    KDIP: Knowledge-aware Dense retrieval + Integrated Prompts
    ==========================================================
    融合以下组件的顶层模块：
    1. SoftPromptInjector — BERT 连续软提示注入
    2. KnowledgeGatedFusion — 检索权重 + KAD 置信度的门控融合
    3. 与 KAD 的 MoCo 对比学习协同
    
    使用方式:
    - 在 forward 阶段, 先调用 inject_prompts() 修改 inputs_embeds
    - 然后通过 gated_fusion() 融合知识权重与 KAD 置信度
    """
    def __init__(self, hidden_dim: int = 768, proj_dim: int = 256,
                 num_prompt_slots: int = 4,
                 init_phrase_ids: Optional[torch.Tensor] = None,
                 bert_tokenizer=None, bert_model=None,
                 prompt_dropout: float = 0.1,
                 use_retrieval: bool = True,
                 use_soft_prompts: bool = True):
        super().__init__()
        
        self.use_retrieval = use_retrieval
        self.use_soft_prompts = use_soft_prompts
        
        # 软提示注入器
        if use_soft_prompts:
            self.prompt_injector = SoftPromptInjector(
                hidden_dim=hidden_dim,
                num_slots=num_prompt_slots,
                init_phrase_ids=init_phrase_ids,
                bert_tokenizer=bert_tokenizer,
                bert_model=bert_model,
                dropout=prompt_dropout,
            )
        
        # 知识门控融合
        if use_retrieval:
            self.knowledge_fusion = KnowledgeGatedFusion(
                hidden_dim=hidden_dim,
                proj_dim=proj_dim,
            )
            # 知识检索权重编码器 (将 Top-K 检索结果聚合为单向量)
            self.retrieval_agg = nn.Sequential(
                nn.Linear(proj_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, 1),
            )
        
        # 可选: KDIP 辅助损失权重
        self.kdip_loss_weight = nn.Parameter(torch.tensor(0.01))
        
        logger.info(f"KDIP module initialized: use_retrieval={use_retrieval}, "
                    f"use_soft_prompts={use_soft_prompts}, "
                    f"num_prompt_slots={num_prompt_slots}")
    
    def inject_prompts(self, inputs_embeds, attention_mask, position_ids=None,
                       entity_positions=None):
        """注入软提示 (如果启用)"""
        if not self.use_soft_prompts:
            return inputs_embeds, attention_mask, position_ids, entity_positions
        
        return self.prompt_injector(
            inputs_embeds, attention_mask, position_ids, entity_positions
        )
    
    def gated_fusion(self, rep, retrieval_weight=None, kad_conf=None):
        """门控融合 (如果启用检索)"""
        if not self.use_retrieval or retrieval_weight is None or kad_conf is None:
            return rep
        
        return self.knowledge_fusion(rep, retrieval_weight, kad_conf)
    
    def forward(self, rep, retrieval_weight=None, kad_conf=None):
        """
        KDIP 前向
        Args:
            rep: [B, D] 融合特征
            retrieval_weight: [B, 1] 检索权重 (可选)
            kad_conf: [B, 1] KAD 置信度
        Returns:
            gated_rep: [B, D] 门控调制后的特征
            aux_loss: scalar KDIP 辅助损失
        """
        if self.use_retrieval and retrieval_weight is not None and kad_conf is not None:
            gated_rep = self.gated_fusion(rep, retrieval_weight, kad_conf)
            
            # 辅助损失: 鼓励门控值多样化 (防坍缩)
            gate_input = torch.cat([retrieval_weight, kad_conf], dim=-1)
            gate_val = torch.sigmoid(self.knowledge_fusion.gate(gate_input))
            aux_loss = -0.01 * gate_val.std()
        else:
            gated_rep = rep
            aux_loss = torch.tensor(0.0, device=rep.device)
        
        return gated_rep, aux_loss
