import logging
import torch
import numpy as np
from torch import nn, optim
from .base_model import SentenceRE
from torch.nn.functional import gelu,relu
from torch.nn import functional as F
from transformers.modeling_outputs import TokenClassifierOutput
from .kad import KAD

class SoftmaxNN(SentenceRE):
    """
    Softmax classifier for sentence-level relation extraction.
    标准 CE 分类头 (v4+, ROC 路线已废弃).
    """

    def __init__(self, sentence_encoder, num_class, use_entity_type=True):
        """
        Args:
            sentence_encoder: encoder for sentences
            num_class: number of classes
            use_entity_type: inject entity type embeddings into entity reps
        """
        super().__init__()
        self.sentence_encoder = sentence_encoder
        self.num_class = num_class
        self.use_entity_type = use_entity_type
        self.fc = nn.Linear(self.sentence_encoder.hidden_size, num_class)
        self.softmax = nn.Softmax(-1)
        self.drop = nn.Dropout()

        # KAD: MoCo + MMD (去掉 confidence 头，去掉 soft prompt)
        self.kad = KAD(text_dim=768, img_dim=768, proj_dim=256, temp=0.07)

    def infer(self, item):
        self.eval()
        item = self.sentence_encoder.tokenize(item)
        logits = self.forward(*item)
        logits = self.softmax(logits)
        score, pred = logits.max(-1)
        score = score.item()
        pred = pred.item()
        return self.id2rel[pred], score

    def forward(self, *args):
        """
        Args:
            args: 包含 token, att_mask, pos1, pos2, token_phrase, att_mask_phrase,
                  image_diff, image_ori, image_diff_objects, image_ori_objects, weights
                  共 11 个位置参数
        Return:
            logits, (B, N)
            rep, (B, H)
            con_loss: contrastive loss (scalar)
            mmd_loss: MMD alignment loss (scalar)
        """
        # Entity Type Injection: 默认 args[11]=entity_types, 通过 use_entity_type 控制
        if self.use_entity_type:
            encoder_args = args  # 12 个参数 (含 entity_types)
        else:
            encoder_args = args[:11]  # 11 个标准参数 (去掉 entity_types)

        rep, text_cls, img_feat, cva_score = self.sentence_encoder(*encoder_args)
        rep = self.drop(rep)

        logits = self.fc(rep)  # (B, N) 标准 CE 线性分类头

        # KAD: 对比学习 + MMD 模态对齐
        con_loss, mmd_loss = self.kad(text_cls, img_feat)

        return logits, rep, con_loss, mmd_loss, cva_score


class AttnMixupLayer(nn.Module):
    """
    AttnMixup: MHSA + Mixup 计算模块（来自 I2SRM 论文）
    - 队列管理在 SentenceRE 中，此处只做纯计算
    - MHSA: 当前 batch 与历史样本做自注意力 → 全局特征 rep_star
    - Mixup: rep 与 rep_star 做 Beta 插值 → 增强特征 rep_mixed
    """
    def __init__(self, feat_dim=768, mixup_alpha=0.2):
        super().__init__()
        self.feat_dim = feat_dim
        self.mixup_alpha = mixup_alpha

        # MHSA 参数 (Eq 8-10: r_ij = v^T tanh(W·H + b))
        self.attn_W = nn.Linear(feat_dim, feat_dim)
        self.attn_v = nn.Linear(feat_dim, 1)

    def forward(self, rep, rep_history=None):
        """
        Args:
            rep: [B, D] 当前 batch 特征
            rep_history: [K, D] 从队列采样的历史特征
        Returns:
            rep_star: [B, D] MHSA 全局注意力特征
            rep_mixed: [B, D] Mixup 插值增强特征
        """
        B = rep.size(0)

        # 拼接当前 batch + 历史样本
        if rep_history is not None and rep_history.size(0) > 0:
            H = torch.cat([rep, rep_history], dim=0)  # [B+K, D]
        else:
            H = rep

        # MHSA: 计算全局注意力权重 (单头)
        scores = self.attn_v(torch.tanh(self.attn_W(H))).squeeze(-1)  # [N]
        attn = F.softmax(scores, dim=-1)  # [N]

        # 全局加权和 → 广播到所有当前样本
        rep_global = (attn.unsqueeze(-1) * H).sum(dim=0)  # [D]
        rep_star = rep_global.unsqueeze(0).expand(B, -1)  # [B, D]

        # Mixup: rep 与 rep_star 做 Beta 插值
        if self.training and self.mixup_alpha > 0:
            lam = np.random.beta(self.mixup_alpha, self.mixup_alpha,
                                 size=(B, 1)).astype(np.float32)
            lam = torch.from_numpy(lam).to(rep.device)
            rep_mixed = lam * rep + (1 - lam) * rep_star
        else:
            rep_mixed = rep_star

        return rep_star, rep_mixed
