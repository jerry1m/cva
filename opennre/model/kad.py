"""
Knowledge-Aware Discriminator (KAD) — v2
- InfoNCE + MoCo 动量编码器 + 跨批次特征队列
- MMD 模态对齐（替代 GRL 对抗训练）
- 可训练置信度（梯度回传 + 无 L2 惩罚，防坍缩）
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


@torch.no_grad()
def _dequeue_and_enqueue(queue, queue_ptr, feat, queue_size):
    """FIFO 环形队列"""
    B = feat.size(0)
    ptr = queue_ptr.item()
    end = min(ptr + B, queue_size)
    put_len = end - ptr
    queue[ptr:end] = feat[:put_len]
    if put_len < B:
        remaining = B - put_len
        queue[0:remaining] = feat[put_len:]
        queue_ptr[0] = remaining
    else:
        queue_ptr[0] = end if end < queue_size else 0


def mmd_rbf_loss(x, y):
    """
    Multi-scale RBF MMD loss
    直接度量两组特征分布的差异，无需对抗训练
    """
    sigmas = [0.1, 0.5, 1.0, 2.0, 5.0]
    loss = 0.0
    for sigma in sigmas:
        gamma = 1.0 / (2.0 * sigma ** 2)
        xx = torch.exp(-gamma * torch.cdist(x, x, p=2))
        yy = torch.exp(-gamma * torch.cdist(y, y, p=2))
        xy = torch.exp(-gamma * torch.cdist(x, y, p=2))
        loss += xx.mean() + yy.mean() - 2.0 * xy.mean()
    return loss / len(sigmas)


class KAD(nn.Module):
    """
    Knowledge-Aware Discriminator — v2 (simplified)
    保留: MoCo 动量编码器 + InfoNCE + MMD 模态对齐
    去掉: 可训练置信度（证明会坍缩，std≈0.005）
    """
    def __init__(self, text_dim=768, img_dim=768, proj_dim=256, temp=0.07,
                 queue_size=1024, momentum=0.999):
        super().__init__()
        self.temp = temp
        self.queue_size = queue_size
        self.momentum = momentum

        # ========== 在线投影头（梯度更新） ==========
        self.text_proj = nn.Linear(text_dim, proj_dim)
        self.img_proj = nn.Linear(img_dim, proj_dim)

        # ========== 动量投影头（EMA 更新，无梯度） ==========
        self.text_proj_m = nn.Linear(text_dim, proj_dim)
        self.img_proj_m = nn.Linear(img_dim, proj_dim)
        self._init_momentum()

        # ========== 跨批次特征队列（存储动量特征） ==========
        self.register_buffer(
            'text_queue',
            F.normalize(torch.randn(queue_size, proj_dim), p=2, dim=-1)
        )
        self.register_buffer(
            'img_queue',
            F.normalize(torch.randn(queue_size, proj_dim), p=2, dim=-1)
        )
        self.register_buffer('queue_ptr', torch.zeros(1, dtype=torch.long))

        self._init_weights()

    # ---------- 初始化 ----------

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                m.weight.data.normal_(mean=0.0, std=0.02)
                if m.bias is not None:
                    m.bias.data.zero_()

    def _init_momentum(self):
        """动量编码器 = 在线编码器（冻结）"""
        for p_m, p_q in zip(
            self.text_proj_m.parameters(), self.text_proj.parameters()
        ):
            p_m.data.copy_(p_q.data)
            p_m.requires_grad = False
        for p_m, p_q in zip(
            self.img_proj_m.parameters(), self.img_proj.parameters()
        ):
            p_m.data.copy_(p_q.data)
            p_m.requires_grad = False

    # ---------- MoCo 动量更新 ----------

    @torch.no_grad()
    def _momentum_update(self):
        """θ_m = momentum * θ_m + (1 - momentum) * θ_q"""
        for p_m, p_q in zip(
            self.text_proj_m.parameters(), self.text_proj.parameters()
        ):
            p_m.data = self.momentum * p_m.data + (1.0 - self.momentum) * p_q.data
        for p_m, p_q in zip(
            self.img_proj_m.parameters(), self.img_proj.parameters()
        ):
            p_m.data = self.momentum * p_m.data + (1.0 - self.momentum) * p_q.data

    # ---------- InfoNCE 对比损失 ----------

    def info_nce_loss(self, text_feat, img_feat):
        """
        MoCo-style InfoNCE:
        - query:  在线编码器当前特征
        - keys:   队列中的动量特征 + 当前在线特征
        正样本: (text_i, img_i) 配对
        """
        B = text_feat.size(0)
        img_queue = self.img_queue.clone().detach()
        text_queue = self.text_queue.clone().detach()

        img_all = torch.cat([img_feat, img_queue], dim=0)    # [B+Q, D]
        text_all = torch.cat([text_feat, text_queue], dim=0)

        sim_t2i = torch.mm(text_feat, img_all.T) / self.temp   # [B, B+Q]
        sim_i2t = torch.mm(img_feat, text_all.T) / self.temp   # [B, B+Q]

        labels = torch.arange(B, device=text_feat.device, dtype=torch.long)
        loss_t2i = F.cross_entropy(sim_t2i, labels)
        loss_i2t = F.cross_entropy(sim_i2t, labels)

        return (loss_t2i + loss_i2t) / 2.0

    # ---------- MMD 模态对齐（替代 GRL 对抗） ----------

    def mmd_alignment_loss(self, text_feat, img_feat):
        """MMD 直接度量分布差异（无对抗不稳定）"""
        return mmd_rbf_loss(text_feat, img_feat)

    # ---------- 前向 ----------

    def forward(self, text_cls, img_feat):
        """
        Args:
            text_cls: [B, text_dim] BERT [CLS]
            img_feat: [B, img_dim]  图像全局特征
        Returns:
            con_loss: InfoNCE 对比损失 (scalar)
            mmd_loss: MMD 模态对齐损失 (scalar)
        """
        # 在线编码
        text_proj = self.text_proj(text_cls)
        img_proj = self.img_proj(img_feat)
        text_norm = F.normalize(text_proj, p=2, dim=-1)
        img_norm = F.normalize(img_proj, p=2, dim=-1)

        # InfoNCE 对比损失
        con_loss = self.info_nce_loss(text_norm, img_norm)

        # MMD 模态对齐
        mmd_loss = self.mmd_alignment_loss(text_norm, img_norm)

        # 动量更新（仅训练阶段）
        if self.training:
            with torch.no_grad():
                text_proj_m = self.text_proj_m(text_cls)
                img_proj_m = self.img_proj_m(img_feat)
                text_norm_m = F.normalize(text_proj_m, p=2, dim=-1)
                img_norm_m = F.normalize(img_proj_m, p=2, dim=-1)
                _dequeue_and_enqueue(
                    self.text_queue, self.queue_ptr, text_norm_m, self.queue_size
                )
                _dequeue_and_enqueue(
                    self.img_queue, self.queue_ptr, img_norm_m, self.queue_size
                )
            self._momentum_update()

        return con_loss, mmd_loss
