"""
Relation Semantic Encoder (ROC).
Loads relation descriptions from JSON and encodes them into fixed BERT embeddings
for cosine-similarity-based retrieval.
"""

import json
import os
import torch
import torch.nn as nn
from torch.nn import functional as F

# ── 从 JSON 加载关系描述 ──
_DESC_PATH = os.path.join(os.path.dirname(__file__), '../../data/relation_descriptions.json')
with open(_DESC_PATH) as f:
    RELATION_DESCRIPTIONS = json.load(f)


def encode_relation_descriptions(bert_model, tokenizer, rel2id, device=None, max_length=64):
    """
    Encode all relation descriptions into fixed BERT [CLS] embeddings.

    Args:
        bert_model: HuggingFace BertModel (pre-trained, NOT fine-tuned)
        tokenizer: BertTokenizer
        rel2id: dict mapping relation name -> id
        device: torch device
        max_length: max tokenization length for descriptions

    Returns:
        rel_embeddings: torch.Tensor [num_rel, 768], frozen BERT [CLS] embeddings
    """
    bert_model.eval()
    num_rel = len(rel2id)
    id2rel = {v: k for k, v in rel2id.items()}

    embeds = []
    with torch.no_grad():
        for i in range(num_rel):
            rel_name = id2rel[i]
            desc = RELATION_DESCRIPTIONS.get(rel_name, rel_name)  # fallback to raw name
            tokens = tokenizer(
                desc,
                return_tensors='pt',
                padding=True,
                truncation=True,
                max_length=max_length
            )
            if device is not None:
                tokens = {k: v.to(device) for k, v in tokens.items()}
            output = bert_model(**tokens)
            cls_vec = output.last_hidden_state[:, 0, :]  # [1, 768]
            embeds.append(cls_vec)

    return torch.cat(embeds, dim=0)  # [num_rel, 768]


class RelationSemanticEncoder(nn.Module):
    """
    Encodes relation descriptions into fixed semantic embeddings.
    Used as the classification weight matrix in cosine-similarity retrieval.

    Args:
        rel_embeddings: frozen [num_rel, 768] from BERT
        temperature: scaling factor for logits
        proj_dim: project rep to this dim before cosine (default 768)
    """
    def __init__(self, rel_embeddings, temperature=1.0, proj_dim=768):
        super().__init__()
        self.num_rel = rel_embeddings.size(0)
        self.temperature = temperature

        # Frozen relation description embeddings
        self.register_buffer('rel_embeddings', rel_embeddings)  # [N, 768]

        # Learned projection: rep (1536) → rel space (768)
        # Single Linear is sufficient — MLP projection experiments (v6) showed no improvement.
        self.proj = nn.Linear(1536, proj_dim)

    def forward(self, rep):
        """
        Args:
            rep: [B, 1536] encoder output
        Returns:
            logits: [B, N] cosine similarity * temperature
        """
        # Project rep into relation embedding space
        rep_proj = F.normalize(self.proj(rep), p=2, dim=-1)  # [B, 768]
        rel_norm = F.normalize(self.rel_embeddings, p=2, dim=-1)  # [N, 768]

        # Cosine similarity logits
        logits = torch.mm(rep_proj, rel_norm.t())  # [B, N]
        logits = logits * self.temperature

        return logits
