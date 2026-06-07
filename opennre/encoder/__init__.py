from __future__ import absolute_import
from __future__ import division
from __future__ import print_function


from .bert_encoder import TMR_RE
# 使用 transformers 库中的 BertModel，避免本地 modeling_bert 版本冲突
# from .modeling_bert import BertModel
# from .bert_encoder1 import BERTEncoder, BERTEntityEncoder
__all__ = [
    'TMR_RE',
]