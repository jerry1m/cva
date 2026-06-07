"""
Knowledge Augmentation module for TMR-RE.
Includes dense knowledge retrieval and entity description indexing.
"""

import importlib
import os

# 延迟加载 dense_knowledge 模块（避免 seqeval 等依赖冲突）
_dk_mod = None

def _get_dk():
    global _dk_mod
    if _dk_mod is None:
        _dk_path = os.path.join(os.path.dirname(__file__), 'dense_knowledge.py')
        _spec = importlib.util.spec_from_file_location('dense_knowledge', _dk_path)
        _dk_mod = importlib.util.module_from_spec(_spec)
        _spec.loader.exec_module(_dk_mod)
    return _dk_mod

def __getattr__(name):
    if name in ('DenseKnowledgeRetriever', 'KnowledgeAugmentedDataProcessor', 'EntityDescriptionDB'):
        return getattr(_get_dk(), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

__all__ = ['DenseKnowledgeRetriever', 'KnowledgeAugmentedDataProcessor', 'EntityDescriptionDB']
