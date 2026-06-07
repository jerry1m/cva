"""
Dense Knowledge Retrieval Module (方案1, v2)
==============================================
离线知识库构建 + 在线密集检索，替代传统 EL。

v2 变更:
1. 使用本地 BERT (bert-base-uncased) 替代 sentence_transformers，无需联网
2. 支持加载预构建的 knowledge_base_v2 (FAISS index + entity_db.json)
3. 与 build_knowledge_base.py 无缝衔接
"""

import os
import json
import logging
import numpy as np
from typing import List, Dict, Optional, Tuple

import torch
import torch.nn.functional as F

logger = logging.getLogger(__name__)


# ======================== 实体描述数据库 ========================

class EntityDescriptionDB:
    """
    实体描述数据库（轻量级内存版）
    存储 entity_name -> {description, frequency, relations, cooccurs, examples}
    从 knowledge_base_v2/entity_db.json 加载。
    """
    def __init__(self):
        self.entities: Dict[str, dict] = {}  # name -> metadata
    
    def add_from_json(self, json_path: str):
        """从 JSON 文件批量加载实体"""
        with open(json_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        for item in data:
            name = item.get("name", "")
            if name:
                self.entities[name] = item
        logger.info(f"Loaded {len(self.entities)} entities from {json_path}")
    
    def get(self, name: str) -> Optional[dict]:
        return self.entities.get(name)
    
    def __len__(self):
        return len(self.entities)
    
    @classmethod
    def load(cls, path: str):
        db = cls()
        db.add_from_json(path)
        return db


# ======================== 本地 BERT 编码器 ========================

class LocalBERTEncoder:
    """
    本地 BERT 编码器，与 build_knowledge_base.py 中的 BERTEncoder 保持一致。
    使用 bert-base-uncased，取 [CLS] 向量作为文本表示。
    无需联网，无需下载额外模型。
    """
    def __init__(self, model_path: str = "", device: str = "cpu"):
        if not model_path:
            # 自动查找项目根目录下的 bert-base-uncased
            script_dir = os.path.dirname(os.path.abspath(__file__))
            project_root = os.path.abspath(os.path.join(script_dir, '..', '..'))
            model_path = os.path.join(project_root, '..', 'bert-base-uncased')
            # 也尝试 PRNet 根目录
            if not os.path.exists(model_path):
                model_path = os.path.join(os.path.dirname(project_root), 'bert-base-uncased')
            if not os.path.exists(model_path):
                model_path = '/home/luguanghui/PRNet/TMR/bert-base-uncased'
        
        self.model_path = model_path
        self.device = device
        self.tokenizer = None
        self.model = None
        self._lazy_load()
    
    def _lazy_load(self):
        from transformers import BertTokenizer, BertModel
        if self.tokenizer is None:
            logger.info(f"Loading BERT from {self.model_path}")
            self.tokenizer = BertTokenizer.from_pretrained(self.model_path)
            self.model = BertModel.from_pretrained(
                self.model_path, output_hidden_states=False
            ).to(self.device)
            self.model.eval()
    
    def encode(self, texts: List[str], batch_size: int = 128) -> np.ndarray:
        """编码文本列表为 [CLS] 向量 (L2 归一化)"""
        self._lazy_load()
        all_embs = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            enc = self.tokenizer(batch, padding=True, truncation=True,
                                 max_length=64, return_tensors='pt')
            enc = {k: v.to(self.device) for k, v in enc.items()}
            with torch.no_grad():
                cls_vec = self.model(**enc).last_hidden_state[:, 0, :].cpu().numpy()
            all_embs.append(cls_vec)
        embs = np.concatenate(all_embs, axis=0)
        norms = np.linalg.norm(embs, axis=1, keepdims=True)
        norms = np.where(norms < 1e-12, 1.0, norms)
        return embs / norms


# ======================== 密集知识检索器 (v2) ========================

class DenseKnowledgeRetriever:
    """
    密集知识检索器 (v2)
    
    功能:
    1. 加载预构建的 v2 知识库 (FAISS index + entity_db.json)
    2. 使用本地 BERT 编码查询 (无需 sentence_transformers)
    3. 上下文感知查询 + Top-K 检索
    
    用法:
        retriever = DenseKnowledgeRetriever.load_v2("output/knowledge_base_v2")
        results = retriever.search("Trump", context_window="president")
    """
    def __init__(self, device: str = "cpu"):
        self.device = device
        self.encoder = None  # LocalBERTEncoder
        self.faiss_index = None
        self.id_to_entity: Dict[int, dict] = {}  # vector_id -> entity metadata
        self.name_to_id: Dict[str, int] = {}  # entity_name -> vector_id
        self.dimension = 0
    
    @classmethod
    def load_v2(cls, kb_dir: str = "output/knowledge_base_v3",
                device: str = "cpu") -> "DenseKnowledgeRetriever":
        """
        加载预构建的 v2 知识库
        Args:
            kb_dir: 知识库目录 (含 knowledge.index, id_to_entity.json, entity_db.json)
            device: 推理设备
        Returns:
            DenseKnowledgeRetriever 实例，已加载索引和编码器
        """
        import faiss
        
        retriever = cls(device=device)
        
        # 加载 FAISS 索引
        idx_path = os.path.join(kb_dir, 'knowledge.index')
        if not os.path.exists(idx_path):
            raise FileNotFoundError(f"FAISS index not found: {idx_path}")
        retriever.faiss_index = faiss.read_index(idx_path)
        retriever.dimension = retriever.faiss_index.d
        logger.info(f"Loaded FAISS index: {retriever.faiss_index.ntotal} vectors, dim={retriever.dimension}")
        
        # 加载 ID -> 实体映射
        meta_path = os.path.join(kb_dir, 'id_to_entity.json')
        if os.path.exists(meta_path):
            with open(meta_path, 'r') as f:
                raw = json.load(f)
            retriever.id_to_entity = {int(k): v for k, v in raw.items()}
            # 构建 name -> id 索引
            for vid, meta in retriever.id_to_entity.items():
                name = meta.get('name', '')
                if name:
                    retriever.name_to_id[name] = vid
            logger.info(f"Loaded {len(retriever.name_to_id)} entity name mappings")
        
        # 初始化本地 BERT 编码器
        retriever.encoder = LocalBERTEncoder(device=device)
        
        return retriever
    
    def search(self, query: str, top_k: int = 5,
               context_window: str = "",
               threshold: float = 0.3) -> List[dict]:
        """
        检索 Top-K 知识条目
        Args:
            query: 查询文本（一般为实体 mention）
            context_window: 局部上下文窗口文本
            top_k: 返回的最相似结果数
            threshold: 相似度硬过滤阈值
        Returns:
            [{name, desc, frequency, weight}, ...]
            注意: 不含 relation 信息，防止标签泄露。
        """
        if self.faiss_index is None:
            logger.error("FAISS index not loaded!")
            return []
        
        # 构造查询文本
        if context_window:
            full_query = f"{query} mentioned in: {context_window[:100]}"
        else:
            full_query = query
        
        query_vec = self.encoder.encode([full_query])
        
        scores, indices = self.faiss_index.search(query_vec.astype(np.float32), top_k)
        
        results = []
        for score, idx in zip(scores[0], indices[0]):
            if score < threshold:
                continue
            idx = int(idx)
            meta = self.id_to_entity.get(idx, {})
            results.append({
                "name": meta.get("name", ""),
                "desc": meta.get("description", ""),
                "frequency": meta.get("frequency", 0),
                "weight": float(score),
            })
        
        return results
    
    def lookup(self, entity_name: str) -> Optional[dict]:
        """
        精确名称查找（快速路径，无需编码）
        """
        vid = self.name_to_id.get(entity_name)
        if vid is None:
            return None
        meta = self.id_to_entity.get(vid, {})
        return {
            "name": meta.get("name", ""),
            "desc": meta.get("description", ""),
            "frequency": meta.get("frequency", 0),
            "weight": 1.0,
        }


# ======================== 与 DataLoader 的接口 ========================

class KnowledgeAugmentedDataProcessor:
    """
    知识增强数据处理器 (v2)
    
    在 DataLoader 阶段为每个样本附加检索到的知识信息。
    
    v2 改进:
    - 预热型 (warmup): 初始化时预编码全部实体名称，避免逐样本 BERT 推理
    - 快速路径: 精确名称匹配直接返回，仅 OOV 实体触发 FAISS 检索
    - 缓存机制: 避免重复检索
    
    用法:
        retriever = DenseKnowledgeRetriever.load_v2("output/knowledge_base_v2")
        processor = KnowledgeAugmentedDataProcessor(retriever)
        knowledge = processor.process_sample(sample)
    """
    def __init__(self, retriever: DenseKnowledgeRetriever,
                 cache_path: str = "",
                 use_warmup: bool = True):
        self.retriever = retriever
        self.cache_path = cache_path
        self.cache: Dict[str, list] = {}
        self._name_lookup_cache: Dict[str, list] = {}  # name -> knowledge
        
        # 加载磁盘缓存
        if cache_path and os.path.exists(cache_path):
            with open(cache_path, 'r') as f:
                self.cache = json.load(f)
            logger.info(f"Loaded knowledge cache: {len(self.cache)} entries from {cache_path}")
        
        # 预热: 预编码所有已知实体名称 → 可快速精确匹配
        if use_warmup and retriever.name_to_id:
            logger.info(f"Warming up with {len(retriever.name_to_id)} known entities...")
            for name in retriever.name_to_id:
                result = retriever.lookup(name)
                if result:
                    self._name_lookup_cache[name] = [result]
            logger.info(f"Warmup done: {len(self._name_lookup_cache)} entities cached")
    
    def save_cache(self):
        if not self.cache_path:
            return
        os.makedirs(os.path.dirname(self.cache_path), exist_ok=True)
        with open(self.cache_path, 'w') as f:
            json.dump(self.cache, f, ensure_ascii=False, indent=2)
        logger.info(f"Knowledge cache saved: {len(self.cache)} entries")
    
    def get_knowledge(self, mention: str) -> List[dict]:
        """
        为单个 mention 获取知识（快速路径 + FAISS 回退）
        
        策略:
        1. 先在预热缓存中精确匹配 → O(1) 返回
        2. 未命中时，使用 FAISS 近似检索 → 可处理拼写变体
        """
        # 快速路径: 精确名称匹配
        if mention in self._name_lookup_cache:
            return self._name_lookup_cache[mention]
        
        # 缓存检查
        cache_key = mention
        if cache_key in self.cache:
            return self.cache[cache_key]
        
        # FAISS 回退检索
        results = self.retriever.search(
            query=mention,
            top_k=3,
            threshold=0.3,
        )
        self.cache[cache_key] = results
        return results
    
    def process_sample(self, sample: dict) -> dict:
        """
        为单个数据样本附加知识
        sample 包含: h(头实体), t(尾实体)
        Returns:
            {"knowledge_h": [...], "knowledge_t": [...]}
        """
        mention_h = sample.get('h', {}).get('name', '')
        mention_t = sample.get('t', {}).get('name', '')
        
        knowledge_h = self.get_knowledge(mention_h)
        knowledge_t = self.get_knowledge(mention_t)
        
        return {
            "knowledge_h": knowledge_h,
            "knowledge_t": knowledge_t,
        }
