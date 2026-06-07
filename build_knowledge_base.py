
"""
知识库构建脚本 (v2 — 数据自身上下文增强)
不再依赖外部百科 API，从数据自身的上下文句子中提取实体描述。
"""

import os, json, logging, numpy as np
from collections import defaultdict, Counter
from typing import List

logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
logger = logging.getLogger(__name__)


def load_data(data_path: str) -> List[dict]:
    import ast
    samples = []
    with open(data_path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line: continue
            try:
                samples.append(ast.literal_eval(line))
            except Exception as e:
                logger.warning(f'Skip: {e}')
    logger.info(f'Loaded {len(samples)} from {data_path}')
    return samples


def extract_entity_info(samples: List[dict]) -> dict:
    info = defaultdict(lambda: {
        'name': '', 'frequency': 0, 'role_head': 0, 'role_tail': 0,
        'relations': Counter(), 'co_occur': set(), 'sentences': [],
    })
    for s in samples:
        hn = s.get('h', {}).get('name', '')
        tn = s.get('t', {}).get('name', '')
        rel = s.get('relation', '')
        sent = ' '.join(s.get('token', []))
        if hn:
            i = info[hn]; i['name'] = hn; i['frequency'] += 1
            i['role_head'] += 1; i['relations'][rel] += 1
            if tn: i['co_occur'].add(tn)
            i['sentences'].append((sent, rel, 'head'))
        if tn:
            i = info[tn]; i['name'] = tn; i['frequency'] += 1
            i['role_tail'] += 1; i['relations'][rel] += 1
            if hn: i['co_occur'].add(hn)
            i['sentences'].append((sent, rel, 'tail'))
    logger.info(f'Extracted {len(info)} entities')
    return dict(info)


def build_description(name: str, info: dict, max_sents: int = 2) -> str:
    """
    构建实体描述 — 仅含词汇级信息（频率、角色、共现实体），无关系标签。
    防止 KDIP 引入标签泄露（test 时通过知识库间接看到 train 的关系分布）。
    """
    freq = info['frequency']
    co_list = sorted(info['co_occur'])[:8]
    co_str = ', '.join(co_list) if co_list else 'none'

    if freq == 1:
        return f'{name} is an entity appearing once in the training data.'

    parts = [f'{name} is a named entity appearing {freq} times in the training data.']
    parts.append(f'Appears as head {info["role_head"]}x, tail {info["role_tail"]}x.')
    if co_list: parts.append(f'Co-occurs with: {co_str}.')

    seen, n = set(), 0
    for sent, rel, role in info['sentences']:
        clean = sent.strip()
        if clean and clean not in seen and n < max_sents:
            seen.add(clean)
            if len(clean) > 120: clean = clean[:120] + '...'
            marker = '<<' if role == 'head' else '>>'
            parts.append(f'Example: "{clean}" (as {marker}{name}{marker}).')
            n += 1
    return ' '.join(parts)


def build_entity_db(entity_info: dict, out_dir: str = 'output/knowledge_base_v3') -> str:
    """
    v3: 移除 relation_hints，仅保留词汇级实体信息。
    输出目录改为 knowledge_base_v3 以区分旧版。
    """
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, 'entity_db.json')
    ents = []
    for name, info in entity_info.items():
        desc = build_description(name, info)
        ents.append({
            'name': name, 'description': desc, 'frequency': info['frequency'],
            'role_head': info['role_head'], 'role_tail': info['role_tail'],
            'co_occur': list(info['co_occur'])[:10],
        })
    with open(path, 'w') as f:
        json.dump(ents, f, ensure_ascii=False, indent=2)
    logger.info(f'Saved {len(ents)} entities to {path}')
    return path


class BERTEncoder:
    def __init__(self, bert_path=None):
        import torch, transformers
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        if bert_path is None:
            cand = os.path.join(os.path.dirname(__file__), '../../bert-base-uncased')
            if os.path.exists(cand):
                bert_path = cand
            else:
                bert_path = '/home/luguanghui/PRNet/TMR/bert-base-uncased'
        self.tokenizer = transformers.BertTokenizer.from_pretrained(bert_path)
        self.model = transformers.BertModel.from_pretrained(bert_path)
        self.model.to(self.device).eval()

    def encode(self, texts, batch_size=64):
        import torch
        from tqdm import tqdm
        all_embs = []
        batches = [texts[i:i+batch_size] for i in range(0, len(texts), batch_size)]
        with torch.no_grad():
            for batch in tqdm(batches):
                enc = self.tokenizer(batch, padding=True, truncation=True,
                                     max_length=64, return_tensors='pt')
                enc = {k: v.to(self.device) for k, v in enc.items()}
                cls_vec = self.model(**enc).last_hidden_state[:, 0, :].cpu().numpy()
                all_embs.append(cls_vec)
        embs = np.concatenate(all_embs, axis=0)
        return embs / (np.linalg.norm(embs, axis=1, keepdims=True) + 1e-12)


def build_faiss_index(db_path: str, out_dir: str = 'output/knowledge_base_v3'):
    import faiss
    with open(db_path) as f:
        entities = json.load(f)
    descs = [e['description'] for e in entities]
    logger.info(f'Encoding {len(descs)} descriptions...')
    encoder = BERTEncoder()
    embs = encoder.encode(descs)
    index = faiss.IndexFlatIP(embs.shape[1])
    index.add(embs.astype(np.float32))
    logger.info(f'FAISS index: {index.ntotal} vectors, dim={embs.shape[1]}')
    os.makedirs(out_dir, exist_ok=True)
    faiss.write_index(index, os.path.join(out_dir, 'knowledge.index'))
    id_map = {str(i): e for i, e in enumerate(entities)}
    with open(os.path.join(out_dir, 'id_to_entity.json'), 'w') as f:
        json.dump(id_map, f, ensure_ascii=False, indent=2)
    logger.info(f'Saved to {out_dir}')


def test_retrieval(out_dir: str = 'output/knowledge_base_v3', top_k: int = 5):
    import faiss
    idx_path = os.path.join(out_dir, 'knowledge.index')
    meta_path = os.path.join(out_dir, 'id_to_entity.json')
    if not os.path.exists(idx_path): return
    index = faiss.read_index(idx_path)
    with open(meta_path) as f:
        id_map = json.load(f)
    name2id = {v['name']: int(k) for k, v in id_map.items()}
    logger.info('=== 检索质量测试 ===')
    for name in ['Trump', 'China', 'London', 'Arsenal', 'Iran']:
        if name not in name2id: continue
        vec = index.reconstruct(name2id[name]).reshape(1, -1)
        scores, idxs = index.search(vec, top_k)
        hits = [id_map[str(i)]['name'] for i in idxs[0]]
        logger.info(f"  '{name}' -> {hits}")
        logger.info(f'    scores: {[f"{s:.3f}" for s in scores[0]]}')


def main():
    root = os.path.dirname(os.path.abspath(__file__))
    data_dir = os.path.join(root, 'data', 'txt')
    out_dir = os.path.join(root, 'output', 'knowledge_base_v3')
    all_s = []
    # 仅加载训练集，避免 test 数据泄露到知识库
    for split in ['ours_train']:
        p = os.path.join(data_dir, f'{split}.txt')
        if os.path.exists(p): all_s.extend(load_data(p))
    if not all_s: logger.error('No data!'); return
    entity_info = extract_entity_info(all_s)
    db_path = build_entity_db(entity_info, out_dir)
    with open(db_path) as f: db = json.load(f)
    logger.info('=== 描述示例 ===')
    for ent in db[:3]:
        logger.info(f'  [{ent["frequency"]}x] {ent["name"]}')
        logger.info(f'  {ent["description"][:250]}')
    build_faiss_index(db_path, out_dir)
    test_retrieval(out_dir)
    logger.info('Knowledge base v2 built!')


if __name__ == '__main__':
    main()
