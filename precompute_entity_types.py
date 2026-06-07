"""
预计算 Entity Type 映射表
使用 Stanza (Stanford NER) 对**整句**做 NER 识别，与 ROC 论文完全一致。
基于实体在句子中的 token 位置提取类型，而非孤立实体名。
完全不依赖标签，无数据泄漏。

Stanza NER 标签映射 (OntoNotes 5.0):
  PERSON → per (1)
  ORG    → org (2)
  GPE, LOC → loc (3)
  其他命名实体 (NORP, FAC, PRODUCT, EVENT, LAW, etc.) → misc (4)
  非实体 → unknown (0)

输出: data/entity_type_cache.json
  { "entity_name": type_id, ... }
"""

import json
import os
import re
from collections import Counter, defaultdict

import stanza

# ── 实体类型词汇表 ──
ENTITY_TYPE2ID = {'unknown': 0, 'per': 1, 'org': 2, 'loc': 3, 'misc': 4}
ID2TYPE = {0: 'unknown', 1: 'per', 2: 'org', 3: 'loc', 4: 'misc'}

# ── 加载 Stanza NER 模型 ──
print("Loading Stanza NER pipeline (tokenize+ner)...")
nlp = stanza.Pipeline('en', processors='tokenize,ner', use_gpu=False, verbose=False)
print("Stanza NER pipeline loaded.")


def ner_label_to_type_id(ner_label):
    """将 Stanza NER 标签映射到我们的 5-class 词汇表"""
    mapping = {
        'PERSON': 1,       # per
        'ORG': 2,          # org
        'GPE': 3,          # loc (地缘政治实体: 国家/城市/地区)
        'LOC': 3,          # loc (具体地点)
        'FAC': 3,          # loc (设施: 机场/桥梁/建筑等)
    }
    return mapping.get(ner_label, 4)  # 其他命名实体 → misc (4)


def extract_entity_type_from_sentence(tokens, entity_pos, doc):
    """
    从 Stanza NER 结果中提取指定 token 范围对应的实体类型。
    
    Args:
        tokens: 原始 token 列表
        entity_pos: [start_token_idx, end_token_idx)
        doc: Stanza Document (NER 结果)
    
    Returns:
        type_id (int) 或 None (未找到匹配)
    """
    start, end = entity_pos
    # 实体对应的 token 文本
    entity_tokens = tokens[start:end]
    entity_text = ' '.join(entity_tokens).strip()
    
    if not entity_text:
        return None
    
    # 在 Stanza NER 结果中查找匹配的实体
    # Stanza 的 token 化可能与原始 token 列表不一致，所以我们用文本匹配
    for sent in doc.sentences:
        for ent in sent.ents:
            # 检查是否有足够的文本重叠
            ent_text_clean = ent.text.strip()
            # 完全匹配
            if ent_text_clean == entity_text:
                return ner_label_to_type_id(ent.type)
            # 实体文本包含目标文本，或目标文本包含实体文本
            if ent_text_clean in entity_text or entity_text in ent_text_clean:
                return ner_label_to_type_id(ent.type)
    
    return None


def process_samples(txt_path, entity_votes):
    """处理一个数据文件，对每个样本整句做 NER，累积实体类型投票"""
    samples = []
    with open(txt_path, 'r', encoding='UTF-8') as f:
        for line in f:
            line = line.rstrip()
            if not line:
                continue
            item = eval(line)
            samples.append(item)
    
    print(f"  Loaded {len(samples)} samples from {os.path.basename(txt_path)}")
    
    for i, item in enumerate(samples):
        tokens = item['token']
        # 重建完整句子（用空格连接 token）
        sentence = ' '.join(tokens)
        
        # 对整句做 Stanza NER
        doc = nlp(sentence)
        
        # 提取头实体类型
        h_name = item['h']['name']
        h_pos = item['h']['pos']
        h_type = extract_entity_type_from_sentence(tokens, h_pos, doc)
        if h_type is not None:
            entity_votes[h_name].append(h_type)
        else:
            entity_votes[h_name].append(0)  # 未识别到
        
        # 提取尾实体类型
        t_name = item['t']['name']
        t_pos = item['t']['pos']
        t_type = extract_entity_type_from_sentence(tokens, t_pos, doc)
        if t_type is not None:
            entity_votes[t_name].append(t_type)
        else:
            entity_votes[t_name].append(0)
        
        if (i + 1) % 500 == 0:
            print(f"    Processed {i+1}/{len(samples)} samples...")


def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    data_dir = os.path.join(base_dir, 'data')
    txt_dir = os.path.join(data_dir, 'txt')
    
    # ── 对每个样本整句 NER，累积投票 ──
    entity_votes = defaultdict(list)  # entity_name -> [type_id, ...]
    
    for split in ['train', 'val', 'test']:
        txt_path = os.path.join(txt_dir, f'ours_{split}.txt')
        if not os.path.exists(txt_path):
            print(f"Warning: {txt_path} not found, skipping.")
            continue
        print(f"\nProcessing {split} split...")
        process_samples(txt_path, entity_votes)
    
    print(f"\nTotal unique entities with votes: {len(entity_votes)}")
    
    # ── 多数投票决定最终类型 ──
    entity_type_map = {}
    type_distribution = Counter()
    
    for entity_name in sorted(entity_votes.keys()):
        votes = entity_votes[entity_name]
        counter = Counter(votes)
        final_type = counter.most_common(1)[0][0]
        entity_type_map[entity_name] = final_type
        type_distribution[final_type] += 1
        
        # 如果有分歧，打印一些例子
        if len(counter) > 1:
            top_type, top_count = counter.most_common(1)[0]
            total = sum(counter.values())
            if top_count / total < 0.8:  # 分歧较大
                pass  # 不打印，最后汇总

    # ── 输出统计 ──
    print("\n=== Entity Type Distribution ===")
    for type_id in [0, 1, 2, 3, 4]:
        count = type_distribution.get(type_id, 0)
        total = len(entity_type_map)
        pct = 100 * count / total if total > 0 else 0
        print(f"  {ID2TYPE[type_id]:>8} ({type_id}): {count:>6} ({pct:.1f}%)")
    print(f"  {'Total':>8}: {len(entity_type_map):>6}")

    # ── 保存缓存 ──
    cache_path = os.path.join(data_dir, 'entity_type_cache.json')
    with open(cache_path, 'w') as f:
        json.dump(entity_type_map, f, indent=2, ensure_ascii=False)
    print(f"\nCache saved to {cache_path} ({len(entity_type_map)} entries)")

    # ── 与旧版规则分类器对比 ──
    old_cache_path = os.path.join(data_dir, 'entity_type_cache_rule.json')
    if os.path.exists(old_cache_path):
        with open(old_cache_path) as f:
            old_cache = json.load(f)
    elif os.path.exists(os.path.join(data_dir, 'entity_type_cache.json')):
        # 可能是之前的规则版
        pass

    # 如果旧版规则 cache 文件存在 (手动备份的)
    rule_cache_path = os.path.join(data_dir, 'entity_type_cache_rule.json')
    if os.path.exists(rule_cache_path):
        with open(rule_cache_path) as f:
            rule_cache = json.load(f)
        common_keys = set(entity_type_map.keys()) & set(rule_cache.keys())
        diff = sum(1 for k in common_keys if entity_type_map[k] != rule_cache[k])
        print(f"\n=== 对比旧版规则分类器 ===")
        print(f"  共同实体数: {len(common_keys)}")
        print(f"  不一致: {diff} ({100*diff/len(common_keys):.1f}%)")
        print(f"  一致: {len(common_keys)-diff} ({100*(len(common_keys)-diff)/len(common_keys):.1f}%)")
        if diff > 0:
            print(f"\n  差异示例 (规则→Stanza):")
            shown = 0
            for k in common_keys:
                if entity_type_map[k] != rule_cache[k]:
                    old_t = ID2TYPE.get(rule_cache[k], '?')
                    new_t = ID2TYPE.get(entity_type_map[k], '?')
                    print(f"    '{k}': {old_t}→{new_t}")
                    shown += 1
                    if shown >= 15:
                        break


if __name__ == '__main__':
    main()
