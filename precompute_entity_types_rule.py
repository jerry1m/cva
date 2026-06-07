"""
预计算 Entity Type 映射表
使用规则分类（基于实体名字特征），完全不依赖标签，无数据泄漏。

输出: data/entity_type_cache.json
  { "entity_name": type_id, ... }
  type_id: 0=unknown, 1=per, 2=org, 3=loc, 4=misc
"""

import json
import re
import os
from collections import Counter

# ── 实体类型词汇表 ──
ENTITY_TYPE2ID = {'unknown': 0, 'per': 1, 'org': 2, 'loc': 3, 'misc': 4}

# ── 常用人名（名字开头） ──
COMMON_FIRST_NAMES = {
    'abraham', 'adam', 'alan', 'albert', 'alex', 'alexander', 'alfred', 'ali',
    'andrew', 'andy', 'angel', 'anna', 'anthony', 'antonio', 'arthur', 'ashley',
    'ben', 'benjamin', 'bill', 'bob', 'brad', 'brian', 'bruce',
    'carl', 'carlos', 'carol', 'catherine', 'charles', 'chris', 'christian',
    'christina', 'christine', 'christopher', 'clark', 'craig',
    'dan', 'daniel', 'dave', 'david', 'dennis', 'diana', 'dick', 'donald',
    'donna', 'dorothy', 'douglas',
    'edward', 'elizabeth', 'emily', 'emma', 'eric', 'eva',
    'frank', 'fred', 'frederick',
    'gary', 'george', 'gerald', 'gloria', 'grace', 'greg',
    'hannah', 'harold', 'harry', 'helen', 'henry', 'howard',
    'ian', 'irene', 'iris', 'jack', 'jackie', 'jacob', 'james', 'jamie',
    'jane', 'janet', 'jason', 'jean', 'jeff', 'jeffrey', 'jennifer',
    'jerry', 'jessica', 'jim', 'jimmy', 'joan', 'joe', 'john', 'johnny',
    'jonathan', 'jose', 'joseph', 'josh', 'joshua', 'judy', 'julia', 'julie',
    'justin',
    'karen', 'kate', 'katherine', 'kathleen', 'kathy', 'kevin', 'kim',
    'laura', 'lee', 'leo', 'leonard', 'linda', 'lisa', 'louis', 'louise',
    'luke',
    'margaret', 'maria', 'mark', 'martha', 'martin', 'mary', 'matt',
    'matthew', 'megan', 'michael', 'michelle', 'mike',
    'nancy', 'nathan', 'nicholas', 'nick', 'nicole', 'noah',
    'olivia', 'oscar',
    'pamela', 'patricia', 'patrick', 'paul', 'peter', 'philip', 'phillip',
    'rachel', 'ralph', 'randy', 'raymond', 'rebecca', 'richard', 'rick',
    'robert', 'roberto', 'robin', 'roger', 'ronald', 'rose', 'roy', 'russell',
    'ryan',
    'sam', 'samuel', 'sandra', 'sara', 'sarah', 'scott', 'sean', 'shane',
    'sharon', 'stephanie', 'stephen', 'steve', 'steven', 'susan',
    'tammy', 'ted', 'teresa', 'terry', 'thomas', 'tim', 'timothy', 'tina',
    'tom', 'tommy', 'tony', 'tracy', 'travis',
    'victor', 'virginia',
    'walter', 'wayne', 'william', 'willie',
    'yuki',
    'rafael', 'mery', 'denis', 'gus', 'paul', 'paulstrangwood',
}

# ── 地点关键词 ──
LOC_KEYWORDS = {
    'lake', 'mount', 'mountain', 'river', 'city', 'street', 'road', 'avenue',
    'park', 'square', 'bridge', 'tower', 'building', 'center', 'museum',
    'airport', 'station', 'harbor', 'port', 'bay', 'beach', 'coast', 'island',
    'valley', 'hill', 'forest', 'desert', 'sea', 'ocean', 'falls',
    'county', 'province', 'state', 'kingdom', 'republic', 'territory',
    'cathedral', 'church', 'temple', 'mosque', 'shrine',
    'palace', 'castle', 'fort', 'wall', 'gate', 'tunnel',
    'university', 'college', 'school', 'academy', 'institute',
    'hospital', 'clinic', 'stadium', 'arena', 'theatre', 'theater',
    'gallery', 'library', 'studio', 'garden', 'zoo',
    'dam', 'creek', 'springs', 'canyon', 'plateau', 'cape', 'point',
}

# ── 组织关键词 ──
ORG_KEYWORDS = {
    'corp', 'corporation', 'inc', 'ltd', 'llc', 'company', 'co',
    'group', 'association', 'assoc', 'fund', 'foundation',
    'committee', 'commission', 'council', 'agency', 'bureau',
    'ministry', 'department', 'division', 'authority',
    'club', 'team', 'league', 'association',
    'bank', 'fund', 'trust', 'union', 'guild',
    'airlines', 'airways', 'railway', 'railroad',
    'hotel', 'resort', 'restaurant', 'cafe', 'bar',
    'studio', 'production', 'entertainment', 'media',
    'network', 'broadcasting', 'news', 'press',
    'charity', 'organization', 'society',
    'party', 'movement', 'front', 'coalition',
    'fc', 'afc', 'nfc', 'nba', 'nfl', 'mlb', 'nhl', 'fifa', 'uefa',
    'church', 'parish', 'diocese',
    'motors', 'automotive', 'aerospace', 'defense',
    'lab', 'laboratory', 'research',
    'board', 'council', 'parliament', 'senate', 'congress',
    'titans', 'patriots', 'cowboys', 'packers', 'giants',
    'lakers', 'warriors', 'celtics', 'bulls', 'heat',
    'yankees', 'redsocks', 'dodgers', 'cubs', 'giants',
    'united', 'city', 'real', 'athletic',
}

# ── 娱乐/作品常见后缀（通常 misc） ──
MEDIA_SUFFIXES = {
    'film', 'movie', 'show', 'series', 'episode', 'season',
    'song', 'album', 'single', 'track', 'concert', 'tour',
    'book', 'novel', 'magazine', 'article', 'paper',
    'game', 'expansion', 'pack', 'edition', 'version',
    'award', 'prize', 'medal', 'trophy', 'cup', 'championship',
    'festival', 'expo', 'conference', 'summit', 'forum',
    'act', 'bill', 'law', 'treaty', 'agreement', 'resolution',
    'operation', 'project', 'program', 'initiative', 'campaign',
    'league', 'cup', 'bowl', 'derby', 'grand', 'prix',
}

# ── 国家/地区名称（常见） ──
COUNTRIES = {
    'afghanistan', 'albania', 'algeria', 'andorra', 'angola', 'argentina',
    'armenia', 'australia', 'austria', 'azerbaijan',
    'bahamas', 'bahrain', 'bangladesh', 'barbados', 'belarus', 'belgium',
    'belize', 'benin', 'bhutan', 'bolivia', 'botswana', 'brazil', 'brunei',
    'bulgaria', 'burkina', 'burundi',
    'cambodia', 'cameroon', 'canada', 'chad', 'chile', 'china', 'colombia',
    'congo', 'croatia', 'cuba', 'cyprus', 'czech',
    'denmark', 'djibouti', 'dominica',
    'ecuador', 'egypt', 'salvador', 'england', 'eritrea', 'estonia',
    'ethiopia',
    'fiji', 'finland', 'france',
    'gabon', 'gambia', 'georgia', 'germany', 'ghana', 'greece', 'guatemala',
    'guinea', 'guyana',
    'haiti', 'honduras', 'hungary',
    'iceland', 'india', 'indonesia', 'iran', 'iraq', 'ireland', 'israel',
    'italy', 'ivory',
    'jamaica', 'japan', 'jordan',
    'kazakhstan', 'kenya', 'kuwait',
    'laos', 'latvia', 'lebanon', 'liberia', 'libya', 'liechtenstein',
    'lithuania', 'luxembourg',
    'madagascar', 'malawi', 'malaysia', 'maldives', 'mali', 'malta',
    'mauritania', 'mauritius', 'mexico', 'moldova', 'monaco', 'mongolia',
    'montenegro', 'morocco', 'mozambique', 'myanmar',
    'namibia', 'nepal', 'netherlands', 'zealand', 'nicaragua', 'niger',
    'nigeria', 'korea', 'macedonia', 'norway',
    'oman',
    'pakistan', 'panama', 'paraguay', 'peru', 'philippines', 'poland',
    'portugal',
    'qatar',
    'romania', 'russia', 'rwanda',
    'arabia', 'senegal', 'serbia', 'seychelles', 'singapore', 'slovakia',
    'slovenia', 'somalia', 'africa', 'sudan', 'spain', 'lanka', 'suriname',
    'swaziland', 'sweden', 'switzerland', 'syria',
    'taiwan', 'tajikistan', 'tanzania', 'thailand', 'timor', 'togo',
    'tonga', 'tunisia', 'turkey', 'turkmenistan',
    'uganda', 'ukraine', 'emirates', 'britain', 'kingdom', 'states',
    'uruguay', 'uzbekistan',
    'vanuatu', 'vatican', 'venezuela', 'vietnam',
    'yemen',
    'zambia', 'zimbabwe',
}

# ── 知名城市 ──
CITIES = {
    'paris', 'london', 'tokyo', 'new', 'york', 'los', 'angeles', 'chicago',
    'houston', 'phoenix', 'philadelphia', 'antonio', 'diego',
    'dallas', 'jose', 'austin', 'jacksonville', 'francisco', 'columbus',
    'charlotte', 'indianapolis', 'seattle', 'denver', 'washington',
    'boston', 'nashville', 'baltimore', 'oklahoma', 'louisville',
    'portland', 'vegas', 'milwaukee', 'albuquerque', 'tucson',
    'fresno', 'sacramento', 'mesa', 'atlanta', 'kansas', 'omaha',
    'colorado', 'raleigh', 'miami', 'long', 'virginia', 'oakland',
    'minneapolis', 'tampa', 'tulsa', 'wichita', 'cleveland',
    'cincinnati', 'pittsburgh', 'orlando', 'newark', 'richmond',
    'honolulu', 'anchorage',
    'beijing', 'shanghai', 'shenzhen', 'guangzhou', 'seoul', 'mumbai',
    'delhi', 'bangkok', 'moscow', 'dubai', 'istanbul', 'rome', 'milan',
    'madrid', 'barcelona', 'berlin', 'munich', 'hamburg', 'sydney',
    'melbourne', 'toronto', 'vancouver', 'montreal', 'cairo', 'nairobi',
    'cape', 'johannesburg', 'rio', 'sao', 'buenos', 'aires', 'lima',
    'cauayan',
}

# ── 知名人物 ──
KNOWN_PERSONS = {
    'trump', 'obama', 'bush', 'clinton', 'reagan', 'carter', 'nixon',
    'kennedy', 'roosevelt', 'eisenhower', 'lincoln', 'washington',
    'churchill', 'napoleon', 'hitler', 'stalin', 'mao', 'gandhi',
    'mandela', 'king', 'tutu', 'dalai',
    'einstein', 'newton', 'darwin', 'galileo', 'curie', 'tesla', 'hawking',
    'messi', 'ronaldo', 'neymar', 'lebron', 'curry', 'durant', 'brady',
    'federer', 'nadal', 'djokovic', 'murray', 'woods', 'ali', 'tyson',
    'beyonce', 'taylor', 'adele', 'bieber', 'gaga', 'rihanna', 'shakira',
    'beatles', 'dylan', 'hendrix', 'jagger', 'presley', 'jackson',
    'einstein', 'freud', 'marx', 'plato', 'socrates', 'aristotle',
    'shakespeare', 'dickens', 'hemingway', 'twain', 'orwell', 'huxley',
    'rowling', 'tolkien', 'martin', 'grisham', 'king',
    'bezos', 'musk', 'gates', 'buffett', 'zuckerberg', 'jobs', 'cook',
    'disney', 'spielberg', 'cameron', 'nolan', 'tarantino', 'scorsese',
    'bowie', 'prince', 'wonder', 'marley', 'springsteen', 'mccartney',
    'lennon', 'harrison', 'starr', 'jagger', 'richards', 'page', 'plant',
}

# ── Twitter 账号后缀识别（常见模式） ──
ORG_TWITTER_SUFFIX = {
    'news', 'times', 'post', 'guardian', 'daily', 'weekly', 'sport',
    'team', 'fc', 'official', 'real', 'air', 'rail', 'tv', 'radio',
    'corp', 'inc', 'ltd',
}


def classify_entity_type(entity_name):
    """
    基于规则的实体类型分类器，完全无监督、无标签依赖。

    Rules:
    - @username: 根据用户名特征判断 per/org
    - 纯数字 / 符号 → misc
    - 常见人物名 → per
    - 国家/城市 → loc
    - 地点关键词 → loc
    - 组织关键词 → org
    - 作品/媒体后缀 → misc
    - 单字大写开头的普通词 → 按上下文综合判断
    """
    name = entity_name.strip()
    if not name:
        return 'unknown'

    name_lower = name.lower()

    # ── Rule 1: Twitter 账号 ──
    if name.startswith('@'):
        # 去掉 @ 后的部分
        handle = name[1:].lower()
        # 全数字 → misc
        if handle.isdigit():
            return 'misc'
        # 含 org 关键词后缀 → org
        for suffix in ORG_TWITTER_SUFFIX:
            if handle.endswith(suffix) or handle == suffix:
                return 'org'
        # 全大写缩写 → org
        if handle.isupper() and len(handle) <= 5:
            return 'org'
        # 包含下划线 + 单词长度 > 3 → 可能是个人账号 per
        if '_' in handle or '-' in handle:
            return 'per'
        # 默认个人账号
        return 'per'

    # ── Rule 2: 纯数字 → misc
    if name_lower.isdigit():
        return 'misc'

    # ── Rule 3: 纯符号 → misc
    if all(not c.isalnum() for c in name):
        return 'misc'

    # ── Rule 4: 检查是否为已知国家/城市
    # 处理多词名称: "New York", "South Wales" 等
    words = name_lower.split()

    # 检查是否所有单词都是国家或城市的一部分
    country_match = sum(1 for w in words if w in COUNTRIES)
    city_match = sum(1 for w in words if w in CITIES)

    if country_match >= 1 and (country_match == len(words) or len(words) <= 2):
        return 'loc'
    if city_match >= 1 and (city_match >= len(words) - 1 or len(words) <= 2):
        return 'loc'

    # ── Rule 5: 检查地点关键词
    for kw in LOC_KEYWORDS:
        if kw in words or name_lower.endswith(kw) or name_lower.startswith(kw):
            return 'loc'

    # 国家/城市后缀
    if any(name_lower.endswith(s) for s in ['land', 'burg', 'burgh', 'ford', 'mouth', 'shire', 'town', 'ville', 'berg', 'stein', 'stadt']):
        return 'loc'

    # ── Rule 6: 检查已知人物
    for known in KNOWN_PERSONS:
        if known in words or name_lower == known:
            return 'per'

    # ── Rule 7: 检查常见人名
    if words[0] in COMMON_FIRST_NAMES and len(words) >= 2:
        # 名字 + 姓氏模式 → per
        # 排除 "United States", "New York" 等
        if words[0] not in {'united', 'new', 'south', 'north', 'east', 'west',
                            'san', 'las', 'los', 'saint', 'st', 'mount', 'fort',
                            'port', 'rio', 'sao', 'buenos', 'cape', 'sierra',
                            'abu', 'bin', 'ibn', 'al-', 'mac', 'mc', 'o\'',
                            'van', 'von', 'da', 'de', 'del', 'della', 'di'}:
            return 'per'

    # ── Rule 8: 检查组织关键词
    for kw in ORG_KEYWORDS:
        if kw in words or name_lower.endswith(kw):
            return 'org'

    # ── Rule 9: 全大写缩写（2-5 字符）→ org
    if name.isupper() and 2 <= len(name) <= 6 and not any(c in name for c in '@._-'):
        return 'org'

    # ── Rule 10: 媒体/作品后缀 → misc
    for suffix in MEDIA_SUFFIXES:
        if name_lower.endswith(suffix) or name_lower == suffix:
            return 'misc'

    # ── Rule 11: 包含 "the" 且多词 → loc/org（如 "the White House"）
    if words[0] == 'the' and len(words) >= 2:
        return 'loc'  # 趋向于地点/场所

    # ── Rule 12: 包含 & 或 Co. → org
    if '&' in name or name.endswith('.'):
        return 'org'

    # ── Rule 13: 检查是否像一个人名（首字母大写、2-3 个词）
    if len(words) == 2 and words[0][0].isupper() and words[1][0].isupper():
        # 两个词都大写开头 → 可能是人名
        return 'per'

    # ── 默认: misc
    return 'misc'


def precompute_entity_types(data_dir='./data'):
    """从所有数据分片中提取唯一实体名称，预计算类型并保存缓存。"""
    txt_dir = os.path.join(data_dir, 'txt')
    cache_path = os.path.join(data_dir, 'entity_type_cache.json')

    all_entities = set()
    entity_source = {}  # entity_name -> list of sources (train/val/test)

    for split in ['train', 'val', 'test']:
        filepath = os.path.join(txt_dir, f'ours_{split}.txt')
        if not os.path.exists(filepath):
            print(f"  [跳过] {filepath} 不存在")
            continue
        with open(filepath) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                item = eval(line)
                h_name = item['h']['name']
                t_name = item['t']['name']
                all_entities.add(h_name)
                all_entities.add(t_name)
                entity_source.setdefault(h_name, set()).add(split)
                entity_source.setdefault(t_name, set()).add(split)

    print(f"共发现 {len(all_entities)} 个唯一实体:")
    for split in ['train', 'val', 'test']:
        count = sum(1 for v in entity_source.values() if split in v)
        print(f"  {split}: {count} 个实体")

    # 分类
    type_cache = {}
    stats = Counter()
    for entity in sorted(all_entities):
        etype = classify_entity_type(entity)
        type_cache[entity] = etype
        stats[etype] += 1

    print(f"\n分类结果统计:")
    for etype, count in stats.most_common():
        pct = count / len(all_entities) * 100
        print(f"  {etype}: {count} ({pct:.1f}%)")

    # 保存映射为 ID
    id_cache = {name: ENTITY_TYPE2ID[etype] for name, etype in type_cache.items()}
    with open(cache_path, 'w') as f:
        json.dump(id_cache, f, indent=2)
    print(f"\n实体类型缓存已保存到 {cache_path}")
    print(f"大小: {len(id_cache)} 条映射")

    # 打印一些例子
    print("\n分类示例:")
    for entity, etype in list(type_cache.items())[:20]:
        print(f"  {entity:40s} → {etype}")


if __name__ == '__main__':
    precompute_entity_types()
