#!/usr/bin/env python3
"""
TMR-RE VG 数据重新生成脚本

严格按照用户规范:
  1. 用 NLTK 提取 token 中的名词短语 (noun phrases)
  2. 构造 GroundingDINO prompt: "{h_name} . {t_name} . {noun_phrases}"
  3. 对 img_org/{mode}/ 中的原图运行 Grounded-SAM-2 检测物体
  4. 保存裁剪图为 {imgname}_pred_yolo_crop_{num}.png
  5. 保存 dict: {imgname: [filenames]} → mre_{mode}_dict.pth
  6. 同时也对 diffusion_pic/{mode}/ 检测, 保存 bbox → mre_dif_{mode}_dict.pth

用法:
  conda activate TMR
  cd TMR-main/TMR-RE
  python generate_vg.py                    # 全量生成
  python generate_vg.py --mode train       # 只生成 train
  python generate_vg.py --skip-diffusion   # 跳过 diffusion
"""

import os
import sys
import torch
import numpy as np
from PIL import Image
from tqdm import tqdm
import argparse
import nltk
from nltk import word_tokenize, pos_tag
from nltk.chunk import RegexpParser

# ========== transformers 5.x 兼容: BertModel 补丁 ==========
# transformers 5.x 移除了 get_head_mask, get_extended_attention_mask, invert_attention_mask
# GroundingDINO 的 BertModelWarper 依赖这些方法, 需要 monkey-patch

def _patch_bert_model():
    """
    Monkey-patch BertModel 兼容 transformers 5.x (PyTorch 2.12):
      - 补上被移除的 get_head_mask / get_extended_attention_mask / invert_attention_mask
      - 禁用 SDPA attention (BertSdpaSelfAttention 与旧版 attention mask 格式不兼容)
    """
    from transformers import BertModel, BertConfig
    import torch

    # ==== 禁用 SDPA: 修改 config 加载 ====
    _orig_config_from_pretrained = BertConfig.from_pretrained
    @classmethod
    def _patched_config_from_pretrained(cls, pretrained_model_name_or_path, *args, **kwargs):
        kwargs['attn_implementation'] = 'eager'
        return _orig_config_from_pretrained(pretrained_model_name_or_path, *args, **kwargs)
    BertConfig.from_pretrained = _patched_config_from_pretrained

    # ==== 补丁方法 ====

    def _get_head_mask(self, head_mask, num_hidden_layers, is_attention_chunked=False):
        if head_mask is not None:
            head_mask = self._convert_head_mask_to_5d(head_mask, num_hidden_layers)
            if is_attention_chunked:
                head_mask = head_mask.unsqueeze(-1)
        else:
            head_mask = [None] * num_hidden_layers
        return head_mask

    def _convert_head_mask_to_5d(self, head_mask, num_hidden_layers):
        if head_mask.dim() == 1:
            head_mask = head_mask.unsqueeze(0).unsqueeze(0).unsqueeze(-1).unsqueeze(-1)
            head_mask = head_mask.expand(num_hidden_layers, -1, -1, -1, -1)
        elif head_mask.dim() == 2:
            head_mask = head_mask.unsqueeze(1).unsqueeze(-1).unsqueeze(-1)
        assert head_mask.dim() == 5, f'head_mask.dim() != 5, got {head_mask.dim()}'
        return head_mask

    def _get_extended_attention_mask(self, attention_mask, input_shape, device=None, dtype=None):
        if dtype is None:
            try:
                dtype = next(self.parameters()).dtype
            except (StopIteration, RuntimeError):
                dtype = torch.float32
        if device is None:
            device = attention_mask.device
        if attention_mask.dim() == 2:
            extended_attention_mask = attention_mask[:, None, None, :]
        elif attention_mask.dim() == 3:
            extended_attention_mask = attention_mask[:, None, :, :]
        else:
            extended_attention_mask = attention_mask[:, None, None, :]
        extended_attention_mask = extended_attention_mask.to(dtype=dtype, device=device)
        extended_attention_mask = (1.0 - extended_attention_mask) * torch.finfo(dtype).min
        return extended_attention_mask

    def _invert_attention_mask(self, encoder_attention_mask):
        if encoder_attention_mask.dim() == 3:
            encoder_extended_attention_mask = encoder_attention_mask[:, None, :, :]
        elif encoder_attention_mask.dim() == 2:
            encoder_extended_attention_mask = encoder_attention_mask[:, None, None, :]
        else:
            encoder_extended_attention_mask = encoder_attention_mask[:, None, None, :]
        device = encoder_attention_mask.device
        try:
            dtype = next(self.parameters()).dtype
        except (StopIteration, RuntimeError):
            dtype = torch.float32
        encoder_extended_attention_mask = encoder_extended_attention_mask.to(dtype=dtype, device=device)
        encoder_extended_attention_mask = (1.0 - encoder_extended_attention_mask) * torch.finfo(dtype).min
        return encoder_extended_attention_mask

    BertModel.get_head_mask = _get_head_mask
    BertModel._convert_head_mask_to_5d = _convert_head_mask_to_5d
    BertModel.get_extended_attention_mask = _get_extended_attention_mask
    BertModel.invert_attention_mask = _invert_attention_mask
    return True

_patch_bert_model()

# ========== Grounded-SAM-2 imports ==========
GROUNDED_SAM2_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 
                                  '..', '..', 'Grounded-SAM-2-main')
GROUNDED_SAM2_ROOT = os.path.abspath(GROUNDED_SAM2_ROOT)
sys.path.insert(0, GROUNDED_SAM2_ROOT)
sys.path.insert(0, os.path.join(GROUNDED_SAM2_ROOT, 'grounding_dino'))

from sam2.build_sam import build_sam2
from sam2.sam2_image_predictor import SAM2ImagePredictor
from grounding_dino.groundingdino.util.inference import load_model, load_image, predict
from torchvision.ops import box_convert
import cv2

# ========== 路径配置 ==========
ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(ROOT, 'data')
IMG_ORG_DIR = os.path.join(DATA_DIR, 'img_org')
IMG_VG_DIR = os.path.join(DATA_DIR, 'img_vg')
DIFFUSION_DIR = os.path.join(DATA_DIR, 'diffusion_pic')
TXT_DIR = os.path.join(DATA_DIR, 'txt')

# Grounded-SAM-2 配置
SAM2_CHECKPOINT = os.path.join(GROUNDED_SAM2_ROOT, 'checkpoints', 'sam2.1_hiera_large.pt')
SAM2_MODEL_CONFIG = os.path.join(GROUNDED_SAM2_ROOT, 'sam2', 'configs', 'sam2.1', 'sam2.1_hiera_l.yaml')
GD_CONFIG = os.path.join(GROUNDED_SAM2_ROOT, 'grounding_dino', 'groundingdino', 'config', 'GroundingDINO_SwinT_OGC.py')
GD_CHECKPOINT = os.path.join(GROUNDED_SAM2_ROOT, 'gdino_checkpoints', 'groundingdino_swint_ogc.pth')

# 检测阈值
BOX_THRESHOLD = 0.35
TEXT_THRESHOLD = 0.25
MAX_OBJECTS = 5  # 每张图最多保留的物体数

# ========== NLTK 语法解析器: 提取名词短语 ==========

# 下载 NLTK 资源 (如未下载)
def ensure_nltk_data():
    """确保 NLTK 必要资源已下载"""
    resources = [
        ('tokenizers/punkt_tab', 'tokenizers/punkt_tab'),
        ('taggers/averaged_perceptron_tagger_eng', 'taggers/averaged_perceptron_tagger_eng'),
    ]
    for res_name, res_path in resources:
        try:
            nltk.data.find(res_path)
        except LookupError:
            print(f'  下载 NLTK 资源: {res_name}')
            nltk.download(res_name.rsplit('/', 1)[-1] if '/' in res_name else res_name)


# 名词短语提取语法
NP_GRAMMAR = r"""
    NP: {<DT|JJ|NN.*|VBG|VBN>+<NN.*|VBG|VBN>*}  # 名词短语
        {<NNP|NNPS>+}                              # 专有名词序列
"""


def extract_noun_phrases(tokens):
    """用 NLTK 从 token 列表提取名词短语"""
    text = ' '.join(tokens)
    try:
        words = word_tokenize(text)
        pos_tags = pos_tag(words)
        grammar = RegexpParser(NP_GRAMMAR)
        tree = grammar.parse(pos_tags)
        phrases = []
        for subtree in tree.subtrees():
            if subtree.label() == 'NP':
                phrase = ' '.join(word for word, tag in subtree.leaves())
                if phrase and len(phrase.split()) >= 1:
                    phrases.append(phrase)
        return phrases
    except Exception as e:
        print(f'  [NLTK 警告] {e}')
        return []


# ========== 模型加载 (单例) ==========

_model_instances = {}
_original_cwd = None


def get_models(device='cuda'):
    """
    加载 SAM2 + GroundingDINO 模型 (单例)
    
    注意: Hydra 的 build_sam2 要求 config 路径为相对路径,
    且工作目录必须为 Grounded-SAM-2-main/
    """
    global _model_instances, _original_cwd
    if 'sam2' in _model_instances:
        return _model_instances['sam2'], _model_instances['grounding_dino']

    # 设置本地 BERT 路径 (避免 HuggingFace 网络超时)
    local_bert = '/home/luguanghui/PRNet/TMR/bert-base-uncased'
    if os.path.exists(local_bert):
        os.environ['TRANSFORMERS_OFFLINE'] = '1'
        os.environ['HF_HUB_OFFLINE'] = '1'
        os.environ['HF_HOME'] = os.path.dirname(local_bert)
        # 确保缓存中有 BERT 的 symlink
        cache_dir = os.path.expanduser('~/.cache/huggingface/hub')
        bert_link = os.path.join(cache_dir, 'models--bert-base-uncased')
        if not os.path.exists(bert_link):
            print(f'  [信息] 本地 BERT 已找到: {local_bert}')

    # 切换到 Grounded-SAM-2-main 目录 (Hydra 需要)
    _original_cwd = os.getcwd()
    os.chdir(GROUNDED_SAM2_ROOT)

    # SAM2 config: 相对路径 (Hydra 搜索路径 pkg://sam2 内)
    sam2_model_config_rel = 'configs/sam2.1/sam2.1_hiera_l.yaml'

    if not os.path.exists(SAM2_CHECKPOINT):
        alt = SAM2_CHECKPOINT.replace('.pt', '.pt.2')
        if os.path.exists(alt):
            sam2_checkpoint_actual = alt
        else:
            os.chdir(_original_cwd)
            raise FileNotFoundError(f'SAM2 checkpoint not found: {SAM2_CHECKPOINT}')
    else:
        sam2_checkpoint_actual = SAM2_CHECKPOINT

    if not os.path.exists(GD_CHECKPOINT):
        alt = GD_CHECKPOINT + '.2'
        if os.path.exists(alt):
            gd_checkpoint_actual = alt
        else:
            os.chdir(_original_cwd)
            raise FileNotFoundError(f'GroundingDINO checkpoint not found: {GD_CHECKPOINT}')
    else:
        gd_checkpoint_actual = GD_CHECKPOINT

    # GD config: 相对路径
    gd_config_rel = 'grounding_dino/groundingdino/config/GroundingDINO_SwinT_OGC.py'

    print(f'  加载 SAM2: {sam2_checkpoint_actual}')
    sam2_model = build_sam2(sam2_model_config_rel, sam2_checkpoint_actual, device=device)
    sam2_predictor = SAM2ImagePredictor(sam2_model)

    print(f'  加载 GroundingDINO: {gd_checkpoint_actual}')
    grounding_model = load_model(
        model_config_path=gd_config_rel,
        model_checkpoint_path=gd_checkpoint_actual,
        device=device
    )

    # 恢复工作目录
    os.chdir(_original_cwd)

    _model_instances['sam2'] = sam2_predictor
    _model_instances['grounding_dino'] = grounding_model
    return sam2_predictor, grounding_model


# ========== 核心检测函数 ==========

def detect_objects(sam2_predictor, grounding_model, img_path, text_prompt, device='cuda'):
    """
    在单张图上运行 Grounded-SAM-2
    返回: xyxy_boxes (list of [x1,y1,x2,y2]), scores, labels
    """
    if not os.path.exists(img_path):
        return [], [], []

    image_source, image = load_image(img_path)
    h, w, _ = image_source.shape

    sam2_predictor.set_image(image_source)

    boxes, confidences, labels = predict(
        model=grounding_model,
        image=image,
        caption=text_prompt,
        box_threshold=BOX_THRESHOLD,
        text_threshold=TEXT_THRESHOLD,
        device=device
    )

    if boxes is None or len(boxes) == 0:
        return [], [], []

    # cxcywh → xyxy
    boxes = boxes * torch.Tensor([w, h, w, h])
    input_boxes = box_convert(boxes=boxes, in_fmt="cxcywh", out_fmt="xyxy")

    # 生成 mask (不使用 autocast, PyTorch 2.12 兼容)
    if device == 'cuda' and torch.cuda.get_device_properties(0).major >= 8:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    try:
        with torch.autocast(device_type=device, dtype=torch.bfloat16):
            masks, scores, logits = sam2_predictor.predict(
                point_coords=None,
                point_labels=None,
                box=input_boxes.numpy(),
                multimask_output=False,
            )
    except Exception as e:
        # 如果 autocast 失败则重试 (PyTorch 2.12 兼容)
        try:
            masks, scores, logits = sam2_predictor.predict(
                point_coords=None,
                point_labels=None,
                box=input_boxes.numpy(),
                multimask_output=False,
            )
        except Exception as e2:
            print(f'    SAM2 predict error: {e2}')
            masks = None

    # 转成 list of xyxy
    xyxy_list = input_boxes.tolist()
    return xyxy_list, confidences.tolist() if hasattr(confidences, 'tolist') else confidences, labels


# ========== 生成 img_vg 裁剪图 ==========

def _build_prompt_for_item(item):
    """构建单个样本的检测 prompt"""
    h_name = item['h']['name']
    t_name = item['t']['name']
    tokens = item['token']

    noun_phrases = extract_noun_phrases(tokens)
    # 过滤掉 h_name / t_name 中已包含的短语
    filtered_nps = [np for np in noun_phrases 
                  if np.lower() not in h_name.lower() and np.lower() not in t_name.lower()]
    seen = set()
    unique_nps = []
    for np in filtered_nps:
        if np.lower() not in seen:
            seen.add(np.lower())
            unique_nps.append(np)
    unique_nps = unique_nps[:5]

    prompt_parts = [h_name, t_name] + unique_nps
    return ' . '.join(prompt_parts) + ' .'


def generate_img_vg(mode='all', device='cuda'):
    """
    对原图运行 Grounded-SAM-2, 保存物体裁剪图
    - 按 imgname 去重 (同一张图只检测一次)
    - prompt 合并同一张图所有样本的 h_name, t_name 和名词短语
    - 命名: {imgname}_pred_yolo_crop_{num}.png
    - Dict: {imgname: [filenames]}
    """
    modes = ['train', 'val', 'test'] if mode == 'all' else [mode]
    sam2_predictor, grounding_model = get_models(device)

    for md in modes:
        print(f'\n{"="*60}')
        print(f'生成 img_vg/{md}/  (Grounded-SAM-2 检测原图)...')
        print(f'{"="*60}')

        # 加载 txt 数据
        txt_path = os.path.join(TXT_DIR, f'ours_{md}.txt')
        if not os.path.exists(txt_path):
            print(f'  [跳过] {txt_path} 不存在')
            continue

        samples = []
        with open(txt_path, encoding='UTF-8') as f:
            for line in f:
                line = line.rstrip()
                if line:
                    samples.append(eval(line))

        img_dir = os.path.join(IMG_ORG_DIR, md)
        if not os.path.isdir(img_dir):
            print(f'  [跳过] img_org/{md} 不存在')
            continue

        out_dir = os.path.join(IMG_VG_DIR, md)
        os.makedirs(out_dir, exist_ok=True)

        # ========== 按 imgname 分组, 合并 prompt ==========
        print('  按 imgname 分组...')
        img_groups = {}  # imgname -> {img_id, prompts_set, samples}
        for item in samples:
            img_id = item['img_id']
            imgname = img_id.rsplit('.', 1)[0]
            if imgname not in img_groups:
                img_groups[imgname] = {
                    'img_id': img_id,
                    'prompt_parts': set(),
                    'tokens_list': [],
                }
            # 添加 h_name, t_name
            img_groups[imgname]['prompt_parts'].add(item['h']['name'])
            img_groups[imgname]['prompt_parts'].add(item['t']['name'])
            img_groups[imgname]['tokens_list'].append(item['token'])

        # 为每组提取名词短语
        print(f'  提取名词短语 ({len(img_groups)} 组)...')
        for imgname, group in tqdm(img_groups.items(), desc=f'  NP提取 {md}'):
            all_nps = set()
            for tokens in group['tokens_list']:
                phrases = extract_noun_phrases(tokens)
                for np_phrase in phrases:
                    # 过滤掉已存在的 h_name / t_name
                    if all(h.lower() not in np_phrase.lower() for h in group['prompt_parts']):
                        all_nps.add(np_phrase.lower())
            # 最多取 10 个名词短语
            sorted_nps = sorted(all_nps)[:10]
            group['noun_phrases'] = sorted_nps

        # ========== 逐图检测 ==========
        print(f'  运行 Grounded-SAM-2 检测 ({len(img_groups)} 张图)...')

        vg_dict = {}
        saved_total = 0
        skipped_no_det = 0
        skipped_no_img = 0
        skipped_error = 0
        skipped_existing = 0

        for imgname, group in tqdm(img_groups.items(), desc=f'  检测 {md}'):
            # 检查输出是否已存在
            existing = [f for f in os.listdir(out_dir) if f.startswith(imgname + '_pred_yolo_crop_')]
            if len(existing) >= MAX_OBJECTS:
                vg_dict[imgname] = sorted(existing)
                saved_total += len(existing)
                skipped_existing += 1
                continue

            img_path = os.path.join(img_dir, group['img_id'])
            if not os.path.exists(img_path):
                skipped_no_img += 1
                vg_dict[imgname] = []
                continue

            # 构建 prompt
            prompt_parts = list(group['prompt_parts']) + group['noun_phrases']
            text_prompt = ' . '.join(prompt_parts) + ' .'

            # 运行检测
            try:
                xyxy_boxes, confidences, labels = detect_objects(
                    sam2_predictor, grounding_model, img_path, text_prompt, device
                )
            except Exception as e:
                skipped_error += 1
                print(f'    [错误] {imgname}: {e}')
                vg_dict[imgname] = []
                continue

            if not xyxy_boxes or len(xyxy_boxes) == 0:
                skipped_no_det += 1
                vg_dict[imgname] = []
                continue

            # 裁剪并保存
            try:
                img = Image.open(img_path).convert('RGB')
            except Exception as e:
                skipped_no_img += 1
                vg_dict[imgname] = []
                continue

            crop_files = []
            for bi, (x1, y1, x2, y2) in enumerate(xyxy_boxes):
                if bi >= MAX_OBJECTS:
                    break
                x1, y1 = max(0, int(x1)), max(0, int(y1))
                x2, y2 = min(img.width - 1, int(x2)), min(img.height - 1, int(y2))
                if x2 <= x1 or y2 <= y1:
                    continue

                crop = img.crop((x1, y1, x2, y2))
                out_name = f'{imgname}_pred_yolo_crop_{bi}.png'
                crop.save(os.path.join(out_dir, out_name))
                crop_files.append(out_name)
                saved_total += 1

            vg_dict[imgname] = crop_files

        # 保存 dict
        dict_path = os.path.join(TXT_DIR, f'mre_{md}_dict.pth')
        if os.path.exists(dict_path):
            bak = dict_path + '.bak'
            os.rename(dict_path, bak)
            print(f'  [备份] 旧 dict → {bak}')
        torch.save(vg_dict, dict_path)
        print(f'  [保存] dict → {dict_path} ({len(vg_dict)} 条)')

        print(f'  ✅ 保存 {saved_total} 个裁剪图')
        print(f'  ℹ️  无检测={skipped_no_det}, 无原图={skipped_no_img}, '
              f'错误={skipped_error}, 已存在跳过={skipped_existing}')


# ========== 生成 diffusion 检测 bbox ==========

def generate_diffusion_bbox(mode='all', device='cuda'):
    """
    对 SD 扩散图 (diffusion_pic/) 运行检测, 保存 bbox dict
    - 按 img_id 去重 (同一张扩散图只检测一次)
    - 合并同一张图所有样本的 prompt
    - Dict: {int: [tensor(x1,y1,x2,y2), ...]}  (768×768 空间)
    """
    modes = ['train', 'val', 'test'] if mode == 'all' else [mode]
    sam2_predictor, grounding_model = get_models(device)

    for md in modes:
        print(f'\n{"="*60}')
        print(f'生成 diffusion bbox (Grounded-SAM-2 检测扩散图)...')
        print(f'{"="*60}')

        txt_path = os.path.join(TXT_DIR, f'ours_{md}.txt')
        if not os.path.exists(txt_path):
            print(f'  [跳过] {txt_path} 不存在')
            continue

        samples = []
        with open(txt_path, encoding='UTF-8') as f:
            for line in f:
                line = line.rstrip()
                if line:
                    samples.append(eval(line))

        dif_dir = os.path.join(DIFFUSION_DIR, md)
        if not os.path.isdir(dif_dir):
            print(f'  [跳过] diffusion_pic/{md} 不存在')
            continue

        # 按 img_id 分组
        print('  按 img_id 分组...')
        img_groups = {}
        for idx, item in enumerate(samples):
            img_id = item['img_id']
            if img_id not in img_groups:
                img_groups[img_id] = {
                    'indices': [],
                    'prompt_parts': set(),
                    'tokens_list': [],
                }
            img_groups[img_id]['indices'].append(idx)
            img_groups[img_id]['prompt_parts'].add(item['h']['name'])
            img_groups[img_id]['prompt_parts'].add(item['t']['name'])
            img_groups[img_id]['tokens_list'].append(item['token'])

        # 提取名词短语
        for img_id, group in tqdm(img_groups.items(), desc=f'  NP提取 {md}'):
            all_nps = set()
            for tokens in group['tokens_list']:
                phrases = extract_noun_phrases(tokens)
                for np_phrase in phrases:
                    if all(h.lower() not in np_phrase.lower() for h in group['prompt_parts']):
                        all_nps.add(np_phrase.lower())
            group['noun_phrases'] = sorted(all_nps)[:10]

        # 构建 dict: {idx: [tensor(x1,y1,x2,y2), ...]}
        dif_dict = {}
        saved_total = 0
        skipped_no_img = 0
        skipped_error = 0

        print(f'  运行检测 ({len(img_groups)} 张图)...')
        for img_id, group in tqdm(img_groups.items(), desc=f'  检测 {md}'):
            dif_path = os.path.join(dif_dir, img_id)
            if not os.path.exists(dif_path):
                skipped_no_img += 1
                for idx in group['indices']:
                    dif_dict[idx] = []
                continue

            # 构建 prompt
            prompt_parts = list(group['prompt_parts']) + group['noun_phrases']
            text_prompt = ' . '.join(prompt_parts) + ' .'

            try:
                xyxy_boxes, confidences, labels = detect_objects(
                    sam2_predictor, grounding_model, dif_path, text_prompt, device
                )
            except Exception as e:
                skipped_error += 1
                for idx in group['indices']:
                    dif_dict[idx] = []
                continue

            bbox_tensors = []
            for bi, (x1, y1, x2, y2) in enumerate(xyxy_boxes):
                if bi >= MAX_OBJECTS:
                    break
                bbox_tensors.append(torch.tensor([x1, y1, x2, y2]))
                saved_total += 1

            # 同一张图的所有样本共享相同的 bbox
            for idx in group['indices']:
                dif_dict[idx] = bbox_tensors

        # 保存 dict
        dict_path = os.path.join(TXT_DIR, f'mre_dif_{md}_dict.pth')
        if os.path.exists(dict_path):
            bak = dict_path + '.bak'
            os.rename(dict_path, bak)
            print(f'  [备份] 旧 dict → {bak}')
        torch.save(dif_dict, dict_path)
        print(f'  [保存] dif dict → {dict_path} ({len(dif_dict)} 条)')
        print(f'  ✅ 保存 {saved_total} 个 bbox')


# ========== Main ==========

def main():
    parser = argparse.ArgumentParser(description='TMR-RE VG 数据重新生成')
    parser.add_argument('--mode', type=str, default='all',
                        choices=['train', 'val', 'test', 'all'],
                        help='数据集划分')
    parser.add_argument('--skip-diffusion', action='store_true',
                        help='跳过 diffusion 检测')
    parser.add_argument('--device', type=str, default='cuda',
                        help='设备 (cuda / cpu)')
    args = parser.parse_args()

    print(f'{"="*60}')
    print('TMR-RE VG 重新生成')
    print(f'  模式: {args.mode}')
    print(f'  跳过 diffusion: {args.skip_diffusion}')
    print(f'  设备: {args.device}')
    print(f'  Grounded-SAM-2: {GROUNDED_SAM2_ROOT}')
    print(f'  BOX_THRESHOLD={BOX_THRESHOLD}, TEXT_THRESHOLD={TEXT_THRESHOLD}')
    print(f'{"="*60}')

    # 确保 NLTK 数据
    print('\n检查 NLTK 资源...')
    ensure_nltk_data()

    # Step 1: 生成原图 VG 裁剪
    generate_img_vg(args.mode, args.device)

    # Step 2: 生成扩散图 bbox
    if not args.skip_diffusion:
        generate_diffusion_bbox(args.mode, args.device)

    print(f'\n{"="*60}')
    print('✅ 全部完成!')
    print(f'{"="*60}')


if __name__ == '__main__':
    main()
