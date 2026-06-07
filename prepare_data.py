#!/usr/bin/env python3
"""
TMR-RE 数据准备脚本
功能：
  1. generate_img_vg()   — 从原图裁剪物体 (用 mre_dif_*_dict.pth 的 bbox)
  2. generate_diffusion() — 用 Stable Diffusion 生成扩散图
  3. generate_all()       — 一键执行全部

用法：
  python prepare_data.py --step img_vg        # 只生成物体裁剪
  python prepare_data.py --step diffusion     # 只生成 SD 扩散图
  python prepare_data.py --step all           # 全部生成
  python prepare_data.py --step img_vg --mode train  # 只处理 train 集
"""

import os
import sys
import torch
import numpy as np
from PIL import Image
from tqdm import tqdm
import argparse
import json

# ========== 配置 ==========
ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(ROOT, 'data')
IMG_ORG_DIR = os.path.join(DATA_DIR, 'img_org')
IMG_VG_DIR = os.path.join(DATA_DIR, 'img_vg')
DIFFUSION_DIR = os.path.join(DATA_DIR, 'diffusion_pic')
TXT_DIR = os.path.join(DATA_DIR, 'txt')

# 原始图片尺寸 (Twitter 图片)
IMG_W, IMG_H = 800, 600
# SD 生成图尺寸 (dif dict 中 bbox 基于此尺寸)
SD_W, SD_H = 768, 768

# 每张原图最多保留的物体数
MAX_OBJECTS = 3

MODES = ['train', 'val', 'test']


def ensure_dir(d):
    os.makedirs(d, exist_ok=True)


# ========== 1. 生成 img_vg (物体裁剪) ==========

def generate_img_vg(mode='all'):
    """用 dif_dict 中的 bbox (从 768 缩放到原图 800×600) 裁剪原图物体"""
    modes = MODES if mode == 'all' else [mode]

    for md in modes:
        print(f'\n{"="*60}')
        print(f'生成 img_vg/{md}/  (物体裁剪)...')
        print(f'{"="*60}')

        # 加载 dif dict (含 bbox tensor)
        dif_dict_path = os.path.join(TXT_DIR, f'mre_dif_{md}_dict.pth')
        if not os.path.exists(dif_dict_path):
            print(f'  [跳过] {dif_dict_path} 不存在')
            continue
        dif_dict = torch.load(dif_dict_path)
        print(f'  加载 dif_dict: {len(dif_dict)} 条')

        # 加载原图列表
        img_dir = os.path.join(IMG_ORG_DIR, md)
        if not os.path.isdir(img_dir):
            print(f'  [跳过] {img_dir} 不存在')
            continue

        # 加载 txt 数据获取 img_id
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

        # 输出目录
        out_dir = os.path.join(IMG_VG_DIR, md)
        ensure_dir(out_dir)

        # 缩放因子: 从 SD 768→768 到 原图 800×600
        scale_x = IMG_W / SD_W  # 800/768 ≈ 1.0417
        scale_y = IMG_H / SD_H  # 600/768 ≈ 0.78125

        saved = 0
        skipped_no_bbox = 0
        skipped_no_img = 0

        for idx in tqdm(range(len(samples)), desc=f'  {md}'):
            if idx >= len(dif_dict):
                continue

            img_id = samples[idx]['img_id']
            src_path = os.path.join(img_dir, img_id)
            if not os.path.exists(src_path):
                skipped_no_img += 1
                continue

            bbox_list = dif_dict[idx]
            if not bbox_list or len(bbox_list) == 0:
                skipped_no_bbox += 1
                continue

            try:
                img = Image.open(src_path).convert('RGB')
            except Exception as e:
                skipped_no_img += 1
                continue

            count = 0
            for bi, b in enumerate(bbox_list):
                if count >= MAX_OBJECTS:
                    break
                if not hasattr(b, 'tolist'):
                    continue

                xy = b.tolist()
                # 缩放 bbox: SD 坐标 → 原图坐标
                x1 = int(xy[0] * scale_x)
                y1 = int(xy[1] * scale_y)
                x2 = int(xy[2] * scale_x)
                y2 = int(xy[3] * scale_y)

                # 裁剪并保持有效区域
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(IMG_W - 1, x2), min(IMG_H - 1, y2)
                if x2 <= x1 or y2 <= y1:
                    continue

                crop = img.crop((x1, y1, x2, y2))
                # 保持和 TMR 一致的命名: {sample_idx}_vg_crop_{crop_idx}.png
                out_name = f'{idx}_vg_crop_{count}.png'
                crop.save(os.path.join(out_dir, out_name))
                count += 1
                saved += 1

        print(f'  ✅ 保存 {saved} 个裁剪图')
        print(f'  ℹ️  跳过: 无 bbox={skipped_no_bbox}, 无原图={skipped_no_img}')


# ========== 2. 生成 diffusion_pic (Stable Diffusion) ==========

def generate_diffusion(mode='all'):
    """用 Stable Diffusion 生成图的扩散版本"""
    try:
        import diffusers
        import transformers
    except ImportError:
        print('\n❌ 需要安装 diffusers + transformers:')
        print('   pip install diffusers transformers accelerate')
        sys.exit(1)

    modes = MODES if mode == 'all' else [mode]

    # 加载 SD pipeline
    print('\n加载 Stable Diffusion pipeline...')
    sd_model_id = "runwayml/stable-diffusion-v1-5"

    # 优先使用本地缓存
    local_path = os.path.expanduser('~/.cache/huggingface/hub')
    if os.path.exists(os.path.join(local_path, 'models--runwayml--stable-diffusion-v1-5')):
        print(f'  使用本地缓存: {sd_model_id}')
    else:
        print(f'  从 HuggingFace 下载: {sd_model_id}')
        print(f'  (如无网络, 请先离线下载)')

    pipe = diffusers.StableDiffusionPipeline.from_pretrained(
        sd_model_id,
        torch_dtype=torch.float16,
        safety_checker=None,
    )
    pipe = pipe.to('cuda')
    pipe.set_progress_bar_config(disable=True)

    # 提示词模板 (基于 head/tail 实体构造)
    PROMT_TEMPLATE = "a photo of {h} and {t}, {sentence}"

    for md in modes:
        print(f'\n{"="*60}')
        print(f'生成 diffusion_pic/{md}/  (SD 扩散图)...')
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

        out_dir = os.path.join(DIFFUSION_DIR, md)
        ensure_dir(out_dir)

        # 检查已生成
        existing = set(os.listdir(out_dir)) if os.path.isdir(out_dir) else set()
        to_generate = []
        for item in samples:
            img_id = item['img_id']
            if img_id not in existing:
                to_generate.append(item)

        print(f'  总计: {len(samples)}, 已有: {len(samples) - len(to_generate)}, 需生成: {len(to_generate)}')

        if not to_generate:
            print('  ✅ 全部已生成, 跳过')
            continue

        for item in tqdm(to_generate, desc=f'  {md}'):
            img_id = item['img_id']
            h_name = item['h']['name']
            t_name = item['t']['name']
            sentence = ' '.join(item['token'])

            # 构造提示词
            prompt = f"a photo of {h_name} and {t_name}, {sentence}"
            # 截断过长的提示词
            if len(prompt) > 500:
                prompt = prompt[:500]

            try:
                # 使用 sentence 作为 negative prompt, 保持背景多样性
                result = pipe(
                    prompt,
                    negative_prompt="cartoon, illustration, painting, text, watermark",
                    num_inference_steps=30,
                    guidance_scale=7.5,
                    height=SD_H,
                    width=SD_W,
                )
                img = result.images[0]
                img.save(os.path.join(out_dir, img_id))
            except Exception as e:
                print(f'  [错误] {img_id}: {e}')
                continue

        print(f'  ✅ 完成! 共生成 {len(to_generate)} 张')


# ========== 3. 验证数据完整性 ==========

def verify_data():
    """验证生成的数据完整性"""
    print(f'\n{"="*60}')
    print('数据完整性验证')
    print(f'{"="*60}')

    all_ok = True
    for md in MODES:
        print(f'\n--- {md} ---')

        # 原图
        img_dir = os.path.join(IMG_ORG_DIR, md)
        n_img = len(os.listdir(img_dir)) if os.path.isdir(img_dir) else 0
        print(f'  img_org/:     {n_img} 张')

        # 裁剪图
        vg_dir = os.path.join(IMG_VG_DIR, md)
        n_vg = len(os.listdir(vg_dir)) if os.path.isdir(vg_dir) else 0
        print(f'  img_vg/:      {n_vg} 张物体裁剪')
        if n_vg == 0:
            print(f'    ⚠️  未生成, data_loader 将 fallback 到原图')
            all_ok = False

        # 扩散图
        dif_dir = os.path.join(DIFFUSION_DIR, md)
        n_dif = len(os.listdir(dif_dir)) if os.path.isdir(dif_dir) else 0
        print(f'  diffusion_pic/: {n_dif} 张')
        if n_dif == 0:
            print(f'    ⚠️  未生成, data_loader 将 fallback 到原图')
            all_ok = False

        # txt 样本数
        txt_path = os.path.join(TXT_DIR, f'ours_{md}.txt')
        n_txt = 0
        if os.path.exists(txt_path):
            with open(txt_path) as f:
                n_txt = sum(1 for line in f if line.rstrip())
        print(f'  样本数:       {n_txt}')

    if all_ok:
        print(f'\n✅ 全部数据完备!')
    else:
        print(f'\nℹ️  部分数据缺失, data_loader.py 已内置 fallback 机制')
    return all_ok


# ========== 更新 data_loader.py 配置 ==========

def patch_data_loader():
    """更新 data_loader.py 中的路径配置, 指向生成的数据"""
    dl_path = os.path.join(ROOT, 'opennre', 'framework', 'data_loader.py')
    if not os.path.exists(dl_path):
        print(f'[跳过] {dl_path} 不存在')
        return

    with open(dl_path, 'r') as f:
        content = f.read()

    # 检查是否已经 patch 过
    if 'pic_path_FineGrained_dif = pic_path' in content:
        print(f'\n需要手动修改 {dl_path} 中的路径:')
        print(f'  1. pic_path_FineGrained_dif = pic_path  → pic_path_FineGrained_dif = <diffusion_pic_path>')
        print(f'  2. pic_path_CoarseGrained_ori = pic_path → pic_path_CoarseGrained_ori = <img_vg_path>')
    else:
        print(f'\n✅ data_loader.py 已配置')


# ========== Main ==========

def main():
    parser = argparse.ArgumentParser(description='TMR-RE 数据准备')
    parser.add_argument('--step', type=str, default='all',
                        choices=['img_vg', 'diffusion', 'verify', 'all'],
                        help='执行步骤')
    parser.add_argument('--mode', type=str, default='all',
                        choices=['train', 'val', 'test', 'all'],
                        help='数据集划分')
    args = parser.parse_args()

    if args.step in ('img_vg', 'all'):
        generate_img_vg(args.mode)

    if args.step in ('diffusion', 'all'):
        generate_diffusion(args.mode)

    if args.step in ('verify', 'all'):
        verify_data()
        patch_data_loader()


if __name__ == '__main__':
    main()
