"""
可视化验证 data_loader.py 的 4 视角数据加载是否正确。

使用方法：
    python3 visualize_data_loading.py [--num_samples 5] [--output_dir viz_data_check]

输出：每个样本生成一张对比图，包含 4 个视角 + 原始图 + bbox 标注
"""

import argparse
import os
import sys
import json
import torch
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont

# 添加项目路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

def denormalize(tensor):
    """ImageNet 反归一化，将 tensor 转回 0-255 numpy"""
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])
    if isinstance(tensor, torch.Tensor):
        tensor = tensor.numpy()
    if tensor.ndim == 3:
        tensor = tensor.transpose(1, 2, 0)
    tensor = tensor * std + mean
    tensor = np.clip(tensor * 255, 0, 255).astype(np.uint8)
    return tensor


def visualize_sample(img_id, index, data_dir, diff_dir, vg_dir, ori_dir,
                     state_dict_dif, state_dict_ori, output_dir):
    """为单个样本生成可视化"""
    
    # 1. 加载原图
    ori_path = os.path.join(ori_dir, img_id)
    img_ori_bgr = cv2.imread(ori_path)
    img_ori_rgb = cv2.cvtColor(img_ori_bgr, cv2.COLOR_BGR2RGB)
    h_ori, w_ori = img_ori_rgb.shape[:2]
    
    # 2. 加载 diffusion 图
    diff_path = os.path.join(diff_dir, img_id)
    img_diff_bgr = cv2.imread(diff_path)
    if img_diff_bgr is None:
        print(f"  ⚠️  diffusion 图不存在: {diff_path}")
        return
    img_diff_rgb = cv2.cvtColor(img_diff_bgr, cv2.COLOR_BGR2RGB)
    h_diff, w_diff = img_diff_rgb.shape[:2]
    
    # 3. 加载 VG 裁剪图
    vg_crops = []
    for i in range(3):
        vg_path = os.path.join(vg_dir, f'{index}_vg_crop_{i}.png')
        if os.path.exists(vg_path):
            vg_img = cv2.imread(vg_path)
            vg_img = cv2.cvtColor(vg_img, cv2.COLOR_BGR2RGB)
            vg_crops.append(vg_img)
        else:
            break
    
    # 4. 在原图上标注 diffusion bbox (state_dict_dif 的坐标在 768 空间)
    img_ori_with_boxes = img_ori_rgb.copy()
    img_diff_with_boxes = img_diff_rgb.copy()
    
    if index in state_dict_dif:
        dif_bboxes = state_dict_dif[index]
        for bi, bbox in enumerate(dif_bboxes):
            if bi >= 3:
                break
            if isinstance(bbox, torch.Tensor):
                xy = bbox.tolist()
            else:
                xy = bbox
            
            # 缩放 bbox 到 diffusion 图尺寸 (768×768)
            scale_x_diff = w_diff / 768.0
            scale_y_diff = h_diff / 768.0
            x1_d = int(xy[0] * scale_x_diff)
            y1_d = int(xy[1] * scale_y_diff)
            x2_d = int(xy[2] * scale_x_diff)
            y2_d = int(xy[3] * scale_y_diff)
            
            # 在 diffusion 图上画 bbox
            color = [(255, 0, 0), (0, 255, 0), (255, 255, 0)][bi % 3]
            cv2.rectangle(img_diff_with_boxes, (x1_d, y1_d), (x2_d, y2_d), color, 3)
            cv2.putText(img_diff_with_boxes, f'dif_box_{bi}', (x1_d, max(20, y1_d-5)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
            
            # 将 bbox 从 768 空间缩放到原图 (800×600) 
            # ⚠️ 注意：这里的 bbox 来自 SD 生成的 diffusion 图 (768×768),
            # 直接缩放回原图 (800×600) 会有坐标系不匹配的问题
            scale_x_ori = w_ori / 768.0
            scale_y_ori = h_ori / 768.0
            x1_o = int(xy[0] * scale_x_ori)
            y1_o = int(xy[1] * scale_y_ori)
            x2_o = int(xy[2] * scale_x_ori)
            y2_o = int(xy[3] * scale_y_ori)
            
            cv2.rectangle(img_ori_with_boxes, (x1_o, y1_o), (x2_o, y2_o), color, 3)
            cv2.putText(img_ori_with_boxes, f'dif_box_{bi}', (x1_o, max(20, y1_o-5)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

    # 5. 从 data_loader 获取实际加载的 4 个视角 (tensor)
    # 模拟 data_loader 的处理
    from torchvision import transforms
    transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])])
    
    # FineGrained 视角: cv2 resize (224,224)
    pic_dif = cv2.resize(img_diff_rgb, (224, 224), interpolation=cv2.INTER_AREA)
    pic_ori = cv2.resize(img_ori_rgb, (224, 224), interpolation=cv2.INTER_AREA)
    
    # CoarseGrained_dif: 从 diffusion 图 crop (使用 state_dict_dif bbox)
    aux_imgs_dif = []
    if index in state_dict_dif:
        for i, bbox in enumerate(state_dict_dif[index]):
            if i >= 3:
                break
            xy = bbox.tolist() if isinstance(bbox, torch.Tensor) else bbox
            scale_x = w_diff / 768.0
            scale_y = h_diff / 768.0
            x1 = int(xy[0] * scale_x)
            y1 = int(xy[1] * scale_y)
            x2 = int(xy[2] * scale_x)
            y2 = int(xy[3] * scale_y)
            crop = img_diff_rgb[y1:y2, x1:x2]
            if crop.size == 0:
                continue
            crop_pil = Image.fromarray(crop)
            crop_tensor = transform(crop_pil)
            aux_imgs_dif.append(denormalize(crop_tensor))
    
    # CoarseGrained_ori: VG 裁剪图
    aux_imgs_ori = []
    for i in range(3):
        vg_path = os.path.join(vg_dir, f'{index}_vg_crop_{i}.png')
        if os.path.exists(vg_path):
            vg_img = cv2.imread(vg_path)
            vg_img = cv2.cvtColor(vg_img, cv2.COLOR_BGR2RGB)
            aux_imgs_ori.append(cv2.resize(vg_img, (224, 224)))
    
    # === 拼图 ===
    rows = []
    
    # Row 0: 原图和 diffusion 图 (带 bbox) — 缩放到匹配 1792 宽度
    row0_ori = cv2.resize(img_ori_with_boxes, (896, 300))
    row0_diff = cv2.resize(img_diff_with_boxes, (896, 300))
    row0 = np.hstack([row0_ori, row0_diff])
    rows.append(row0)
    
    # Row 1: 4 个视角 (FineGrained_ori, FineGrained_dif, CoarseGrained_ori[], CoarseGrained_dif[])
    row1_parts = [
        cv2.resize(pic_ori, (224, 224)),
        cv2.resize(pic_dif, (224, 224)),
    ]
    # 补齐 VG crop 显示
    for ci in range(3):
        if ci < len(aux_imgs_ori):
            row1_parts.append(cv2.resize(aux_imgs_ori[ci], (224, 224)))
        else:
            row1_parts.append(np.zeros((224, 224, 3), dtype=np.uint8))
    # 补齐 dif crop 显示
    for ci in range(3):
        if ci < len(aux_imgs_dif):
            row1_parts.append(cv2.resize(aux_imgs_dif[ci], (224, 224)))
        else:
            row1_parts.append(np.zeros((224, 224, 3), dtype=np.uint8))
    
    row1 = np.hstack(row1_parts[:8])  # 2 + 3 + 3 = 8
    rows.append(row1)
    
    # Row 2: 标注文字
    labels = ['FineGrained_ori', 'FineGrained_dif',
              'VG_crop_0', 'VG_crop_1', 'VG_crop_2',
              'Dif_crop_0', 'Dif_crop_1', 'Dif_crop_2']
    label_bar = np.ones((30, 224*8, 3), dtype=np.uint8) * 255
    for li, label in enumerate(labels):
        cv2.putText(label_bar, label, (li*224 + 10, 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
    rows.append(label_bar)
    
    # 信息栏
    info = f"Sample {index} | img_id: {img_id} | dif_bboxes: {len(state_dict_dif.get(index, []))} | VG_crops: {len(vg_crops)}"
    info_bar = np.ones((40, 224*8, 3), dtype=np.uint8) * 240
    cv2.putText(info_bar, info, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1)
    
    # 组装
    canvas = np.vstack([info_bar] + rows)
    
    # 保存
    os.makedirs(output_dir, exist_ok=True)
    out_path = os.path.join(output_dir, f'sample_{index}_{img_id.replace("/", "_")}.png')
    Image.fromarray(canvas).save(out_path)
    print(f"  ✅ 已保存: {out_path}")
    
    # 额外检查：VG crop 是否与原图上的 bbox 区域一致
    if len(vg_crops) > 0 and index in state_dict_dif:
        print(f"  📊 VG crop 0 尺寸: {vg_crops[0].shape[:2]}")
    if index in state_dict_dif:
        print(f"  📊 state_dict_dif 条目数: {len(state_dict_dif[index])}")
        for bi, bbox in enumerate(state_dict_dif[index][:3]):
            xy = bbox.tolist() if isinstance(bbox, torch.Tensor) else bbox
            print(f"      dif_bbox[{bi}]: [{xy[0]:.1f}, {xy[1]:.1f}, {xy[2]:.1f}, {xy[3]:.1f}] (768空间)")


def main():
    parser = argparse.ArgumentParser(description='可视化验证 data_loader 数据加载')
    parser.add_argument('--num_samples', type=int, default=5,
                       help='要检查的样本数量')
    parser.add_argument('--output_dir', type=str, default='viz_data_check',
                       help='输出目录')
    parser.add_argument('--start_index', type=int, default=0,
                       help='起始样本索引')
    parser.add_argument('--mode', type=str, default='train',
                       choices=['train', 'val', 'test'],
                       help='数据集划分')
    args = parser.parse_args()
    
    base_dir = os.path.dirname(os.path.abspath(__file__))
    
    # 路径
    data_dir = os.path.join(base_dir, 'data')
    txt_dir = os.path.join(data_dir, 'txt')
    ori_dir = os.path.join(data_dir, 'img_org', args.mode)
    diff_dir = os.path.join(data_dir, 'diffusion_pic', args.mode)
    vg_dir = os.path.join(data_dir, 'img_vg', args.mode)
    
    print(f"=== 数据加载可视化检查 ({args.mode}) ===")
    print(f"原图目录: {ori_dir} ({len(os.listdir(ori_dir)) if os.path.isdir(ori_dir) else '❌ 不存在'} 文件)")
    print(f"扩散图目录: {diff_dir} ({len(os.listdir(diff_dir)) if os.path.isdir(diff_dir) else '❌ 不存在'} 文件)")
    print(f"VG裁剪目录: {vg_dir} ({len(os.listdir(vg_dir)) if os.path.isdir(vg_dir) else '❌ 不存在'} 文件)")
    
    # 检查 diffusion 图是否与原图一一对应
    ori_files = set(os.listdir(ori_dir)) if os.path.isdir(ori_dir) else set()
    diff_files = set(os.listdir(diff_dir)) if os.path.isdir(diff_dir) else set()
    missing_diff = ori_files - diff_files
    missing_ori = diff_files - ori_files
    print(f"\n原图 vs diffusion 图:")
    print(f"  原图有但 diffusion 没有: {len(missing_diff)} 张")
    print(f"  diffusion 有但原图没有: {len(missing_ori)} 张")
    if len(missing_diff) > 0:
        print(f"  缺失示例: {list(missing_diff)[:3]}")
    
    # 加载 state_dict
    state_dict_dif = torch.load(os.path.join(txt_dir, f'mre_dif_{args.mode}_dict.pth'),
                                map_location='cpu', weights_only=True) if os.path.exists(
        os.path.join(txt_dir, f'mre_dif_{args.mode}_dict.pth')) else {}
    state_dict_ori = torch.load(os.path.join(txt_dir, f'mre_{args.mode}_dict.pth'),
                                map_location='cpu', weights_only=True) if os.path.exists(
        os.path.join(txt_dir, f'mre_{args.mode}_dict.pth')) else {}
    print(f"\nstate_dict_dif: {len(state_dict_dif)} 条, state_dict_ori: {len(state_dict_ori)} 条")
    
    # 显示 state_dict_ori 的内容类型
    if len(state_dict_ori) > 0:
        sample_val = state_dict_ori[0]
        print(f"state_dict_ori[0] 类型: {type(sample_val)}, 内容: {str(sample_val)[:100]}")
    if len(state_dict_dif) > 0:
        sample_val = state_dict_dif[0]
        print(f"state_dict_dif[0] 类型: {type(sample_val)}, 内容: {str(sample_val)[:100]}")
    
    # 读取数据
    text_path = os.path.join(txt_dir, f'ours_{args.mode}.txt')
    data = []
    with open(text_path, encoding='UTF-8') as f:
        for line in f:
            line = line.rstrip()
            if len(line) > 0:
                data.append(eval(line))
    print(f"\n数据集: {len(data)} 条样本\n")
    
    # 可视化
    end_index = min(args.start_index + args.num_samples, len(data))
    for idx in range(args.start_index, end_index):
        item = data[idx]
        img_id = item['img_id']
        h_name = item['h']['name']
        t_name = item['t']['name']
        relation = item['relation']
        print(f"\n[{idx}/{len(data)}] img_id={img_id} | {h_name} → {t_name} | relation={relation}")
        visualize_sample(
            img_id=img_id,
            index=idx,
            data_dir=data_dir,
            diff_dir=diff_dir,
            vg_dir=vg_dir,
            ori_dir=ori_dir,
            state_dict_dif=state_dict_dif,
            state_dict_ori=state_dict_ori,
            output_dir=args.output_dir,
        )
    
    print(f"\n✅ 可视化完成! 图片保存在 {os.path.join(base_dir, args.output_dir)}")
    print(f"请手动检查每张图:")
    print(f"  1. FineGrained_ori 是否是原图 resize?")
    print(f"  2. FineGrained_dif 是否是 SD 扩散图? (应与原图语义一致但视觉不同)")
    print(f"  3. VG_crop_* 是否是正确的物体裁剪? (是否包含 head/tail 实体)")
    print(f"  4. Dif_crop_* 是否与 VG 裁剪区域对应?")
    print(f"  5. 原图上画的蓝色/绿色 bbox 位置是否合理?")


if __name__ == '__main__':
    main()
