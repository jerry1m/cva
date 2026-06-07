import torch
import torch.utils.data as data
import os, random, json, logging
import numpy as np
import sklearn.metrics
import cv2
from tqdm import tqdm, trange
import torch.nn as nn
from torchvision import transforms
from PIL import Image

class SentenceREDataset(data.Dataset):
    """
    Sentence-level relation extraction dataset
    """

    def __init__(self, text_path, pic_path, rel2id, tokenizer, sample_ratio, kwargs,
                 knowledge_processor=None):
        """
        Args:
            text_path: path of the input text
            pic_path: path of the input image
            rel2id: dictionary of relation->id mapping
            tokenizer: function of tokenizing
            sample_ratio: training data sampling ratio
            knowledge_processor: KnowledgeAugmentedDataProcessor 实例 (KDIP 用)
        """

        super().__init__()
        self.knowledge_processor = knowledge_processor
        self.text_path = text_path
        if 'train' in text_path:
            mode = 'train'
        elif 'val' in text_path:
            mode = 'val'
        else:
            mode = 'test'

        # get diffusion image path (SD generated, 768×768)
        self.pic_path_FineGrained_dif = os.path.join(os.path.dirname(os.path.dirname(pic_path)), 'diffusion_pic', mode)
        if not os.path.isdir(self.pic_path_FineGrained_dif):
            self.pic_path_FineGrained_dif = pic_path
            print(f'[data_loader] diffusion_pic not found at {self.pic_path_FineGrained_dif}, fallback to original images')
        # get original images path
        self.pic_path_FineGrained_ori = pic_path
        # CoarseGrained_ori: try img_vg first, fallback to original images
        self.pic_path_CoarseGrained_ori = os.path.join(os.path.dirname(os.path.dirname(pic_path)), 'img_vg', mode)
        if not os.path.isdir(self.pic_path_CoarseGrained_ori):
            self.pic_path_CoarseGrained_ori = pic_path
            print(f'[data_loader] img_vg not found at {self.pic_path_CoarseGrained_ori}, fallback to original images')

        # Load the text file
        self.data = []
        f = open(text_path, encoding='UTF-8')
        f_lines = f.readlines()
        for i1 in tqdm(range(len(f_lines))):
            line = f_lines[i1].rstrip()
            if len(line) > 0:
                dic1 = eval(line)
                self.data.append(dic1)
        f.close()
        self.rel2id = rel2id
        logging.info(
            "Loaded sentence RE dataset {} with {} lines and {} relations.".format(text_path, len(self.data),
                                                                                   len(self.rel2id)))

        # get the path of reflecting dict
        self.img_aux_path_dif = text_path.replace('ours_{}.txt'.format(mode), 'mre_dif_{}_dict.pth'.format(mode))
        self.img_aux_path_ori = text_path.replace('ours_{}.txt'.format(mode), 'mre_{}_dict.pth'.format(mode))
        # load the reflecting dict
        self.state_dict_dif = torch.load(self.img_aux_path_dif)
        self.state_dict_ori = torch.load(self.img_aux_path_ori)

        # get the path of correlation scores
        self.weak_ori = text_path.replace('ours_{}.txt'.format(mode), '{}_weight_weak.txt'.format(mode))
        self.strong_ori = text_path.replace('ours_{}.txt'.format(mode), '{}_weight_strong.txt'.format(mode))
        self.weak_dif = text_path.replace('ours_{}.txt'.format(mode), 'dif_{}_weight_weak.txt'.format(mode))
        self.strong_dif = text_path.replace('ours_{}.txt'.format(mode), 'dif_{}_weight_strong.txt'.format(mode))
        # load the correlation scores
        with open(self.weak_ori, 'r', encoding='utf-8') as f_rel:
            lines = f_rel.readlines()
            self.weak_ori = {}
            for line in lines:
                img_id_key, score = line.split('\t')[0], float(line.split('\t')[1].replace('\n', ''))
                self.weak_ori[img_id_key] = score
        with open(self.strong_ori, 'r', encoding='utf-8') as f_rel:
            lines = f_rel.readlines()
            self.strong_ori = {}
            for line in lines:
                img_id_key, score = line.split('\t')[0], float(line.split('\t')[1].replace('\n', ''))
                self.strong_ori[img_id_key] = score
        with open(self.weak_dif, 'r', encoding='utf-8') as f_rel:
            lines = f_rel.readlines()
            self.weak_dif = {}
            for line in lines:
                img_id_key, score = line.split('\t')[0], float(line.split('\t')[1].replace('\n', ''))
                self.weak_dif[img_id_key] = score
        with open(self.strong_dif, 'r', encoding='utf-8') as f_rel:
            lines = f_rel.readlines()
            self.strong_dif = {}
            for line in lines:
                img_id_key, score = line.split('\t')[0], float(line.split('\t')[1].replace('\n', ''))
                self.strong_dif[img_id_key] = score

        self.tokenizer = tokenizer
        self.kwargs = kwargs
        # Entity type mapping vocabulary (used by entity_type_cache)
        self.entity_type2id = {'unknown': 0, 'per': 1, 'org': 2, 'loc': 3, 'misc': 4}

        # ── 加载预计算的实体类型缓存（基于实体名的规则分类器，避免标签泄漏） ──
        cache_path = os.path.join(os.path.dirname(os.path.dirname(text_path)), 'entity_type_cache.json')
        if os.path.exists(cache_path):
            with open(cache_path, 'r') as f:
                self.entity_type_cache = json.load(f)
            logging.info(f"Loaded entity type cache from {cache_path} ({len(self.entity_type_cache)} entries)")
        else:
            self.entity_type_cache = {}
            logging.warning(f"Entity type cache not found at {cache_path}, all entity types will default to 'unknown'")

        self.transform = transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225])])

        # get the path of phrases
        self.phrase_path = text_path.replace('ours_{}.txt'.format(mode), 'phrase_text_{}.json'.format(mode))
        f_grounding = open(self.phrase_path, 'r')
        self.phrase_data = json.load(f_grounding)

        self.sample_ratio = sample_ratio
        sample_indexes = random.choices(list(range(len(f_lines))), k=int(len(f_lines) * sample_ratio))
        if 'train' in pic_path:
            new_state_dict = {}
            new_grounding_text = {}
            num = 0
            for idx in sample_indexes:
                new_state_dict[num] = self.state_dict_dif[idx]
                new_grounding_text[str(num)] = self.phrase_data[str(idx)]
                num += 1
            self.state_dict_dif = new_state_dict
            # NOTE: self.state_dict_ori 使用 imgname 作为 key (从 mre_{mode}_dict.pth 加载),
            #      不依赖样本索引, 因此不需要随采样重映射
            self.phrase_data = new_grounding_text
            tmp_data = [self.data[idx] for idx in sample_indexes]
            self.data = tmp_data

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        aux_imgs_dif = []
        aux_imgs_ori = []
        image_dif = Image.open(os.path.join(self.pic_path_FineGrained_dif, self.data[index]['img_id'])).convert('RGB')

        for i in range(3):
            # get visual objects from generated images
            if len(self.state_dict_dif[index])>i:
                # 动态缩放：bbox 在 768 空间，根据实际图像尺寸缩放
                img_w, img_h = image_dif.size
                scale_x = img_w / 768.0
                scale_y = img_h / 768.0
                xy = self.state_dict_dif[index][i].tolist()
                x1 = int(xy[0] * scale_x)
                y1 = int(xy[1] * scale_y)
                x2 = int(xy[2] * scale_x)
                y2 = int(xy[3] * scale_y)
                aux_img_dif = image_dif.crop((x1, y1, x2, y2))
                try:
                    img_features = self.transform(aux_img_dif).tolist()
                    aux_img_dif = img_features
                    aux_imgs_dif.append(aux_img_dif)
                except:
                    a = 1 # do nothing and skip

            # get visual objects from original images (try img_vg crops first, then fallback)
            img_id = self.data[index]['img_id']
            imgname = img_id.rsplit('.', 1)[0]  # 去掉扩展名
            vg_files = self.state_dict_ori.get(imgname, [])  # imgname-keyed dict
            if i < len(vg_files):
                # try loading from img_vg first
                vg_path = os.path.join(self.pic_path_CoarseGrained_ori, vg_files[i])
                if os.path.exists(vg_path):
                    vg_img = Image.open(vg_path).convert('RGB')
                    img_features_ori = self.transform(vg_img).tolist()
                else:
                    # fallback: use the original image resized as object placeholder
                    image_ori_object = Image.open(os.path.join(self.pic_path_FineGrained_ori, img_id)).convert('RGB')
                    img_features_ori = self.transform(image_ori_object).tolist()
                aux_img_ori = img_features_ori
                aux_imgs_ori.append(aux_img_ori)

        # padding zero tensor if less than 3
        for i in range(3 - len(aux_imgs_dif)):
            aux_imgs_dif.append(torch.zeros((3, 224, 224)).tolist())

        for i in range(3 - len(aux_imgs_ori)):
            aux_imgs_ori.append(torch.zeros((3, 224, 224)).tolist())

        assert len(aux_imgs_dif) == len(aux_imgs_ori) == 3

        item = self.data[index]
        item['grounding'] = self.phrase_data[str(index)] # phrase
        seq = list(self.tokenizer(item, **self.kwargs)) # input ids
        img_id = item['img_id'] # img_id
        h = item['h'] # head entity
        t = item['t'] # tail entity

        # ── 实体类型提取（从预计算缓存中查找，基于实体名规则分类，避免标签泄漏） ──
        head_name = item['h']['name']
        tail_name = item['t']['name']
        head_type_id = self.entity_type_cache.get(head_name, 0)
        tail_type_id = self.entity_type_cache.get(tail_name, 0)

        # 为 ROC 式 token 注入准备: 将类型字符串存入 item, 供 tokenizer 读取
        id2entity_type = {v: k for k, v in self.entity_type2id.items()}
        item['h_type'] = id2entity_type.get(head_type_id, 'unknown')
        item['t_type'] = id2entity_type.get(tail_type_id, 'unknown')

        # load the generated image
        image_dif = cv2.imread((os.path.join(self.pic_path_FineGrained_dif, self.data[index]['img_id'])))
        size = (224, 224)
        img_features_dif = cv2.resize(image_dif, size, interpolation=cv2.INTER_AREA)
        img_features_dif = torch.tensor(img_features_dif)
        img_features_dif = img_features_dif.transpose(1, 2).transpose(0, 1)
        img_dif = torch.reshape(img_features_dif, (3, 224, 224)).to(torch.float32).tolist()

        # load the original image
        image_ori = cv2.imread((os.path.join(self.pic_path_FineGrained_ori, self.data[index]['img_id'])))
        size = (224, 224)
        img_features_ori = cv2.resize(image_ori, size, interpolation=cv2.INTER_AREA)
        img_features_ori = torch.tensor(img_features_ori)
        img_features_ori = img_features_ori.transpose(1, 2).transpose(0, 1)
        img_ori = torch.reshape(img_features_ori, (3, 224, 224)).to(torch.float32).tolist()

        pic_dif = [img_dif]
        pic_ori = [img_ori]
        pic_dif_objects = aux_imgs_dif
        pic_ori_objects = aux_imgs_ori

        np_pic1 = np.array(pic_dif).astype(np.float32)
        np_pic2 = np.array(pic_ori).astype(np.float32)
        np_pic3 = np.array(pic_dif_objects).astype(np.float32)
        np_pic4 = np.array(pic_ori_objects).astype(np.float32)
        weight = [self.weak_ori[img_id], self.strong_ori[img_id], self.weak_dif[img_id], self.strong_dif[img_id]]

        list_p1 = list(torch.tensor(np_pic1).unsqueeze(0))
        list_p2 = list(torch.tensor(np_pic2).unsqueeze(0))
        list_p3 = list(torch.tensor(np_pic3).unsqueeze(0))
        list_p4 = list(torch.tensor(np_pic4).unsqueeze(0))
        
        res = [self.rel2id[item['relation']]] + [img_id] + seq + list_p1 + list_p2 + list_p3 + list_p4 + [torch.tensor(weight).reshape(1,4)]
        res.append(torch.tensor([[head_type_id, tail_type_id]]).long())  # entity type IDs [1, 2]

        # KDIP: 知识检索权重 (标量, 避免 DataParallel 分发非 tensor 数据)
        if self.knowledge_processor is not None:
            knowledge = self.knowledge_processor.process_sample(item)
            # 取 head 和 tail 的最大检索权重均值
            w_h = max([e.get("weight", 0.0) for e in knowledge["knowledge_h"]], default=0.0) if knowledge["knowledge_h"] else 0.0
            w_t = max([e.get("weight", 0.0) for e in knowledge["knowledge_t"]], default=0.0) if knowledge["knowledge_t"] else 0.0
            kdip_weight = (w_h + w_t) / 2.0
            res.append(torch.tensor([kdip_weight]).reshape(1, 1))

        return res  # label, seq1, seq2, ...,pic[, kdip_weight]

    def collate_fn(data):
        data = list(zip(*data))
        labels = data[0]
        img_id = data[1]
        
        # 检查是否包含 KDIP 权重 (最后一个元素是 kdip_weight tensor)
        # item: label(1) + img_id(1) + seq(6) + list_p1(1) + list_p2(1) + list_p3(1) + list_p4(1) + weights(1) + entity_types(1) = 14
        # + kdip_weight(1) = 15
        has_kdip = len(data) > 15
        if has_kdip:
            seqs = data[2:-1]  # 除去最后的 kdip_weight
            kdip_weight = torch.cat(data[-1], 0)  # (B, 1)
        else:
            seqs = data[2:]
            kdip_weight = None
        
        batch_labels = torch.tensor(labels).long()  # (B)
        batch_seqs = []
        for seq in seqs:
            try:
                batch_seqs.append(torch.cat(seq, 0))  # (B, L)
            except:
                batch_seqs.append(torch.stack(seq, 0))  # fallback for 3D tensors
        
        result = [batch_labels] + [img_id] + batch_seqs
        
        if has_kdip:
            result.append(kdip_weight)  # (B, 1) tensor
        
        return result

    def eval(self, pred_result, use_name=False):
        """
        Args:
            pred_result: a list of predicted label (id)
                Make sure that the `shuffle` param is set to `False` when getting the loader.
            use_name: if True, `pred_result` contains predicted relation names instead of ids
        Return:
            {'acc': xx}
        """
        correct = 0
        total = len(self.data)
        correct_positive = 0
        pred_positive = 0
        gold_positive = 0
        correct_category = np.zeros([31, 1])
        org_category = np.zeros([31, 1])
        n_category = np.zeros([31, 1])
        data_with_pred_T = []
        data_with_pred_F = []
        neg = -1
        for name in ['NA', 'na', 'no_relation', 'Other', 'Others', 'none', 'None']:
            if name in self.rel2id:
                if use_name:
                    neg = name
                else:
                    neg = self.rel2id[name]
                break
        y_pred = []
        y_gt = []
        for i in range(total):
            y_pred.append(pred_result[i])
            y_gt.append(self.rel2id[self.data[i]['relation']])
            if use_name:
                golden = self.data[i]['relation']
            else:
                golden = self.rel2id[self.data[i]['relation']]  # Ground Truth Label
                n_category[golden] += 1
            data_with_pred = (str(self.data[i]) + str(pred_result[i]))
            if golden == pred_result[i]:
                correct += 1
                data_with_pred_T.append(data_with_pred)
                if golden != neg:
                    correct_positive += 1
                    correct_category[golden] += 1
                else:
                    correct_category[0] += 1
            else:
                data_with_pred_F.append(data_with_pred)
            if golden != neg:
                gold_positive += 1
                org_category[golden] += 1
            else:
                org_category[0] += 1
            if pred_result[i] != neg:
                pred_positive += 1
        acc = float(correct) / float(total)
        try:
            micro_p = float(correct_positive) / float(pred_positive)
        except:
            micro_p = 0
        try:
            micro_r = float(correct_positive) / float(gold_positive)
        except:
            micro_r = 0
        try:
            micro_f1 = 2 * micro_p * micro_r / (micro_p + micro_r)
        except:
            micro_f1 = 0

        result = {'acc': acc, 'micro_p': micro_p, 'micro_r': micro_r, 'micro_f1': micro_f1}
        logging.info('Evaluation result: {}.'.format(result))
        return result, correct_category, org_category, n_category, data_with_pred_T, data_with_pred_F


def SentenceRELoader(text_path,  pic_path, rel2id, tokenizer,
                     batch_size, shuffle, num_workers=8, sample_ratio=1.0,
                     collate_fn=SentenceREDataset.collate_fn,
                     knowledge_processor=None, **kwargs):
    dataset = SentenceREDataset(text_path=text_path, pic_path=pic_path,
                                rel2id=rel2id,
                                tokenizer=tokenizer,
                                sample_ratio=sample_ratio,
                                kwargs=kwargs,
                                knowledge_processor=knowledge_processor)
    data_loader = data.DataLoader(dataset=dataset,
                                  batch_size=batch_size,
                                  shuffle=shuffle,
                                  pin_memory=True,
                                  num_workers=num_workers,
                                  collate_fn=collate_fn)
    return data_loader




