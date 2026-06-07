import logging
import os
import torch
import torch.nn as nn
from transformers import BertTokenizer
import transformers
import math
from torch.nn import functional as F
import json
from torch.nn.functional import gelu, relu, tanh
import numpy as np
from torch import nn
from torchvision.models import resnet50
import timm


class TMR_RE(nn.Module):
    def __init__(self, max_length, pretrain_path, blank_padding=True, mask_entity=False, entity_type_token=False, skip_unknown_type=False):
        """
        max_length: max length of sentence
        pretrain_path: path of pretrain model
        blank_padding: need padding or not
        mask_entity: mask the entity tokens or not
        entity_type_token: inject entity type as [unused_N] token in BERT input (ROC style)
        skip_unknown_type: when entity_type_token=True, skip injecting token for 'unknown' type entities
        """
        super().__init__()
        self.max_length = max_length
        self.blank_padding = blank_padding
        self.mask_entity = mask_entity
        self.entity_type_token = entity_type_token
        self.skip_unknown_type = skip_unknown_type
        self.hidden_size = 768*2

        self.nclass = 300
        # ── TMR-main 原版: pretrained=False + 本地 a1 配方权重 ──
        # self.model_resnet50 = timm.create_model('resnet50', pretrained=False)
        # self.model_resnet50.load_state_dict(torch.load(os.path.join(os.path.dirname(__file__), '../../resnet50_a1_0-14fe96d1.pth')))
        # ── 消融实验: 使用 timm 默认 ImageNet 预训练权重（与 TMR-ori 一致） ──
        self.model_resnet50 = timm.create_model('resnet50', pretrained=True)
        for param in self.model_resnet50.parameters():
            param.requires_grad = True

        logging.info('Loading BERT pre-trained checkpoint.')
        self.bert = transformers.BertModel.from_pretrained(pretrain_path) # get the pre-trained BERT model for the text
        self.tokenizer = BertTokenizer.from_pretrained(pretrain_path)
        self.linear = nn.Linear(self.hidden_size, self.hidden_size)
        self.linear_pic = nn.Linear(2048, self.hidden_size//2)
        self.linear_final = nn.Linear(self.hidden_size*2 + self.hidden_size, self.hidden_size)

        # the attention mechanism for fine-grained features
        self.linear_q_fine = nn.Linear(768, self.hidden_size//2)
        self.linear_k_fine = nn.Linear(self.hidden_size//2, self.hidden_size//2)
        self.linear_v_fine = nn.Linear(self.hidden_size//2, self.hidden_size//2)

        # the attention mechanism for coarse-grained features
        self.linear_q_coarse = nn.Linear(self.hidden_size//2, self.hidden_size//2)
        self.linear_k_coarse = nn.Linear(self.hidden_size//2, self.hidden_size//2)
        self.linear_v_coarse = nn.Linear(self.hidden_size//2, self.hidden_size//2)

        self.linear_weights = nn.Linear(self.hidden_size*3, 3)
        self.linear_phrases = nn.Linear(self.hidden_size//2, self.hidden_size)
        self.linear_extend_pic = nn.Linear(self.hidden_size//2, self.hidden_size//2)
        self.dropout_linear = nn.Dropout(0.5)

        # ── 实体类型嵌入 (Entity Type Injection) ──
        # 5 类: unknown(0), per(1), org(2), loc(3), misc(4)
        self.entity_type_embedding = nn.Embedding(5, 768)  # [num_types, 768] = BERT hidden dim

        # ── ROC式 token 注入 ──
        # entity type → [unused] token 映射 (字符串 key, 与 item['h_type'] 一致)
        # 在实体 marker token 前插入, 让 BERT attention 感知类型
        self.type_marker_tokens = {
            'unknown': '[unused6]',
            'per': '[unused7]',
            'org': '[unused8]',
            'loc': '[unused9]',
            'misc': '[unused10]',
        }
        # 预计算 token id (从 tokenizer vocab 获取)
        self._type_marker_ids = None  # 延迟初始化, 在第一次 tokenize 时构建

    def forward(self, token, att_mask, pos1, pos2, token_phrase, att_mask_phrase,
                image_diff, image_ori, image_diff_objects, image_ori_objects, weights,
                entity_types=None):
        """
        Args:
            token: (B, L), index of tokens
            att_mask: (B, L), attention mask (1 for contents and 0 for padding)
            pos1: (B, 1), position of the head entity starter
            pos2: (B, 1), position of the tail entity starter
            image_ori: the original images from the dataset
            image_ori_objects: the visual objects from the original images
            images_diff: the generated images from stable-diffusion
            images_diff_objects: the visual objects from the generated images
            weights: the correlation coefficient between text and two types of images
            entity_types: (B, 2), [head_type_id, tail_type_id], optional
        """

        feature_DifImg_FineGrained = self.model_resnet50.forward_features(image_diff)
        feature_OriImg_FineGrained = self.model_resnet50.forward_features(image_ori)
        feature_DifImg_CoarseGrained = self.model_resnet50.forward_features(image_diff_objects)
        feature_OriImg_CoarseGrained = self.model_resnet50.forward_features(image_ori_objects)

        pic_diff = torch.reshape(feature_DifImg_FineGrained, (-1,2048,49))
        pic_diff = torch.transpose(pic_diff, 1, 2)
        pic_diff = torch.reshape(pic_diff, (-1, 49, 2048))
        pic_diff = self.linear_pic(pic_diff)
        pic_diff_ = torch.sum(pic_diff, dim=1)

        pic_ori = torch.reshape(feature_OriImg_FineGrained, (-1, 2048, 49))
        pic_ori = torch.transpose(pic_ori, 1, 2)
        pic_ori = torch.reshape(pic_ori, (-1, 49, 2048))
        pic_ori = self.linear_pic(pic_ori)
        pic_ori_ = torch.sum(pic_ori,dim=1)

        pic_diff_objects = torch.reshape(feature_DifImg_CoarseGrained, (-1, 2048, 49))
        pic_diff_objects = torch.transpose(pic_diff_objects, 1, 2)
        pic_diff_objects = torch.reshape(pic_diff_objects, (-1, 3, 49, 2048))
        pic_diff_objects = torch.sum(pic_diff_objects, dim=2)
        pic_diff_objects = self.linear_pic(pic_diff_objects)
        pic_diff_objects_ = torch.sum(pic_diff_objects,dim=1)

        pic_ori_objects = torch.reshape(feature_OriImg_CoarseGrained, (-1, 2048, 49))
        pic_ori_objects = torch.transpose(pic_ori_objects, 1, 2)
        pic_ori_objects = torch.reshape(pic_ori_objects, (-1, 3, 49, 2048))
        pic_ori_objects = torch.sum(pic_ori_objects, dim=2)
        pic_ori_objects = self.linear_pic(pic_ori_objects)
        pic_ori_objects_ = torch.sum(pic_ori_objects,dim=1)

        output_text = self.bert(token, attention_mask=att_mask)
        hidden_text = output_text[0]

        output_phrases = self.bert(token_phrase, attention_mask=att_mask_phrase)
        hidden_phrases = output_phrases[0]

        hidden_k_text = self.linear_k_fine(hidden_text)
        hidden_v_text = self.linear_v_fine(hidden_text)
        pic_q_diff = self.linear_q_fine(pic_diff)
        pic_diffusion = torch.sum(torch.tanh(self.att(pic_q_diff, hidden_k_text, hidden_v_text)), dim=1)

        hidden_k_text = self.linear_k_fine(hidden_text)
        hidden_v_text = self.linear_v_fine(hidden_text)
        pic_q_origin = self.linear_q_fine(pic_ori)
        pic_original = torch.sum(torch.tanh(self.att(pic_q_origin, hidden_k_text, hidden_v_text)), dim=1)

        hidden_k_phrases = self.linear_k_coarse(hidden_phrases)
        hidden_v_phrases = self.linear_v_coarse(hidden_phrases)
        pic_q_diff_objects = self.linear_q_coarse(pic_diff_objects)
        pic_diffusion_objects = torch.sum(torch.tanh(self.att(pic_q_diff_objects, hidden_k_phrases, hidden_v_phrases)), dim=1)

        hidden_k_phrases = self.linear_k_coarse(hidden_phrases)
        hidden_v_phrases = self.linear_v_coarse(hidden_phrases)
        pic_q_ori_objects = self.linear_q_coarse(pic_ori_objects)
        pic_original_objects = torch.sum(torch.tanh(self.att(pic_q_ori_objects, hidden_k_phrases, hidden_v_phrases)), dim=1)

        # coarse-grained textual features
        hidden_phrases = torch.sum(hidden_phrases, dim=1)
        hidden_phrases = self.linear_phrases(hidden_phrases)

        # Get entity start hidden state
        onehot_head = torch.zeros(hidden_text.size()[:2]).float().to(hidden_text.device)  # (B, L)
        onehot_tail = torch.zeros(hidden_text.size()[:2]).float().to(hidden_text.device)  # (B, L)
        onehot_head = onehot_head.scatter_(1, pos1, 1)
        onehot_tail = onehot_tail.scatter_(1, pos2, 1)
        head_hidden = (onehot_head.unsqueeze(2) * hidden_text).sum(1)  # (B, H)
        tail_hidden = (onehot_tail.unsqueeze(2) * hidden_text).sum(1)  # (B, H)

        # --- CVA: Cross-View Agreement ---
        # 4 个视角特征 (在 CLIP 加权合并之前的原始跨模态特征)
        f_ori = pic_original + pic_ori_            # 原图细粒度 [B, 384]
        f_ori_obj = pic_original_objects + pic_ori_objects_  # 原图粗粒度 [B, 384]
        f_diff = pic_diffusion + pic_diff_          # SD 生成图细粒度 [B, 384]
        f_diff_obj = pic_diffusion_objects + pic_diff_objects_  # SD 生成图粗粒度 [B, 384]
        views = torch.stack([f_ori, f_ori_obj, f_diff, f_diff_obj], dim=1)  # [B, 4, 384]
        views_norm = F.normalize(views, p=2, dim=-1)
        sim_matrix = torch.bmm(views_norm, views_norm.transpose(1, 2))  # [B, 4, 4]
        triu_indices = torch.triu_indices(4, 4, offset=1, device=views.device)
        cva_pairs = sim_matrix[:, triu_indices[0], triu_indices[1]]  # [B, 6]
        cva_score = cva_pairs.mean(dim=-1, keepdim=True)  # [B, 1], 值域 [-1, 1]

        # ── 实体类型注入 (Entity Type Injection) ──
        # 当 entity_type_token=True 时, 类型信息已通过 [unused] token 注入 BERT, 跳过加法注入
        if entity_types is not None and not self.entity_type_token:
            head_type_embed = self.entity_type_embedding(entity_types[:, 0])  # [B, 768]
            tail_type_embed = self.entity_type_embedding(entity_types[:, 1])  # [B, 768]
            head_hidden = head_hidden + head_type_embed
            tail_hidden = tail_hidden + tail_type_embed

        # fine-grained textual features
        x = torch.cat([head_hidden, tail_hidden], dim=-1)
        
        pic_ori_final = (pic_original+pic_ori_) * weights[:, 1].reshape(-1, 1) + (pic_original_objects+pic_ori_objects_) * weights[:, 0].reshape(-1,1)
        pic_diff_final = (pic_diffusion+pic_diff_) * weights[:, 3].reshape(-1, 1) + (pic_diffusion_objects+pic_diff_objects_) * weights[:, 2].reshape(-1, 1)
        
        pic_ori = torch.tanh(self.linear_extend_pic(pic_ori_final))
        pic_diff = torch.tanh(self.linear_extend_pic(pic_diff_final))
        
        x = torch.cat([x, hidden_phrases, pic_ori, pic_diff], dim=-1)
        x = self.linear_final(self.dropout_linear(x))

        # --- KAD 需要的额外输出 ---
        # text_cls: BERT [CLS] token 向量, shape [B, 768]
        text_cls = hidden_text[:, 0, :]
        # img_global: 图像全局特征 (ori + diff 的平均), shape [B, 768]
        img_global = (pic_ori_ + pic_diff_) / 2.0

        return x, text_cls, img_global, cva_score

    def tokenize(self, item):
        """
        Args:
            item: data instance containing 'text' / 'token', 'h' and 't'
            When entity_type_token=True, also expects 'h_type' and 't_type'
        Return:
            Name of the relation of the sentence
        """
        if len(item) == 5 and not isinstance(item, dict):
            indexed_tokens = self.tokenizer.convert_tokens_to_ids(item)
            indexed_tokens = torch.tensor(indexed_tokens).long().unsqueeze(0)

            return indexed_tokens

        # Sentence -> token
        if 'text' in item:
            sentence = item['text']
            is_token = False
        elif 'token' in item:
            sentence = item['token']
            is_token = True

        pos_head = item['h']['pos']
        pos_tail = item['t']['pos']

        pos_min = pos_head
        pos_max = pos_tail
        if pos_head[0] > pos_tail[0]:
            pos_min = pos_tail
            pos_max = pos_head
            rev = True
        else:
            rev = False

        if not is_token:
            sent0 = self.tokenizer.tokenize(sentence[:pos_min[0]])
            ent0 = self.tokenizer.tokenize(sentence[pos_min[0]:pos_min[1]])
            sent1 = self.tokenizer.tokenize(sentence[pos_min[1]:pos_max[0]])
            ent1 = self.tokenizer.tokenize(sentence[pos_max[0]:pos_max[1]])
            sent2 = self.tokenizer.tokenize(sentence[pos_max[1]:])
        else:
            sent0 = self.tokenizer.tokenize(' '.join(sentence[:pos_min[0]]))
            ent0 = self.tokenizer.tokenize(' '.join(sentence[pos_min[0]:pos_min[1]]))
            sent1 = self.tokenizer.tokenize(' '.join(sentence[pos_min[1]:pos_max[0]]))
            ent1 = self.tokenizer.tokenize(' '.join(sentence[pos_max[0]:pos_max[1]]))
            sent2 = self.tokenizer.tokenize(' '.join(sentence[pos_max[1]:]))

        if self.mask_entity:
            ent0 = ['[unused4]'] if not rev else ['[unused5]']
            ent1 = ['[unused5]'] if not rev else ['[unused4]']
        else:
            ent0 = ['[unused0]'] + ent0 + ['[unused1]'] if not rev else ['[unused2]'] + ent0 + ['[unused3]']
            ent1 = ['[unused2]'] + ent1 + ['[unused3]'] if not rev else ['[unused0]'] + ent1 + ['[unused1]']

        # ── ROC式实体类型 token 注入 ──
        # 在实体 marker ([unused0]/[unused2]) 前插入类型 marker token
        # 例如: [CLS] [unused7] [unused0] Apple [unused1] is ... [SEP]
        # skip_unknown_type=True 时, 'unknown' 类型不注入任何 token
        if self.entity_type_token and 'h_type' in item and 't_type' in item:
            # 延迟初始化 type marker token ids
            if self._type_marker_ids is None:
                self._type_marker_ids = {
                    k: self.tokenizer.convert_tokens_to_ids(v)
                    for k, v in self.type_marker_tokens.items()
                }
            h_type_marker = [] if (self.skip_unknown_type and item['h_type'] == 'unknown') else [self.type_marker_tokens[item['h_type']]]
            t_type_marker = [] if (self.skip_unknown_type and item['t_type'] == 'unknown') else [self.type_marker_tokens[item['t_type']]]
            if not rev:
                ent0 = h_type_marker + ent0  # 类型 marker 在实体 marker 之前
                ent1 = t_type_marker + ent1
            else:
                ent0 = t_type_marker + ent0
                ent1 = h_type_marker + ent1

        re_tokens = ['[CLS]'] + sent0 + ent0 + sent1 + ent1 + sent2 + ['[SEP]']
        pos1 = 1 + len(sent0) if not rev else 1 + len(sent0 + ent0 + sent1)
        pos2 = 1 + len(sent0 + ent0 + sent1) if not rev else 1 + len(sent0)
        pos1 = min(self.max_length - 1, pos1)
        pos2 = min(self.max_length - 1, pos2)
        indexed_tokens = self.tokenizer.convert_tokens_to_ids(re_tokens)
        avai_len = len(indexed_tokens)

        # Position
        pos1 = torch.tensor([[pos1]]).long()
        pos2 = torch.tensor([[pos2]]).long()

        # Padding
        if self.blank_padding:
            while len(indexed_tokens) < self.max_length:
                indexed_tokens.append(0)  # 0 is id for [PAD]
            indexed_tokens = indexed_tokens[:self.max_length]
        indexed_tokens = torch.tensor(indexed_tokens).long().unsqueeze(0)  # (1, L)

        # Attention mask
        att_mask = torch.zeros(indexed_tokens.size()).long()  # (1, L)
        att_mask[0, :avai_len] = 1

        phrases = item['grounding']
        token_phrases =self.tokenizer.convert_tokens_to_ids(phrases.split(' '))
        while len(token_phrases)<6:
            token_phrases.append(0)
        token_phrases = token_phrases[:6]
        token_phrases = torch.tensor(token_phrases).long().unsqueeze(0)
        att_mask_phrases = torch.zeros(token_phrases.size()).long()
        return indexed_tokens, att_mask, pos1, pos2, token_phrases, att_mask_phrases

    # the attention mechanism
    def att(self, query, key, value):
        d_k = query.size(-1)

        scores = torch.matmul(
            query, key.transpose(-2, -1)
        ) / math.sqrt(d_k)  # (5,50)
        att_map = F.softmax(scores, dim=-1)

        return torch.matmul(att_map, value)

    def init_weights(self, module):
        """ Initialize the weights.
        """
        if isinstance(module, (nn.Linear, nn.Embedding)):
            module.weight.data.normal_(mean=0.0, std=0.05)


class MLP(nn.Module):
    def __init__(self, input_sizes, dropout_prob=0.2, bias=False):
        super(MLP, self).__init__()
        self.layers = nn.ModuleList()
        for i in range(1, len(input_sizes)):
            self.layers.append(nn.Linear(input_sizes[i - 1], input_sizes[i], bias=bias))
        self.norm_layers = nn.ModuleList()
        if len(input_sizes) > 2:
            for i in range(1, len(input_sizes) - 1):
                self.norm_layers.append(nn.LayerNorm(input_sizes[i]))
        self.drop_out = nn.Dropout(p=dropout_prob)

    def forward(self, x):
        for i, layer in enumerate(self.layers):
            x = layer(self.drop_out(x))
            if i < len(self.layers) - 1:
                # x = gelu(x)
                x = relu(x)
                if len(self.norm_layers):
                    x = self.norm_layers[i](x)
        return x




