import os, logging, json
from tqdm import tqdm
import torch
import torch.nn.functional as F
from torch import nn, optim
from .data_loader import SentenceRELoader
from .utils import AverageMeter
import numpy as np
from sklearn import metrics
try:
    from seqeval.metrics import f1_score  # 未使用，仅兼容旧版
except:
    pass

class SentenceRE(nn.Module):
    def __init__(self,
                 model,
                 train_path,
                 train_pic_path,
                 val_path,
                 val_pic_path,
                 test_path,
                 test_pic_path,
                 ckpt,
                 batch_size=64,
                 max_epoch=100,
                 lr=0.1,
                 weight_decay=1e-3,
                 warmup_step=300,
                 opt='adamw',
                 sample_ratio=1.0,
                 kad_alpha=0.1,
                 kad_beta=0.05,
                 cva_alpha=0.0,
                 attnmixup_gamma=0.0,
                 attnmixup_queue_size=1024,
                 attnmixup_sample_k=24,
                 mixup_alpha=0.2):

        super().__init__()
        self.max_epoch = max_epoch
        # Load data
        if train_path != None:
            self.train_loader = SentenceRELoader(
                train_path,
                train_pic_path,
                model.rel2id,
                model.sentence_encoder.tokenize,
                batch_size,
                True,
                sample_ratio=sample_ratio)

        if val_path != None:
            self.val_loader = SentenceRELoader(
                val_path,
                val_pic_path,
                model.rel2id,
                model.sentence_encoder.tokenize,
                batch_size,
                False,
                sample_ratio=sample_ratio)

        if test_path != None:
            self.test_loader = SentenceRELoader(
                test_path,
                test_pic_path,
                model.rel2id,
                model.sentence_encoder.tokenize,
                batch_size,
                False,
                sample_ratio=sample_ratio)
        # Model
        self.model = model
        self.parallel_model = nn.DataParallel(self.model)
        # Criterion
        self.criterion = nn.CrossEntropyLoss()
        # Params and optimizer
        params = self.parameters()
        self.lr = lr
        if opt == 'sgd':
            self.optimizer = optim.SGD(params, lr, weight_decay=weight_decay)
        elif opt == 'adam':
            self.optimizer = optim.Adam(params, lr, weight_decay=weight_decay)
        elif opt == 'adamw':  # Optimizer for BERT
            from torch.optim import AdamW
            params = list(self.named_parameters())
            no_decay = ['bias', 'LayerNorm.bias', 'LayerNorm.weight']
            grouped_params = [
                {
                    'params': [p for n, p in params if not any(nd in n for nd in no_decay)],
                    'weight_decay': 0.01,
                    'lr': lr,
                    'ori_lr': lr
                },
                {
                    'params': [p for n, p in params if any(nd in n for nd in no_decay)],
                    'weight_decay': 0.0,
                    'lr': lr,
                    'ori_lr': lr
                }
            ]
            self.optimizer = AdamW(grouped_params)
        else:
            raise Exception("Invalid optimizer. Must be 'sgd' or 'adam' or 'adamw'.")
        # Warmup
        if warmup_step > 0:
            from transformers import get_linear_schedule_with_warmup
            training_steps = self.train_loader.dataset.__len__() // batch_size * self.max_epoch
            self.scheduler = get_linear_schedule_with_warmup(self.optimizer, num_warmup_steps=warmup_step,
                                                             num_training_steps=training_steps)
        else:
            self.scheduler = None
        # KAD hyper-parameters
        self.kad_alpha = kad_alpha
        self.kad_beta = kad_beta
        # CVA hyper-parameters
        self.cva_alpha = cva_alpha

        # AttnMixup hyper-parameters
        self.attnmixup_gamma = attnmixup_gamma
        self.attnmixup_sample_k = attnmixup_sample_k

        if self.attnmixup_gamma > 0:
            from opennre.model.softmax_nn import AttnMixupLayer
            self.attnmixup_layer = AttnMixupLayer(
                feat_dim=model.sentence_encoder.hidden_size,
                mixup_alpha=mixup_alpha,
            )
            # 文本特征队列 (FIFO, 主 GPU 管理, 不在 DataParallel 内)
            self.rep_queue = torch.randn(attnmixup_queue_size,
                                         model.sentence_encoder.hidden_size)
            self.rep_queue = F.normalize(self.rep_queue, p=2, dim=-1)
            self.rep_queue_ptr = 0
        else:
            self.attnmixup_layer = None
            self.rep_queue = None

        # Cuda
        if torch.cuda.is_available():
            self.cuda()
        # Ckpt
        self.ckpt = ckpt

    def train_model(self, metric='acc'):
        best_metric = 0
        global_step = 0
        loader = [self.train_loader]
        for epoch in range(self.max_epoch):
            self.train()
            logging.info("=== Epoch %d train ===" % epoch)
            avg_loss = AverageMeter()
            avg_acc = AverageMeter()
            avg_f1 = AverageMeter()
            for l1 in loader:
                t = tqdm(l1, ncols=110)
                for iter, data in enumerate(t):
                    if torch.cuda.is_available():
                        for i in range(len(data)):
                            try:
                                data[i] = data[i].cuda()
                            except:
                                pass

                    label = data[0]
                    img_id = data[1]
                    args = data[2:]

                    logits, rep, con_loss, mmd_loss, cva_score = self.parallel_model(*args)

                    # KAD 损失的标量聚合 (DataParallel 下各 GPU 的损失被拼接)
                    con_loss = con_loss.mean() if con_loss.dim() > 0 else con_loss
                    mmd_loss = mmd_loss.mean() if mmd_loss.dim() > 0 else mmd_loss
                    cva_score = cva_score.mean() if cva_score.dim() > 1 else cva_score

                    # CVA 加权交叉熵: 4 视角一致性高的样本赋予更高权重
                    if self.cva_alpha > 0:
                        per_sample_ce = F.cross_entropy(logits, label, reduction='none')
                        cva_weight = 1.0 + self.cva_alpha * cva_score.squeeze(-1).detach()
                        ce_loss = (per_sample_ce * cva_weight).mean()
                    else:
                        ce_loss = self.criterion(logits, label)

                    # AttnMixup (单 GPU, DataParallel 外)
                    if self.attnmixup_gamma > 0 and self.training:
                        rep_history = self._sample_rep_queue(rep.device)
                        rep_star, rep_mixed = self.attnmixup_layer(rep, rep_history)
                        logits_mix = self.model.fc(rep_mixed)
                        mixup_loss = F.cross_entropy(logits_mix, label)
                        self._enqueue_rep(rep.detach())
                    else:
                        mixup_loss = 0.0

                    loss = (
                        ce_loss
                        + self.kad_alpha * con_loss
                        + self.kad_beta * mmd_loss
                        + self.attnmixup_gamma * mixup_loss
                    )

                    score, pred = logits.max(-1)  # (B)
                    acc = float((pred == label).long().sum()) / label.size(0)
                    f1 = metrics.f1_score(pred.cpu(), label.cpu(), average='macro')
                    avg_loss.update(loss.item(), label.size(0))
                    avg_acc.update(acc, label.size(0))
                    avg_f1.update(f1, label.size(0))
                    # Log
                    postfix_dict = dict(loss=avg_loss.avg, acc=avg_acc.avg, f1=avg_f1.avg,
                                        con=con_loss.item(), mmd=mmd_loss.item(),
                                        cva=cva_score.mean().item())
                    if self.attnmixup_gamma > 0:
                        postfix_dict['mix'] = mixup_loss.item() if isinstance(mixup_loss, torch.Tensor) else mixup_loss
                    t.set_postfix(**postfix_dict)
                    # Optimize
                    loss.backward()
                    self.optimizer.step()
                    if self.scheduler is not None:
                        self.scheduler.step()
                    self.optimizer.zero_grad()
                    global_step += 1

            # Val
            logging.info("=== Epoch %d val ===" % epoch)
            result, correct_category, org_category, n_category, data_pred_t, data_pred_f, id_list, feature_list = self.eval_model(
                self.val_loader)
            logging.info('Metric {} current / best: {} / {}'.format(metric, result[metric], best_metric))
            if result[metric] > best_metric:
                best_metric = result[metric]

                folder_path = '/'.join(self.ckpt.split('/')[:-1])
                if not os.path.exists(folder_path):
                    os.mkdir(folder_path)
                torch.save({'state_dict': self.model.state_dict()}, self.ckpt)
                logging.info("Best ckpt and saved.")
        logging.info("Best %s on val set: %f" % (metric, best_metric))

    def eval_model(self, eval_loader):
        self.eval()
        avg_acc = AverageMeter()
        avg_loss = AverageMeter()
        pred_result = []
        id_list = []
        feature_list = []
        with torch.no_grad():
            t = tqdm(eval_loader, ncols=110)
            for iter, data in enumerate(t):
                if torch.cuda.is_available():
                    for i in range(len(data)):
                        try:
                            data[i] = data[i].cuda()
                        except:
                            pass
                label = data[0]
                img_id = data[1]
                args = data[2:]
                outputs = self.parallel_model(*args)
                logits, rep = outputs[0], outputs[1]  # KAD 额外输出在 eval 时忽略
                loss = self.criterion(logits, label)
                score, pred = logits.max(-1)  # (B)
                id_list.append(img_id)
                feature_list.append(rep)
                # Save result
                for i in range(pred.size(0)):
                    pred_result.append(pred[i].item())

                # Log
                acc = float((pred == label).long().sum()) / label.size(0)
                avg_acc.update(acc, pred.size(0))
                avg_loss.update(loss.item(), pred.size(0))
                t.set_postfix(loss=avg_loss.avg, acc=avg_acc.avg)
        result, correct_category, org_category, n_category, data_pred_t, data_pred_f = eval_loader.dataset.eval(
            pred_result)
        # save prediction into JSON (每次 eval 用 ckpt 名区分，避免 val/test 互相覆盖)
        ckpt_basename = os.path.splitext(os.path.basename(self.ckpt))[0]
        pred_json_path = f'./pred_results_{ckpt_basename}.json'
        with open(pred_json_path, 'w') as f2:
            json.dump(pred_result, f2)
        return result, correct_category, org_category, n_category, data_pred_t, data_pred_f, id_list, feature_list

    @torch.no_grad()
    def _enqueue_rep(self, feat):
        """FIFO 入队: 当前 batch 的 rep 加入队列尾部"""
        B = feat.size(0)
        ptr = self.rep_queue_ptr
        end = min(ptr + B, self.rep_queue.size(0))
        put_len = end - ptr
        self.rep_queue[ptr:end] = feat[:put_len]
        if put_len < B:
            remaining = B - put_len
            self.rep_queue[0:remaining] = feat[put_len:]
            self.rep_queue_ptr = remaining
        else:
            self.rep_queue_ptr = end if end < self.rep_queue.size(0) else 0

    @torch.no_grad()
    def _sample_rep_queue(self, device):
        """从队列随机采样 K 个历史特征"""
        k = self.attnmixup_sample_k
        available = min(self.rep_queue_ptr, self.rep_queue.size(0))
        if available >= k:
            idx = torch.randperm(available, device='cpu')[:k]
            return self.rep_queue[idx].to(device)
        elif available > 0:
            rep_k = self.rep_queue[:available].to(device)
            pad = torch.zeros(k - available, rep_k.size(-1), device=device)
            return torch.cat([rep_k, pad], dim=0)
        else:
            return torch.zeros(k, self.rep_queue.size(-1), device=device)

    def load_state_dict(self, state_dict):
        self.model.load_state_dict(state_dict)

