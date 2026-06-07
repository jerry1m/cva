# coding:utf-8
import torch
import numpy as np
import json
import opennre.encoder, opennre.model, opennre.framework
import sys
import os
import argparse
import random
import logging
from tqdm import tqdm

parser = argparse.ArgumentParser()
parser.add_argument('--pretrain_path', default='bert-base-uncased',
                    help='Pre-trained ckpt path / model name (hugginface)')
parser.add_argument('--ckpt', default='default',
                    help='Checkpoint name')
parser.add_argument('--only_test', action='store_true',
                    help='Only run test')
parser.add_argument('--mask_entity', action='store_true',
                    help='Mask entity mentions')

# Data
parser.add_argument('--metric', default='micro_f1', choices=['micro_f1', 'acc'],
                    help='Metric for picking up best checkpoint')
parser.add_argument('--train_file', default='', type=str,
                    help='Training data file')
parser.add_argument('--val_file', default='', type=str,
                    help='Validation data file')
parser.add_argument('--test_file', default='', type=str,
                    help='Test data file')
parser.add_argument('--rel2id_file', default='', type=str,
                    help='Relation to ID file')

# Hyper-parameters
parser.add_argument('--batch_size', default=32, type=int,
                    help='Batch size')
parser.add_argument('--lr', default=2e-5, type=float,
                    help='Learning rate')
parser.add_argument('--max_length', default=128, type=int,
                    help='Maximum sentence length')
parser.add_argument('--max_epoch', default=8, type=int,
                    help='Max number of training epochs')
parser.add_argument('--sample_ratio', default=1.0, type=float,
                    help="only for low resource.")

# KAD hyper-parameters
parser.add_argument('--kad_alpha', default=0.1, type=float,
                    help='KAD contrastive loss weight')
parser.add_argument('--kad_beta', default=0.05, type=float,
                    help='KAD MMD alignment loss weight')
parser.add_argument('--cva_alpha', default=0.0, type=float,
                    help='CVA (Cross-View Agreement) weight for per-sample CE weighting')
parser.add_argument('--attnmixup_gamma', default=0.0, type=float,
                    help='AttnMixup auxiliary loss weight (0=disable)')
parser.add_argument('--entity_type', default=1, type=int, choices=[0,1],
                    help='Entity Type Injection (0=disable, 1=enable)')
parser.add_argument('--entity_type_token', action='store_true',
                    help='ROC式 Entity Type Marker Token 注入 (在实体 marker 前插入 [unused6]~[unused10])')
parser.add_argument('--skip_unknown_type', action='store_true',
                    help='当 entity_type_token=True 时, 跳过 "unknown" 类型的 token 注入')

parser.add_argument('--seed', default=47, type=int,
                    help='Random seed for reproducibility')
parser.add_argument('--run_id', default='', type=str,
                    help='Run ID for loading existing checkpoint (only_test mode)')
args = parser.parse_args()

# 生成唯一 RUN_ID (时间戳 + 随机后缀，防止并发覆盖)
import datetime
RUN_ID = args.run_id if args.run_id else datetime.datetime.now().strftime('%Y%m%d_%H%M%S') + f'_{random.randint(100,999)}'

# Some basic settings
if not os.path.exists('ckpt'):
    os.mkdir('ckpt')
ckpt_path = 'ckpt/{}_{}.pth.tar'.format(args.ckpt, RUN_ID)

# text
root_path = '.'
args.train_file = os.path.join(root_path, 'data', 'txt/ours_train.txt')
args.val_file = os.path.join(root_path, 'data', 'txt/ours_val.txt')
args.test_file = os.path.join(root_path, 'data', 'txt/ours_test.txt')
# original image
# root_path2 = '/home/thecharm/re/RE/benchmark/ours/'
# args.pic_train_file = os.path.join(root_path2,  'img_org/train')
# args.pic_val_file = os.path.join(root_path2,   'img_org/val')
# args.pic_test_file = os.path.join(root_path2,   'img_org/test')
args.pic_train_file = os.path.join(root_path, 'data',  'img_org/train')
args.pic_val_file = os.path.join(root_path, 'data',  'img_org/val')
args.pic_test_file = os.path.join(root_path, 'data',  'img_org/test')
# target relations
args.rel2id_file = os.path.join(root_path, 'data', 'ours_rel2id.json')
if not os.path.exists(args.test_file):
    logging.warn("Test file {} does not exist! Use val file instead".format(args.test_file))
    args.test_file = args.val_file
args.metric = 'micro_f1'

logging.info('Arguments:')
for arg in vars(args):
    logging.info('    {}: {}'.format(arg, getattr(args, arg)))

rel2id = json.load(open(args.rel2id_file))
id2rel = {v: k for k, v in rel2id.items()}

# Define the sentence encoder
sentence_encoder = opennre.encoder.TMR_RE(
        max_length=args.max_length,
        pretrain_path=args.pretrain_path,
        mask_entity=args.mask_entity,
        entity_type_token=args.entity_type_token,
        skip_unknown_type=args.skip_unknown_type,
        )

# Set random seeds
random.seed(args.seed)
np.random.seed(args.seed)
torch.manual_seed(args.seed)
torch.cuda.manual_seed_all(args.seed)

# Define the model
model = opennre.model.SoftmaxNN(
    sentence_encoder=sentence_encoder,
    num_class=len(rel2id),
    use_entity_type=bool(args.entity_type)
)
model.rel2id = rel2id  # SentenceRE framework 需要 model.rel2id 来初始化 DataLoader
model.id2rel = id2rel  # infer 方法需要 id2rel

# Define the whole training framework
framework = opennre.framework.SentenceRE(
    train_path=args.train_file,
    train_pic_path=args.pic_train_file,
    val_path=args.val_file,
    val_pic_path=args.pic_val_file,
    test_path=args.test_file,
    test_pic_path=args.pic_test_file,
    model=model,
    ckpt=ckpt_path,
    batch_size=args.batch_size,
    max_epoch=args.max_epoch,
    lr=args.lr,
    opt='adamw',
    sample_ratio=args.sample_ratio,
    kad_alpha=args.kad_alpha,
    kad_beta=args.kad_beta,
    cva_alpha=args.cva_alpha,
    attnmixup_gamma=args.attnmixup_gamma
)

# Train the model
if not args.only_test:
    framework.train_model('micro_f1')

# Val
for loader in [framework.val_loader]:
    framework.load_state_dict(torch.load(ckpt_path)['state_dict'])
    result, correct_category, org_category, n_category, data_pred_t, data_pred_f, id_list, feature_list = framework.eval_model(
        loader)
    acc_category = correct_category / org_category
    # Print the result
    logging.info('Val set results:\n')
    logging.info('Accuracy: {}\n'.format(result['acc']))
    logging.info('Micro precision: {}\n'.format(result['micro_p']))
    logging.info('Micro recall: {}\n'.format(result['micro_r']))
    logging.info('Micro F1: {}'.format(result['micro_f1']))

# Test
for loader in [framework.test_loader]:
    framework.load_state_dict(torch.load(ckpt_path)['state_dict'])
    result, correct_category, org_category, n_category, data_pred_t, data_pred_f, id_list, feature_list = framework.eval_model(
        loader)
    acc_category = correct_category / org_category
    # Print the result
    logging.info('Test set results:\n')
    logging.info('Accuracy: {}\n'.format(result['acc']))
    logging.info('Micro precision: {}\n'.format(result['micro_p']))
    logging.info('Micro recall: {}\n'.format(result['micro_r']))
    logging.info('Micro F1: {}'.format(result['micro_f1']))
    with open('./results/test/' + args.ckpt + f'_{RUN_ID}_result.txt', 'w') as f:
        for i in range(len(rel2id)):
            f.write(str(id2rel[i]) + ':' + str(acc_category[i]) + 'the count is ' + str(n_category[i]) + '\n')
        f.write('Test set results: \n')
        f.write('Accuracy: {}\n'.format(result['acc']))
        f.write('Micro precision: {}\n'.format(result['micro_p']))
        f.write('Micro recall: {}\n'.format(result['micro_r']))
        f.write('Micro F1: {}\n'.format(result['micro_f1']))
    with open('./results/test/' + args.ckpt + f'_{RUN_ID}_data_with_pred_t.json', 'w', encoding='UTF-8') as f1:
        for i in range(len(data_pred_t)):
            f1.write(data_pred_t[i] + "\n")
    with open('./results/test/' + args.ckpt + f'_{RUN_ID}_data_with_pred_f.json', 'w', encoding='UTF-8') as f2:
        for i in range(len(data_pred_f)):
            f2.write(data_pred_f[i] + "\n")
