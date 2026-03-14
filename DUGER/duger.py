#!/usr/bin/env Python
# coding=utf-8
from __future__ import absolute_import, print_function
import torch.utils.data
from torch.utils.tensorboard import SummaryWriter
from torch.backends import cudnn
from models.resnet_aug import resnet18_cifar_aux
from models.resnet_imagenet import resnet18_imagenet_aux
from tqdm import tqdm
from utils import mkdir_if_missing, logging, display, utils #collect_confusion_data
from torch.optim.lr_scheduler import StepLR
from ImageFolder import *
import torch.utils.data
import torchvision.transforms as transforms
from models.cvae import CVAE_Cifar
from CIFAR100 import CIFAR100
from copy import deepcopy
from configs_duger import get_train_args
import sys
import time
import torch.utils.data
import torchvision.datasets as datasets
from torch.utils.data import DataLoader, Subset, ConcatDataset
import torch.nn.functional as F
import numpy as np
 
cudnn.benchmark = True

def to_binary(labels,args):
    # Y_onehot is used to generate one-hot encoding
    y_onehot = torch.FloatTensor(len(labels), args.num_class)
    y_onehot.zero_()
    y_onehot.scatter_(1, labels.cpu()[:,None], 1)
    code_binary = y_onehot.cuda()
    return code_binary

def get_model(model):
    return deepcopy(model.state_dict())

def set_model_(model, state_dict):
    model.load_state_dict(deepcopy(state_dict))
    return model

def freeze_model(model):
    for param in model.parameters():
        param.requires_grad = False
    return model

class DistillKL(torch.nn.Module):
    """Distilling the Knowledge in a Neural Network"""
    def __init__(self, T):
        super(DistillKL, self).__init__()
        self.T = T

    def forward(self, y_s, y_t):
        p_s = torch.nn.functional.log_softmax(y_s/self.T, dim=1)
        p_t = torch.nn.functional.softmax(y_t/self.T, dim=1)
        loss = torch.nn.functional.kl_div(p_s, p_t, reduction='batchmean') * (self.T**2)
        return loss


def compute_average_forgetting(result_path, total_acc):
    """
    total_acc: 直接传入的准确率矩阵，形状大致为 [T, T]
               total_acc[t, k] = 在学完任务 t 之后，在任务 k 上的准确率
    result_path: 保存 aver_f.txt 的目录
    """

    # 1. 确保是 numpy 数组
    acc = np.array(total_acc, dtype=float)

    # 2. 只取前 T×T（有时列数可能比行多/少，这里保护一下）
    T = acc.shape[0]
    if acc.shape[1] < T:
        T = acc.shape[1]
        acc = acc[:T, :T]
    else:
        acc = acc[:T, :T]

    # 3. 最后一行是所有任务学完后的最终准确率 A_{T-1, k}
    final_acc = acc[T - 1, :]

    # 4. 计算每个任务的 forgetting F_k = best_acc_k - final_acc_k
    forgettings = []
    for k in range(T - 1):  # 最后一个任务不算遗忘
        # 该任务在被学完之后到倒数第二个时间步之间的最好准确率
        # 行范围 [k, T-1)，列固定为 k
        valid_hist = acc[k:T - 1, k]

        # 过滤掉 NaN（如果有没评估到的）
        valid_hist = valid_hist[np.isfinite(valid_hist)]
        if valid_hist.size == 0:
            # 没有效历史记录的话，遗忘记为 0（也可以选择跳过）
            F_k = 0.0
        else:
            best_acc = np.max(valid_hist)
            F_k = best_acc - final_acc[k]

        forgettings.append(F_k)

    # 5. 计算平均遗忘
    if len(forgettings) > 0:
        avg_forgetting = float(np.mean(forgettings))
    else:
        avg_forgetting = 0.0

    # 6. 写入 aver_f.txt
    out_path = result_path # os.path.join(result_path, "aver_f.txt")
    with open(out_path, "a+") as f:
        f.write("Per-task forgetting (absolute accuracy points):\n")
        f.write(" ".join(f"{v:.6f}" for v in forgettings) + "\n")
        f.write(f"Average forgetting: {avg_forgetting:.6f}\n")

    print(f"[Info] Average forgetting saved to {out_path}")
    print("Per-task forgetting:", forgettings)
    print("Average forgetting:", avg_forgetting)


def evaluate_sample_scores(model, dataset, batch_size, K=100, use_uncertainty=True, use_representativeness=True, use_diversity=True):
    """
    从每个类中分别选取 top-K 个：
    1. 不确定性高（entropy 最大）
    2. 代表性强（距离类中心最近）
    3. 多样性强（距离类中心最远）
    返回一个基于 dataset 的 Subset，用于后续训练。
    """
    model.eval()
    all_features, all_probs, all_targets = [], [], []
    num_samples = len(dataset)

    # 为了能和 dataset 的顺序对齐，这里不 shuffle
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)

    with torch.no_grad():
        for inputs, targets in loader:
            inputs = inputs.cuda()
            targets = targets.cuda()

            # 适配你当前的模型结构：
            # features = model.backbone(x), logits = model.backbone.embed(features)
            feats = model.backbone(inputs)
            logits = model.backbone.embed(feats)
            probs = F.softmax(logits, dim=1)

            all_probs.append(probs.cpu())
            all_features.append(feats.cpu())
            all_targets.append(targets.cpu())

    all_probs    = torch.cat(all_probs, dim=0)      # [N, C]
    all_features = torch.cat(all_features, dim=0)   # [N, D]
    all_targets  = torch.cat(all_targets, dim=0)    # [N]

    assert all_targets.shape[0] == num_samples

    # 1) 不确定性（熵）
    uncertainty = (-all_probs * torch.log(all_probs + 1e-8)).sum(dim=1)  # [N]

    # 2) / 3) 代表性 + 多样性
    unique_classes = all_targets.unique()
    represent_scores = torch.zeros(len(all_targets))
    diversity_scores = torch.zeros(len(all_targets))

    for c in unique_classes:
        cls_mask     = (all_targets == c)
        cls_indices  = torch.where(cls_mask)[0]          # 这些 index 就是 dataset 里的顺序
        cls_features = all_features[cls_mask]

        if cls_features.size(0) == 0:
            continue

        cls_center = cls_features.mean(dim=0, keepdim=True)
        dists = torch.norm(cls_features - cls_center, dim=1)

        represent_scores[cls_indices] = -dists   # 越近越代表
        diversity_scores[cls_indices] = dists    # 越远越多样

    # 4) 每个类分别取 top-K（不确定性 + 代表性 + 多样性）
    selected_indices = []
    for c in unique_classes:

        cls_mask    = (all_targets == c)
        cls_indices = torch.where(cls_mask)[0]

        if cls_indices.numel() == 0:
            continue

        # 类内 top-K 不确定性
        cls_uncert = uncertainty[cls_indices]
        k_uncert = min(K, cls_uncert.numel())
        _, top_uncert_idx = torch.topk(cls_uncert, k=k_uncert, largest=True)

        # 类内 top-K 代表性（距离最近）
        cls_repr = represent_scores[cls_indices]
        k_repr = min(K, cls_repr.numel())
        _, top_repr_idx = torch.topk(cls_repr, k=k_repr, largest=True)

        # 类内 top-K 多样性（距离最远）
        cls_div = diversity_scores[cls_indices]
        k_div = min(K, cls_div.numel())
        _, top_div_idx = torch.topk(cls_div, k=k_div, largest=True)

        selected_sub_idx = []
        if use_uncertainty:
            selected_sub_idx.append(top_uncert_idx)
            # print("use_uncertainty")
        if use_representativeness:
            selected_sub_idx.append(top_repr_idx)
            # print("use_representativeness")
        if use_diversity:
            selected_sub_idx.append(top_div_idx)
            # print("use_diversity")
        if len(selected_sub_idx) == 0:
            # print("noall")
            continue  # 三个都关了，直接跳过该类
        selected_sub_idx = torch.cat(selected_sub_idx)
        selected_cls = cls_indices[selected_sub_idx]


        # 映射回“全局样本下标”（与 dataset 顺序一致）
        # selected_cls = cls_indices[torch.cat([top_uncert_idx, top_repr_idx, top_div_idx])]
        selected_indices.extend(selected_cls.tolist())

    selected_indices = torch.unique(torch.tensor(selected_indices, dtype=torch.long))

    # 5) 构建子集（Subset 不需要 dataset.subset，兼容所有 PyTorch Dataset）
    selected_dataset = Subset(dataset, selected_indices.tolist())
    print(
        f"[DataSelec] Selected {len(selected_dataset)} samples "
        f"from {len(dataset)} (classes={len(unique_classes)}, K={K} per metric)."
    )
    return selected_dataset


def train_task(args, train_loader, current_task, pre_index=[], test_tasks=[], result_path='', curr_index=[], replay_ratio=[], class_order=[], num_class_per_task=0):
    
    # 原始数据集（用来做样本评估）
    base_train_dataset = train_loader.dataset
    subset_dataset = None
    subset_built = False
    
    num_class_per_task = (args.num_class-args.nb_cl_fg) // args.num_task
    if num_class_per_task==0:
        pass  # JT
    else:
        old_task_factor = args.nb_cl_fg // num_class_per_task + current_task - 1
    log_dir = args.log_dir
    mkdir_if_missing(log_dir)

    sys.stdout = logging.Logger(os.path.join(log_dir, 'log_task{}.txt'.format(current_task)))
    tb_writer = SummaryWriter(log_dir)
    display(args)
    # One-hot encoding or attribute encoding
    if args.data == 'imagenet_sub' or args.data == 'imagenet_full':
        model = resnet18_imagenet_aux(num_classes=args.num_class)
    elif args.data == 'cifar100':
        model = resnet18_cifar_aux(num_classes = 100)
    elif args.data == 'cifar10':
        model = resnet18_cifar_aux(num_classes = 10)
    elif args.data == 'mnist':
        model = resnet18_cifar_aux(num_classes = 10)
    elif args.data == 'fmnist':
        model = resnet18_cifar_aux(num_classes = 10)
    elif args.data == 'svhn':
        model = resnet18_cifar_aux(num_classes = 10)

    if current_task > 0:  # TODO
        model = torch.load(os.path.join(log_dir, 'task_' + str(current_task - 1).zfill(2) + '_%d_model.pkl' % int(args.epochs - 1)))  # , weights_only=False
        model_old = deepcopy(model)
        model_old.eval()
        model_old = freeze_model(model_old)

    model = model.cuda()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = StepLR(optimizer, step_size=args.lr_decay_step, gamma=args.lr_decay)
    loss_mse = torch.nn.MSELoss(reduction='sum')

    # Initialize generator and discriminator
    if current_task == 0:
        args.encoder_layer_sizes = [args.feat_dim, args.hidden_dim, args.hidden_dim]
        args.decoder_layer_sizes = [args.hidden_dim, args.hidden_dim, args.feat_dim]
        args.latent_size = args.latent_dim
        args.class_dim = args.num_class
        cvae = CVAE_Cifar(args)
    else:
        cvae = torch.load(os.path.join(log_dir, 'task_' + str(current_task - 1).zfill(2) + '_%d_model_vae.pkl' % int(args.epochs_vae - 1)))  # , weights_only=False
        cvae_old = deepcopy(cvae)
        cvae_old.eval()
        cvae_old = freeze_model(cvae_old)
    cvae = cvae.cuda()
    # print(cvae)  编码解码各三层
    vae_lr=args.lr
    optimizer_cvae = torch.optim.Adam(cvae.parameters(), lr=vae_lr)

    for p in cvae.parameters():  # set requires_grad to False
        p.requires_grad = False    

    ###############################################################Feature extractor training####################################################
    if current_task > 0:
        model = model.eval()
    if not os.path.exists(os.path.join(log_dir, 'task_' + str(current_task).zfill(2) + '_%d_model.pkl' % (args.epochs-1))) or 1==1:
        for epoch in tqdm(range(args.epochs)):

            # 在 warmup 结束后、第一次进入 epoch == warmup_epochs 时构建子集
            if (
                getattr(args, "data_selec", False)           # 是否启用样本选择
                and (epoch == args.warmup_epochs)           # warmup 之后
                and (not subset_built)                      # 只构建一次
            ):
                print("[DataSelec] Warmup finished. Start evaluating sample scores...")
                subset_dataset = evaluate_sample_scores(
                    model=model,
                    dataset=base_train_dataset,
                    batch_size=args.BatchSize,              # 和原来训练 batch 一致
                    K=getattr(args, "select_top_k", 10),    # 你可以再加一个参数控制 K
                    use_uncertainty=getattr(args, "use_uncertainty", True),
                    use_representativeness=getattr(args, "use_representativeness", True),
                    use_diversity=getattr(args, "use_diversity", True),
                )
                combined_dataset = ConcatDataset([base_train_dataset, subset_dataset])
                train_loader = torch.utils.data.DataLoader(
                    combined_dataset,
                    batch_size=args.BatchSize,
                    shuffle=True,
                    num_workers=args.nThreads,
                    drop_last=True,
                )
                subset_built = True
                print(f"[DataSelec] Train loader is now combined: "
                    f"{len(base_train_dataset)} + {len(subset_dataset)} = {len(combined_dataset)} samples.")


            loss_log = {'C/loss': 0.0,
                        'C/cls_previous': 0.0,
                        'C/cls_current': 0.0,
                        'C/aug_blockORkd': 0.0,
                        'C/aug_dist': 0.0}
            # scheduler.step()
            for batch, data in enumerate(train_loader, 0):
                inputs1, labels1 = data
                inputs1, labels1 = inputs1.cuda(), labels1.cuda()
                inputs, labels = inputs1, labels1   #!
                size = inputs.shape[1:]
                inputs = torch.stack([torch.rot90(inputs, k, (2, 3)) for k in range(4)], 1).view(-1, *size)
                labels = torch.stack([labels * 4 + i for i in range(4)], 1).view(-1)

                embed_feat, ss_logits = model(inputs, grad=True)

                loss = torch.zeros(1).cuda()
                cls_current = torch.zeros(1).cuda()  # classification loss for the current task
                cls_previous = torch.zeros(1).cuda()  # classification loss for the previous tasks
                aug_blockORkd = torch.zeros(1).cuda()  # augmented loss for the block-wise feature map or the knowledge distillation
                aug_dist = torch.zeros(1).cuda()  # augmented loss for the distance of the last blocks between previous and current model

                optimizer.zero_grad()
                if current_task == 0:
                    soft_feat = model.backbone.embed(embed_feat)
                    for i in range(len(ss_logits)):
                        aug_blockORkd = aug_blockORkd + torch.nn.CrossEntropyLoss()(ss_logits[i], labels)
                    cls_current = torch.nn.CrossEntropyLoss()(soft_feat[0::4], labels1)
                    loss = cls_current + aug_blockORkd
                else:
                    embed_feat_old, ss_logits_old = model_old(inputs)
                    aug_dist = torch.dist(embed_feat, embed_feat_old, 2)
                    aug_dist = old_task_factor * aug_dist
                    for i in range(len(ss_logits)-1):
                        aug_blockORkd = aug_blockORkd + DistillKL(args.tau)(ss_logits[i], ss_logits_old[i])
                    aug_blockORkd = old_task_factor * aug_blockORkd

                    embed_sythesis = []
                    embed_label_sythesis = []
                    
                    if (getattr(args, "replay_alloc", False)):
                        if current_task <= 1:  # 第1个任务不涉及过去的遗忘，正常重放
                            # n_prev = len(pre_index)
                            # # 一次性随机生成 BatchSize 个索引
                            # rand_indices = np.random.randint(0, n_prev, size=args.BatchSize)
                            # # 对应的类标签
                            # embed_label_sythesis.extend(pre_index[idx] for idx in rand_indices)
                            ind = list(range(len(pre_index)))
                            for _ in range(args.BatchSize):  # 对于每个batch，随机抽取学过的类编号
                                np.random.shuffle(ind)
                                embed_label_sythesis.append(pre_index[ind[0]])
                        else:
                            # 从第2个任务开始，开始用dp策略
                            replay_ratio_tensor = torch.from_numpy(replay_ratio).float().cuda()
                            allocation = torch.floor(replay_ratio_tensor * args.BatchSize).to(torch.int)
                            # print(f"allocation:{allocation}")
                            # allocation = torch.floor(replay_ratio * args.BatchSize).to(torch.int)
                            if torch.sum(allocation, dim=-1) < args.BatchSize:
                                addition_num = args.BatchSize-torch.sum(allocation, dim=-1)
                                _, indice = torch.min(allocation, dim=-1)
                                allocation[indice] += addition_num
                            assert torch.sum(allocation, dim=-1) == args.BatchSize
                            
                            for task_id, cur_size in enumerate(allocation):
                                if task_id==0:
                                    select_range = torch.tensor(
                                        class_order[0:args.nb_cl_fg]
                                    ).cuda()
                                else:
                                    select_range = torch.tensor(
                                        class_order[args.nb_cl_fg+num_class_per_task*(task_id-1) :args.nb_cl_fg+num_class_per_task*(task_id)]
                                    ).cuda()
                                
                                # print(f"select_range:{select_range}")
                                rand_idx = torch.randint(
                                    low=0,
                                    high=len(select_range),
                                    size=(cur_size,),
                                    device=select_range.device
                                )
                                selected_labels = select_range[rand_idx]
                                embed_label_sythesis.extend(selected_labels.tolist())
                            
                            # for _idx, replay_count in enumerate(allocation):
                            #     # for classes_idx in pre_index:
                            #     embed_label_sythesis += [pre_index[_idx]]*replay_count
                            assert len(embed_label_sythesis) == args.BatchSize
                    
                    else:

                        allocation = [0] * (1+args.num_task)
                        ind = list(range(len(pre_index)))
                        for _ in range(args.BatchSize):  # 对于每个batch，随机抽取学过的类编号
                            np.random.shuffle(ind)
                            cls_label = pre_index[ind[0]]
                            embed_label_sythesis.append(cls_label)
                            if args.record_allocation:
                                # ===== 判断该类属于哪个 task =====
                                if cls_label < args.nb_cl_fg:
                                    task_id = 0
                                else:
                                    task_id = 1 + (cls_label - args.nb_cl_fg) // num_class_per_task
                                allocation[task_id] += 1

                    embed_label_sythesis = np.asarray(embed_label_sythesis)
                    embed_label_sythesis = torch.from_numpy(embed_label_sythesis).cuda()

                    z = torch.Tensor(np.random.normal(0, 1, (args.BatchSize, args.latent_dim))).cuda()
                    embed_sythesis = cvae.inference(z, c=embed_label_sythesis.long())
                    embed_sythesis = torch.cat((embed_feat[0::4],embed_sythesis))
                    embed_label_sythesis = torch.cat((labels1,embed_label_sythesis.cuda()))
                    soft_feat_syt = model.backbone.embed(embed_sythesis)
                    batch_size1 = inputs1.shape[0]
                    cls_current = torch.nn.CrossEntropyLoss()(soft_feat_syt[:batch_size1], embed_label_sythesis[:batch_size1])
                    cls_current = cls_current / (old_task_factor + 1)
                    cls_previous = torch.nn.CrossEntropyLoss()(soft_feat_syt[batch_size1:], embed_label_sythesis[batch_size1:])
                    cls_previous = (cls_previous * old_task_factor) / (old_task_factor + 1)
                    loss = cls_current + cls_previous + (aug_blockORkd + aug_dist) * args.tradeoff
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 10000)
                optimizer.step()
                loss_log['C/loss'] += loss.item()
                loss_log['C/cls_current'] += cls_current.item()
                loss_log['C/cls_previous'] += cls_previous.item()
                loss_log['C/aug_blockORkd'] += aug_blockORkd.item()
                loss_log['C/aug_dist'] += aug_dist.item()
                if epoch == 0 and batch == 0:
                    print(50 * '#')
            scheduler.step()
            print('[CLS %05d]\t C/loss: %.3f \t C/cls_current: %.3f \t C/aug_blockORkd: %.3f \t C/cls_previous: %.3f \t C/aug_dist: %.3f'
                % (epoch + 1, loss_log['C/loss'], loss_log['C/cls_current'], loss_log['C/aug_blockORkd'], loss_log['C/cls_previous'], loss_log['C/aug_dist']))
            for k, v in loss_log.items():
                if v != 0:
                    tb_writer.add_scalar('Task {} - Classifier/{}'.format(current_task, k), v, epoch + 1)

            if epoch == args.epochs-1:
                torch.save(model, os.path.join(log_dir, 'task_' + str(current_task).zfill(2) + '_%d_model.pkl' % epoch))
    else:
        model = torch.load(os.path.join(log_dir, 'task_' + str(current_task).zfill(2) + '_%d_model.pkl' % (args.epochs-1)))  # , weights_only=False

        
    ################################################################## CVAE Training stage####################################################
    model = model.eval()
    for p in model.parameters():
        p.requires_grad = False
    for p in cvae.parameters():
        p.requires_grad = True
    if current_task != args.num_task:
        for epoch in range(args.epochs_vae):
            loss_log = {'V/loss': 0.0, 'V/var': 0.0, 'V/rec': 0.0, 'V/cls_current': 0.0, 'V/cls_previous': 0.0, 'V/aug': 0.0}
            # scheduler_VAE.step()
            for batch, data in enumerate(train_loader, 0):
                inputs, labels = data
                inputs, labels = inputs.cuda(), labels.cuda()
                real_feat = model.backbone(inputs)
                # print(real_feat)
                # print(torch.max(real_feat), torch.min(real_feat))  # 特征经过relu激活，最小值为0

                optimizer_cvae.zero_grad()
                fake_feat, mu, logvar, z = cvae(real_feat, labels.long())
                loss_rec = torch.nn.MSELoss(reduction='sum')(real_feat, fake_feat) / real_feat.size(0)
                loss_var = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp()) / real_feat.size(0)
                # print(torch.max(fake_feat), torch.min(fake_feat))  # relu激活，最大值10左右，最小值0

                if current_task == 0:
                    loss_aug, cls_previous = torch.zeros(1).cuda(), torch.zeros(1).cuda()
                    fake_feat_soft = model.backbone.embed(fake_feat)
                    cls_current = torch.nn.CrossEntropyLoss()(fake_feat_soft, labels)
                else:
                    # labels of pre-tasks
                    ind = list(range(len(pre_index)))
                    embed_label_sythesis = []
                    for _ in range(args.BatchSize):
                        np.random.shuffle(ind)
                        embed_label_sythesis.append(pre_index[ind[0]])
                    embed_label_sythesis = np.asarray(embed_label_sythesis)
                    embed_label_sythesis = torch.from_numpy(embed_label_sythesis).cuda()
                    z = torch.Tensor(np.random.normal(0, 1, (args.BatchSize, args.latent_dim))).cuda()
                    pre_feat = cvae.inference(z, embed_label_sythesis.long())
                    fake_feat_soft = model.backbone.embed(fake_feat)
                    cls_current = torch.nn.CrossEntropyLoss()(fake_feat_soft, labels.cuda())
                    cls_current = cls_current / (old_task_factor + 1)
                    fake_feat_soft_ = model.backbone.embed(pre_feat)
                    cls_previous = torch.nn.CrossEntropyLoss()(fake_feat_soft_, embed_label_sythesis.cuda()) * old_task_factor
                    cls_previous = cls_previous / (old_task_factor + 1)
                    pre_feat_old = cvae_old.inference(z, embed_label_sythesis.long())
                    loss_aug = loss_mse(pre_feat, pre_feat_old) * old_task_factor
                cvae_loss = loss_rec + loss_var + (cls_previous + cls_current) * args.tradeoff + loss_aug * args.vae_tradeoff
                loss_log['V/loss'] += cvae_loss.item()
                loss_log['V/var'] += loss_var.item()
                loss_log['V/rec'] += loss_rec.item()
                loss_log['V/cls_current'] += cls_current.item() * args.tradeoff
                loss_log['V/cls_previous'] += cls_previous.item() * args.tradeoff
                loss_log['V/aug'] += loss_aug.item() * args.vae_tradeoff
                cvae_loss.backward()
                optimizer_cvae.step()
            print('[CVAE %05d]\t V/loss: %.3f \t V/var: %.3f \t V/rec: %.3f \t V/cls_current: %.3f \t V/cls_previous: %.3f \t V/aug: %.3f' %
                  (epoch + 1, loss_log['V/loss'], loss_log['V/var'], loss_log['V/rec'], loss_log['V/cls_current'], loss_log['V/cls_previous'], loss_log['V/aug']))
            for k, v in loss_log.items():
                if v != 0:
                    tb_writer.add_scalar('Task {} - VAE/{}'.format(current_task, k), v, epoch + 1)
        torch.save(cvae, os.path.join(log_dir, 'task_' + str(current_task).zfill(2) + '_%d_model_vae.pkl' % (args.epochs_vae - 1)))
    tb_writer.close()

    with torch.no_grad():
        seen_correct = 0
        seen_total = 0
        task_accs = []
        # 求所有类的平均acc
        for task_id, test_loader in enumerate(test_tasks):
            correct = 0
            total = 0
            model.eval()
            
            for data, labels in test_loader:
                data, labels = data.cuda(), labels.cuda()
                
                # 获取特征
                features = model.backbone(data)
                # 通过分类器得到预测结果
                outputs = model.backbone.embed(features)
                
                # 计算准确率
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
                seen_total += labels.size(0)
                seen_correct += (predicted == labels).sum().item()
            
            accuracy = 100 * correct / total
            
            task_accs.append(accuracy)
            print(f'Task {task_id} Accuracy: {accuracy:.2f}%')
            with open(f'{result_path}/total_acc.txt', 'a+') as file:
                file.write(str(accuracy)+ '\t')
            file.close()
        with open(f'{result_path}/total_acc.txt', 'a+') as file:
            file.write('\n')
        file.close()

        # 求aver_inc_acc:
        correct = 0
        total = 0
        model.eval()
        for task_id, test_loader in enumerate(test_tasks):
            for data, labels in test_loader:
                data, labels = data.cuda(), labels.cuda()
                
                # 获取特征
                features = model.backbone(data)
                # 通过分类器得到预测结果
                outputs = model.backbone.embed(features)
                
                # 计算准确率
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
        accuracy = 100 * correct / total
        top1_curve.append(accuracy) 

        seen_dataset = ConcatDataset([loader.dataset for loader in test_tasks])
        seen_test_loader = DataLoader(seen_dataset, batch_size=args.BatchSize, shuffle=False)
        save_dir = os.path.join(result_path, f"seed{args.seed}conf")
        os.makedirs(save_dir, exist_ok=True)
        utils.collect_confusion_data(_network=model, loader=seen_test_loader, task_id=task_id, save_dir=save_dir, task_num=args.num_task, increments=num_class_per_task, class_order=class_random_perm)
    if current_task <= 1:
        allocation = []
    return {
        "task_accs": task_accs, 
        "allocation": allocation
    }

def compute_forgetting_rate(acc_list: np.ndarray, current_task_idx: int):
    """
    计算当前任务完成后所有旧任务的遗忘率（基于任务级 accuracy）

    参数:
        acc_list (np.ndarray): 形状为 [num_tasks, num_tasks] 的准确率矩阵，
                               其中 acc_list[t, p] 表示“在学完任务 t 之后，
                               在任务 p 上的准确率”（没有测到的可以是 0 或 NaN）
        current_task_idx (int): 当前任务索引 τ（从 0 开始），
                                即“刚刚完成训练的任务编号”

    返回:
        forgetting_rates (list): 对于所有旧任务 p=0..τ-1 的遗忘率列表
                                 fp = (best_acc_p - current_acc_p) / best_acc_p
                                 若历史记录无效或 best≈0，则 fp=0
    """
    acc = deepcopy(acc_list)
    forgetting_rates = []

    # 遍历所有旧任务 p（当前任务自己没有“被遗忘”的概念）
    for p in range(current_task_idx):
        # 取出在当前任务之前的历史准确率 acc[0..current_task_idx-1, p]
        hist = acc[:current_task_idx, p]

        # 去掉 NaN / inf 之类的无效值
        valid = hist[np.isfinite(hist)]
        if valid.size == 0:
            # 没有有效历史记录，视为 0 遗忘
            forgetting_rates.append(0.0)
            continue

        # 历史最高准确率 max(Acc_i,p)  (i < τ)
        max_acc_p = np.max(valid)

        # 当前准确率 Acc_τ,p
        current_acc_p = acc[current_task_idx, p]
        if (not np.isfinite(current_acc_p)) or max_acc_p <= 1e-12:
            fp = 0.0
        else:
            fp = max((max_acc_p - current_acc_p) / max_acc_p, 0.0)

        forgetting_rates.append(fp)

    return np.array(forgetting_rates, dtype=np.float64)

def compute_interference_rate(acc_list: np.ndarray, current_task_idx: int):
    """
    计算当前任务 Tτ 对所有旧任务的干扰率 IP_p（基于任务级 accuracy）

    参数：
        acc_list (np.ndarray): 形状为 [num_tasks, num_tasks] 的准确率矩阵，
                               acc_list[t, p] = 学完任务 t 后，对任务 p 的 accuracy
        current_task_idx (int): 当前任务 τ（从 0 开始）

    返回：
        interference_rates (list): 对每个旧任务 p 的干扰率 IP_p
                                   归一化后的权重，总和为 1
    """
    acc = deepcopy(acc_list)

    # 第 0 个任务没有旧任务
    if current_task_idx == 0:
        return []

    prev_idx = current_task_idx - 1
    diffs = []

    # 对 p = 0..(τ-1) 的旧任务计算干扰量
    for p in range(current_task_idx):
        acc_prev = acc[prev_idx, p]
        acc_now  = acc[current_task_idx, p]

        # 若任何一项无效（NaN、inf），干扰记为 0
        if not (np.isfinite(acc_prev) and np.isfinite(acc_now)):
            delta = 0.0
        else:
            delta = acc_prev - acc_now   #（上一任务 → 当前任务 的下降幅度）

        # 用 exp(delta) 作为任务 p 的“干扰强度”
        diffs.append(np.exp(delta))

    diffs = np.array(diffs, dtype=np.float32)

    # 归一化成概率分布（若全 0，则均匀分布）
    if diffs.sum() <= 1e-6:
        interference_rates = np.ones_like(diffs) / len(diffs)
    else:
        interference_rates = diffs / diffs.sum()

    return np.array(interference_rates, dtype=np.float64)

def compute_replay_ratio(acc_list: np.ndarray, current_task_idx: int):
    fr = compute_forgetting_rate(acc_list=acc_list, current_task_idx=current_task_idx)
    ir = compute_interference_rate(acc_list=acc_list, current_task_idx=current_task_idx)
    if current_task_idx == 0:
        return fr, ir, np.array([1.0])
    new_task_rer = float(np.sum(fr * ir))
    replay_ratio = np.concatenate([fr, np.array([new_task_rer])], axis=0)
    # exp_fr = np.exp(fr - np.max(fr))
    # replay_ratio = exp_fr / np.sum(exp_fr)
    exp_rer = np.exp(replay_ratio)
    # ---- Normalize ----
    if replay_ratio.sum() <= 1e-9:
        # 回退：均匀分布
        replay_ratio = np.ones_like(replay_ratio) / replay_ratio.size
    else:
        replay_ratio = exp_rer / exp_rer.sum()
        # replay_ratio = replay_ratio / replay_ratio.sum()

    return fr, ir, replay_ratio


if __name__ == '__main__':
    top1_curve = []
    args = get_train_args()
    current_script = os.path.basename(__file__).replace(".py", "")
    result_path = "logs/{}/{}/{}_init/{}_tasks".format(current_script ,args.data, args.nb_cl_fg, args.num_task)
    if not os.path.exists(result_path):
        os.makedirs(result_path)
    result_file = os.path.join(result_path, f"seed{args.seed}.txt")
    # result_path = os.path.join(os.path.dirname(__file__), 'results', time.strftime(r'%Y-%m-%d_%H-%M-%S', time.localtime())) 
    # os.makedirs(result_path) 
    config_file = result_file# result_path + '/configs.txt'
    with open(config_file, "a+") as f:
        f.write("CONFIGS:\n")
        for key, value in vars(args).items():
            f.write(f"{key}: {value}\n")
        f.write("\n")
    f.close()


    # Data
    print('==> Preparing data..')
    
    if args.data == 'imagenet_sub' or args.data == 'imagenet_full':
        mean_values = [0.485, 0.456, 0.406]
        std_values = [0.229, 0.224, 0.225]
        transform_train = transforms.Compose([
            #transforms.Resize(256),
            transforms.RandomResizedCrop(224),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean_values,
                                 std=std_values)
        ])
        traindir = os.path.join(args.dir, 'ILSVRC12_256', 'train')

        transform_test = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean_values, std=std_values)
        ])
        valdir = os.path.join(args.dir, 'ILSVRC12_256', 'val')   # 改成你自己的 val 路径

    elif args.data == 'cifar100':
        transform_train = transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
        ])
        traindir = args.dir + '/cifar100'
    
    elif args.data == 'cifar10':
        transform_train = transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            # transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
        ])
        traindir = args.dir + '/cifar10'
        
    elif args.data == 'mnist':
        transform_train = transforms.Compose([
            transforms.Resize(32),  # 将MNIST的28x28调整为32x32
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            # transforms.Normalize((0.1307,), (0.3081,)),  # MNIST的均值和标准差
            transforms.Lambda(lambda x: x.repeat(3, 1, 1)),
        ])
        traindir = args.dir + '/mnist'
    
    elif args.data == 'svhn':
        transform_train = transforms.Compose([
            transforms.Resize(32),  # 将svhn的28x28调整为32x32
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize((0.4377, 0.4438, 0.4728), (0.1980, 0.2010, 0.1970)),  # SVHN的均值和标准差
            # transforms.Normalize((0.2860,), (0.3530,)),  # FMNIST的均值和标准差
            # transforms.Lambda(lambda x: x.repeat(3, 1, 1)),  # 将单通道图像转换为3通道
        ])
        traindir = args.dir + '/svhn'

    elif args.data == 'fmnist':
        transform_train = transforms.Compose([
            transforms.Resize(32),  # 将FMNIST的28x28调整为32x32
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            
            # transforms.Normalize((0.2860,), (0.3530,)),  # FMNIST的均值和标准差
            transforms.Lambda(lambda x: x.repeat(3, 1, 1)),  # 将单通道图像转换为3通道
        ])
        traindir = args.dir + '/fmnist'

    num_classes = args.num_class 
    num_task = args.num_task
    num_class_per_task = (num_classes-args.nb_cl_fg) // num_task
    
    class_random_perm = list(range(num_classes))      # multihead fails if random permutaion here
    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu

    test_tasks = []  # 存储所有测试数据集
    replay_ratio = []
    total_acc = np.full((num_task+1, num_task+1), np.nan, dtype=np.float32)  # 保存所有任务的acc列表

    for i in range(args.start, num_task+1):
        print("-------------------Get started--------------- ")
        print("Training on Task " + str(i))
        if i == 0:
            pre_index = 0
            class_index = class_random_perm[:args.nb_cl_fg]
        else:
            pre_index = class_random_perm[:args.nb_cl_fg + (i-1) * num_class_per_task]
            class_index = class_random_perm[args.nb_cl_fg + (i-1) * num_class_per_task:args.nb_cl_fg + (i) * num_class_per_task]

        if args.data == 'cifar100':
            np.random.seed(args.seed)
            torch.manual_seed(args.seed)
            torch.cuda.manual_seed_all(args.seed)

            target_transform = np.random.permutation(num_classes)
            trainset = CIFAR100(root=traindir, train=True, download=True, transform=transform_train, target_transform = target_transform, index = class_index)
            train_loader = torch.utils.data.DataLoader(trainset, batch_size=args.BatchSize, shuffle=True, num_workers=args.nThreads,drop_last=True)
            testset = CIFAR100(root=traindir, train=False, download=True, transform=transform_train, target_transform = target_transform, index = class_index)
            test_loader = torch.utils.data.DataLoader(testset, batch_size=args.BatchSize, shuffle=False, num_workers=args.nThreads,drop_last=True)
            test_tasks.append(test_loader)
        
        elif args.data == 'cifar10':
            np.random.seed(args.seed)
            torch.manual_seed(args.seed)
            torch.cuda.manual_seed_all(args.seed)

            target_transform = np.random.permutation(num_classes)
            trainset = datasets.CIFAR10(root=traindir, train=True, download=True, transform=transform_train)
            # 根据class_index筛选数据
            mask = np.zeros(len(trainset), dtype=bool)
            for idx in class_index:
                mask = mask | (np.array(trainset.targets) == idx)
            trainset.data = trainset.data[mask]
            trainset.targets = [target for i, target in enumerate(trainset.targets) if mask[i]]
            print(len(trainset))
            train_loader = torch.utils.data.DataLoader(trainset, batch_size=args.BatchSize, shuffle=True, num_workers=args.nThreads,drop_last=True)
            
            testset = datasets.CIFAR10(root=traindir, train=False, download=True, transform=transform_train)
            # 根据class_index筛选数据
            mask = np.zeros(len(testset), dtype=bool)
            for idx in class_index:
                mask = mask | (np.array(testset.targets) == idx)
            testset.data = testset.data[mask]
            testset.targets = [target for i, target in enumerate(testset.targets) if mask[i]]
            
            test_loader = torch.utils.data.DataLoader(testset, batch_size=args.BatchSize, shuffle=False, num_workers=args.nThreads,drop_last=True)
            test_tasks.append(test_loader)
        
        elif args.data == 'mnist':
            np.random.seed(args.seed)
            torch.manual_seed(args.seed)
            torch.cuda.manual_seed_all(args.seed)

            target_transform = np.random.permutation(num_classes)
            trainset = datasets.MNIST(root=traindir, train=True, download=True, transform=transform_train)
            # 根据class_index筛选数据
            mask = np.zeros(len(trainset), dtype=bool)
            for idx in class_index:
                mask = mask | (np.array(trainset.targets) == idx)
            trainset.data = trainset.data[mask]
            trainset.targets = [target for i, target in enumerate(trainset.targets) if mask[i]]
            
            train_loader = torch.utils.data.DataLoader(trainset, batch_size=args.BatchSize, shuffle=True, num_workers=args.nThreads,drop_last=True)
            
            testset = datasets.MNIST(root=traindir, train=False, download=True, transform=transform_train)
            # 根据class_index筛选数据
            mask = np.zeros(len(testset), dtype=bool)
            for idx in class_index:
                mask = mask | (np.array(testset.targets) == idx)
            testset.data = testset.data[mask]
            testset.targets = [target for i, target in enumerate(testset.targets) if mask[i]]
            
            test_loader = torch.utils.data.DataLoader(testset, batch_size=args.BatchSize, shuffle=False, num_workers=args.nThreads,drop_last=True)
            test_tasks.append(test_loader)

        elif args.data == 'svhn':
            np.random.seed(args.seed)
            torch.manual_seed(args.seed)
            torch.cuda.manual_seed_all(args.seed)

            target_transform = np.random.permutation(num_classes)
            trainset = datasets.SVHN(root=traindir, split='train', download=True, transform=transform_train)

            # 根据class_index筛选数据
            mask = np.zeros(len(trainset), dtype=bool)
            for idx in class_index:
                mask = mask | (np.array(trainset.labels) == idx)
            trainset.data = trainset.data[mask]
            trainset.labels = [target for i, target in enumerate(trainset.labels) if mask[i]]
            
            train_loader = torch.utils.data.DataLoader(trainset, batch_size=args.BatchSize, shuffle=True, num_workers=args.nThreads,drop_last=True)
            
            testset = datasets.SVHN(root=traindir, split='test', download=True, transform=transform_train)
            # 根据class_index筛选数据
            mask = np.zeros(len(testset), dtype=bool)
            for idx in class_index:
                mask = mask | (np.array(testset.labels) == idx)
            testset.data = testset.data[mask]
            testset.labels = [target for i, target in enumerate(testset.labels) if mask[i]]
            
            test_loader = torch.utils.data.DataLoader(testset, batch_size=args.BatchSize, shuffle=False, num_workers=args.nThreads,drop_last=True)
            test_tasks.append(test_loader)

        elif args.data == 'fmnist':
            np.random.seed(args.seed)
            torch.manual_seed(args.seed)
            torch.cuda.manual_seed_all(args.seed)

            target_transform = np.random.permutation(num_classes)
            trainset = datasets.FashionMNIST(root=traindir, train=True, download=True, transform=transform_train)
            # 根据class_index筛选数据
            mask = np.zeros(len(trainset), dtype=bool)
            for idx in class_index:
                mask = mask | (np.array(trainset.targets) == idx)
            trainset.data = trainset.data[mask]
            trainset.targets = [target for i, target in enumerate(trainset.targets) if mask[i]]
            
            train_loader = torch.utils.data.DataLoader(trainset, batch_size=args.BatchSize, shuffle=True, num_workers=args.nThreads,drop_last=True)
            
            testset = datasets.FashionMNIST(root=traindir, train=False, download=True, transform=transform_train)
            # 根据class_index筛选数据
            mask = np.zeros(len(testset), dtype=bool)
            for idx in class_index:
                mask = mask | (np.array(testset.targets) == idx)
            testset.data = testset.data[mask]
            testset.targets = [target for i, target in enumerate(testset.targets) if mask[i]]
            
            test_loader = torch.utils.data.DataLoader(testset, batch_size=args.BatchSize, shuffle=False, num_workers=args.nThreads,drop_last=True)
            test_tasks.append(test_loader)
        
        elif args.data == 'imagenet_sub' or args.data == 'imagenet_full':
            np.random.seed(args.seed)
            torch.manual_seed(args.seed)
            torch.cuda.manual_seed_all(args.seed)

            trainfolder = ImageFolder(traindir, transform_train, index=class_index)
            train_loader = torch.utils.data.DataLoader(
                trainfolder, batch_size=args.BatchSize,
                shuffle=True,
                drop_last=True, num_workers=args.nThreads)
            print(f"Train set contains {len(trainfolder.classes)} classes")

            testfolder = ImageFolder(valdir, transform_test, index=class_index)
            test_loader = torch.utils.data.DataLoader(
                testfolder, batch_size=args.BatchSize,
                shuffle=False, drop_last=False, num_workers=args.nThreads
            )
            test_tasks.append(test_loader)
        # print(f"Dataset size: {len(trainset)}")
        train_output = train_task(args, train_loader, i, pre_index=pre_index, test_tasks=test_tasks, result_path=result_path, curr_index=class_index, replay_ratio=replay_ratio, class_order=class_random_perm, num_class_per_task=num_class_per_task)
        for task_id, acc in enumerate(train_output["task_accs"]):
            total_acc[i, task_id] = acc
        print(total_acc)
        with open(result_file, "a+") as f:       # append 模式
            f.write("\n=== total_acc after task {} ===\n".format(i))
            np.savetxt(f, total_acc, fmt="%.6f")
        fr, ir, replay_ratio = compute_replay_ratio(acc_list=total_acc, current_task_idx=i)
        with open(result_file, "a+") as f:       # append 模式
            f.write(f"forgettinng_rate:{fr}\n")
            f.write(f"interference_rate:{ir}\n")
            f.write(f"replay_ratio:{replay_ratio}\n")
            f.write(f"allocation:{train_output['allocation']}\n")
        print(f"fr:{fr}\nir:{ir}\nrer:{replay_ratio}")
    
    print(top1_curve)
    print(len(top1_curve))
    aver_inc_acc = sum(top1_curve)/len(top1_curve)
    print(aver_inc_acc)
    with open(result_file, 'a+') as file:
        file.write("top1_curve:\n")
        file.write(str(top1_curve) + '\n')
    with open(result_file, 'a+') as file:
        file.write("aver_inc_acc:\n")
        file.write(str(aver_inc_acc)+ '\n')
    file.close()
    compute_average_forgetting(result_file, total_acc)
    with open(result_file, 'a+') as file:
        file.write("\n\n\n\n\n")



