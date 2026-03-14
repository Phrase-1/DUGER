#!/usr/bin/env python
# -*- encoding: utf-8 -*-
import os, sys, errno, torch
import numpy as np


class Logger(object):
    def __init__(self, fpath=None):
        self.console = sys.stdout
        self.file = None
        if fpath is not None:
            mkdir_if_missing(os.path.dirname(fpath))
            self.file = open(fpath, 'w')

    def __del__(self):
        self.close()

    def __enter__(self):
        pass

    def __exit__(self, *args):
        self.close()

    def write(self, msg):
        self.console.write(msg)
        if self.file is not None:
            self.file.write(msg)

    def flush(self):
        self.console.flush()
        if self.file is not None:
            self.file.flush()
            os.fsync(self.file.fileno())

    def close(self):
        self.console.close()
        if self.file is not None:
            self.file.close()

def mkdir_if_missing(dir_path):
    try:
        os.makedirs(dir_path)
    except OSError as e:
        if e.errno != errno.EEXIST:
            raise


def idx2onehot(idx, n):
    assert torch.max(idx).item() < n

    if idx.dim() == 1:
        idx = idx.unsqueeze(1)
    onehot = torch.zeros(idx.size(0), n).to(idx.device)
    onehot.scatter_(1, idx, 1)

    return onehot

def save_confusion_raw(all_labels, all_preds, task_id, save_dir="confusion_raw", task_num=0, increments=0, class_order=[]):
    """
    保存混淆矩阵的原始数据，包括:
    - all_preds（模型预测）
    - all_labels（真实标签）
    - class_order（原始类别映射）
    - task_boundaries（用于按任务构建Block confusion matrix）
    """
    

    os.makedirs(save_dir, exist_ok=True)

    # 保存预测/真实标签
    np.save(os.path.join(save_dir, f"task{task_id}_preds.npy"), all_preds)
    np.save(os.path.join(save_dir, f"task{task_id}_labels.npy"), all_labels)

    # 保存当前 class order（只需保存一次）
    class_order_path = os.path.join(save_dir, "class_order.npy")
    if not os.path.exists(class_order_path):
        class_order = np.array(class_order)
        np.save(class_order_path, class_order)

    # 保存 task boundaries（每个任务的类划分范围）
    boundaries_path = os.path.join(save_dir, "task_boundaries.npy")
    if not os.path.exists(boundaries_path):
        # 每 task class 数量，如每个 task 10 类
        increment_each_task = increments
        task_num = task_num

        boundaries = []
        current = 0
        for _ in range(task_num):
            boundaries.append(current)
            current += increment_each_task
        boundaries.append(current)  # 最后边界

        np.save(boundaries_path, np.array(boundaries))

    print(f"Saved raw confusion data for task {task_id}")

def collect_confusion_data(_network, loader, task_id, save_dir="confusion_raw", task_num=0, increments=0, class_order=[]):
    """
    从 DataLoader 收集模型对所有样本的预测和真实标签，并保存。
    针对 deliberate/eTag 结构：统一用 backbone + embed 得到分类 logits。
    """
    _network.eval()
    all_preds = []
    all_labels = []

    # class_order 如果要用来把 head 索引映射回原始类别，在这里转成 numpy
    if class_order is not None and len(class_order) > 0:
        class_order = np.asarray(class_order)
    else:
        class_order = None

    with torch.no_grad():
        for inputs, targets in loader:
            inputs = inputs.cuda()
            targets = targets.cuda()

            # 和训练保持一致：单通道 -> 3 通道
            if inputs.shape[1] == 1:
                inputs = inputs.repeat(1, 3, 1, 1)

            # 注意这里不用 _network(inputs)，而是显式 backbone + embed
            feat   = _network.backbone(inputs)          # 特征
            logits = _network.backbone.embed(feat)      # 分类 logits，[B, #seen_classes]

            # head 空间里的类别索引
            head_idx = torch.argmax(logits, dim=1).cpu().numpy()

            # 如果有 class_order，就映射回原始类别 ID（例如 0~99）
            if class_order is not None:
                preds = class_order[head_idx]
            else:
                preds = head_idx  # 已经是最终类别

            all_preds.append(torch.from_numpy(preds))
            all_labels.append(targets.cpu())

    all_preds  = torch.cat(all_preds).numpy()
    all_labels = torch.cat(all_labels).numpy()

    # 保存原始数据
    save_confusion_raw(all_labels, all_preds, task_id, save_dir, task_num=task_num, increments=increments, class_order=class_order)

    _network.train()