# -*- coding: utf-8 -*-
"""多模态晚期融合训练：刀具显微图 + 主轴两向振动频谱图。

Nonastreda 数据集里每个样本除了 3100×1000 的刃口显微图（tool/），还带
主轴 x、y 两向振动信号的频谱图（spec/x/、spec/y/）。切削振动对磨损阶段
的响应与图像互补——磨损加重时颤振纹与频谱能量分布会先于刃口形貌变化。
本脚本把两路信息各过一个 ResNet18 分支，取 avgpool 特征拼接后分类，
在同一套留一刀（LOTO）协议下与单模态基线对比。

对照配置（--mode）：
  tool   仅显微图单分支，等价于 train.py 的正式配置，用于确认同码同果
  spec   仅频谱图单分支，看振动谱单独的信息量
  fusion 双分支拼接，本脚本的主角

用法（在 bishe 环境下）：
  python model/train_fusion.py --mode fusion --epochs 16 --tag fusion
"""
import argparse, json, os, random, sys
from collections import Counter

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import models

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "backend"))
sys.path.insert(0, HERE)
from app.services.preprocess import (train_transform, eval_transform,  # noqa: E402
                                     IMAGENET_MEAN, IMAGENET_STD)
from train import fold_metrics, class_weights_of  # noqa: E402

CLASSES = ["轻微", "中等", "严重"]
LABEL_MAP = {"sharp": 0, "used": 1, "dulled": 2}
RAW = os.path.join(os.path.dirname(HERE), "data", "nonastreda_raw")
OUT_DIR = os.path.join(HERE, "weights")


def spec_transforms(size):
    """频谱图专用变换。

    显微图那套随机旋转会把频率轴转歪，频谱上的旋转不具备物理意义，
    这里只保留尺寸归一、左右翻转（等价于交换 x/y 两向的摆放顺序，
    对磨损等级判断不影响）与轻微亮度扰动。
    """
    from torchvision import transforms
    mean, std = IMAGENET_MEAN, IMAGENET_STD
    tr = transforms.Compose([
        transforms.Resize(tuple(size)),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=0.15),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
    ev = transforms.Compose([
        transforms.Resize(tuple(size)),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
    return tr, ev


def build_samples():
    """按 metadata.csv 组样本，(tool路径, spec拼接图缓存路径, 刀具号, 标签)。"""
    meta = pd.read_csv(os.path.join(RAW, "metadata.csv"))
    meta = meta.dropna(subset=["sample_id", "image_label", "tool_file_name",
                               "spec_x_file_name", "spec_y_file_name"])
    samples = []
    for _, r in meta.iterrows():
        if r["image_label"] not in LABEL_MAP:
            continue
        sid = str(r["sample_id"])
        tool = "T" + sid.split("R")[0].lstrip("T").zfill(2)
        tool_p = os.path.join(RAW, str(r["tool_file_name"]).replace("/", os.sep))
        sx = os.path.join(RAW, str(r["spec_x_file_name"]).replace("/", os.sep))
        sy = os.path.join(RAW, str(r["spec_y_file_name"]).replace("/", os.sep))
        if not (os.path.exists(tool_p) and os.path.exists(sx) and os.path.exists(sy)):
            continue
        samples.append((tool_p, sx, sy, tool, LABEL_MAP[r["image_label"]]))
    return samples


class SpecCache:
    """spec_x 与 spec_y 左右拼成一张图后缩到 448 宽缓存，避免每个 epoch 重复解码。

    频谱图不适用显微图那套刃口梯度 ROI，只做等比缩放；x、y 两向拼在一起
    保留它们在频率轴上的对齐关系。
    """

    def __init__(self, cache_dir, width=448):
        self.dir = cache_dir
        self.width = width
        os.makedirs(cache_dir, exist_ok=True)

    def path_of(self, sx, sy):
        key = os.path.splitext(os.path.basename(sx))[0]
        return os.path.join(self.dir, key + ".jpg")

    def build(self, sx, sy):
        dst = self.path_of(sx, sy)
        if os.path.exists(dst):
            return dst
        with Image.open(sx) as a, Image.open(sy) as b:
            a, b = a.convert("RGB"), b.convert("RGB")
            # 两向频谱统一等比缩到同高再左右拼接，保持频率轴对齐
            th = 224
            a = a.resize((max(1, a.width * th // a.height), th))
            b = b.resize((max(1, b.width * th // b.height), th))
            combo = Image.new("RGB", (a.width + b.width, th))
            combo.paste(a, (0, 0))
            combo.paste(b, (a.width, 0))
            combo.save(dst, quality=92)
        return dst


class PairDataset(Dataset):
    """mode=tool/spec 时只喂对应那一路；fusion 时两路都喂。

    两路的输入尺寸不同：显微图是 224×224 方形，两向频谱左右拼接后是
    224×448 宽幅——频谱的横轴是频率，压成方形会把共振峰的间距挤没。
    """

    def __init__(self, samples, spec_cache, tool_tfs, spec_tfs, mode, train):
        self.items = samples
        self.cache = spec_cache
        idx = 0 if train else 1  # (训练变换, 评估变换)
        self.tool_tf = tool_tfs[idx]
        self.spec_tf = spec_tfs[idx]
        self.mode = mode

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        tool_p, sx, sy, _, y = self.items[i]
        if self.mode == "tool":
            with Image.open(tool_p) as im:
                return self.tool_tf(im.convert("RGB")), y
        spec_p = self.cache.path_of(sx, sy)
        if not os.path.exists(spec_p):
            spec_p = self.cache.build(sx, sy)
        if self.mode == "spec":
            with Image.open(spec_p) as im:
                return self.spec_tf(im.convert("RGB")), y
        with Image.open(tool_p) as a, Image.open(spec_p) as b:
            return (self.tool_tf(a.convert("RGB")), self.spec_tf(b.convert("RGB"))), y


def stem_resnet18():
    m = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    return nn.Sequential(*list(m.children())[:-1])  # 保留到 avgpool，输出 (B,512,1,1)


class FusionNet(nn.Module):
    """两个 ResNet18 分支各出 512 维特征，拼接后一个线性头。
    样本量小，头刻意做薄：参数集中在两个预训练骨干里。"""

    def __init__(self, mode, n=len(CLASSES)):
        super().__init__()
        self.mode = mode
        self.branches = nn.ModuleDict()
        if mode in ("tool", "fusion"):
            self.branches["tool"] = stem_resnet18()
        if mode in ("spec", "fusion"):
            self.branches["spec"] = stem_resnet18()
        feat = 512 * len(self.branches)
        self.head = nn.Sequential(nn.Flatten(), nn.Dropout(0.3), nn.Linear(feat, n))

    def forward(self, x):
        if self.mode == "tool":
            f = self.branches["tool"](x)
        elif self.mode == "spec":
            f = self.branches["spec"](x)
        else:
            f = torch.cat([self.branches["tool"](x[0]), self.branches["spec"](x[1])], dim=1)
        return self.head(f)


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    preds, labels = [], []
    for x, y in loader:
        if isinstance(x, (list, tuple)):
            x = [t.to(device, non_blocking=True) for t in x]
        else:
            x = x.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=(device == "cuda")):
            prob = torch.softmax(model(x), dim=1)
        preds += prob.argmax(1).cpu().tolist()
        labels += y.tolist()
    acc = float((np.array(preds) == np.array(labels)).mean()) if labels else 0.0
    return acc, preds, labels


def loto_cv(samples, args, device, spec_cache):
    tools = sorted({s[3] for s in samples})
    tool_tfs = (train_transform(tuple(args.size)), eval_transform(tuple(args.size)))
    spec_tfs = spec_transforms(tuple(args.spec_size))
    accs, all_preds, all_labels = [], [], []
    for held in tools:
        test = [s for s in samples if s[3] == held]
        train = [s for s in samples if s[3] != held]
        tr = DataLoader(PairDataset(train, spec_cache, tool_tfs, spec_tfs, args.mode, True),
                         batch_size=args.batch, shuffle=True,
                         num_workers=args.workers, persistent_workers=args.workers > 0)
        te = DataLoader(PairDataset(test, spec_cache, tool_tfs, spec_tfs, args.mode, False),
                        batch_size=args.batch, num_workers=args.workers,
                        persistent_workers=args.workers > 0)
        model = FusionNet(args.mode).to(device)
        opt = torch.optim.Adam(model.parameters(), lr=1e-4)
        cw = class_weights_of([(None, s[4]) for s in train]).to(device)
        crit = nn.CrossEntropyLoss(weight=cw)
        scaler = torch.amp.GradScaler("cuda") if device == "cuda" else None
        for _ in range(args.epochs):
            model.train()
            for x, y in tr:
                if isinstance(x, (list, tuple)):
                    x = [t.to(device, non_blocking=True) for t in x]
                else:
                    x = x.to(device, non_blocking=True)
                y = y.to(device, non_blocking=True)
                opt.zero_grad()
                if scaler is not None:
                    with torch.amp.autocast("cuda"):
                        loss = crit(model(x), y)
                    scaler.scale(loss).backward()
                    scaler.step(opt)
                    scaler.update()
                else:
                    crit(model(x), y).backward()
                    opt.step()
        acc, preds, labels = evaluate(model, te, device)
        accs.append(acc)
        all_preds.extend(preds)
        all_labels.extend(labels)
        print(f"[LOTO hold={held}] {args.mode} acc={acc:.4f}", flush=True)

    cm, (p, r, f1) = fold_metrics(all_preds, all_labels)
    item = {"mean_acc": round(float(np.mean(accs)), 4), "folds": len(accs),
            "fold_accs": [round(a, 4) for a in accs],
            "precision_macro": round(p, 4), "recall_macro": round(r, 4),
            "f1_macro": round(f1, 4), "confusion_matrix": cm.tolist(),
            "_config": {"mode": args.mode, "epochs": args.epochs,
                        "size": list(args.size), "class_weight": True}}
    print(json.dumps(item, ensure_ascii=False, indent=2))
    if args.tag:
        path = os.path.join(OUT_DIR, "ablation.json")
        hist = {}
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                hist = json.load(f)
        hist[args.tag] = item
        with open(path, "w", encoding="utf-8") as f:
            json.dump(hist, f, ensure_ascii=False, indent=2)
    return item


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="fusion", choices=["tool", "spec", "fusion"])
    ap.add_argument("--epochs", type=int, default=16)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--size", type=int, nargs=2, default=[224, 224], metavar=("H", "W"),
                    help="显微图分支输入尺寸")
    ap.add_argument("--spec-size", type=int, nargs=2, default=[224, 448], metavar=("H", "W"),
                    help="频谱分支输入尺寸，宽幅以保留频率轴")
    ap.add_argument("--workers", type=int, default=-1)
    ap.add_argument("--tag", default="", help="写入 ablation.json 的实验名")
    args = ap.parse_args()

    random.seed(42); np.random.seed(42); torch.manual_seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.workers < 0:
        args.workers = 4 if device == "cuda" else 0
    samples = build_samples()
    if not samples:
        raise SystemExit("没有可用样本：确认 chip/work/spec 模态已下载（scripts/download_modalities.py）。")
    print(f"设备: {device}，模式: {args.mode}，刀具数: "
          f"{len({s[3] for s in samples})}，样本: {len(samples)}")
    spec_cache = SpecCache(os.path.join(os.path.dirname(HERE), "data", "cache_spec"))
    loto_cv(samples, args, device, spec_cache)


if __name__ == "__main__":
    main()
