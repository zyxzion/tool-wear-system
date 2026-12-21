# -*- coding: utf-8 -*-
"""外部数据集预训练：在独立公开磨损图像集上预训练 ResNet18 骨干，
供 train_boost.py --pretrained-path 热启动。主评估口径（Nonastreda LOTO）不变。

数据源（Zenodo 19239342，直连下载，与 Nonastreda 无交集 → 无泄漏）：
  Microscopic Dataset of Cutting Tool Flank Wear with Quantitative Measurements
  and Expert Labels（104 刀片 / 277 张显微图，VBmax 定量 + 专家评级）
  data/ext_flankwear_zenodo/
    images.zip  -> 自动解压 images/
    Measurements_and_classification.csv（No.;Vbmax[mm];Area;Comment;Expert opinion）
  专家评级映射：1 ok for FINE → 轻微(0) / 2 ok for ROUGH → 中等(1) / 3 damaged → 严重(2)

训练：3 类专家评级 CE（label smoothing 0.05）+ VB 回归辅助（0.3 * SmoothL1，z-score），
按刀片号 80/20 分组划分 train/val（同一刀片多张视图不跨集），保存 val acc 最优权重。

产出：model/weights/ext_pretrain_r18.pt（纯 state_dict）+ ext_pretrain_r18.meta.json
红线：不动 cv_metrics.json / 部署权重 / 既有实验结果。
"""
import argparse
import csv
import json
import os
import random
import re
import zipfile

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
EXT_DIR = os.path.join(ROOT, "data", "ext_flankwear_zenodo")
OUT_DIR = os.path.join(HERE, "weights")
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}

import sys
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "backend"))
from train_boost import ClsVbNet  # noqa: E402
from app.services.preprocess import IMAGENET_MEAN, IMAGENET_STD  # noqa: E402

EXPERT_TO_CLS = {0: 0, 1: 0, 2: 1, 3: 2}   # 0=新/1=轻微 2=中等 3=严重（与 CLASSES 同序）
CLS_NAMES = ["轻微", "中等", "严重"]


# ---------------------------------------------------------------- 数据解析
def ensure_unzipped():
    img_root = None
    for cand in ("images", "Images", "image", "Image"):
        p = os.path.join(EXT_DIR, cand)
        if os.path.isdir(p):
            img_root = p
            break
    if img_root is None:
        zp = os.path.join(EXT_DIR, "images.zip")
        if not os.path.exists(zp):
            raise SystemExit(f"缺 {zp}，请先下载 Zenodo 19239342 的 images.zip")
        print(f"[prep] 解压 {zp} ...", flush=True)
        with zipfile.ZipFile(zp) as z:
            z.extractall(EXT_DIR)
        for cand in ("images", "Images", "image", "Image"):
            p = os.path.join(EXT_DIR, cand)
            if os.path.isdir(p):
                img_root = p
                break
        if img_root is None:
            # 扁平 zip：EXT_DIR 下直接出图
            img_root = EXT_DIR
    return img_root


def parse_labels():
    """读取 Measurements_and_classification.csv → {row_id: (cls, vb_mm)}。"""
    path = None
    for f in os.listdir(EXT_DIR):
        if f.lower().endswith(".csv") and "measurement" in f.lower().replace(" ", ""):
            path = os.path.join(EXT_DIR, f)
            break
    if path is None:
        raise SystemExit(f"{EXT_DIR} 下无 Measurements*.csv")
    out = {}
    with open(path, encoding="utf-8-sig", newline="") as fh:
        rows = list(csv.reader(fh, delimiter=";"))
    for row in rows[1:]:
        if not row or not row[0].strip():
            continue
        rid = row[0].strip()
        vb_s = row[1].replace(",", ".").strip() if len(row) > 1 else ""
        try:
            vb = float(vb_s)   # '/'、空 → 无 VB 测量（Broken/Not used 刀片），仍可用分类标签
        except ValueError:
            vb = None
        m = re.search(r"(\d)", row[4] if len(row) > 4 else "")
        if not m:
            continue
        cls = EXPERT_TO_CLS.get(int(m.group(1)))
        if cls is None:
            continue
        out[rid] = (cls, vb)
    return out


def collect_samples(img_root, labels):
    """图像文件 → 样本列表 [(path, cls, vb_mm, row_id)]，文件名按行号最长前缀匹配。"""
    ids = sorted(labels.keys(), key=len, reverse=True)
    samples, unmatched = [], []
    for dirpath, _, files in os.walk(img_root):
        for f in files:
            ext = os.path.splitext(f)[1].lower()
            if ext not in IMG_EXT:
                continue
            stem = os.path.splitext(f)[0]
            hit = None
            for rid in ids:
                if stem == rid or stem.startswith(rid):
                    hit = rid
                    break
                if re.fullmatch(re.escape(rid) + r"[_\-\(\s].*", stem):
                    hit = rid
                    break
            if hit is None:
                unmatched.append(f)
                continue
            cls, vb = labels[hit]
            samples.append((os.path.join(dirpath, f), cls, vb, hit))
    return samples, unmatched


# ---------------------------------------------------------------- 训练侧
class ExtDS(Dataset):
    def __init__(self, samples, tf, vb_mean, vb_std):
        self.s = samples
        self.tf = tf
        self.vb_mean, self.vb_std = vb_mean, vb_std

    def __len__(self):
        return len(self.s)

    def __getitem__(self, i):
        p, cls, vb, _ = self.s[i]
        with Image.open(p) as im:
            x = self.tf(im.convert("RGB"))
        if vb is None:
            return x, cls, 0.0, 0.0   # vb_mask=0：无 VB 测量，仅训分类
        return x, cls, (vb * 1000.0 - self.vb_mean) / self.vb_std, 1.0   # VB: mm → µm 后 z-score


def train_tf(size=224):
    return transforms.Compose([
        transforms.Resize((size, size)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.3),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


def eval_tf(size=224):
    return transforms.Compose([
        transforms.Resize((size, size)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--vb-w", type=float, default=0.3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default=os.path.join(OUT_DIR, "ext_pretrain_r18.pt"))
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    img_root = ensure_unzipped()
    labels = parse_labels()
    samples, unmatched = collect_samples(img_root, labels)
    print(f"[prep] 标注 {len(labels)} 行 / 匹配图像 {len(samples)} 张 / 未匹配 {len(unmatched)}", flush=True)
    if unmatched[:5]:
        print(f"[prep] 未匹配样例: {unmatched[:5]}", flush=True)
    if len(samples) < 50:
        raise SystemExit("可用图像过少，检查 images/ 目录结构")

    # 按刀片号分组划分，防同刀片泄漏
    by_id = {}
    for s in samples:
        by_id.setdefault(s[3], []).append(s)
    ids = sorted(by_id.keys())
    random.shuffle(ids)
    n_val = max(1, int(round(len(ids) * 0.2)))
    val_ids = set(ids[:n_val])
    tr = [s for rid in ids if rid not in val_ids for s in by_id[rid]]
    va = [s for rid in ids if rid in val_ids for s in by_id[rid]]
    cnt = [sum(1 for s in tr if s[1] == c) for c in range(3)]
    print(f"[prep] train={len(tr)} val={len(va)} 刀片 {len(ids)}（val {n_val}）类分布(轻微/中等/严重)={cnt}", flush=True)

    vb_vals = [s[2] * 1000.0 for s in tr if s[2] is not None]
    vb_mean, vb_std = float(np.mean(vb_vals)), float(np.std(vb_vals)) + 1e-8

    tr_loader = DataLoader(ExtDS(tr, train_tf(), vb_mean, vb_std),
                           batch_size=args.batch, shuffle=True, num_workers=0)
    va_loader = DataLoader(ExtDS(va, eval_tf(), vb_mean, vb_std),
                           batch_size=args.batch, shuffle=False, num_workers=0)

    model = ClsVbNet("resnet18", vb_aux=True).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    crit = nn.CrossEntropyLoss(label_smoothing=0.05)
    crit_vb = nn.SmoothL1Loss()

    best_acc, best_state, best_ep = -1.0, None, -1
    for ep in range(args.epochs):
        model.train()
        tot, hit, n = 0.0, 0, 0
        for x, y, v, vm in tr_loader:
            x, y, v, vm = x.to(device), y.to(device), v.to(device), vm.to(device)
            opt.zero_grad()
            lc, lv = model(x)
            loss = crit(lc, y)
            if float(vm.sum()) > 0:
                loss = loss + args.vb_w * crit_vb(lv[vm.bool()], v[vm.bool()])
            loss.backward()
            opt.step()
            tot += float(loss) * len(y)
            hit += int((lc.argmax(1) == y).sum())
            n += len(y)
        model.eval()
        vhit, vn = 0, 0
        with torch.no_grad():
            for x, y, v, vm in va_loader:
                x, y = x.to(device), y.to(device)
                lc, _ = model(x)
                vhit += int((lc.argmax(1) == y).sum())
                vn += len(y)
        vacc = vhit / max(vn, 1)
        if vacc > best_acc:
            best_acc, best_ep = vacc, ep
            best_state = {k: t.detach().clone() for k, t in model.state_dict().items()}
        if (ep + 1) % 10 == 0 or ep == 0:
            print(f"[ep {ep + 1}/{args.epochs}] train_loss={tot / max(n, 1):.4f} "
                  f"train_acc={hit / max(n, 1):.4f} val_acc={vacc:.4f} (best {best_acc:.4f}@{best_ep + 1})", flush=True)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    torch.save(best_state, args.out)
    meta = {
        "source": "Zenodo 19239342 flank-wear microscopic (104 inserts / 277 imgs)",
        "mapping": "expert 1/2/3 -> 轻微/中等/严重",
        "train_n": len(tr), "val_n": len(va),
        "val_acc": round(best_acc, 4), "best_epoch": best_ep + 1,
        "vb_mean_um": round(vb_mean, 2), "vb_std_um": round(vb_std, 2),
        "epochs": args.epochs, "vb_w": args.vb_w,
    }
    with open(os.path.splitext(args.out)[0] + ".meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print(f"[done] 保存 {args.out} val_acc={best_acc:.4f}", flush=True)


if __name__ == "__main__":
    main()
