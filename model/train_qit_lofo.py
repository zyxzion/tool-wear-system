# -*- coding: utf-8 -*-
"""QIT-CEMC 4 折按刃留一（Leave-One-Flute-Out, LOFO）三分类基准实验。

设计要点：
1. 直接读取 E:\\QIT-CEMC\\extracted\\tool wear.xls 中 4 条侧刃各自的独立 VBmax 列
   （列 1/4/7/10），每张 side-<f>.png 只绑定该物理侧刃自身的实测 VBmax，避免 4 刃共享最大值。
2. 依据任务书 / ISO 3685 判据切分三类：<0.15 mm 轻微 / 0.15–0.30 mm 中等 / ≥0.30 mm 严重。
3. 严格按物理侧刃 F1–F4 做 4 折留一（LOFO）：每次留出 1 条完整侧刃的全部周期（1–68），
   用其余 3 条侧刃训练，杜绝同刃时序邻帧泄漏；且如实标注其为「单刀 4 刃 LOFO」（非多刀 LOTO）。
4. 仅写新文件 model/weights/cv_metrics_qit_lofo.json 与 qit_lofo_predictions.json，
   不触碰任何已有 Nonastreda 结果或部署权重。
"""
import argparse
import json
import os
import random
import sys
import time
from collections import Counter

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import xlrd
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "backend"))
sys.path.insert(0, HERE)

from app.services.preprocess import IMAGENET_MEAN, IMAGENET_STD  # noqa: E402
from train import CLASSES, TinyCNN, class_weights_of, fold_metrics, svm_hog_baseline  # noqa: E402

DEFAULT_QIT_ROOT = r"E:\QIT-CEMC\extracted"
OUT_DIR = os.path.join(HERE, "weights")
METRICS_FILE = os.path.join(OUT_DIR, "cv_metrics_qit_lofo.json")
PREDS_FILE = os.path.join(OUT_DIR, "qit_lofo_predictions.json")
FLUTE_VB_COLS = {1: 1, 2: 4, 3: 7, 4: 10}


def set_seed(seed: int, device: str):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device == "cuda":
        torch.cuda.manual_seed_all(seed)


def vb_to_label(vb: float, t1: float = 0.15, t2: float = 0.30) -> int:
    if vb < t1:
        return 0
    if vb < t2:
        return 1
    return 2


def scan_qit_by_flute(qit_root: str, t1: float = 0.15, t2: float = 0.30):
    xls_path = os.path.join(qit_root, "tool wear.xls")
    if not os.path.exists(xls_path):
        raise FileNotFoundError(f"未找到 QIT-CEMC 标签文件: {xls_path}")
    wb = xlrd.open_workbook(xls_path)
    sh = wb.sheet_by_index(0)

    by_flute = {f"F{f}": [] for f in sorted(FLUTE_VB_COLS)}
    for r in range(4, sh.nrows):
        cyc_raw = sh.cell_value(r, 0)
        if not isinstance(cyc_raw, (int, float)):
            continue
        cyc = int(round(cyc_raw))
        for flute, col in FLUTE_VB_COLS.items():
            vb_raw = sh.cell_value(r, col)
            if not isinstance(vb_raw, (int, float)):
                continue
            img_path = os.path.join(qit_root, "Image", f"{cyc:02d}", f"side-{flute}.png")
            if not os.path.exists(img_path):
                continue
            vb = float(vb_raw)
            by_flute[f"F{flute}"].append({
                "path": img_path,
                "label": vb_to_label(vb, t1, t2),
                "vb": vb,
                "cycle": cyc,
                "flute": f"F{flute}",
                "sid": f"C{cyc:02d}_F{flute}",
            })
    return by_flute


def compute_selective(probs: np.ndarray, labels: np.ndarray, taus=(0.95, 0.90)):
    max_p = probs.max(axis=1)
    preds = probs.argmax(axis=1)
    n = len(labels)
    out = {}
    for tau in taus:
        m = max_p >= tau
        cnt = int(m.sum())
        cov = round(cnt / n, 4) if n else 0.0
        acc = round(float((preds[m] == labels[m]).mean()), 4) if cnt > 0 else None
        out[f"tau_{tau:.2f}"] = {"auto_n": cnt, "total_n": n, "coverage": cov, "auto_acc": acc}
    return out


class QitImgDS(Dataset):
    def __init__(self, rows, tf, vb_stats):
        self.rows = rows
        self.tf = tf
        self.vb_stats = vb_stats

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        with Image.open(r["path"]) as im:
            x = self.tf(im.convert("RGB"))
        vb_z = (r["vb"] - self.vb_stats[0]) / self.vb_stats[1]
        return x, r["label"], torch.tensor(vb_z, dtype=torch.float32)


class QitBackboneNet(nn.Module):
    def __init__(self, arch: str, vb_aux: bool):
        super().__init__()
        self.arch = arch
        if arch == "tinycnn":
            base = TinyCNN(n=len(CLASSES))
            self.feat = nn.Sequential(*list(base.net.children())[:-1])
            dim = 64
        elif arch == "resnet18":
            m = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
            dim = m.fc.in_features
            self.feat = nn.Sequential(*list(m.children())[:-1], nn.Flatten(1))
        elif arch == "convnext_tiny":
            m = models.convnext_tiny(weights=models.ConvNeXt_Tiny_Weights.DEFAULT)
            dim = m.classifier[2].in_features
            self.feat = nn.Sequential(m.features, m.avgpool, m.classifier[0], m.classifier[1])
        else:
            raise ValueError(f"Unsupported arch: {arch}")
        self.drop = nn.Dropout(0.2)
        self.cls = nn.Linear(dim, len(CLASSES))
        self.vb = nn.Linear(dim, 1) if (vb_aux and arch != "tinycnn") else None

    def backbone_params(self):
        return list(self.feat.parameters())

    def head_params(self):
        ps = list(self.cls.parameters())
        if self.vb is not None:
            ps += list(self.vb.parameters())
        return ps

    def forward(self, x):
        f = self.drop(self.feat(x))
        return self.cls(f), (self.vb(f).squeeze(1) if self.vb is not None else None)


def build_cnn_transforms(size=224):
    tr_tf = transforms.Compose([
        transforms.Resize((size, size)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ColorJitter(brightness=0.25, contrast=0.2),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    ev_tf = transforms.Compose([
        transforms.Resize((size, size)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    return tr_tf, ev_tf


def run_nn_fold(arch: str, train_rows, test_rows, args, device: str):
    vb_vals = [r["vb"] for r in train_rows]
    vb_stats = (float(np.mean(vb_vals)), float(np.std(vb_vals)) + 1e-8)
    tr_tf, ev_tf = build_cnn_transforms(224)
    tr_ds = QitImgDS(train_rows, tr_tf, vb_stats)
    te_ds = QitImgDS(test_rows, ev_tf, vb_stats)

    cw = class_weights_of([(r["path"], r["label"]) for r in train_rows]).to(device)
    crit = nn.CrossEntropyLoss(weight=cw, label_smoothing=0.05)
    crit_vb = nn.SmoothL1Loss()

    seed_probs = []
    n_seeds = 1 if arch == "tinycnn" else args.seeds
    epochs = args.epochs
    for s_idx in range(n_seeds):
        set_seed(42 + s_idx, device)
        tr_loader = DataLoader(tr_ds, batch_size=args.batch, shuffle=True, num_workers=0)
        te_loader = DataLoader(te_ds, batch_size=args.batch, shuffle=False, num_workers=0)
        model = QitBackboneNet(arch, vb_aux=(args.vb_aux > 0)).to(device)
        if arch == "tinycnn":
            opt = torch.optim.Adam(model.parameters(), lr=1e-3)
        elif arch == "resnet18":
            opt = torch.optim.AdamW([
                {"params": model.backbone_params(), "lr": 1e-4},
                {"params": model.head_params(), "lr": 5e-4},
            ], weight_decay=1e-2)
        else:
            opt = torch.optim.AdamW([
                {"params": model.backbone_params(), "lr": 5e-5},
                {"params": model.head_params(), "lr": 5e-4},
            ], weight_decay=1e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1))
        scaler = torch.amp.GradScaler("cuda") if device == "cuda" else None

        for _ in range(epochs):
            model.train()
            for x, y, vb_z in tr_loader:
                x, y, vb_z = x.to(device), y.to(device), vb_z.to(device)
                opt.zero_grad()
                with torch.amp.autocast("cuda", enabled=(device == "cuda")):
                    lc, lv = model(x)
                    loss = crit(lc, y)
                    if lv is not None:
                        loss = loss + args.vb_aux * crit_vb(lv, vb_z)
                if scaler is not None:
                    scaler.scale(loss).backward()
                    scaler.step(opt)
                    scaler.update()
                else:
                    loss.backward()
                    opt.step()
            sched.step()

        model.eval()
        probs = []
        with torch.no_grad():
            for x, _, _ in te_loader:
                x = x.to(device)
                with torch.amp.autocast("cuda", enabled=(device == "cuda")):
                    lc, _ = model(x)
                probs.append(torch.softmax(lc.float(), dim=1).cpu())
        seed_probs.append(torch.cat(probs).numpy())
        del model
        if device == "cuda":
            torch.cuda.empty_cache()

    ens = np.mean(seed_probs, axis=0)
    return ens.argmax(1).tolist(), ens.tolist()


@torch.no_grad()
def extract_qit_dinov2_cache(by_flute, device: str):
    backbone = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14").eval().to(device)
    tf = transforms.Compose([
        transforms.Resize((224, 224), interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    cache = {}
    for rows in by_flute.values():
        for r in rows:
            with Image.open(r["path"]) as im:
                im_rgb = im.convert("RGB")
                w, h = im_rgb.size
                crops = [im_rgb, im_rgb.crop((0, 0, h, h)), im_rgb.crop((max(0, w - h), 0, w, h))] if w > h else [im_rgb]
                batch = torch.stack([tf(c) for c in crops]).to(device)
            with torch.amp.autocast("cuda", enabled=(device == "cuda")):
                d = backbone.forward_features(batch)
                vec = torch.cat([d["x_norm_clstoken"], d["x_norm_patchtokens"].mean(dim=1)], dim=1)
            vec = F.normalize(vec.float(), p=2, dim=1).mean(dim=0)
            cache[r["path"]] = F.normalize(vec, p=2, dim=0).cpu().numpy()
    del backbone
    if device == "cuda":
        torch.cuda.empty_cache()
    return cache


def run_dinov2_probe_fold(train_rows, test_rows, feat_cache, args, device: str):
    from sklearn.preprocessing import StandardScaler

    X_tr = np.stack([feat_cache[r["path"]] for r in train_rows])
    y_tr = np.asarray([r["label"] for r in train_rows], dtype=np.int64)
    X_te = np.stack([feat_cache[r["path"]] for r in test_rows])

    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr).astype(np.float32)
    X_te_s = scaler.transform(X_te).astype(np.float32)

    vb_vals = [r["vb"] for r in train_rows]
    vb_stats = (float(np.mean(vb_vals)), float(np.std(vb_vals)) + 1e-8)
    v_tr = np.asarray([(r["vb"] - vb_stats[0]) / vb_stats[1] for r in train_rows], dtype=np.float32)

    cw = class_weights_of([(r["path"], r["label"]) for r in train_rows]).to(device)
    crit = nn.CrossEntropyLoss(weight=cw, label_smoothing=0.05)
    crit_vb = nn.SmoothL1Loss()

    ds_tr = torch.utils.data.TensorDataset(torch.from_numpy(X_tr_s), torch.from_numpy(y_tr), torch.from_numpy(v_tr))
    x_te_t = torch.from_numpy(X_te_s).to(device)

    seed_probs = []
    for s_idx in range(args.seeds):
        set_seed(42 + s_idx, device)
        loader = DataLoader(ds_tr, batch_size=32, shuffle=True)
        net = nn.Sequential(
            nn.Linear(X_tr_s.shape[1], 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(0.35),
        ).to(device)
        cls_head = nn.Linear(256, len(CLASSES)).to(device)
        vb_head = nn.Linear(256, 1).to(device) if args.vb_aux > 0 else None
        params = list(net.parameters()) + list(cls_head.parameters()) + (list(vb_head.parameters()) if vb_head else [])
        opt = torch.optim.AdamW(params, lr=1e-3, weight_decay=1e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=40)
        for _ in range(40):
            net.train()
            cls_head.train()
            for xb, yb, vb in loader:
                xb, yb, vb = xb.to(device), yb.to(device), vb.to(device)
                opt.zero_grad()
                h = net(xb)
                loss = crit(cls_head(h), yb)
                if vb_head is not None:
                    loss = loss + args.vb_aux * crit_vb(vb_head(h).squeeze(1), vb)
                loss.backward()
                opt.step()
            sched.step()
        net.eval()
        cls_head.eval()
        with torch.no_grad():
            seed_probs.append(torch.softmax(cls_head(net(x_te_t)), dim=1).cpu().numpy())
    ens = np.mean(seed_probs, axis=0)
    return ens.argmax(1).tolist(), ens.tolist()


def save_qit_outputs(model_name, entry, sample_rows):
    os.makedirs(OUT_DIR, exist_ok=True)
    hist = json.load(open(METRICS_FILE, encoding="utf-8")) if os.path.exists(METRICS_FILE) else {}
    hist[model_name] = entry
    with open(METRICS_FILE, "w", encoding="utf-8") as f:
        json.dump(hist, f, ensure_ascii=False, indent=2)

    preds = json.load(open(PREDS_FILE, encoding="utf-8")) if os.path.exists(PREDS_FILE) else {}
    preds[model_name] = sample_rows
    with open(PREDS_FILE, "w", encoding="utf-8") as f:
        json.dump(preds, f, ensure_ascii=False, indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=DEFAULT_QIT_ROOT)
    ap.add_argument("--t1", type=float, default=0.15)
    ap.add_argument("--t2", type=float, default=0.30)
    ap.add_argument("--models", nargs="+", default=["svm", "tinycnn", "resnet18", "convnext_tiny", "dinov2_probe"],
                    choices=["svm", "tinycnn", "resnet18", "convnext_tiny", "dinov2_probe"])
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--vb-aux", type=float, default=0.3)
    ap.add_argument("--only-folds", default="", help="逗号分隔 F1..F4，冒烟调试用")
    ap.add_argument("--save-partial", action="store_true")
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    args = ap.parse_args()

    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    by_flute = scan_qit_by_flute(args.root, args.t1, args.t2)
    all_flutes = sorted(by_flute.keys())
    target_flutes = [f.strip() for f in args.only_folds.split(",") if f.strip()] if args.only_folds else all_flutes
    should_save = (len(target_flutes) == len(all_flutes)) or args.save_partial

    flute_dist = {
        fl: dict(sorted(Counter(r["label"] for r in by_flute[fl]).items()))
        for fl in all_flutes
    }
    print(f"QIT-CEMC LOFO 启动: device={device} total={sum(len(v) for v in by_flute.values())} "
          f"flute_dist={flute_dist} models={args.models} save={should_save}", flush=True)

    dino_cache = extract_qit_dinov2_cache(by_flute, device) if "dinov2_probe" in args.models else None

    for mname in args.models:
        t0 = time.time()
        all_labels, all_preds, all_probs, sample_rows, fold_detail = [], [], [], [], []
        for held in target_flutes:
            test_rows = list(by_flute[held])
            train_rows = [r for fl in all_flutes if fl != held for r in by_flute[fl]]

            if mname == "svm":
                preds = svm_hog_baseline(
                    [(r["path"], r["label"]) for r in train_rows],
                    [(r["path"], r["label"]) for r in test_rows],
                    roi="none",
                )
                probs = [[1.0 if i == p else 0.0 for i in range(len(CLASSES))] for p in preds]
            elif mname == "dinov2_probe":
                preds, probs = run_dinov2_probe_fold(train_rows, test_rows, dino_cache, args, device)
            else:
                preds, probs = run_nn_fold(mname, train_rows, test_rows, args, device)

            labels = [r["label"] for r in test_rows]
            acc = float((np.asarray(preds) == np.asarray(labels)).mean())
            fold_detail.append({"held": held, "n": len(labels), "acc": round(acc, 4)})
            all_labels += labels
            all_preds += preds
            all_probs += probs
            for r, pr, pb in zip(test_rows, preds, probs):
                sample_rows.append({
                    "sid": r["sid"], "flute": held, "cycle": r["cycle"],
                    "vb": round(r["vb"], 4), "y": int(r["label"]),
                    "pred": int(pr), "prob": [round(float(v), 5) for v in pb],
                })
            print(f"[QIT LOFO {mname} hold={held}] n={len(labels)} acc={acc:.4f}", flush=True)

        cm, (p, r, f1) = fold_metrics(all_preds, all_labels)
        entry = {
            "mean_acc": round(float(np.mean([d["acc"] for d in fold_detail])), 4),
            "merged_acc": round(float((np.asarray(all_preds) == np.asarray(all_labels)).mean()), 4),
            "precision_macro": round(p, 4),
            "recall_macro": round(r, 4),
            "f1_macro": round(f1, 4),
            "confusion_matrix": cm.tolist(),
            "selective": compute_selective(np.asarray(all_probs), np.asarray(all_labels)) if mname != "svm" else None,
            "fold_detail": fold_detail,
            "flute_class_counts": flute_dist,
            "config": {
                "model": mname, "thresholds_mm": [args.t1, args.t2],
                "epochs": args.epochs if mname in ("tinycnn", "resnet18", "convnext_tiny") else None,
                "seeds": 1 if mname in ("svm", "tinycnn") else args.seeds,
                "vb_aux": args.vb_aux if mname not in ("svm", "tinycnn") else 0.0,
                "elapsed_sec": round(time.time() - t0, 1),
                "protocol": "QIT-CEMC 单刀 4 侧刃按刃留一（4 折 LOFO），每条侧刃使用 tool wear.xls 各自独立 VBmax，非多刀 LOTO",
            },
        }
        if should_save:
            save_qit_outputs(mname, entry, sample_rows)
        print(f"完成 {mname}: mean={entry['mean_acc']:.4f} merged={entry['merged_acc']:.4f} "
              f"macroF1={entry['f1_macro']:.4f} elapsed={entry['config']['elapsed_sec']}s saved={should_save}", flush=True)


if __name__ == "__main__":
    main()
