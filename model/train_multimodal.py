# -*- coding: utf-8 -*-
"""多模态融合实验：tool + work（工件表面）双视图 ResNet18，LOTO 10 折。

与 train_boost.py 同口径（scan_dataset / fold_metrics / load_meta 复用、
--drop-unsynced 剔除不同步标注、--vb-aux 0.3 VB 辅助），仅替换输入为双视图融合：
  f = concat(backbone_tool(x_t), backbone_work(x_w)) → cls(3) + vb(1)
work 图缺失样本以黑图占位（自然视图缺失鲁棒）。

结果只写 model/weights/cv_metrics_multimodal.json / multimodal_progress.json，
不触碰 cv_metrics.json 与既有 boost 结果。红线：不编造数据、不改已披露数值。
"""
import argparse
import json
import os
import random
import sys
import time

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "backend"))
sys.path.insert(0, HERE)
from app.services.preprocess import IMAGENET_MEAN, IMAGENET_STD  # noqa: E402
from train import scan_dataset, class_weights_of, fold_metrics, CLASSES  # noqa: E402
from train_boost import load_meta, sid_of, train_tf_baseline  # noqa: E402

WORK_DIR = os.path.join(ROOT, "data", "nonastreda_raw", "work")
CHIP_DIR = os.path.join(ROOT, "data", "nonastreda_raw", "chip")
OUT_DIR = os.path.join(HERE, "weights")


def eval_tf(size=224):
    return transforms.Compose([
        transforms.Resize((size, size)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


def find_view(sid, exts, folder):
    for e in exts:
        p = os.path.join(folder, sid + e)
        if os.path.exists(p):
            return p
    return None


class TwoViewDS(Dataset):
    def __init__(self, samples, tf, vb_raw, vb_stats, view="work"):
        self.samples, self.tf = samples, tf
        self.vb_raw, self.vb_stats = vb_raw, vb_stats
        self.view_dir = WORK_DIR if view == "work" else CHIP_DIR
        self.exts = (".png", ".jpg", ".jpeg")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        p, y = self.samples[i]
        sid = sid_of(p)
        with Image.open(p) as im:
            x1 = self.tf(im.convert("RGB"))
        vp = find_view(sid, self.exts, self.view_dir)
        if vp:
            with Image.open(vp) as im:
                x2 = self.tf(im.convert("RGB"))
        else:
            x2 = torch.zeros_like(x1)   # 视图缺失占位
        vb = self.vb_raw.get(p)
        if vb is None:
            vb_z, mask = 0.0, 0.0
        else:
            vb_z = (vb - self.vb_stats[0]) / self.vb_stats[1]
            mask = 1.0
        return x1, x2, y, vb_z, mask


class TwoViewNet(nn.Module):
    def __init__(self, vb_aux=True):
        super().__init__()
        m1 = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        m2 = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        self.b1 = nn.Sequential(*list(m1.children())[:-1])
        self.b2 = nn.Sequential(*list(m2.children())[:-1])
        self.cls = nn.Linear(512 * 2, len(CLASSES))
        self.vb = nn.Linear(512 * 2, 1) if vb_aux else None

    def forward(self, x1, x2):
        f = torch.cat([self.b1(x1).flatten(1), self.b2(x2).flatten(1)], 1)
        if self.vb is not None:
            return self.cls(f), self.vb(f).squeeze(1)
        return self.cls(f), None


def run_fold(held, by_tool, meta, args, device):
    tool_ids = sorted(by_tool.keys())
    test = by_tool[held]
    train = [s for t in tool_ids if t != held for s in by_tool[t]]
    if args.drop_unsynced:
        train = [s for s in train if meta.get(sid_of(s[0]), {}).get("sync", True)]
    vb_raw = {}
    for p, _ in train + test:
        v = meta.get(sid_of(p), {}).get("vb")
        if v is not None:
            vb_raw[p] = v
    tr_vals = [vb_raw[p] for p, _ in train if p in vb_raw]
    vb_stats = (float(np.mean(tr_vals)), float(np.std(tr_vals)) + 1e-8) if tr_vals else (0.0, 1.0)

    tf_tr = train_tf_baseline(args.resolution)
    tf_ev = eval_tf(args.resolution)
    tr_loader = DataLoader(TwoViewDS(train, tf_tr, vb_raw, vb_stats, args.view),
                           batch_size=args.batch, shuffle=True, num_workers=0,
                           drop_last=len(train) > args.batch)
    te_ds = TwoViewDS(test, tf_ev, vb_raw, vb_stats, args.view)
    te_loader = DataLoader(te_ds, batch_size=args.batch, shuffle=False, num_workers=0)

    cw = class_weights_of(train).to(device)
    crit = nn.CrossEntropyLoss(weight=cw, label_smoothing=0.05)
    crit_vb = nn.SmoothL1Loss()

    seed_probs, labels_ref = [], None
    for seed in range(args.seeds):
        random.seed(42 + seed)
        np.random.seed(42 + seed)
        torch.manual_seed(42 + seed)
        if device == "cuda":
            torch.cuda.manual_seed_all(42 + seed)
        model = TwoViewNet(vb_aux=args.vb_aux > 0).to(device)
        opt = torch.optim.Adam(model.parameters(), lr=1e-4)
        for ep in range(args.epochs):
            model.train()
            for x1, x2, y, v, vm in tr_loader:
                x1, x2 = x1.to(device), x2.to(device)
                y, v, vm = y.to(device), v.to(device), vm.to(device)
                opt.zero_grad()
                lc, lv = model(x1, x2)
                loss = crit(lc, y)
                if lv is not None and float(vm.sum()) > 0:
                    loss = loss + args.vb_aux * crit_vb(lv[vm.bool()], v[vm.bool()])
                loss.backward()
                opt.step()
        model.eval()
        probs, ys = [], []
        with torch.no_grad():
            for x1, x2, y, v, vm in te_loader:
                lc, _ = model(x1.to(device), x2.to(device))
                probs.append(torch.softmax(lc, 1).cpu())
                ys.append(y)
        pr = torch.cat(probs)
        seed_probs.append(pr)
        labels_ref = torch.cat(ys).tolist()
        del model
        if device == "cuda":
            torch.cuda.empty_cache()
    ens = torch.stack(seed_probs).mean(0)
    return labels_ref, ens.argmax(1).tolist(), ens.tolist()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join(ROOT, "data", "wear_images"))
    ap.add_argument("--view", default="work", choices=["work", "chip"])
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--resolution", type=int, default=224)
    ap.add_argument("--vb-aux", type=float, default=0.3)
    ap.add_argument("--drop-unsynced", action="store_true", default=True)
    ap.add_argument("--run-key", default="")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    by_tool = scan_dataset(args.data)
    meta = load_meta()
    tool_ids = sorted(by_tool.keys())
    run_key = args.run_key or f"MM_{args.view}_s{args.seeds}_vb{args.vb_aux:g}"
    out_path = os.path.join(OUT_DIR, "cv_metrics_multimodal.json")
    prog_path = os.path.join(OUT_DIR, "multimodal_progress.json")
    hist = json.load(open(out_path, encoding="utf-8")) if os.path.exists(out_path) else {}
    prog = json.load(open(prog_path, encoding="utf-8")) if os.path.exists(prog_path) else {}
    prog.setdefault(run_key, {})

    n_work = len([f for f in os.listdir(WORK_DIR) if f.lower().endswith((".png", ".jpg"))]) \
        if os.path.isdir(WORK_DIR) else 0
    print(f"设备={device} 刀具={len(tool_ids)} view={args.view} 本地图对={n_work} "
          f"run_key={run_key}", flush=True)

    all_preds, all_labels, all_probs, all_sids, all_tools = [], [], [], [], []
    fold_detail = []
    t0 = time.time()
    for held in tool_ids:
        labels, preds, probs = run_fold(held, by_tool, meta, args, device)
        acc = float((np.array(preds) == np.array(labels)).mean())
        fold_detail.append({"held": held, "acc": round(acc, 4)})
        all_preds += preds
        all_labels += labels
        all_probs += probs
        all_sids += [sid_of(p) for p, _ in by_tool[held]]
        all_tools += [held] * len(labels)
        print(f"[{run_key} hold={held}] acc={acc:.4f} ({time.time() - t0:.0f}s)", flush=True)
        prog[run_key][held] = round(acc, 4)
        json.dump(prog, open(prog_path, "w", encoding="utf-8"), ensure_ascii=False, indent=2)

    cm, (p, r, f1) = fold_metrics(all_preds, all_labels)
    entry = {
        "mean_acc": round(float(np.mean([d["acc"] for d in fold_detail])), 4),
        "merged_acc": round(float((np.array(all_preds) == np.array(all_labels)).mean()), 4),
        "precision_macro": round(p, 4), "recall_macro": round(r, 4), "f1_macro": round(f1, 4),
        "confusion_matrix": cm.tolist(),
        "fold_detail": fold_detail,
        "config": {"view": args.view, "seeds": args.seeds, "epochs": args.epochs,
                   "vb_aux": args.vb_aux, "drop_unsynced": True, "fusion": "concat 2xResNet18",
                   "protocol": "LOTO 与 train.py 同口径；cv_metrics.json 未改动"},
        "_baseline_ref": 0.7562,
    }
    hist[run_key] = entry
    json.dump(hist, open(out_path, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    pred_path = os.path.join(OUT_DIR, "multimodal_predictions.json")
    mm_preds = json.load(open(pred_path, encoding="utf-8")) if os.path.exists(pred_path) else {}
    mm_preds[run_key] = [
        {"sid": s, "tool": t, "y": y, "pred": pr, "prob": [round(v, 5) for v in pb]}
        for s, t, y, pr, pb in zip(all_sids, all_tools, all_labels, all_preds, all_probs)]
    with open(pred_path, "w", encoding="utf-8") as f:
        json.dump(mm_preds, f, ensure_ascii=False, indent=1)
    print(f"完成 {run_key}：mean={entry['mean_acc']} merged={entry['merged_acc']} "
          f"对照 E3 0.7562，耗时 {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
