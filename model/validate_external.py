# -*- coding: utf-8 -*-
"""独立验证与标注一致性分析，对应论文第 6 章的补充实验。

留一刀交叉验证给出的指标都来自同一批数据，模型是否只是记住了这十把刀的
成像习惯，单靠折内准确率回答不了。本脚本从两条独立的证据线切入：一是用
与图像标注过程相互独立的力信号阶段标签作参考，检验图像模型的决策是否
与之吻合；二是用成像机制完全不同的合成磨损图作域外测试集，观察决策边界
在域外还剩下多少判别力。两者都不参与训练与超参选择。

标注噪声此前只作为精度差距的解释被写进论文，没有实测支撑。这里在完全
相同的 10 折划分下，只改变训练集中 71 条图像标签与力信号阶段标签不一致
样本的处理方式（保留、剔除、降权），测试集始终不动，由此把解释变成可核查
的对照结果；顺带把逐样本预测按连续磨损量 VB 分层，看误差究竟落在哪里。

用法：
  python model/validate_external.py --part train   --epochs 12
  python model/validate_external.py --part analyze
  python model/validate_external.py --part all     --epochs 12
  python model/validate_external.py --part train   --folds T01 --epochs 2  # 快速自检
"""
import argparse
import json
import os
import random
import sys
from collections import Counter, defaultdict

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "backend"))
sys.path.insert(0, HERE)

from app.services.preprocess import train_transform, eval_transform  # noqa: E402
from train import build_resnet18, class_weights_of, fold_metrics  # noqa: E402

CLASSES = ["轻微", "中等", "严重"]
LABEL_MAP = {"sharp": 0, "used": 1, "dulled": 2}
RAW = os.path.join(ROOT, "data", "nonastreda_raw")
CACHE = os.path.join(ROOT, "data", "cache_full")
SYNTH = os.path.join(ROOT, "data", "wear_synth")
OUT_DIR = os.path.join(HERE, "weights")
SETTINGS = ("full", "drop", "downweight")


def load_samples(root):
    """把缓存目录里的图片与 metadata.csv 的字段按 sample_id 对齐。

    缓存目录沿用「刀具编号/等级/原文件名」的结构，文件名即数据集的
    sample_id，因此不需要额外的映射表。刀具划分以目录名为准，与正式
    训练脚本的留一刀划分保持一致。
    """
    meta = pd.read_csv(os.path.join(RAW, "metadata.csv"))
    info = {}
    for _, r in meta.iterrows():
        info[str(r["sample_id"])] = {
            "sync": str(r["labels_in_sync"]).strip().lower() == "true",
            "phase": int(r["force_phase_label"]) - 1,
            "vb": float(r["flank_wear"]),
            "image_label": str(r["image_label"]),
            "phase_name": str(r["force_phase_name"]),
        }
    samples, unmatched = [], []
    for tool in sorted(os.listdir(root)):
        tdir = os.path.join(root, tool)
        if not os.path.isdir(tdir):
            continue
        for label, cname in enumerate(CLASSES):
            cdir = os.path.join(tdir, cname)
            if not os.path.isdir(cdir):
                continue
            for f in sorted(os.listdir(cdir)):
                if not f.lower().endswith((".jpg", ".jpeg", ".png", ".bmp")):
                    continue
                sid = os.path.splitext(f)[0]
                m = info.get(sid)
                if m is None:
                    unmatched.append(sid)
                    continue
                s = dict(m)
                s.update({"path": os.path.join(cdir, f), "sid": sid,
                          "tool": tool, "label": label})
                samples.append(s)
    if unmatched:
        print(f"警告：{len(unmatched)} 张图片未在 metadata 中找到，前 5 个 {unmatched[:5]}")
    return samples


class SampleDataset(Dataset):
    """相比正式训练的 WearDataset 多带一个逐样本损失权重，供降权组使用。"""

    def __init__(self, samples, weights, tf):
        self.samples, self.weights, self.tf = samples, weights, tf

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        s = self.samples[i]
        with Image.open(s["path"]) as im:
            x = self.tf(im.convert("RGB"))
        return x, s["label"], self.weights[i]


def split_train(all_train, setting):
    """测试集恒定，只改训练集中不同步样本的处理方式。"""
    if setting == "drop":
        kept = [s for s in all_train if s["sync"]]
        return kept, [1.0] * len(kept)
    if setting == "downweight":
        w = [0.3 if not s["sync"] else 1.0 for s in all_train]
        return all_train, w
    return all_train, [1.0] * len(all_train)


def train_one(train_samples, test_samples, weights, args, device, seed=42):
    """单折单设置：固定随机种子，使三种设置的初始化与样本顺序尽量可比。"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    tr_tf = train_transform(tuple(args.size), "none")
    ev_tf = eval_transform(tuple(args.size), "none")
    tr_loader = DataLoader(SampleDataset(train_samples, weights, tr_tf),
                           batch_size=args.batch, shuffle=True, generator=gen,
                           num_workers=0)
    te_loader = DataLoader(SampleDataset(test_samples, [1.0] * len(test_samples), ev_tf),
                           batch_size=args.batch, shuffle=False, num_workers=0)

    model = build_resnet18(True).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-4)
    cw = class_weights_of([(None, s["label"]) for s in train_samples]).to(device)
    crit = nn.CrossEntropyLoss(weight=cw, reduction="none")
    scaler = torch.amp.GradScaler("cuda") if device == "cuda" else None
    for _ in range(args.epochs):
        model.train()
        for x, y, w in tr_loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            w = w.to(device, non_blocking=True)
            opt.zero_grad()
            if scaler is not None:
                with torch.amp.autocast("cuda"):
                    lv = crit(model(x), y)
                loss = (lv * w.to(lv.dtype)).mean()
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
            else:
                lv = crit(model(x), y)
                (lv * w).mean().backward()
                opt.step()

    model.eval()
    preds, confs = [], []
    with torch.no_grad():
        for x, _, _ in te_loader:
            x = x.to(device, non_blocking=True)
            with torch.amp.autocast("cuda", enabled=(device == "cuda")):
                prob = torch.softmax(model(x), dim=1)
            c, p = prob.max(1)
            confs += c.float().cpu().tolist()
            preds += p.cpu().tolist()
    return preds, confs


def part_train(args, device, samples):
    by_tool = defaultdict(list)
    for s in samples:
        by_tool[s["tool"]].append(s)
    tools = sorted(by_tool)
    if args.folds:
        keep = {t.strip() for t in args.folds.split(",") if t.strip()}
        tools = [t for t in tools if t in keep]
        if not tools:
            raise SystemExit(f"--folds 没有匹配到刀具：{args.folds}")
    print(f"设备 {device}，评估折 {tools}，每折 {len(SETTINGS)} 种设置，"
          f"{args.epochs} 轮，训练样本全量 {len(samples)} 条", flush=True)

    collected = {k: ([], []) for k in SETTINGS}
    records = []
    for held in tools:
        test = by_tool[held]
        all_train = [s for t in sorted(by_tool) if t != held for s in by_tool[t]]
        for setting in SETTINGS:
            tr, w = split_train(all_train, setting)
            preds, confs = train_one(tr, test, w, args, device)
            labels = [s["label"] for s in test]
            collected[setting][0].extend(preds)
            collected[setting][1].extend(labels)
            acc = float(np.mean(np.array(preds) == np.array(labels)))
            print(f"[hold={held}] {setting:11s} train={len(tr):3d} acc={acc:.4f}", flush=True)
            if setting == "full":
                for s, p, c in zip(test, preds, confs):
                    records.append({"sid": s["sid"], "tool": s["tool"],
                                    "y": s["label"], "pred": int(p),
                                    "phase": s["phase"], "sync": s["sync"],
                                    "vb": round(s["vb"], 2),
                                    "image_label": s["image_label"],
                                    "conf": round(float(c), 4)})

    summary = {}
    for k in SETTINGS:
        preds, labels = collected[k]
        if not preds:
            continue
        cm, (p, r, f1) = fold_metrics(preds, labels)
        summary[k] = {"mean_acc": round(float(np.mean(np.array(preds) == np.array(labels))), 4),
                      "precision_macro": round(p, 4), "recall_macro": round(r, 4),
                      "f1_macro": round(f1, 4), "confusion_matrix": cm.tolist(),
                      "n_test": len(labels)}
    summary["_config"] = {"folds": tools, "epochs": args.epochs,
                          "batch": args.batch, "size": list(args.size),
                          "class_weight": True,
                          "noise_samples_excluded_or_downweighted": sum(
                              1 for s in samples if not s["sync"])}
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(os.path.join(OUT_DIR, "sensitivity.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    with open(os.path.join(OUT_DIR, "loto_predictions.json"), "w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return records


def synth_eval(device):
    """域外验证：部署权重在成像机制不同的合成磨损图上的表现。

    权重来自正式训练的最后一折（留出 T10），训练时只见 T01–T09 的真实
    显微图；合成图由程序按磨损程度叠加纹理生成，与真实图没有样本重叠，
    也不参与任何超参选择。
    """
    cfg_path = os.path.join(OUT_DIR, "model_config.json")
    with open(cfg_path, encoding="utf-8") as f:
        cfg = json.load(f)
    size = tuple(cfg.get("size", [224, 224]))
    model = build_resnet18(False)
    sd = torch.load(os.path.join(OUT_DIR, "resnet18_wear.pt"), map_location="cpu")
    model.load_state_dict(sd)
    model = model.to(device).eval()
    tf = eval_transform(size, "none")

    items = []
    for tool in sorted(os.listdir(SYNTH)):
        for label, cname in enumerate(CLASSES):
            cdir = os.path.join(SYNTH, tool, cname)
            if not os.path.isdir(cdir):
                continue
            for f in sorted(os.listdir(cdir)):
                if f.lower().endswith((".jpg", ".jpeg", ".png", ".bmp")):
                    items.append((os.path.join(cdir, f), label))
    preds, labels, confs = [], [], []
    with torch.no_grad():
        for path, y in items:
            with Image.open(path) as im:
                x = tf(im.convert("RGB")).unsqueeze(0).to(device)
            with torch.amp.autocast("cuda", enabled=(device == "cuda")):
                prob = torch.softmax(model(x), dim=1)
            c, p = prob.max(1)
            preds.append(int(p.item()))
            labels.append(y)
            confs.append(round(float(c.item()), 4))
    cm, (p, r, f1) = fold_metrics(preds, labels)
    return {"n": len(items), "tools": len(set(os.listdir(SYNTH))),
            "accuracy": round(float(np.mean(np.array(preds) == np.array(labels))), 4),
            "precision_macro": round(p, 4), "recall_macro": round(r, 4),
            "f1_macro": round(f1, 4), "mean_confidence": round(float(np.mean(confs)), 4),
            "confusion_matrix": cm.tolist(),
            "per_class_acc": [round(float(cm[i][i] / max(cm[i].sum(), 1)), 4) for i in range(3)]}


def cohen_kappa(a, b):
    n = len(a)
    po = float(np.mean(np.array(a) == np.array(b)))
    ca, cb = Counter(a), Counter(b)
    pe = sum((ca[k] / n) * (cb[k] / n) for k in range(3))
    return round((po - pe) / (1 - pe), 4) if pe < 1 else 0.0, round(po, 4)


def cross_modal(records):
    """以力信号阶段标签作独立参考，检验图像模型预测的一致性。

    力信号阶段由切削力信号划分，与显微图像的人工形貌标注是两条独立的
    标注链路；两者一致的 441 条样本可视为一份带独立参考标签的验证集。
    """
    sync = [r for r in records if r["sync"]]
    nosync = [r for r in records if not r["sync"]]
    kappa, po = cohen_kappa([r["pred"] for r in records], [r["phase"] for r in records])
    kappa_y, _ = cohen_kappa([r["pred"] for r in records], [r["y"] for r in records])
    near = Counter()
    for r in nosync:
        hit_y, hit_phase = r["pred"] == r["y"], r["pred"] == r["phase"]
        near["near_image" if hit_y and not hit_phase else
             "near_force" if hit_phase and not hit_y else
             "both" if hit_y and hit_phase else "neither"] += 1
    return {
        "n_total": len(records),
        "agree_with_force_phase": round(
            float(np.mean([r["pred"] == r["phase"] for r in records])), 4),
        "cohen_kappa_vs_force_phase": kappa,
        "cohen_kappa_vs_image_label": kappa_y,
        "observed_agreement": po,
        "sync_subset": {
            "n": len(sync),
            "acc_vs_image_label": round(float(np.mean([r["pred"] == r["y"] for r in sync])), 4),
            "agree_with_force_phase": round(float(np.mean([r["pred"] == r["phase"] for r in sync])), 4),
        },
        "nosync_subset": {"n": len(nosync), "prediction_affinity": dict(near),
                          "acc_vs_image_label": round(float(np.mean(
                              [r["pred"] == r["y"] for r in nosync])), 4)},
    }


def vb_stratified(records):
    """按连续磨损量分箱统计误判率，并检查误判是否集中在相邻等级。"""
    bins = [(0, 50), (50, 80), (80, 120), (120, 150), (150, 1e9)]
    out = []
    for lo, hi in bins:
        g = [r for r in records if lo <= r["vb"] < hi]
        if not g:
            continue
        err = [r for r in g if r["pred"] != r["y"]]
        out.append({"vb_range_um": f"{lo}–{hi if hi < 1e8 else '∞'}",
                    "n": len(g), "errors": len(err),
                    "error_rate": round(len(err) / len(g), 4),
                    "mean_vb": round(float(np.mean([r["vb"] for r in g])), 2)})
    by_label = []
    for i, cname in enumerate(CLASSES):
        g = [r for r in records if r["y"] == i]
        err = [r for r in g if r["pred"] != r["y"]]
        by_label.append({"class": cname, "n": len(g), "errors": len(err),
                         "error_rate": round(len(err) / len(g), 4)})
    by_sync = []
    for flag, name in [(True, "sync"), (False, "nosync")]:
        g = [r for r in records if r["sync"] == flag]
        err = [r for r in g if r["pred"] != r["y"]]
        by_sync.append({"group": name, "n": len(g), "errors": len(err),
                        "error_rate": round(len(err) / len(g), 4)})
    errs = [r for r in records if r["pred"] != r["y"]]
    adjacent = sum(1 for r in errs if abs(r["pred"] - r["y"]) == 1)
    return {"vb_bins": out, "by_class": by_label, "by_sync": by_sync,
            "n_errors": len(errs),
            "adjacent_class_errors": adjacent,
            "adjacent_ratio": round(adjacent / len(errs), 4) if errs else 0.0,
            "mean_conf_correct": round(float(np.mean(
                [r["conf"] for r in records if r["pred"] == r["y"]])), 4),
            "mean_conf_wrong": round(float(np.mean(
                [r["conf"] for r in records if r["pred"] != r["y"]])), 4)}


def part_analyze(device):
    path = os.path.join(OUT_DIR, "loto_predictions.json")
    if not os.path.exists(path):
        raise SystemExit("缺少逐样本预测，请先执行 --part train")
    with open(path, encoding="utf-8") as f:
        records = json.load(f)
    result = {"cross_modal_reference": cross_modal(records),
              "vb_stratified": vb_stratified(records),
              "domain_shift_synth": synth_eval(device)}
    with open(os.path.join(OUT_DIR, "external_validation.json"), "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", default="all", choices=["train", "analyze", "all"])
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--size", type=int, nargs=2, default=[224, 224], metavar=("H", "W"))
    ap.add_argument("--folds", default="", help="只跑指定折，逗号分隔，用于快速自检")
    ap.add_argument("--data", default=CACHE, help="图像根目录，默认用已缩放的缓存")
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.part in ("train", "all"):
        samples = load_samples(args.data)
        print(f"样本索引：{len(samples)} 条，其中标注不同步 "
              f"{sum(1 for s in samples if not s['sync'])} 条", flush=True)
        part_train(args, device, samples)
    if args.part in ("analyze", "all"):
        part_analyze(device)


if __name__ == "__main__":
    main()
