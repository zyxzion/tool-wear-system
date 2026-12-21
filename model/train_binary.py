# -*- coding: utf-8 -*-
"""二分类换刀判据补充实验（补充指标，不替换三分类主指标 0.7168）。

任务定义：把既有形貌三分类在决策层粗化为「是否触发换刀提醒」二分类。
  正类 1 = 需换刀 = 严重(dulled, y=2)
  负类 0 = 不需换刀 = 轻微(sharp, y=0) + 中等(used, y=1)
依据：任务书「CNN 图像识别判定磨损等级为『严重』时，自动提醒更换刀具」。
注意：本实验是在既有形貌标签上做类别合并，不是按 ISO 3685 的 VB 阈值重新标注；
      形貌分级与 VB 判据不等价，论文 4.3 节已说明二者分属不同环节。

两条实验线：
  A 决策级粗化：对已定稿 10 折逐样本预测(loto_predictions.json)直接做类别合并，
    零训练成本，且正好对应真实部署链路（三分类 argmax 后判断是否「严重」）。
  B 重训二分类：以 2 类输出重新训练 ResNet18，LOTO 10 折，配置与正式训练一致
    （224×224、base 增强、类别加权、Adam 1e-4、12 轮、固定种子 42、无 TTA）。

结果写入 weights/binary_metrics.json 与 weights/binary_predictions.json，
不覆盖 cv_metrics.json，也不改动任何已定稿实验产物。

用法：
  python model/train_binary.py                      # 全量 10 折
  python model/train_binary.py --folds T01 --epochs 1   # 单折快速自检
  python model/train_binary.py --skip-retrain       # 只跑 A 线
"""
import argparse
import json
import os
import random
import sys
from collections import Counter, defaultdict

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import models

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "backend"))
from app.services.preprocess import train_transform, eval_transform  # noqa: E402

sys.path.insert(0, HERE)
from train import WearDataset, scan_dataset, train_epoch, fold_metrics  # noqa: E402

WEIGHTS = os.path.join(HERE, "weights")
DATA = os.path.join(ROOT, "data", "wear_images")
LOTO = os.path.join(WEIGHTS, "loto_predictions.json")


def to_binary(y):
    """三分类标签 -> 二分类标签：严重为需换刀，其余为不需换刀。"""
    return 1 if y == 2 else 0


def build_resnet18_binary():
    m = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    m.fc = nn.Linear(m.fc.in_features, 2)
    return m


def binary_class_weight(samples):
    """2 类版反比频次权重，与 train.py 的 class_weights_of 同式（分母改为 2）。"""
    cnt = Counter(y for _, y in samples)
    n = len(samples)
    return torch.tensor([n / (2 * cnt.get(i, 1)) for i in range(2)], dtype=torch.float32)


@torch.no_grad()
def evaluate_binary(model, loader, device):
    model.eval()
    preds, labels, confs = [], [], []
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=(device == "cuda")):
            prob = torch.softmax(model(x), dim=1)
        preds += prob.argmax(1).cpu().tolist()
        labels += y.tolist()
        confs += prob.max(1).values.float().cpu().tolist()
    return preds, labels, confs


def summarize(fold_accs, all_pred, all_true):
    """折均准确率为主指标，另给合并矩阵命中率；两者口径不同，不可混用。"""
    cm, (p, r, f1) = fold_metrics(all_pred, all_true, n=2)
    tp, fp, fn, tn = int(cm[1][1]), int(cm[0][1]), int(cm[1][0]), int(cm[0][0])
    prec_pos = tp / (tp + fp) if tp + fp else 0.0
    rec_pos = tp / (tp + fn) if tp + fn else 0.0
    f1_pos = 2 * prec_pos * rec_pos / (prec_pos + rec_pos) if prec_pos + rec_pos else 0.0
    pooled = float((np.array(all_pred) == np.array(all_true)).mean())
    return {
        "mean_acc": round(float(np.mean(fold_accs)), 4),
        "folds": len(fold_accs),
        "fold_accs": [round(x, 4) for x in fold_accs],
        "pooled_acc": round(pooled, 4),
        "n_test": len(all_true),
        "precision_macro": round(p, 4),
        "recall_macro": round(r, 4),
        "f1_macro": round(f1, 4),
        "positive_class": {
            "name": "需换刀(严重)",
            "precision": round(prec_pos, 4),
            "recall": round(rec_pos, 4),
            "f1": round(f1_pos, 4),
            "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        },
        "confusion_matrix": cm.tolist(),
    }


def line_a(records):
    """A 线：对已定稿 10 折逐样本预测做决策级类别合并。"""
    by_tool = defaultdict(list)
    for rec in records:
        by_tool[rec["tool"]].append(rec)
    fold_accs, all_pred, all_true = [], [], []
    for tool in sorted(by_tool):
        pred = [to_binary(x["pred"]) for x in by_tool[tool]]
        true = [to_binary(x["y"]) for x in by_tool[tool]]
        fold_accs.append(float((np.array(pred) == np.array(true)).mean()))
        all_pred += pred
        all_true += true
    return summarize(fold_accs, all_pred, all_true)


def verify_source(records):
    """如实核对两个数据源的口径差异，不静默混用。

    实测：loto_predictions.json 汇总命中 356/512 = 0.6953，与 sensitivity.json
    的 full 组一致，属论文 6.5 节「独立重跑」；cv_metrics.json 的部署配置为
    368/512 = 0.7188。两者不是同一批预测。A 线因此改用 cv_metrics.json 的
    3x3 合并混淆矩阵按类别合并推导，独立重跑组只作附加核对记录。
    """
    cm = np.zeros((3, 3), dtype=int)
    for x in records:
        cm[x["y"]][x["pred"]] += 1
    hit = int(cm.diagonal().sum())
    cv = json.load(open(os.path.join(WEIGHTS, "cv_metrics.json"), encoding="utf-8"))
    ref = np.array(cv["resnet18"]["confusion_matrix"], dtype=int)
    deploy_hit = int(ref.diagonal().sum())
    same = cm.tolist() == ref.tolist()
    print(f"[自检] 逐样本文件命中 {hit}/512={hit/512:.4f}；部署配置矩阵命中 "
          f"{deploy_hit}/512={deploy_hit/512:.4f}；同一批预测：{same}", flush=True)
    return {
        "deploy_pooled_hit": deploy_hit, "deploy_n": 512,
        "deploy_pooled_acc": round(deploy_hit / 512, 4),
        "independent_pooled_hit": hit, "independent_n": len(records),
        "independent_pooled_acc": round(hit / len(records), 4),
        "same_prediction_batch": bool(same),
        "note": "loto_predictions.json 对应论文 6.5 节独立重跑组(0.6953)，"
                "cv_metrics.json 为 6.4 节部署配置(0.7168)；A 线采用后者，"
                "独立重跑组仅作 A_independent_recheck 附加记录，不进入论文补充表",
        "independent_confusion_matrix": cm.tolist(),
    }


def line_a_from_cm():
    """A 线主结果：由 6.4 节部署配置 3x3 合并混淆矩阵按类别合并推导 2x2。

    该次训练未保存逐样本预测，故只给合并矩阵口径(pooled)，不报折均准确率。
    """
    cv = json.load(open(os.path.join(WEIGHTS, "cv_metrics.json"), encoding="utf-8"))
    cm3 = np.array(cv["resnet18"]["confusion_matrix"], dtype=int)
    tn = int(cm3[0:2, 0:2].sum())
    fp = int(cm3[0:2, 2].sum())
    fn = int(cm3[2, 0:2].sum())
    tp = int(cm3[2, 2])
    all_pred = [0] * tn + [1] * fp + [0] * fn + [1] * tp
    all_true = [0] * (tn + fp) + [1] * (fn + tp)
    s = summarize([float((np.array(all_pred) == np.array(all_true)).mean())],
                  all_pred, all_true)
    s["mean_acc"] = None
    s["fold_accs"] = None
    s["folds"] = 10
    s["acc_basis"] = "由 3x3 合并混淆矩阵按类别合并推导，无逐样本记录，不报折均准确率"
    return s


def line_b(args, device, hold_ids=None):
    """B 线：重训 2 类 ResNet18，LOTO 10 折，配置与正式训练一致。"""
    by_tool = scan_dataset(DATA)
    tool_ids = sorted(by_tool.keys())
    if hold_ids is None:
        if args.folds:
            keep = {t.strip() for t in args.folds.split(",") if t.strip()}
            hold_ids = [t for t in tool_ids if t in keep]
            if not hold_ids:
                raise SystemExit("--folds 未匹配到任何刀具")
        else:
            hold_ids = tool_ids
    tf_tr = train_transform(args.size, "none", strong=False)
    tf_ev = eval_transform(args.size, "none")
    fold_accs, all_pred, all_true, per_sample = [], [], [], []
    for held in hold_ids:
        train_raw = [s for t in tool_ids if t != held for s in by_tool[t]]
        test_raw = by_tool[held]
        train = [(p, to_binary(y)) for p, y in train_raw]
        test = [(p, to_binary(y)) for p, y in test_raw]
        tr_loader = DataLoader(WearDataset(train, tf_tr), batch_size=args.batch,
                               shuffle=True, num_workers=0)
        te_loader = DataLoader(WearDataset(test, tf_ev), batch_size=args.batch,
                               num_workers=0)
        model = build_resnet18_binary().to(device)
        opt = torch.optim.Adam(model.parameters(), lr=1e-4)
        crit = nn.CrossEntropyLoss(weight=binary_class_weight(train).to(device))
        scaler = torch.amp.GradScaler("cuda") if device == "cuda" else None
        for _ in range(args.epochs):
            train_epoch(model, tr_loader, opt, device, crit, scaler)
        preds, labels, confs = evaluate_binary(model, te_loader, device)
        fold_accs.append(float((np.array(preds) == np.array(labels)).mean()))
        all_pred += preds
        all_true += labels
        for (p, _), y, pr, cf in zip(test, labels, preds, confs):
            per_sample.append({
                "sid": os.path.splitext(os.path.basename(p))[0],
                "tool": held, "y": y, "pred": pr, "conf": round(float(cf), 4),
            })
        print(f"[B LOTO hold={held}] acc={fold_accs[-1]:.4f}", flush=True)
        del model
        if device == "cuda":
            torch.cuda.empty_cache()
    return summarize(fold_accs, all_pred, all_true), per_sample


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--size", type=int, nargs=2, default=[224, 224])
    ap.add_argument("--folds", default="", help="只跑指定折，逗号分隔，如 T01")
    ap.add_argument("--skip-retrain", action="store_true", help="只跑 A 线")
    ap.add_argument("--out", default="", help="结果输出目录，默认 weights/")
    args = ap.parse_args()

    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        torch.cuda.manual_seed_all(42)
    print(f"[环境] device={device}, torch={torch.__version__}, "
          f"epochs={args.epochs}, batch={args.batch}, size={tuple(args.size)}", flush=True)

    outdir = args.out or WEIGHTS
    os.makedirs(outdir, exist_ok=True)
    records = json.load(open(LOTO, encoding="utf-8"))

    result = {
        "task": "二分类换刀判据补充实验（补充指标，不替换三分类主指标）",
        "label_mapping": {
            "0": "不需换刀 = 轻微(sharp,y=0) + 中等(used,y=1)",
            "1": "需换刀 = 严重(dulled,y=2)",
            "basis": "任务书：CNN 判定磨损等级为『严重』时自动提醒更换刀具；"
                     "在既有形貌三分类标签上做决策级合并，非按 ISO 3685 VB 阈值重新标注",
        },
        "protocol": "按刀具编号留一刀 10 折；与正式训练同配置；"
                    "mean_acc 为折均准确率，pooled_acc 为合并混淆矩阵命中率，两者不可混用",
        "source_check": verify_source(records),
        "A_decision_coarsening": {
            "desc": "由 6.4 节部署配置(0.7168)的 3x3 合并混淆矩阵按类别合并推导，"
                    "对应真实部署链路，零训练成本；只有合并矩阵口径，不报折均",
            **line_a_from_cm(),
        },
        "A_independent_recheck": {
            "desc": "附加记录：基于 loto_predictions.json（论文 6.5 节独立重跑组，"
                    "0.6953）的逐样本粗化，仅用于核对量级，不进入论文补充表",
            **line_a(records),
        },
        "environment": {
            "torch": torch.__version__, "device": device,
            "epochs": args.epochs, "batch": args.batch,
            "size": list(args.size), "class_weight": True, "tta": False,
            "seed": 42,
            "note": "交接说明记录为 CPU / PyTorch 2.9.1；本次实测环境已有 CUDA，"
                    "重训结果与该记录不同，仅作为补充对照，不改写任何既有实验数值",
        },
        "notes": [
            "本结果为补充指标，不替换 6.4 节主指标 0.7168（10 折折均）与 0.7188（合并矩阵命中率）。",
            "二分类把『轻微/中等』合并为同一类，消除了两类之间的混淆，因此准确率高于三分类属口径变化，非模型能力提升。",
            "正类为『需换刀』，其召回率对应换刀提醒的漏报风险，工程意义优先于总体准确率。",
            "loto_predictions.json 属论文 6.5 节独立重跑组(0.6953)，与 6.4 节部署配置(0.7168)"
            "不是同一批预测；A 线由部署配置的合并混淆矩阵推导，独立重跑组仅作附加核对，"
            "两者不混用、不相减。",
        ],
    }

    if not args.skip_retrain:
        b, per_sample = line_b(args, device)
        result["B_retrained_binary"] = {
            "desc": "以 2 类输出重训 ResNet18，LOTO 10 折，配置与正式训练一致",
            **b,
        }
        with open(os.path.join(outdir, "binary_predictions.json"), "w", encoding="utf-8") as f:
            json.dump(per_sample, f, ensure_ascii=False, indent=2)
        print(f"[B] 逐样本预测已写出：{len(per_sample)} 条", flush=True)
    else:
        # 只重算 A 线时保留已跑完的 B 线，避免重复 10 折训练
        existing = os.path.join(outdir, "binary_metrics.json")
        if os.path.exists(existing):
            prev = json.load(open(existing, encoding="utf-8"))
            if "B_retrained_binary" in prev:
                result["B_retrained_binary"] = prev["B_retrained_binary"]
                print("[合并] 保留已有 B 线结果", flush=True)

    with open(os.path.join(outdir, "binary_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(json.dumps({k: v for k, v in result.items()
                      if k.startswith(("A_", "B_", "source_check"))},
                     ensure_ascii=False, indent=2), flush=True)
    print("[完成] 结果：", os.path.join(outdir, "binary_metrics.json"), flush=True)


if __name__ == "__main__":
    main()
