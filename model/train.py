# -*- coding: utf-8 -*-
"""刀具磨损图像三分类训练脚本（轻微/中等/严重）。

数据集约定（Nonastreda 组织方式）：
  data/wear_images/<刀具编号>/<轻微|中等|严重>/*.jpg
评估采用留一刀交叉验证（Leave-One-Tool-Out），以刀具编号为划分单位——
同一把刀的样本高度相关，若按样本随机划分，近重复样本会同时出现在
训练集和测试集两侧，评估结果会明显虚高。

模型：ResNet18（ImageNet 迁移学习）为主，另带自建轻量 CNN 与 SVM+HOG 作对照。

除了跑正式训练，这个脚本也用来做消融：--roi / --size / --aug / --cw / --tta
几个开关可以单独打开，结果按 --tag 追加进 weights/ablation.json，
不覆盖正式训练产出的 cv_metrics.json。

用法：
  python model/train.py --data data/wear_images --epochs 16
  python model/train.py --data data/wear_images --epochs 16 --roi band --size 224 672 --cw --tta --tag roi_wide
"""
import argparse, json, os, random, sys
from collections import Counter, defaultdict

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torchvision import models
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "backend"))
from app.services.preprocess import train_transform, eval_transform, RoiCrop  # noqa: E402

CLASSES = ["轻微", "中等", "严重"]
OUT_DIR = os.path.join(HERE, "weights")


class WearDataset(Dataset):
    def __init__(self, samples, tf):
        self.samples, self.tf = samples, tf

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        path, label = self.samples[i]
        with Image.open(path) as im:
            return self.tf(im.convert("RGB")), label


def scan_dataset(root):
    """返回 {tool_id: [(path, label), ...]}，顺带把读不出来、尺寸过小的图筛掉。"""
    by_tool = defaultdict(list)
    skipped = 0
    for tool_id in sorted(os.listdir(root)):
        tdir = os.path.join(root, tool_id)
        if not os.path.isdir(tdir):
            continue
        for label, cname in enumerate(CLASSES):
            cdir = os.path.join(tdir, cname)
            if not os.path.isdir(cdir):
                continue
            for f in os.listdir(cdir):
                if not f.lower().endswith((".jpg", ".jpeg", ".png", ".bmp")):
                    continue
                p = os.path.join(cdir, f)
                try:
                    with Image.open(p) as im:
                        ok = im.width >= 32 and im.height >= 32
                except Exception:
                    ok = False
                if ok:
                    by_tool[tool_id].append((p, label))
                else:
                    skipped += 1
    if skipped:
        print(f"数据清洗：跳过 {skipped} 张无法读取或尺寸过小的图片")
    return by_tool


class TinyCNN(nn.Module):
    def __init__(self, n=3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 16, 3, 2, 1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, 2, 1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, 2, 1), nn.ReLU(), nn.AdaptiveAvgPool2d(1),
            nn.Flatten(), nn.Linear(64, n))
    def forward(self, x):
        return self.net(x)


def build_resnet18(pretrained=True):
    w = models.ResNet18_Weights.DEFAULT if pretrained else None
    m = models.resnet18(weights=w)
    m.fc = nn.Linear(m.fc.in_features, len(CLASSES))
    return m


def class_weights_of(samples):
    """按训练集类别频次取反比权重，缓解“中等”这类边界类被压过的问题。"""
    cnt = Counter(y for _, y in samples)
    n = len(samples)
    w = [n / (len(CLASSES) * cnt.get(i, 1)) for i in range(len(CLASSES))]
    return torch.tensor(w, dtype=torch.float32)


def train_epoch(model, loader, opt, device, crit, scaler=None):
    model.train()
    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        opt.zero_grad()
        if scaler is not None:  # 混合精度：4GB 移动卡上能把前向反向压快一倍左右
            with torch.amp.autocast("cuda"):
                loss = crit(model(x), y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
        else:
            crit(model(x), y).backward()
            opt.step()


@torch.no_grad()
def evaluate(model, loader, device, tta=False):
    """tta 打开时对原图与水平翻转各算一次，softmax 取平均。"""
    model.eval()
    preds, labels = [], []
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=(device == "cuda")):
            prob = torch.softmax(model(x), dim=1)
            if tta:
                prob = (prob + torch.softmax(model(torch.flip(x, dims=[3])), dim=1)) / 2
        preds += prob.argmax(1).cpu().tolist()
        labels += y.tolist()
    acc = float((np.array(preds) == np.array(labels)).mean()) if labels else 0.0
    return acc, preds, labels


def svm_hog_baseline(train_samples, test_samples, roi="none"):
    from skimage.feature import hog
    from sklearn.svm import SVC
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    def feat(samples):
        out, ys = [], []
        for path, y in samples:
            with Image.open(path) as im:
                g = RoiCrop(roi)(im.convert("L")).resize((128, 128))
            out.append(hog(np.asarray(g), orientations=9, pixels_per_cell=(16, 16),
                           cells_per_block=(2, 2)))
            ys.append(y)
        return np.array(out), np.array(ys)

    Xtr, ytr = feat(train_samples)
    Xte, yte = feat(test_samples)
    clf = make_pipeline(StandardScaler(), SVC(kernel="rbf"))
    clf.fit(Xtr, ytr)
    return clf.predict(Xte).tolist()  # 返回预测值，指标在外面统一算


def fold_metrics(preds, labels, n=len(CLASSES)):
    """混淆矩阵 + macro 精确率/召回率/F1，只用 numpy 就能算，不强制依赖 sklearn。"""
    cm = np.zeros((n, n), dtype=int)
    for p, t in zip(preds, labels):
        cm[t][p] += 1
    per_cls = []
    for i in range(n):
        tp = cm[i][i]
        fp = cm[:, i].sum() - tp
        fn = cm[i, :].sum() - tp
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        per_cls.append((prec, rec, f1))
    macro = tuple(float(np.mean(v)) for v in zip(*per_cls))
    return cm, macro


def loto_cv(by_tool, args, device):
    tool_ids = sorted(by_tool.keys())
    # --folds 只限定评估哪几折，训练集照样用其余全部刀具
    if args.folds:
        keep = {t.strip() for t in args.folds.split(",") if t.strip()}
        hold_ids = [t for t in tool_ids if t in keep]
        if not hold_ids:
            raise SystemExit(f"--folds 里没有匹配的刀具：{args.folds}")
    else:
        hold_ids = tool_ids
    results = {"resnet18": [], "tinycnn": [], "svm_hog": []}
    collected = {k: ([], []) for k in results}  # 跨折汇总的预测/真值，给混淆矩阵用
    # 用了缓存目录就说明 ROI 与缩放已经在别处做过，这里只补增强和目标尺寸
    tf_roi = "none" if args.cache else args.roi
    tr_tf = train_transform(args.size, tf_roi, strong=(args.aug == "strong"))
    ev_tf = eval_transform(args.size, tf_roi)
    save_cfg = args.tag in (None, "", "best")

    for held in hold_ids:
        test = by_tool[held]
        train = [s for t in tool_ids if t != held for s in by_tool[t]]
        if not test or not train:
            continue
        tr_loader = DataLoader(WearDataset(train, tr_tf), batch_size=args.batch, shuffle=True,
                               num_workers=args.workers, persistent_workers=args.workers > 0)
        te_loader = DataLoader(WearDataset(test, ev_tf), batch_size=args.batch,
                               num_workers=args.workers, persistent_workers=args.workers > 0)

        cw = class_weights_of(train).to(device) if args.cw else None
        for name, model in [("resnet18", build_resnet18(True)), ("tinycnn", TinyCNN())]:
            model = model.to(device)
            opt = torch.optim.Adam(model.parameters(), lr=1e-4 if name == "resnet18" else 1e-3)
            crit = nn.CrossEntropyLoss(weight=cw if name == "resnet18" else None)
            scaler = torch.amp.GradScaler("cuda") if device == "cuda" else None
            for _ in range(args.epochs):
                train_epoch(model, tr_loader, opt, device, crit, scaler)
            acc, preds, labels = evaluate(model, te_loader, device, tta=args.tta and name == "resnet18")
            results[name].append(acc)
            collected[name][0].extend(preds)
            collected[name][1].extend(labels)
            print(f"[LOTO hold={held}] {name} acc={acc:.4f}", flush=True)
            if name == "resnet18" and save_cfg and held == hold_ids[-1]:
                # 最后一折的权重：训练集里没有这把刀，正好当部署模型用
                os.makedirs(OUT_DIR, exist_ok=True)
                torch.save(model.cpu().state_dict(), os.path.join(OUT_DIR, "resnet18_wear.pt"))
                with open(os.path.join(OUT_DIR, "model_config.json"), "w", encoding="utf-8") as f:
                    json.dump({"arch": "resnet18", "size": list(args.size), "roi": args.roi,
                               "tta": bool(args.tta)}, f, ensure_ascii=False, indent=2)

        if not args.no_svm:
            try:
                preds = svm_hog_baseline(train, test, roi=args.roi)
                truth = [y for _, y in test]
                acc = float((np.array(preds) == np.array(truth)).mean())
                results["svm_hog"].append(acc)
                collected["svm_hog"][0].extend(preds)
                collected["svm_hog"][1].extend(truth)
                print(f"[LOTO hold={held}] svm_hog acc={acc:.4f}", flush=True)
            except ImportError:
                print("scikit-image 未安装，跳过 SVM+HOG 对照（pip install scikit-image）")
                args.no_svm = True

    summary = {}
    for k, v in results.items():
        if not v:
            continue
        item = {"mean_acc": round(float(np.mean(v)), 4), "folds": len(v),
                "fold_accs": [round(x, 4) for x in v]}
        preds, labels = collected[k]
        if preds:
            cm, (p, r, f1) = fold_metrics(preds, labels)
            item["precision_macro"] = round(p, 4)
            item["recall_macro"] = round(r, 4)
            item["f1_macro"] = round(f1, 4)
            item["confusion_matrix"] = cm.tolist()
        summary[k] = item

    cfg = {"roi": args.roi, "size": list(args.size), "aug": args.aug,
           "class_weight": bool(args.cw), "tta": bool(args.tta), "epochs": args.epochs}
    summary["_config"] = cfg
    print(json.dumps(summary, ensure_ascii=False, indent=2))

    os.makedirs(OUT_DIR, exist_ok=True)
    if args.tag:
        # 消融记录累加保存，方便横向对比；正式训练不加 --tag，直接覆盖 cv_metrics.json
        path = os.path.join(OUT_DIR, "ablation.json")
        hist = {}
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                hist = json.load(f)
        hist[args.tag] = summary
        with open(path, "w", encoding="utf-8") as f:
            json.dump(hist, f, ensure_ascii=False, indent=2)
    else:
        with open(os.path.join(OUT_DIR, "cv_metrics.json"), "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--roi", default="none", choices=["none", "band"])
    ap.add_argument("--size", type=int, nargs=2, default=[224, 224],
                    metavar=("H", "W"), help="输入尺寸，宽幅输入可用 224 672")
    ap.add_argument("--aug", default="base", choices=["base", "strong"])
    ap.add_argument("--cw", action="store_true", help="类别加权损失")
    ap.add_argument("--tta", action="store_true", help="推理时水平翻转平均")
    ap.add_argument("--workers", type=int, default=-1, help="数据加载进程数，-1 表示自动")
    ap.add_argument("--no-svm", action="store_true")
    ap.add_argument("--tag", default="", help="消融实验名，给了就写 ablation.json")
    ap.add_argument("--cache", default="", help="预处理缓存目录（scripts/make_cache.py 产出）")
    ap.add_argument("--folds", default="", help="只跑指定折，逗号分隔，如 T01,T05")
    args = ap.parse_args()

    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.workers < 0:
        args.workers = 6 if device == "cuda" else 0
    # 每轮只有十几个 step，cudnn.benchmark 的自动调优反而拖慢整体，保持关闭
    by_tool = scan_dataset(args.cache or args.data)
    if len(by_tool) < 2:
        raise SystemExit(f"有效刀具目录不足（{len(by_tool)} 个），留一刀交叉验证至少需要 2 把刀。")
    print(f"设备: {device}，刀具数: {len(by_tool)}，样本总数: {sum(len(v) for v in by_tool.values())}，"
          f"输入: {tuple(args.size)}，roi={args.roi}，aug={args.aug}，cw={args.cw}，tta={args.tta}")
    loto_cv(by_tool, args, device)


if __name__ == "__main__":
    main()
