# -*- coding: utf-8 -*-
"""Phase 1-B: ConvNeXt-Tiny 与 DINOv2-Small 在 Nonastreda 严格 10 折 LOTO 下的基准评测。

协议约束：
- 严格复用 model/train.py 的 scan_dataset / class_weights_of / fold_metrics 与
  model/train_boost.py 的 load_meta / sid_of，保证同数据集、同 10 折按刀留一划分、
  同宏平均指标口径。
- 零数据泄漏：--drop-unsynced 仅过滤训练集；vb_stats (mean, std) 与 StandardScaler
  仅在当前训练折上拟合；测试折始终保留该刀具完整样本。
- 结果仅写入新文件：
  model/weights/cv_metrics_phase1b.json
  model/weights/phase1b_predictions.json
  model/weights/phase1b_progress.json
  绝不触碰 cv_metrics.json / cv_metrics_boost.json / cv_metrics_multimodal.json
  或已部署权重。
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
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "backend"))
sys.path.insert(0, HERE)

from app.services.preprocess import IMAGENET_MEAN, IMAGENET_STD, crop_edge_band  # noqa: E402
from train import CLASSES, class_weights_of, fold_metrics, scan_dataset  # noqa: E402
from train_boost import load_meta, sid_of  # noqa: E402

WORK_DIR = os.path.join(ROOT, "data", "nonastreda_raw", "work")
OUT_DIR = os.path.join(HERE, "weights")
METRICS_FILE = os.path.join(OUT_DIR, "cv_metrics_phase1b.json")
PREDS_FILE = os.path.join(OUT_DIR, "phase1b_predictions.json")
PROG_FILE = os.path.join(OUT_DIR, "phase1b_progress.json")
LIVE_FILE = os.path.join(OUT_DIR, "phase1b_live.json")


def set_seed(seed: int, device: str):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device == "cuda":
        torch.cuda.manual_seed_all(seed)


def find_work_image(sid: str):
    for ext in (".png", ".jpg", ".jpeg"):
        p = os.path.join(WORK_DIR, sid + ext)
        if os.path.exists(p):
            return p
    return None


def extract_tool_tiles(img: Image.Image, roi_mode: str):
    """保持长宽比的刀具刃口多切片：保留 3100x1000 横向细粒度磨损纹理。"""
    if roi_mode == "full":
        return [img]
    if roi_mode == "tiles3":
        w, h = img.size
        if w <= h:
            return [img]
        xs = [0, max(0, (w - h) // 2), max(0, w - h)]
        return [img.crop((x, 0, x + h, h)) for x in xs] + [img]
    if roi_mode == "band_tiles3":
        band = crop_edge_band(img)
        bw, bh = band.size
        if bw <= bh or bh < 32:
            return [band]
        xs = [int(round(x)) for x in np.linspace(0, bw - bh, 5)]
        return [band.crop((x, 0, x + bh, bh)) for x in xs] + [band]
    raise ValueError(f"Unsupported tile roi_mode: {roi_mode}")


def extract_work_tiles(img: Image.Image):
    """工件表面图（512x512）取整图 + 四象限共 5 个视窗。"""
    w, h = img.size
    mx, my = w // 2, h // 2
    quads = [
        img.crop((0, 0, mx, my)),
        img.crop((mx, 0, w, my)),
        img.crop((0, my, mx, h)),
        img.crop((mx, my, w, h)),
    ]
    return [img] + quads


def compute_selective(probs: np.ndarray, labels: np.ndarray, taus=(0.95, 0.90)):
    max_p = probs.max(axis=1)
    preds = probs.argmax(axis=1)
    n = len(labels)
    out = {}
    for tau in taus:
        mask = max_p >= tau
        auto_n = int(mask.sum())
        cov = round(auto_n / n, 4) if n else 0.0
        acc = round(float((preds[mask] == labels[mask]).mean()), 4) if auto_n > 0 else None
        out[f"tau_{tau:.2f}"] = {"auto_n": auto_n, "total_n": n, "coverage": cov, "auto_acc": acc}
    return out


def prepare_fold_split(held, by_tool, meta, drop_unsynced: bool):
    tool_ids = sorted(by_tool.keys())
    test = list(by_tool[held])
    train = [s for t in tool_ids if t != held for s in by_tool[t]]
    if drop_unsynced:
        train = [s for s in train if meta.get(sid_of(s[0]), {}).get("sync", True)]
    vb_raw = {}
    for p, _ in train + test:
        v = meta.get(sid_of(p), {}).get("vb")
        if v is not None:
            vb_raw[p] = v
    tr_vals = [vb_raw[p] for p, _ in train if p in vb_raw]
    vb_stats = (float(np.mean(tr_vals)), float(np.std(tr_vals)) + 1e-8) if tr_vals else (0.0, 1.0)
    return train, test, vb_raw, vb_stats


def build_summary_entry(all_labels, all_preds, all_probs, fold_detail, config):
    arr_p = np.asarray(all_probs, dtype=np.float64)
    arr_y = np.asarray(all_labels, dtype=np.int64)
    arr_pred = np.asarray(all_preds, dtype=np.int64)
    cm, (p, r, f1) = fold_metrics(all_preds, all_labels)
    return {
        "mean_acc": round(float(np.mean([d["acc"] for d in fold_detail])), 4),
        "merged_acc": round(float((arr_pred == arr_y).mean()), 4),
        "precision_macro": round(p, 4),
        "recall_macro": round(r, 4),
        "f1_macro": round(f1, 4),
        "confusion_matrix": cm.tolist(),
        "selective": compute_selective(arr_p, arr_y),
        "fold_detail": fold_detail,
        "config": config,
        "refs": {"resnet18_base": 0.7168, "e3_single": 0.7562, "mm_work_r18": 0.8629},
    }


def save_outputs(run_key, entry, sample_rows, prog_map):
    os.makedirs(OUT_DIR, exist_ok=True)
    hist = json.load(open(METRICS_FILE, encoding="utf-8")) if os.path.exists(METRICS_FILE) else {}
    hist[run_key] = entry
    with open(METRICS_FILE, "w", encoding="utf-8") as f:
        json.dump(hist, f, ensure_ascii=False, indent=2)

    preds_hist = json.load(open(PREDS_FILE, encoding="utf-8")) if os.path.exists(PREDS_FILE) else {}
    preds_hist[run_key] = sample_rows
    with open(PREDS_FILE, "w", encoding="utf-8") as f:
        json.dump(preds_hist, f, ensure_ascii=False, indent=1)

    if prog_map is not None:
        prog_all = json.load(open(PROG_FILE, encoding="utf-8")) if os.path.exists(PROG_FILE) else {}
        prog_all[run_key] = prog_map
        with open(PROG_FILE, "w", encoding="utf-8") as f:
            json.dump(prog_all, f, ensure_ascii=False, indent=2)


def save_live(run_key, fold_detail, config, status="running"):
    """每折实时落盘到独立文件，避免中途停止丢失进度（不污染正式结果文件）。"""
    os.makedirs(OUT_DIR, exist_ok=True)
    live = json.load(open(LIVE_FILE, encoding="utf-8")) if os.path.exists(LIVE_FILE) else {}
    live[run_key] = {
        "status": status,
        "config": config,
        "folds_done": len(fold_detail),
        "fold_detail": fold_detail,
        "running_mean": round(float(np.mean([d["acc"] for d in fold_detail])), 4) if fold_detail else None,
        "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    with open(LIVE_FILE, "w", encoding="utf-8") as f:
        json.dump(live, f, ensure_ascii=False, indent=2)


# ---------------------------------------------------------------------------
# Mode 1: DINOv2-Small frozen feature probe
# ---------------------------------------------------------------------------
def load_dinov2_vits14(device: str):
    model = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14")
    model.eval().to(device)
    return model


@torch.no_grad()
def encode_dinov2_tiles(backbone, pil_tiles, tf, device: str) -> np.ndarray:
    batch = torch.stack([tf(im.convert("RGB")) for im in pil_tiles]).to(device)
    with torch.amp.autocast("cuda", enabled=(device == "cuda")):
        feats_dict = backbone.forward_features(batch)
        cls_tok = feats_dict["x_norm_clstoken"]
        patch_mean = feats_dict["x_norm_patchtokens"].mean(dim=1)
        vec = torch.cat([cls_tok, patch_mean], dim=1)  # (T, 768)
    vec = F.normalize(vec.float(), p=2, dim=1).mean(dim=0)
    vec = F.normalize(vec, p=2, dim=0)
    return vec.cpu().numpy()


def extract_dinov2_cache(by_tool, roi_mode: str, view: str, device: str):
    t0 = time.time()
    backbone = load_dinov2_vits14(device)
    tf = transforms.Compose([
        transforms.Resize((224, 224), interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    feat_cache = {}
    work_missing = 0
    for samples in by_tool.values():
        for p, _ in samples:
            with Image.open(p) as im:
                im_rgb = im.convert("RGB")
                f_tool = encode_dinov2_tiles(backbone, extract_tool_tiles(im_rgb, roi_mode), tf, device)
            if view == "work":
                wp = find_work_image(sid_of(p))
                if wp is not None:
                    with Image.open(wp) as wim:
                        f_work = encode_dinov2_tiles(backbone, extract_work_tiles(wim.convert("RGB")), tf, device)
                else:
                    work_missing += 1
                    f_work = np.zeros_like(f_tool)
                feat_cache[p] = np.concatenate([f_tool, f_work], axis=0)
            else:
                feat_cache[p] = f_tool
    dim = len(next(iter(feat_cache.values())))
    print(f"DINOv2-Small 特征缓存完成：{len(feat_cache)} 张, dim={dim}, "
          f"work缺失={work_missing}, 耗时={time.time() - t0:.1f}s", flush=True)
    del backbone
    if device == "cuda":
        torch.cuda.empty_cache()
    return feat_cache


class ProbeMLP(nn.Module):
    def __init__(self, in_dim: int, hidden: int = 256, vb_aux: bool = True):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(0.35),
        )
        self.cls = nn.Linear(hidden, len(CLASSES))
        self.vb = nn.Linear(hidden, 1) if vb_aux else None

    def forward(self, x):
        h = self.net(x)
        return self.cls(h), (self.vb(h).squeeze(1) if self.vb is not None else None)


def run_probe_fold(held, by_tool, meta, feat_cache, args, device: str):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    train, test, vb_raw, vb_stats = prepare_fold_split(held, by_tool, meta, args.drop_unsynced)
    X_tr = np.stack([feat_cache[p] for p, _ in train])
    y_tr = np.asarray([y for _, y in train], dtype=np.int64)
    X_te = np.stack([feat_cache[p] for p, _ in test])
    y_te = [y for _, y in test]

    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr).astype(np.float32)
    X_te_s = scaler.transform(X_te).astype(np.float32)

    if args.head == "logreg":
        clf = LogisticRegression(C=args.C, max_iter=2000, class_weight="balanced", random_state=42)
        clf.fit(X_tr_s, y_tr)
        probs = clf.predict_proba(X_te_s)
        return y_te, probs.argmax(1).tolist(), probs.tolist()

    # MLP 多种子集成
    v_tr = np.asarray(
        [(vb_raw[p] - vb_stats[0]) / vb_stats[1] if p in vb_raw else 0.0 for p, _ in train],
        dtype=np.float32,
    )
    m_tr = np.asarray([1.0 if p in vb_raw else 0.0 for p, _ in train], dtype=np.float32)
    cw = class_weights_of(train).to(device)
    crit = nn.CrossEntropyLoss(weight=cw, label_smoothing=0.05)
    crit_vb = nn.SmoothL1Loss()

    ds_tr = torch.utils.data.TensorDataset(
        torch.from_numpy(X_tr_s),
        torch.from_numpy(y_tr),
        torch.from_numpy(v_tr),
        torch.from_numpy(m_tr),
    )
    x_te_t = torch.from_numpy(X_te_s).to(device)

    seed_probs = []
    epochs = args.epochs
    for seed_idx in range(args.seeds):
        set_seed(42 + seed_idx, device)
        tr_loader = DataLoader(ds_tr, batch_size=32, shuffle=True, drop_last=False)
        model = ProbeMLP(X_tr_s.shape[1], hidden=256, vb_aux=(args.vb_aux > 0)).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1))
        for _ in range(epochs):
            model.train()
            for xb, yb, vb, mb in tr_loader:
                xb, yb = xb.to(device), yb.to(device)
                vb, mb = vb.to(device), mb.to(device)
                opt.zero_grad()
                lc, lv = model(xb)
                loss = crit(lc, yb)
                if lv is not None and float(mb.sum()) > 0:
                    loss = loss + args.vb_aux * crit_vb(lv[mb.bool()], vb[mb.bool()])
                loss.backward()
                opt.step()
            sched.step()
        model.eval()
        with torch.no_grad():
            lc, _ = model(x_te_t)
            seed_probs.append(torch.softmax(lc, dim=1).cpu().numpy())
        del model

    ens = np.mean(seed_probs, axis=0)
    return y_te, ens.argmax(1).tolist(), ens.tolist()


# ---------------------------------------------------------------------------
# Mode 2 & 3: ConvNeXt-Tiny & DINOv2-Small partial fine-tuning
# ---------------------------------------------------------------------------
def ft_target_size(mode: str, roi_mode: str):
    if mode == "convnext_ft":
        if roi_mode == "full":
            return (224, 224)
        if roi_mode in ("wide", "band_wide"):
            return (224, 448)
    elif mode == "dinov2_ft":
        if roi_mode in ("full", "band"):
            return (224, 224)
    raise ValueError(f"Unsupported roi_mode={roi_mode} for mode={mode}")


def build_ft_transforms(mode: str, roi_mode: str):
    size = ft_target_size(mode, roi_mode)
    use_band = roi_mode.startswith("band")
    interp = (
        transforms.InterpolationMode.BICUBIC
        if mode == "dinov2_ft"
        else transforms.InterpolationMode.BILINEAR
    )

    class BandOp:
        def __call__(self, im):
            return crop_edge_band(im) if use_band else im

    tr_tool = transforms.Compose([
        BandOp(),
        transforms.Resize(size, interpolation=interp),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ColorJitter(brightness=0.3, contrast=0.2),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    ev_tool = transforms.Compose([
        BandOp(),
        transforms.Resize(size, interpolation=interp),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    tr_work = transforms.Compose([
        transforms.Resize((224, 224), interpolation=interp),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ColorJitter(brightness=0.3, contrast=0.2),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    ev_work = transforms.Compose([
        transforms.Resize((224, 224), interpolation=interp),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    return tr_tool, ev_tool, tr_work, ev_work


class FineTuneDS(Dataset):
    def __init__(self, samples, tf_tool, tf_work, vb_raw, vb_stats, view: str):
        self.samples = samples
        self.tf_tool = tf_tool
        self.tf_work = tf_work
        self.vb_raw = vb_raw
        self.vb_stats = vb_stats
        self.view = view

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        p, y = self.samples[i]
        with Image.open(p) as im:
            x1 = self.tf_tool(im.convert("RGB"))
        if self.view == "work":
            wp = find_work_image(sid_of(p))
            if wp is not None:
                with Image.open(wp) as wim:
                    x2 = self.tf_work(wim.convert("RGB"))
            else:
                x2 = torch.zeros((3, 224, 224), dtype=x1.dtype)
        else:
            x2 = torch.empty(0)
        vb = self.vb_raw.get(p)
        if vb is None or self.vb_stats[1] == 0:
            vb_z, mask = 0.0, 0.0
        else:
            vb_z, mask = (vb - self.vb_stats[0]) / self.vb_stats[1], 1.0
        return x1, x2, y, torch.tensor(vb_z, dtype=torch.float32), torch.tensor(mask, dtype=torch.float32)


class ConvNeXtHeadNet(nn.Module):
    def __init__(self, view: str, vb_aux: bool):
        super().__init__()
        self.view = view
        m1 = models.convnext_tiny(weights=models.ConvNeXt_Tiny_Weights.DEFAULT)
        self.b1 = nn.Sequential(m1.features, m1.avgpool, m1.classifier[0], m1.classifier[1])
        dim = 768
        if view == "work":
            m2 = models.convnext_tiny(weights=models.ConvNeXt_Tiny_Weights.DEFAULT)
            self.b2 = nn.Sequential(m2.features, m2.avgpool, m2.classifier[0], m2.classifier[1])
            dim = 1536
        else:
            self.b2 = None
        self.drop = nn.Dropout(0.2)
        self.cls = nn.Linear(dim, len(CLASSES))
        self.vb = nn.Linear(dim, 1) if vb_aux else None

    def backbone_params(self):
        ps = list(self.b1.parameters())
        if self.b2 is not None:
            ps += list(self.b2.parameters())
        return ps

    def head_params(self):
        ps = list(self.cls.parameters())
        if self.vb is not None:
            ps += list(self.vb.parameters())
        return ps

    def forward(self, x1, x2):
        f = self.b1(x1)
        if self.b2 is not None:
            f = torch.cat([f, self.b2(x2)], dim=1)
        f = self.drop(f)
        return self.cls(f), (self.vb(f).squeeze(1) if self.vb is not None else None)


class DinoV2FineTuneNet(nn.Module):
    def __init__(self, view: str, vb_aux: bool):
        super().__init__()
        self.view = view
        self.b1 = self._make_backbone()
        dim = 768
        if view == "work":
            self.b2 = self._make_backbone()
            dim = 1536
        else:
            self.b2 = None
        self.norm = nn.LayerNorm(dim)
        self.drop = nn.Dropout(0.25)
        self.cls = nn.Linear(dim, len(CLASSES))
        self.vb = nn.Linear(dim, 1) if vb_aux else None

    @staticmethod
    def _make_backbone():
        m = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14")
        for p in m.parameters():
            p.requires_grad = False
        for blk in m.blocks[10:]:
            for p in blk.parameters():
                p.requires_grad = True
        for p in m.norm.parameters():
            p.requires_grad = True
        return m

    @staticmethod
    def _encode(m, x):
        d = m.forward_features(x)
        return torch.cat([d["x_norm_clstoken"], d["x_norm_patchtokens"].mean(dim=1)], dim=1)

    def backbone_params(self):
        ps = [p for p in self.b1.parameters() if p.requires_grad]
        if self.b2 is not None:
            ps += [p for p in self.b2.parameters() if p.requires_grad]
        return ps

    def head_params(self):
        ps = list(self.norm.parameters()) + list(self.cls.parameters())
        if self.vb is not None:
            ps += list(self.vb.parameters())
        return ps

    def forward(self, x1, x2):
        f = self._encode(self.b1, x1)
        if self.b2 is not None:
            f = torch.cat([f, self._encode(self.b2, x2)], dim=1)
        f = self.drop(self.norm(f))
        return self.cls(f), (self.vb(f).squeeze(1) if self.vb is not None else None)


def build_ft_model(mode: str, view: str, vb_aux: bool):
    if mode == "convnext_ft":
        return ConvNeXtHeadNet(view=view, vb_aux=vb_aux)
    if mode == "dinov2_ft":
        return DinoV2FineTuneNet(view=view, vb_aux=vb_aux)
    raise ValueError(f"Unknown ft mode: {mode}")


def run_ft_fold(held, by_tool, meta, args, device: str):
    train, test, vb_raw, vb_stats = prepare_fold_split(held, by_tool, meta, args.drop_unsynced)
    tr_tool, ev_tool, tr_work, ev_work = build_ft_transforms(args.mode, args.roi)
    tr_ds = FineTuneDS(train, tr_tool, tr_work, vb_raw, vb_stats, args.view)
    te_ds = FineTuneDS(test, ev_tool, ev_work, vb_raw, vb_stats, args.view)

    cw = class_weights_of(train).to(device)
    crit = nn.CrossEntropyLoss(weight=cw, label_smoothing=0.05)
    crit_vb = nn.SmoothL1Loss()

    epochs = args.epochs
    lr_bb = 5e-5 if args.mode == "convnext_ft" else 2e-5
    lr_head = 5e-4
    warmup = min(2, max(epochs - 1, 0))
    grad_accum = max(1, args.grad_accum)

    seed_probs, labels_ref = [], None
    peak_mem_mb = 0.0
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()

    for seed_idx in range(args.seeds):
        set_seed(42 + seed_idx, device)
        tr_loader = DataLoader(
            tr_ds, batch_size=args.batch, shuffle=True, num_workers=0,
            pin_memory=(device == "cuda"), drop_last=len(train) > args.batch,
        )
        te_loader = DataLoader(
            te_ds, batch_size=args.batch, shuffle=False, num_workers=0,
            pin_memory=(device == "cuda"),
        )
        model = build_ft_model(args.mode, args.view, args.vb_aux > 0).to(device)
        opt = torch.optim.AdamW(
            [
                {"params": model.backbone_params(), "lr": lr_bb},
                {"params": model.head_params(), "lr": lr_head},
            ],
            weight_decay=1e-2,
        )

        def lr_lambda(ep):
            if warmup > 0 and ep < warmup:
                return float(ep + 1) / float(warmup + 1)
            prog = (ep - warmup) / float(max(1, epochs - warmup))
            return 0.05 + 0.95 * 0.5 * (1.0 + np.cos(np.pi * prog))

        sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
        scaler = torch.amp.GradScaler("cuda") if device == "cuda" else None

        for ep in range(epochs):
            model.train()
            opt.zero_grad()
            n_batches = len(tr_loader)
            for bi, (x1, x2, y, v, vm) in enumerate(tr_loader):
                x1 = x1.to(device, non_blocking=True)
                x2 = x2.to(device, non_blocking=True) if args.view == "work" else None
                y = y.to(device, non_blocking=True)
                v = v.to(device, non_blocking=True)
                vm = vm.to(device, non_blocking=True)

                with torch.amp.autocast("cuda", enabled=(device == "cuda")):
                    lc, lv = model(x1, x2)
                    loss = crit(lc, y)
                    if lv is not None and float(vm.sum()) > 0:
                        loss = loss + args.vb_aux * crit_vb(lv[vm.bool()], v[mb_mask := vm.bool()])
                    loss = loss / grad_accum

                if scaler is not None:
                    scaler.scale(loss).backward()
                    if (bi + 1) % grad_accum == 0 or (bi + 1) == n_batches:
                        scaler.step(opt)
                        scaler.update()
                        opt.zero_grad()
                else:
                    loss.backward()
                    if (bi + 1) % grad_accum == 0 or (bi + 1) == n_batches:
                        opt.step()
                        opt.zero_grad()
            sched.step()

        model.eval()
        probs, ys = [], []
        with torch.no_grad():
            for x1, x2, y, _, _ in te_loader:
                x1 = x1.to(device, non_blocking=True)
                x2 = x2.to(device, non_blocking=True) if args.view == "work" else None
                with torch.amp.autocast("cuda", enabled=(device == "cuda")):
                    lc, _ = model(x1, x2)
                probs.append(torch.softmax(lc.float(), dim=1).cpu())
                ys.append(y)
        seed_probs.append(torch.cat(probs).numpy())
        labels_ref = torch.cat(ys).tolist()
        if device == "cuda":
            peak_mem_mb = max(peak_mem_mb, torch.cuda.max_memory_allocated() / (1024 ** 2))
        del model
        if device == "cuda":
            torch.cuda.empty_cache()

    ens = np.mean(seed_probs, axis=0)
    return labels_ref, ens.argmax(1).tolist(), ens.tolist(), round(peak_mem_mb, 1)


# ---------------------------------------------------------------------------
# Mode 4: Cross-model / cross-file probability ensemble evaluation
# ---------------------------------------------------------------------------
def load_prediction_pool(extra_files):
    pool = {}
    candidates = [PREDS_FILE] + [
        f if os.path.isabs(f) else os.path.join(OUT_DIR, f) for f in extra_files
    ]
    for path in candidates:
        if not os.path.exists(path):
            continue
        data = json.load(open(path, encoding="utf-8"))
        for k, rows in data.items():
            if k not in pool:
                pool[k] = (os.path.basename(path), rows)
    return pool


def run_ensemble_eval(args):
    if not args.keys or len(args.keys) < 2:
        raise ValueError("--mode ensemble_eval 需要通过 --keys 传入至少 2 个预测键名")
    pool = load_prediction_pool(args.extra_pred_files)
    missing = [k for k in args.keys if k not in pool]
    if missing:
        raise KeyError(f"找不到预测键名 {missing}；可用键：{sorted(pool.keys())}")

    ref_src, ref_rows = pool[args.keys[0]]
    n = len(ref_rows)
    if not all("sid" in r and "tool" in r for r in ref_rows):
        raise ValueError(f"{args.keys[0]} ({ref_src}) 缺少 sid/tool 字段，无法安全对齐")

    aligned_probs = []
    sources = {}
    for k in args.keys:
        src, rows = pool[k]
        sources[k] = src
        if len(rows) != n:
            raise ValueError(f"{k} ({src}) 样本数={len(rows)} 与基准 {n} 不一致")
        if all("sid" in r and "tool" in r for r in rows):
            by_key = {(r["sid"], r["tool"]): r for r in rows}
            ordered = []
            for rr in ref_rows:
                match = by_key.get((rr["sid"], rr["tool"]))
                if match is None or match["y"] != rr["y"]:
                    raise ValueError(f"{k} ({src}) 样本 ({rr['sid']}, {rr['tool']}) 对齐失败")
                ordered.append(match["prob"])
            aligned_probs.append(np.asarray(ordered, dtype=np.float64))
        else:
            # 兼容早期未写 sid/tool 的预测文件：仅在逐位 y 完全匹配时才允许对齐
            if not all(r["y"] == rr["y"] for r, rr in zip(rows, ref_rows)):
                raise ValueError(f"{k} ({src}) 既无 sid/tool 且 y 序列不匹配，拒绝集成")
            aligned_probs.append(np.asarray([r["prob"] for r in rows], dtype=np.float64))

    ens = np.mean(aligned_probs, axis=0)
    all_labels = [int(r["y"]) for r in ref_rows]
    all_preds = ens.argmax(axis=1).tolist()

    by_tool_idx = {}
    for idx, rr in enumerate(ref_rows):
        by_tool_idx.setdefault(rr["tool"], []).append(idx)
    fold_detail = []
    for held in sorted(by_tool_idx.keys()):
        idxs = by_tool_idx[held]
        acc = float(np.mean([all_preds[i] == all_labels[i] for i in idxs]))
        fold_detail.append({"held": held, "acc": round(acc, 4)})

    run_key = args.run_key or ("ENS_" + "+".join(args.keys))
    config = {
        "mode": "ensemble_eval",
        "members": args.keys,
        "sources": sources,
        "protocol": "LOTO 逐样本 (sid, tool, y) 精确对齐概率等权平均",
    }
    entry = build_summary_entry(all_labels, all_preds, ens.tolist(), fold_detail, config)
    sample_rows = [
        {"sid": rr["sid"], "tool": rr["tool"], "y": int(rr["y"]), "pred": int(pr),
         "prob": [round(float(v), 5) for v in pb]}
        for rr, pr, pb in zip(ref_rows, all_preds, ens.tolist())
    ]
    save_outputs(run_key, entry, sample_rows, None)
    print(
        f"[ensemble_eval {run_key}] mean={entry['mean_acc']:.4f} merged={entry['merged_acc']:.4f} "
        f"macroF1={entry['f1_macro']:.4f} selective={entry['selective']}",
        flush=True,
    )


def default_roi_for(mode: str) -> str:
    return {"dinov2_probe": "tiles3", "convnext_ft": "wide", "dinov2_ft": "full"}[mode]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True,
                    choices=["dinov2_probe", "convnext_ft", "dinov2_ft", "ensemble_eval"])
    ap.add_argument("--data", default=os.path.join(ROOT, "data", "wear_images"))
    ap.add_argument("--view", default="none", choices=["none", "work"])
    ap.add_argument("--roi", default="")
    ap.add_argument("--head", default="mlp", choices=["mlp", "logreg"])
    ap.add_argument("--C", type=float, default=0.5)
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--epochs", type=int, default=0)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--vb-aux", type=float, default=0.3)
    ap.add_argument("--drop-unsynced", action="store_true", default=True)
    ap.add_argument("--no-drop-unsynced", action="store_false", dest="drop_unsynced")
    ap.add_argument("--only-folds", default="", help="逗号分隔刀具列表，仅冒烟调试用")
    ap.add_argument("--save-partial", action="store_true", help="即使仅跑部分折也写 JSON（调试用）")
    ap.add_argument("--run-key", default="")
    ap.add_argument("--keys", nargs="+", default=[])
    ap.add_argument("--extra-pred-files", nargs="*",
                    default=["multimodal_predictions.json", "boost_predictions.json"])
    args = ap.parse_args()

    if args.mode == "ensemble_eval":
        run_ensemble_eval(args)
        return

    if not args.roi:
        args.roi = default_roi_for(args.mode)
    if args.epochs <= 0:
        args.epochs = 40 if args.mode == "dinov2_probe" else 15

    device = "cuda" if torch.cuda.is_available() else "cpu"
    by_tool = scan_dataset(args.data)
    meta = load_meta()
    all_tools = sorted(by_tool.keys())
    target_tools = (
        [t.strip() for t in args.only_folds.split(",") if t.strip()]
        if args.only_folds else all_tools
    )
    missing_tools = [t for t in target_tools if t not in by_tool]
    if missing_tools:
        raise ValueError(f"未知刀具编号: {missing_tools}")

    if not args.run_key:
        if args.mode == "dinov2_probe":
            tag = f"{args.head}" if args.head == "mlp" else f"logregC{args.C:g}"
            view_tag = "single" if args.view == "none" else args.view
            args.run_key = f"DINOv2s_probe_{view_tag}_{args.roi}_{tag}"
        else:
            view_tag = "single" if args.view == "none" else args.view
            prefix = "ConvNeXtT" if args.mode == "convnext_ft" else "DINOv2s_ft"
            args.run_key = f"{prefix}_{view_tag}_{args.roi}_s{args.seeds}"

    is_full_loto = (len(target_tools) == len(all_tools))
    should_save = is_full_loto or args.save_partial
    print(
        f"Phase 1-B 启动: mode={args.mode} run_key={args.run_key} device={device} "
        f"view={args.view} roi={args.roi} epochs={args.epochs} seeds={args.seeds} "
        f"drop_unsynced={args.drop_unsynced} vb_aux={args.vb_aux} folds={len(target_tools)} "
        f"save={should_save}",
        flush=True,
    )

    feat_cache = None
    if args.mode == "dinov2_probe":
        feat_cache = extract_dinov2_cache(by_tool, args.roi, args.view, device)

    all_labels, all_preds, all_probs, all_sids, all_tool_rows = [], [], [], [], []
    fold_detail = []
    prog_map = {}
    peak_mem_max = 0.0
    t0 = time.time()
    config = {
        "mode": args.mode,
        "view": args.view,
        "roi": args.roi,
        "head": args.head if args.mode == "dinov2_probe" else "linear+vb",
        "seeds": 1 if (args.mode == "dinov2_probe" and args.head == "logreg") else args.seeds,
        "epochs": 0 if (args.mode == "dinov2_probe" and args.head == "logreg") else args.epochs,
        "batch": args.batch,
        "grad_accum": args.grad_accum,
        "vb_aux": args.vb_aux,
        "drop_unsynced": args.drop_unsynced,
        "protocol": "LOTO 与 train.py 同口径；仅训练折 drop_unsynced 且仅训练折拟合缩放/vb_stats",
    }

    # 实时落盘：只要有折要跑就写 run_key 占位，便于中途观察；退出前标记 done
    if should_save:
        save_live(args.run_key, fold_detail, config, status="running")

    for held in target_tools:
        tf0 = time.time()
        if args.mode == "dinov2_probe":
            labels, preds, probs = run_probe_fold(held, by_tool, meta, feat_cache, args, device)
            peak_mb = 0.0
        else:
            labels, preds, probs, peak_mb = run_ft_fold(held, by_tool, meta, args, device)
            peak_mem_max = max(peak_mem_max, peak_mb)

        acc = float((np.asarray(preds) == np.asarray(labels)).mean())
        fold_detail.append({"held": held, "acc": round(acc, 4)})
        prog_map[held] = round(acc, 4)
        all_labels += labels
        all_preds += preds
        all_probs += probs
        all_sids += [sid_of(p) for p, _ in by_tool[held]]
        all_tool_rows += [held] * len(labels)
        mem_msg = f" peakVRAM={peak_mb:.0f}MB" if peak_mb > 0 else ""
        print(
            f"[{args.run_key} hold={held}] n={len(labels)} acc={acc:.4f} "
            f"fold_dt={time.time() - tf0:.1f}s total={time.time() - t0:.1f}s{mem_msg}",
            flush=True,
        )
        if should_save:
            live_cfg = dict(config)
            live_cfg["peak_vram_mb"] = round(peak_mem_max, 1) if peak_mem_max > 0 else None
            live_cfg["elapsed_sec"] = round(time.time() - t0, 1)
            save_live(args.run_key, fold_detail, live_cfg, status="running")

    config["peak_vram_mb"] = round(peak_mem_max, 1) if peak_mem_max > 0 else None
    config["elapsed_sec"] = round(time.time() - t0, 1)
    entry = build_summary_entry(all_labels, all_preds, all_probs, fold_detail, config)
    sample_rows = [
        {"sid": s, "tool": t, "y": int(y), "pred": int(pr), "prob": [round(float(v), 5) for v in pb]}
        for s, t, y, pr, pb in zip(all_sids, all_tool_rows, all_labels, all_preds, all_probs)
    ]

    if should_save:
        save_outputs(args.run_key, entry, sample_rows, prog_map)
        save_live(args.run_key, fold_detail, config, status="done")

    print(
        f"完成 {args.run_key}：mean={entry['mean_acc']:.4f} merged={entry['merged_acc']:.4f} "
        f"macroF1={entry['f1_macro']:.4f} selective={entry['selective']} "
        f"耗时={config['elapsed_sec']}s saved={should_save}",
        flush=True,
    )


if __name__ == "__main__":
    main()
