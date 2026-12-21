# -*- coding: utf-8 -*-
"""90% 冲刺实验：留一刀（LOTO）协议下的强配方提分。

协议与 model/train.py 严格一致（复用 scan_dataset / class_weights_of / fold_metrics，
同一目录扫描、同一折划分、同一混淆矩阵口径），只强化训练配方：

  - AdamW + 线性 warmup + 余弦退火、权重衰减、区分学习率（骨干 1x / 新头 10x）
  - 强增强 + MixUp + 标签平滑 + 类别加权
  - EMA 权重平均、多种子概率集成、翻转 + 5 裁剪 TTA
  - --drop-unsynced  训练侧剔除 metadata.labels_in_sync=False 的 71 条不同步标注
  - --vb-aux        VB（flank_wear）辅助回归多任务头，仅作正则，不改判定头

结果只写 model/weights/cv_metrics_boost.json 与 boost_progress.json，
绝不覆盖已披露的 cv_metrics.json / deploy 权重。

用法：
  python model/train_boost.py --recipe baseline                # 口径一致性校验（应复现 0.7168 量级）
  python model/train_boost.py --recipe boost                   # 主冲刺：ResNet18 ×2 种子
  python model/train_boost.py --recipe boost --arch resnet50 --seeds 1   # 骨干上限探针（非任务书主模型）
  python model/train_boost.py --recipe boost --vb-aux 0.3 --seeds 1      # VB 多任务变体
"""
import argparse, json, os, random, sys, time
from collections import defaultdict

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "backend"))
sys.path.insert(0, HERE)
from app.services.preprocess import IMAGENET_MEAN, IMAGENET_STD  # noqa: E402
from train import scan_dataset, class_weights_of, fold_metrics, CLASSES  # noqa: E402

OUT_DIR = os.path.join(HERE, "weights")
META_CSV = os.path.join(ROOT, "data", "nonastreda_raw", "metadata.csv")


def cache_size_for(res):
    """缓存边长 = 输入分辨率 + 64（5 裁剪 TTA 余量）。"""
    return res + 64


def tta_crops_for(res):
    """5 个裁剪视窗：四角 + 中心（缓存边长 res+64，视窗边长 res）。"""
    off = cache_size_for(res) - res
    return [(0, 0), (0, off), (off, 0), (off, off), (off // 2, off // 2)]


# ---------------------------------------------------------------- 数据侧
def load_meta():
    df = pd.read_csv(META_CSV)
    out = {}
    for _, r in df.iterrows():
        sid = str(r["sample_id"])
        out[sid] = {
            "vb": float(r["flank_wear"]) if pd.notna(r["flank_wear"]) else None,
            "sync": bool(r["labels_in_sync"]) if pd.notna(r["labels_in_sync"]) else True,
        }
    return out


def sid_of(path):
    return os.path.splitext(os.path.basename(path))[0]


def build_cache(by_tool, size=288):
    cache = {}
    for samples in by_tool.values():
        for p, _ in samples:
            with Image.open(p) as im:
                cache[p] = np.asarray(im.convert("RGB").resize((size, size), Image.BILINEAR))
    return cache


class WearDS(Dataset):
    """(tensor, label, vb_z)；boost 配方从内存缓存取图，baseline 配方走磁盘原图。"""

    def __init__(self, samples, tf, cache=None, vb_raw=None, vb_stats=None):
        self.samples, self.tf, self.cache = samples, tf, cache
        self.vb_raw = vb_raw or {}
        self.vb_stats = vb_stats  # (mean, std) 来自训练折，防泄漏

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        p, y = self.samples[i]
        if self.cache is not None:
            img = Image.fromarray(self.cache[p])
        else:
            with Image.open(p) as im:
                img = im.convert("RGB")
        vb = self.vb_raw.get(p)
        if vb is None or self.vb_stats is None or self.vb_stats[1] == 0:
            vb_z = 0.0
        else:
            vb_z = (vb - self.vb_stats[0]) / self.vb_stats[1]
        return self.tf(img), y, torch.tensor(vb_z, dtype=torch.float32)


def train_tf_boost(size=224):
    return transforms.Compose([
        transforms.RandomResizedCrop(size, scale=(0.70, 1.0), ratio=(0.85, 1.2)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomAffine(degrees=10, translate=(0.05, 0.05)),
        transforms.ColorJitter(brightness=0.35, contrast=0.3, saturation=0.1),
        transforms.GaussianBlur(3, sigma=(0.1, 1.0)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


def train_tf_base_cached(size=224):
    """缓存图上的温和增强：与 train.py 的 base 档同款（不含随机裁剪与模糊）。"""
    return transforms.Compose([
        transforms.Resize((size, size)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ColorJitter(brightness=0.3),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


def eval_tf_from_cache(size=224):
    return transforms.Compose([
        transforms.Resize((size, size)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


def train_tf_baseline(size=224):
    return transforms.Compose([
        transforms.Resize((size, size)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.3),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


# ---------------------------------------------------------------- 模型侧
class ClsVbNet(nn.Module):
    """骨干 + 3 类判定头 + 可选 VB 回归头（--vb-aux 打开时启用）。"""

    def __init__(self, arch="resnet18", vb_aux=False, loss_type="ce", pretrained_path=None):
        super().__init__()
        # pretrained_path：外部数据集预训练权重（state_dict），替换 ImageNet 初始化
        if arch == "resnet18":
            w = None if pretrained_path else models.ResNet18_Weights.DEFAULT
            m = models.resnet18(weights=w)
        elif arch == "resnet50":
            w = None if pretrained_path else models.ResNet50_Weights.DEFAULT
            m = models.resnet50(weights=w)
        else:
            raise ValueError(arch)
        self.vb_aux = vb_aux
        self.loss_type = loss_type
        self.backbone = nn.Sequential(*list(m.children())[:-1])
        feat = m.fc.in_features
        out_dim = len(CLASSES) - 1 if loss_type == "coral" else len(CLASSES)
        self.cls = nn.Linear(feat, out_dim)
        self.vb = nn.Linear(feat, 1) if vb_aux else None
        if pretrained_path:
            self._load_pretrained(pretrained_path)

    def _load_pretrained(self, path):
        """加载外部预训练权重（仅取能对上的键，头维度不同则自动跳过）。"""
        ck = torch.load(path, map_location="cpu")
        state = ck.get("state_dict", ck) if isinstance(ck, dict) else ck
        state = {(k[7:] if k.startswith("module.") else k): v for k, v in state.items()}
        missing, unexpected = self.load_state_dict(state, strict=False)
        n_back = sum(1 for k in missing if k.startswith("backbone"))
        print(f"[pretrained] 加载 {os.path.basename(path)}："
              f"missing={len(missing)}(backbone {n_back}) unexpected={len(unexpected)}", flush=True)

    def forward(self, x):
        f = self.backbone(x).flatten(1)
        if self.vb_aux:
            return self.cls(f), self.vb(f).squeeze(1)
        return self.cls(f)


class EMA:
    def __init__(self, model, decay=0.999):
        self.decay = decay
        self.shadow = {k: v.detach().clone() for k, v in model.state_dict().items()}

    def update(self, model):
        for k, v in model.state_dict().items():
            if v.dtype.is_floating_point:
                self.shadow[k].mul_(self.decay).add_(v.detach(), alpha=1.0 - self.decay)
            else:
                self.shadow[k].copy_(v)

    def copy_to(self, model):
        model.load_state_dict(self.shadow)


def make_param_groups(model, base_lr):
    """新头 10x 学习率；bias / norm 不做权重衰减。"""
    head, backbone = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        (head if name.startswith(("cls", "vb")) else backbone).append(p)
    return [
        {"params": backbone, "lr": base_lr, "weight_decay": 0.05},
        {"params": head, "lr": base_lr * 10, "weight_decay": 0.05},
    ]


def lr_lambda(epoch, total, warmup):
    if epoch < warmup:
        return (epoch + 1) / warmup
    t = (epoch - warmup) / max(1, total - warmup)
    return 0.5 * (1.0 + np.cos(np.pi * t)) * 0.99 + 0.01


# ---------------------------------------------------------------- E5 损失函数
class GCELoss(nn.Module):
    """Generalized Cross Entropy（Ma et al. 2020），对称噪声鲁棒。
    L = (1 - p_y^q) / q，q→0 退化为 CE；q=0.7 为文献常用值。"""

    def __init__(self, q=0.7, weight=None):
        super().__init__()
        self.q = q
        self.register_buffer("w", weight if weight is not None else torch.tensor([]))

    def forward(self, logits, targets):
        p = torch.softmax(logits.float(), dim=1)
        p_y = p.gather(1, targets.unsqueeze(1)).squeeze(1)
        loss = (1.0 - p_y.pow(self.q)) / self.q
        if self.w.numel():
            loss = loss * self.w[targets]
        return loss.mean()


class FocalLoss(nn.Module):
    """Focal Loss（Lin et al. 2017），压易分类样本权重，缓解 479/30/3 类别失衡。"""

    def __init__(self, gamma=2.0, weight=None):
        super().__init__()
        self.gamma = gamma
        self.register_buffer("w", weight if weight is not None else torch.tensor([]))

    def forward(self, logits, targets):
        logp = F.log_softmax(logits.float(), dim=1)
        p_y = logp.exp().gather(1, targets.unsqueeze(1)).squeeze(1)
        logp_y = logp.gather(1, targets.unsqueeze(1)).squeeze(1)
        loss = -((1.0 - p_y) ** self.gamma) * logp_y
        if self.w.numel():
            loss = loss * self.w[targets]
        return loss.mean()


class CORALoss(nn.Module):
    """CORAL 序数回归（Cao et al. 2020）：K-1 个累积二分类 logits，
    目标 t_k = 1[y > k]，直接惩罚「相邻等级跨级」与「跨级误判」，
    正对 84% 相邻等级混淆的误差形态。targets 仍为类别下标。"""

    def __init__(self, weight=None):
        super().__init__()
        self.register_buffer("w", weight if weight is not None else torch.tensor([]))

    def forward(self, logits, targets):
        k1 = logits.size(1)
        thr = torch.arange(k1, device=logits.device, dtype=targets.dtype).unsqueeze(0)
        t = (targets.unsqueeze(1) > thr).float()
        loss = F.binary_cross_entropy_with_logits(logits.float(), t, reduction="none")
        if self.w.numel():
            loss = loss * self.w[targets].unsqueeze(1)
        return loss.mean()


def cls_probs(logits, loss_type="ce"):
    """统一把头输出转为 3 类概率（CORAL 累积 sigmoid 差分 / 其余 softmax）。"""
    if loss_type != "coral":
        return torch.softmax(logits.float(), dim=1)
    s = torch.cummin(torch.sigmoid(logits.float()), dim=1)[0]   # 保证单调不增
    b = logits.size(0)
    k1 = logits.size(1)
    probs = torch.zeros(b, k1 + 1, device=logits.device)
    probs[:, 0] = 1.0 - s[:, 0]
    for k in range(1, k1):
        probs[:, k] = s[:, k - 1] - s[:, k]
    probs[:, k1] = s[:, k1 - 1]
    probs = probs.clamp(min=0.0)
    return probs / probs.sum(dim=1, keepdim=True).clamp(min=1e-8)


def make_crit(loss_type, weight, label_smooth):
    if loss_type == "gce":
        return GCELoss(q=0.7, weight=weight)
    if loss_type == "focal":
        return FocalLoss(gamma=2.0, weight=weight)
    if loss_type == "coral":
        return CORALoss(weight=weight)
    return nn.CrossEntropyLoss(weight=weight, label_smoothing=label_smooth)


# ---------------------------------------------------------------- 训练/评估
def train_one(model, loader, opt, sched, device, crit, scaler, ema=None,
              mix_alpha=0.0, vb_w=0.0):
    model.train()
    vb_crit = nn.SmoothL1Loss()
    for x, y, vb_z in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        vb_z = vb_z.to(device, non_blocking=True)
        opt.zero_grad(set_to_none=True)
        use_mix = mix_alpha > 0 and x.size(0) >= 2
        if use_mix:
            lam = float(np.random.beta(mix_alpha, mix_alpha))
            perm = torch.randperm(x.size(0), device=device)
            x_in = lam * x + (1.0 - lam) * x[perm]
        else:
            lam, perm, x_in = 1.0, None, x
        with torch.amp.autocast("cuda", enabled=(device == "cuda")):
            out = model(x_in)
            cls_out, vb_out = (out, None) if not isinstance(out, tuple) else out
            if use_mix:
                loss = lam * crit(cls_out, y) + (1.0 - lam) * crit(cls_out, y[perm])
                if vb_w > 0 and vb_out is not None:
                    loss = loss + vb_w * (lam * vb_crit(vb_out, vb_z)
                                          + (1.0 - lam) * vb_crit(vb_out, vb_z[perm]))
            else:
                loss = crit(cls_out, y)
                if vb_w > 0 and vb_out is not None:
                    loss = loss + vb_w * vb_crit(vb_out, vb_z)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        if ema is not None:
            ema.update(model)
    if sched is not None:
        sched.step()


@torch.no_grad()
def eval_plain(model, samples, cache, device, vb_raw=None, res=224, loss_type="ce"):
    model.eval()
    ds = WearDS(samples, eval_tf_from_cache(res), cache=cache, vb_raw=vb_raw)
    loader = DataLoader(ds, batch_size=64, num_workers=0)
    preds, labels, probs_all = [], [], []
    for x, y, _ in loader:
        x = x.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=(device == "cuda")):
            out = model(x)
            cls_out = out[0] if isinstance(out, tuple) else out
            prob = cls_probs(cls_out, loss_type)
        probs_all.append(prob.cpu())
        preds += prob.argmax(1).tolist()
        labels += y.tolist()
    return preds, labels, torch.cat(probs_all)


@torch.no_grad()
def eval_tta(model, samples, cache, device, res=224, loss_type="ce"):
    """翻转 + 5 裁剪（缓存图上取 res 视窗）共 10 视图概率平均。"""
    model.eval()
    ys = [y for _, y in samples]
    imgs = np.stack([cache[p] for p, _ in samples])
    n = len(samples)
    acc = torch.zeros(n, len(CLASSES))
    mean_t = torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
    std_t = torch.tensor(IMAGENET_STD).view(1, 3, 1, 1)
    for top, left in tta_crops_for(res):
        for flip in (False, True):
            view = imgs[:, top:top + res, left:left + res, :]
            if flip:
                view = view[:, :, ::-1, :]
            view = np.ascontiguousarray(view)
            t = torch.from_numpy(view).permute(0, 3, 1, 2).float() / 255.0
            t = (t - mean_t) / std_t
            outs = []
            for i in range(0, n, 64):
                xb = t[i:i + 64].to(device)
                with torch.amp.autocast("cuda", enabled=(device == "cuda")):
                    o = model(xb)
                    cls_out = o[0] if isinstance(o, tuple) else o
                    outs.append(cls_probs(cls_out, loss_type).cpu())
            acc += torch.cat(outs)
    probs = acc / (len(tta_crops_for(res)) * 2)
    preds = probs.argmax(1).tolist()
    return preds, ys, probs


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

    use_tta = args.recipe == "boost" or args.tta
    res = args.resolution
    if args.recipe == "boost":
        cache = build_cache({held: test, "_train": train}, size=cache_size_for(res))
    elif use_tta:
        cache = build_cache({held: test}, size=cache_size_for(res))   # 仅供 TTA 评估
    else:
        cache = None
    if args.recipe != "boost":
        tf_tr = train_tf_baseline(res)
    elif args.aug == "base":
        tf_tr = train_tf_base_cached(res)
    else:
        tf_tr = train_tf_boost(res)
    base_lr = 3e-4 if args.recipe == "boost" else 1e-4
    epochs = args.epochs or (50 if args.recipe == "boost" else 12)
    warmup = 5 if args.recipe == "boost" else 0
    mix_alpha = args.mix_alpha if args.recipe == "boost" else 0.0
    label_smooth = 0.05 if args.recipe == "boost" else 0.0
    vb_w = args.vb_aux
    cw = class_weights_of(train).to(device)

    tr_ds = WearDS(train, tf_tr,
                   cache=cache if args.recipe == "boost" else None,
                   vb_raw=vb_raw, vb_stats=vb_stats)
    tr_loader = DataLoader(tr_ds, batch_size=args.batch, shuffle=True,
                           num_workers=args.workers, pin_memory=(device == "cuda"),
                           persistent_workers=args.workers > 0, drop_last=len(train) > args.batch)

    seed_probs, plain_probs = [], []
    labels_ref = None
    for seed in range(args.seeds):
        random.seed(42 + seed)
        np.random.seed(42 + seed)
        torch.manual_seed(42 + seed)
        if device == "cuda":
            torch.cuda.manual_seed_all(42 + seed)
        model = ClsVbNet(args.arch, vb_aux=(vb_w > 0), loss_type=args.loss,
                         pretrained_path=args.pretrained_path or None).to(device)
        if args.recipe == "boost":
            opt = torch.optim.AdamW(make_param_groups(model, base_lr), lr=base_lr)
            sched = torch.optim.lr_scheduler.LambdaLR(
                opt, lambda e: lr_lambda(e, epochs, warmup))
        else:
            # 与 train.py 完全同款：常量 lr 的 Adam，无权重衰减、无调度
            opt = torch.optim.Adam(model.parameters(), lr=base_lr)
            sched = None
        crit = make_crit(args.loss, cw, label_smooth)
        scaler = torch.amp.GradScaler("cuda") if device == "cuda" else None
        ema = EMA(model, decay=0.999) if args.recipe == "boost" else None
        swa_acc, swa_n = None, 0
        for ep in range(epochs):
            train_one(model, tr_loader, opt, sched, device, crit, scaler,
                      ema=ema, mix_alpha=mix_alpha, vb_w=vb_w)
            if getattr(args, "swa", False) and ep >= epochs - args.swa_epochs:
                sd = model.state_dict()
                if swa_acc is None:
                    swa_acc = {k: v.detach().clone().float()
                               for k, v in sd.items() if v.dtype.is_floating_point}
                else:
                    for k in swa_acc:
                        swa_acc[k] += sd[k].detach().float()
                swa_n += 1
        if ema is not None:
            ema.copy_to(model)
        if swa_n:
            for k in swa_acc:
                swa_acc[k] /= swa_n
            cur = model.state_dict()
            for k in swa_acc:
                cur[k] = swa_acc[k].to(cur[k].dtype)
            model.load_state_dict(cur)
            print(f"[swa] 平均末段 {swa_n} 个 epoch 权重", flush=True)
        # TTA 集成预测（主口径）与单视图预测（对照口径）
        if use_tta:
            p1, y1, pr1 = eval_tta(model, test, cache, device, res=res, loss_type=args.loss)
        else:
            p1, y1, pr1 = eval_plain(model, test, cache=None, device=device,
                                     vb_raw=vb_raw, res=res, loss_type=args.loss)
        p0, y0, pr0 = eval_plain(model, test,
                                 cache=cache if args.recipe == "boost" else None,
                                 device=device, vb_raw=vb_raw, res=res, loss_type=args.loss)
        seed_probs.append(pr1)
        plain_probs.append(pr0)
        labels_ref = y1
        del model
        if device == "cuda":
            torch.cuda.empty_cache()
    ens = torch.stack(seed_probs).mean(0)
    ens_plain = torch.stack(plain_probs).mean(0)
    return labels_ref, ens.argmax(1).tolist(), ens, ens_plain.argmax(1).tolist(), ens_plain


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join(ROOT, "data", "wear_images"))
    ap.add_argument("--recipe", default="boost", choices=["baseline", "boost"])
    ap.add_argument("--arch", default="resnet18", choices=["resnet18", "resnet50"])
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--epochs", type=int, default=0)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--vb-aux", type=float, default=0.0)
    ap.add_argument("--aug", default="strong", choices=["base", "strong"],
                    help="strong=RandomResizedCrop+模糊；base=与 train.py 同款温和增强")
    ap.add_argument("--mix-alpha", type=float, default=0.4, help="MixUp 的 Beta α；0 关闭")
    ap.add_argument("--drop-unsynced", action="store_true")
    ap.add_argument("--loss", default="ce", choices=["ce", "gce", "focal", "coral"],
                    help="分类损失：ce=交叉熵（默认）；gce=噪声鲁棒；focal=类别失衡；coral=序数回归")
    ap.add_argument("--tta", action="store_true",
                    help="强制 TTA 评估（boost 配方默认启用；baseline 配方需显式打开）")
    ap.add_argument("--resolution", type=int, default=224, choices=[224, 320],
                    help="模型输入分辨率；320 时缓存 384，用于高分辨率长训")
    ap.add_argument("--folds", default="", help="只跑指定折，逗号分隔刀具号")
    ap.add_argument("--run-key", default="", help="结果键名，默认自动生成")
    ap.add_argument("--pretrained-path", default="",
                    help="外部预训练权重路径（如 ext_pretrain_r18.pt），替换 ImageNet 初始化")
    ap.add_argument("--swa", action="store_true", help="末段 epoch 权重平均（SWA）")
    ap.add_argument("--swa-epochs", type=int, default=4, help="参与 SWA 平均的末段 epoch 数")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    by_tool = scan_dataset(args.data)
    meta = load_meta()
    tool_ids = sorted(by_tool.keys())
    if args.folds:
        keep = {t.strip() for t in args.folds.split(",") if t.strip()}
        hold_ids = [t for t in tool_ids if t in keep]
    else:
        hold_ids = tool_ids
    run_key = args.run_key or f"{args.recipe}_{args.arch}_s{args.seeds}" + \
        (f"_res{args.resolution}" if args.resolution != 224 else "") + \
        (f"_{args.aug}" if args.recipe == "boost" and args.aug != "strong" else "") + \
        (f"_mix{args.mix_alpha:g}" if args.recipe == "boost" and args.mix_alpha not in (0.0, 0.4) else "") + \
        ("_vb" if args.vb_aux > 0 else "") + ("_dropunsync" if args.drop_unsynced else "") + \
        (f"_{args.loss}" if args.loss != "ce" else "") + \
        ("_tta" if args.tta and args.recipe != "boost" else "")
    os.makedirs(OUT_DIR, exist_ok=True)
    out_path = os.path.join(OUT_DIR, "cv_metrics_boost.json")
    prog_path = os.path.join(OUT_DIR, "boost_progress.json")
    hist = {}
    if os.path.exists(out_path):
        hist = json.load(open(out_path, encoding="utf-8"))
    prog = json.load(open(prog_path, encoding="utf-8")) if os.path.exists(prog_path) else {}
    prog.setdefault(run_key, {})

    print(f"设备={device} 刀具={len(tool_ids)} 样本={sum(len(v) for v in by_tool.values())} "
          f"recipe={args.recipe} arch={args.arch} seeds={args.seeds} "
          f"epochs={args.epochs or (50 if args.recipe == 'boost' else 12)} "
          f"vb_aux={args.vb_aux} drop_unsynced={args.drop_unsynced}", flush=True)

    all_preds, all_labels, all_plain = [], [], []
    fold_accs, fold_detail = [], []
    records = []
    t0 = time.time()
    for held in hold_ids:
        labels, preds, ens, plain_preds, ens_plain = run_fold(held, by_tool, meta, args, device)
        acc = float((np.array(preds) == np.array(labels)).mean())
        acc_plain = float((np.array(plain_preds) == np.array(labels)).mean())
        fold_accs.append(round(acc, 4))
        fold_detail.append({"held": held, "acc_tta_ens": round(acc, 4),
                            "acc_plain_ens": round(acc_plain, 4)})
        all_preds += preds
        all_labels += labels
        all_plain += plain_preds
        for (p, _), y, pred, prob, pred0, prob0 in zip(by_tool[held], labels, preds, ens.tolist(),
                                                       plain_preds, ens_plain.tolist()):
            records.append({"sid": sid_of(p), "tool": held, "y": y,
                            "pred": pred, "prob": [round(v, 5) for v in prob],
                            "pred_plain": pred0, "prob_plain": [round(v, 5) for v in prob0]})
        print(f"[{run_key} hold={held}] tta_ens={acc:.4f} plain_ens={acc_plain:.4f} "
              f"({time.time() - t0:.0f}s)", flush=True)
        prog[run_key][held] = {"acc_tta_ens": round(acc, 4), "acc_plain_ens": round(acc_plain, 4)}
        json.dump(prog, open(prog_path, "w", encoding="utf-8"), ensure_ascii=False, indent=2)

    cm, (p, r, f1) = fold_metrics(all_preds, all_labels)
    cm0, (p0, r0, f10) = fold_metrics(all_plain, all_labels)
    entry = {
        "mean_acc": round(float(np.mean(fold_accs)), 4),
        "folds": len(fold_accs),
        "fold_accs": fold_accs,
        "fold_detail": fold_detail,
        "precision_macro": round(p, 4),
        "recall_macro": round(r, 4),
        "f1_macro": round(f1, 4),
        "confusion_matrix": cm.tolist(),
        "merged_acc": round(float((np.array(all_preds) == np.array(all_labels)).mean()), 4),
        "plain_view": {
            "mean_acc": round(float(np.mean([d["acc_plain_ens"] for d in fold_detail])), 4),
            "merged_acc": round(float((np.array(all_plain) == np.array(all_labels)).mean()), 4),
            "precision_macro": round(p0, 4), "recall_macro": round(r0, 4),
            "f1_macro": round(f10, 4), "confusion_matrix": cm0.tolist(),
        },
        "_config": {
            "recipe": args.recipe, "arch": args.arch, "seeds": args.seeds,
            "epochs": args.epochs or (50 if args.recipe == "boost" else 12),
            "batch": args.batch, "vb_aux": args.vb_aux,
            "aug": args.aug if args.recipe == "boost" else "base(disk)",
            "mix_alpha": args.mix_alpha if args.recipe == "boost" else 0.0,
            "drop_unsynced": bool(args.drop_unsynced),
            "loss": args.loss,
            "resolution": args.resolution,
            "tta": "flip+5crop" if (args.recipe == "boost" or args.tta) else "none",
            "protocol": "LOTO 与 train.py 同口径；cv_metrics.json 未改动",
        },
        "_baseline_ref": 0.7168,
    }
    hist[run_key] = entry
    json.dump(hist, open(out_path, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    pred_path = os.path.join(OUT_DIR, "boost_predictions.json")
    preds_all = json.load(open(pred_path, encoding="utf-8")) if os.path.exists(pred_path) else {}
    preds_all[run_key] = records
    json.dump(preds_all, open(pred_path, "w", encoding="utf-8"), ensure_ascii=False)
    print(json.dumps(entry, ensure_ascii=False, indent=2))
    print(f"完成 {run_key}：mean_acc={entry['mean_acc']} merged={entry['merged_acc']} "
          f"基线 0.7168，目标 0.90，耗时 {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
