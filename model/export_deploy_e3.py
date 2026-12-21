# -*- coding: utf-8 -*-
"""按论文 6.4 节最优单视图配方 E3（剔除不同步标注 + VB 辅助回归多任务 + 2 种子集成）
训练仅限 T01..T09（严格留出 T10 作为未见测试集），并导出为标准 ResNet18 部署权重。

导出产物：
  - model/weights/resnet18_wear.pt       (seed 42)
  - model/weights/resnet18_wear_s2.pt    (seed 43)
  - model/weights/model_config.json      (包含 ensemble 列表供 cnn_infer.py 加载)

用法：
  python model/export_deploy_e3.py
"""
import argparse
import json
import os
import random
import sys

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import models

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "backend"))
sys.path.insert(0, HERE)

from train import scan_dataset, class_weights_of, CLASSES  # noqa: E402
from train_boost import (  # noqa: E402
    load_meta,
    sid_of,
    WearDS,
    train_tf_baseline,
    ClsVbNet,
    make_crit,
    train_one,
    eval_plain,
)

OUT_DIR = os.path.join(HERE, "weights")
BACKBONE_PREFIX_MAP = {
    "backbone.0.": "conv1.",
    "backbone.1.": "bn1.",
    "backbone.4.": "layer1.",
    "backbone.5.": "layer2.",
    "backbone.6.": "layer3.",
    "backbone.7.": "layer4.",
    "cls.": "fc.",
}


def to_standard_resnet18(cls_vb_net: ClsVbNet) -> models.ResNet:
    """去掉训练期 VB 辅助头，将 ClsVbNet 等价转换为标准 torchvision ResNet18。"""
    std_sd = {}
    for k, v in cls_vb_net.state_dict().items():
        if k.startswith("vb."):
            continue
        mapped = None
        for src_p, dst_p in BACKBONE_PREFIX_MAP.items():
            if k.startswith(src_p):
                mapped = dst_p + k[len(src_p):]
                break
        if mapped is None:
            raise KeyError(f"未识别的状态字典键: {k}")
        std_sd[mapped] = v.detach().cpu().clone()

    std_model = models.resnet18(weights=None)
    std_model.fc = nn.Linear(std_model.fc.in_features, len(CLASSES))
    std_model.load_state_dict(std_sd, strict=True)
    std_model.eval()
    return std_model


def verify_equivalence(cls_vb_net: ClsVbNet, std_model: models.ResNet):
    """用随机张量校验转换后标准 ResNet18 与原多任务网络分类头输出完全一致。"""
    net_cpu = cls_vb_net.cpu().eval()
    x = torch.randn(2, 3, 224, 224)
    with torch.no_grad():
        out = net_cpu(x)
        cls_logits = out[0] if isinstance(out, tuple) else out
        std_logits = std_model(x)
    assert torch.allclose(cls_logits, std_logits, atol=1e-5), (
        f"转换等价性校验失败，最大误差={(cls_logits - std_logits).abs().max().item():.2e}"
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join(ROOT, "data", "wear_images"))
    ap.add_argument("--holdout", default="T10")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--vb-aux", type=float, default=0.3)
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43])
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    by_tool = scan_dataset(args.data)
    meta = load_meta()
    tool_ids = sorted(by_tool.keys())
    if args.holdout not in by_tool:
        raise SystemExit(f"找不到留出刀具：{args.holdout}")

    test = by_tool[args.holdout]
    train_raw = [s for t in tool_ids if t != args.holdout for s in by_tool[t]]
    train = [s for s in train_raw if meta.get(sid_of(s[0]), {}).get("sync", True)]

    vb_raw = {}
    for p, _ in train:
        v = meta.get(sid_of(p), {}).get("vb")
        if v is not None:
            vb_raw[p] = v
    tr_vals = [vb_raw[p] for p, _ in train if p in vb_raw]
    vb_stats = (float(np.mean(tr_vals)), float(np.std(tr_vals)) + 1e-8) if tr_vals else (0.0, 1.0)
    cw = class_weights_of(train).to(device)

    print(
        f"device={device} | train_tools={len(tool_ids)-1} (holdout={args.holdout}, test={len(test)}) | "
        f"train_samples={len(train)} (dropped {len(train_raw)-len(train)} unsynced) | "
        f"epochs={args.epochs} vb_aux={args.vb_aux} seeds={args.seeds}",
        flush=True,
    )

    tr_ds = WearDS(train, train_tf_baseline(224), cache=None, vb_raw=vb_raw, vb_stats=vb_stats)
    tr_loader = DataLoader(
        tr_ds,
        batch_size=args.batch,
        shuffle=True,
        num_workers=0,
        pin_memory=(device == "cuda"),
        drop_last=len(train) > args.batch,
    )

    os.makedirs(OUT_DIR, exist_ok=True)
    out_names = ["resnet18_wear.pt", "resnet18_wear_s2.pt"]
    seed_probs = []
    labels_ref = None

    for idx, seed in enumerate(args.seeds):
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if device == "cuda":
            torch.cuda.manual_seed_all(seed)

        model = ClsVbNet("resnet18", vb_aux=(args.vb_aux > 0), loss_type="ce").to(device)
        opt = torch.optim.Adam(model.parameters(), lr=1e-4)
        crit = make_crit("ce", cw, 0.0)
        scaler = torch.amp.GradScaler("cuda", enabled=(device == "cuda"))
        for _ in range(args.epochs):
            train_one(model, tr_loader, opt, None, device, crit, scaler,
                      ema=None, mix_alpha=0.0, vb_w=args.vb_aux)

        preds, y_true, probs = eval_plain(model, test, cache=None, device=device, res=224, loss_type="ce")
        acc = float((np.array(preds) == np.array(y_true)).mean())
        print(f"[seed={seed}] holdout {args.holdout} acc={acc:.4f} ({int((np.array(preds)==np.array(y_true)).sum())}/{len(y_true)})", flush=True)
        seed_probs.append(probs)
        labels_ref = y_true

        std_model = to_standard_resnet18(model)
        verify_equivalence(model, std_model)

        fname = out_names[idx] if idx < len(out_names) else f"resnet18_wear_s{idx+1}.pt"
        save_path = os.path.join(OUT_DIR, fname)
        torch.save(std_model.state_dict(), save_path)
        print(f"[saved] {fname} (equivalence verified)", flush=True)

        del model, std_model
        if device == "cuda":
            torch.cuda.empty_cache()

    ens_probs = torch.stack(seed_probs).mean(0)
    ens_preds = ens_probs.argmax(1).tolist()
    ens_acc = float((np.array(ens_preds) == np.array(labels_ref)).mean())
    print(
        f"[ensemble {len(args.seeds)} seeds] holdout {args.holdout} acc={ens_acc:.4f} "
        f"({int((np.array(ens_preds)==np.array(labels_ref)).sum())}/{len(labels_ref)})",
        flush=True,
    )

    cfg = {
        "arch": "resnet18",
        "size": [224, 224],
        "roi": "none",
        "tta": False,
        "ensemble": out_names[:len(args.seeds)],
        "recipe": "E3_s2_drop_vb_plain",
        "holdout_tool": args.holdout,
    }
    with open(os.path.join(OUT_DIR, "model_config.json"), "w", encoding="utf-8") as f:
        json.dump(cfg, f, ensure_ascii=False, indent=2)
    print("[saved] model_config.json", flush=True)


if __name__ == "__main__":
    main()
