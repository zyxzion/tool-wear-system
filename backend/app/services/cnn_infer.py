"""磨损图像本地专精识别推理服务（第 2 层）。

默认从 model/weights/model_config.json 读取：
- arch: 骨干架构（默认 resnet18，支持 convnext_tiny）
- ensemble / resnet18_wear.pt: 单视图权重列表，推理取 softmax 概率均值
- 可选 dual_view 配置：若同时提供工件表面图 work_path 且 dual_view 权重存在，
  自动切换双视图融合推理；未配置双视图权重时回退单视图并在返回中说明。
"""
import json
import os
from typing import Optional

from PIL import Image

from ..config import MODEL_CONFIG, MODEL_WEIGHTS, REVIEW_CONFIDENCE_THRESHOLD, WEAR_CLASSES

_model = None
_models = []
_dual_models = []
_cfg = {"arch": "resnet18", "size": [224, 224], "roi": "none", "tta": False}
_torch_ok = False
try:
    import torch
    import torch.nn as nn
    import torchvision.models as tvm
    from .preprocess import eval_transform

    _torch_ok = True
except Exception:
    _torch_ok = False


def _torch_load_cpu(wpath: str):
    try:
        return torch.load(wpath, map_location="cpu", weights_only=True)
    except TypeError:
        return torch.load(wpath, map_location="cpu")


def _load_one_model(arch: str, wpath: str):
    if arch == "resnet18":
        m = tvm.resnet18(weights=None)
        m.fc = nn.Linear(m.fc.in_features, len(WEAR_CLASSES))
    elif arch == "convnext_tiny":
        m = tvm.convnext_tiny(weights=None)
        m.classifier[2] = nn.Linear(m.classifier[2].in_features, len(WEAR_CLASSES))
    else:
        raise ValueError(f"Unsupported local inference arch: {arch}")
    state = _torch_load_cpu(wpath)
    m.load_state_dict(state)
    m.eval()
    return m


def _build_dual_net(arch: str):
    class _DualNet(nn.Module):
        def __init__(self):
            super().__init__()
            if arch == "resnet18":
                m1, m2 = tvm.resnet18(weights=None), tvm.resnet18(weights=None)
                dim = m1.fc.in_features
                self.b1 = nn.Sequential(*list(m1.children())[:-1], nn.Flatten(1))
                self.b2 = nn.Sequential(*list(m2.children())[:-1], nn.Flatten(1))
            elif arch == "convnext_tiny":
                m1, m2 = tvm.convnext_tiny(weights=None), tvm.convnext_tiny(weights=None)
                dim = m1.classifier[2].in_features
                self.b1 = nn.Sequential(m1.features, m1.avgpool, m1.classifier[0], m1.classifier[1])
                self.b2 = nn.Sequential(m2.features, m2.avgpool, m2.classifier[0], m2.classifier[1])
            else:
                raise ValueError(f"Unsupported dual arch: {arch}")
            self.cls = nn.Linear(dim * 2, len(WEAR_CLASSES))

        def forward(self, x1, x2):
            return self.cls(torch.cat([self.b1(x1), self.b2(x2)], dim=1))

    return _DualNet()


def _load():
    global _model, _models, _dual_models, _cfg
    if _models or not _torch_ok:
        return _models
    if os.path.exists(MODEL_CONFIG):
        try:
            with open(MODEL_CONFIG, encoding="utf-8") as f:
                _cfg.update(json.load(f))
        except Exception:
            pass
    weights_dir = os.path.dirname(MODEL_WEIGHTS)
    arch = _cfg.get("arch", "resnet18")
    ens = _cfg.get("ensemble")
    if isinstance(ens, list) and ens:
        paths = [os.path.join(weights_dir, name) for name in ens]
        paths = [p for p in paths if os.path.exists(p)]
    else:
        paths = [MODEL_WEIGHTS] if os.path.exists(MODEL_WEIGHTS) else []
    loaded = [_load_one_model(arch, p) for p in paths]
    if loaded:
        _models = loaded
        _model = loaded[0]

    dv_cfg = _cfg.get("dual_view")
    if isinstance(dv_cfg, dict) and dv_cfg.get("ensemble"):
        dv_arch = dv_cfg.get("arch", arch)
        dv_paths = [os.path.join(weights_dir, name) for name in dv_cfg["ensemble"]]
        dv_paths = [p for p in dv_paths if os.path.exists(p)]
        if dv_paths:
            loaded_dv = []
            for p in dv_paths:
                dm = _build_dual_net(dv_arch)
                dm.load_state_dict(_torch_load_cpu(p), strict=False)
                dm.eval()
                loaded_dv.append(dm)
            _dual_models = loaded_dv
    return _models


def _format_pred(wear_level: str, confidence: float, model: str, probs: dict = None) -> dict:
    threshold = REVIEW_CONFIDENCE_THRESHOLD
    is_local_dl = model not in ("heuristic-fallback",)
    need_review = (not is_local_dl) or (float(confidence) < threshold)
    out = {
        "wear_level": wear_level,
        "confidence": round(float(confidence), 4),
        "model": model,
        "threshold": threshold,
        "need_review": need_review,
        "decision": "建议人工复核" if need_review else "自动判定",
    }
    if probs is not None:
        out["probabilities"] = probs
    return out


def predict_local(path: str, work_path: Optional[str] = None) -> dict:
    """第 2 层本地推理：支持单视图主模型与可选双视图（tool+work）融合。"""
    models_list = _load()
    if work_path and _dual_models:
        dv_cfg = _cfg["dual_view"]
        tf_tool = eval_transform(tuple(dv_cfg.get("tool_size", [224, 448])), dv_cfg.get("roi", "none"))
        tf_work = eval_transform(tuple(dv_cfg.get("work_size", [224, 224])), "none")
        with Image.open(path) as im1, Image.open(work_path) as im2:
            x1 = tf_tool(im1.convert("RGB")).unsqueeze(0)
            x2 = tf_work(im2.convert("RGB")).unsqueeze(0)
        with torch.no_grad():
            probs_acc = [torch.softmax(m(x1, x2), dim=1)[0] for m in _dual_models]
            prob = torch.stack(probs_acc).mean(0)
        idx = int(prob.argmax())
        probs = {WEAR_CLASSES[i]: round(float(prob[i]), 4) for i in range(len(WEAR_CLASSES))}
        model_label = f"{dv_cfg.get('arch', _cfg.get('arch', 'resnet18'))}+work"
        res = _format_pred(WEAR_CLASSES[idx], float(prob[idx]), model_label, probs)
        res["dual_view_used"] = True
        return res

    if models_list:
        arch = _cfg.get("arch", "resnet18")
        tf = eval_transform(tuple(_cfg.get("size", (224, 224))), _cfg.get("roi", "none"))
        with Image.open(path) as im:
            img = tf(im.convert("RGB")).unsqueeze(0)
        with torch.no_grad():
            probs_acc = []
            for m in models_list:
                prob = torch.softmax(m(img), dim=1)
                if _cfg.get("tta"):
                    prob = (prob + torch.softmax(m(torch.flip(img, dims=[3])), dim=1)) / 2
                probs_acc.append(prob[0])
            prob = torch.stack(probs_acc).mean(0)
        idx = int(prob.argmax())
        probs = {WEAR_CLASSES[i]: round(float(prob[i]), 4) for i in range(len(WEAR_CLASSES))}
        res = _format_pred(WEAR_CLASSES[idx], float(prob[idx]), arch, probs)
        res["dual_view_used"] = False
        if work_path:
            res["dual_view_note"] = "已接收工件表面图，当前未配置双视图部署权重，已回退单视图本地模型"
        return res

    # 无权重时的降级做法：用灰度梯度能量粗估磨损程度，只用于联调，不作依据
    import numpy as np

    with Image.open(path) as im:
        g = np.asarray(im.convert("L").resize((224, 224)), dtype=float)
    gy, gx = np.gradient(g)
    energy = float((gx ** 2 + gy ** 2).mean())
    if energy < 80:
        level, conf = "轻微", 0.55
    elif energy < 220:
        level, conf = "中等", 0.5
    else:
        level, conf = "严重", 0.5
    res = _format_pred(level, conf, "heuristic-fallback")
    res["dual_view_used"] = False
    return res


def predict_image(path: str) -> dict:
    """向后兼容的单图推理入口（供离线验证脚本直接调用本地模型）。"""
    return predict_local(path, work_path=None)
