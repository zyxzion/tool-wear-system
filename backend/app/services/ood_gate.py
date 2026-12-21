"""第 1 层域外三路路由（本地 CPU CLIP 零样本识别，永不依赖外部网络）。

将上传图像在毫秒～百毫秒级分为三域：
  - microscope_tool : 显微后刀面/刃口近景图像 → 放行进第 2 层本地专精模型
  - macro_tool      : 普通相机/宏观整刀或刀片照片 → 跳过显微 CNN，交第 3 层 VLM（离线转人工）
  - non_tool        : 与刀具无关图像或空白纯色图 → 直接拒识「无法识别」，防止硬判误报

设计约束：
- 严格固定运行在 CPU（device="cpu"），不抢占 GPU 显存。
- 文本特征原型在首次加载时一次性预计算并归一化缓存。
- 若本机无 CLIP 缓存且离线加载失败，自动退回 fallback-passthrough，不阻塞系统主流程。
"""
import os
import threading
from typing import Dict, List

import numpy as np
from PIL import Image

from ..config import OOD_CLIP_MODEL, OOD_GATE_ENABLED, OOD_MACRO_THRESHOLD, OOD_NON_TOOL_THRESHOLD

_LOCK = threading.Lock()
_LOADED = False
_CLIP_MODEL = None
_CLIP_PROC = None
_GROUP_PROTOS = None  # shape: (3, D)
_CLIP_ERR = None

_GROUP_ORDER = ("microscope_tool", "macro_tool", "non_tool")
_GROUP_PROMPTS: Dict[str, List[str]] = {
    "microscope_tool": [
        "a high magnification optical microscope close-up photo of a worn metal milling cutter cutting edge",
        "a metallographic microscope image showing flank wear scar along a horizontal metallic tool edge",
        "close-up industrial microscopy image of machined metal tool flank wear surface and bright edge line",
        "microscopic flank wear land on a carbide milling tool tip under coaxial illumination",
    ],
    "macro_tool": [
        "a studio or workshop macro photograph of a whole CNC end mill cutter, drill bit, or carbide insert",
        "a regular camera photo showing an indexable carbide insert or milling cutter holder on a table or machine",
        "a handheld or product photograph of metallic CNC cutting tools, flutes, or boring bars",
        "a workshop photo of a lathe cutting tool or milling spindle holding a cutter",
    ],
    "non_tool": [
        "a natural landscape, animal, cat, dog, flower, person, portrait, or food photo",
        "a screenshot of text document, webpage, user interface, table, or code editor",
        "a statistical chart, line graph, plot diagram, or pure geometric illustration",
        "a blank, solid color, random noise, or everyday household object unrelated to metal machining",
    ],
}


def _gate_enabled() -> bool:
    v = os.environ.get("OOD_GATE_ENABLED")
    if v is not None:
        return v.lower() not in ("0", "false", "no")
    return bool(OOD_GATE_ENABLED)


def _ensure_clip_loaded():
    global _LOADED, _CLIP_MODEL, _CLIP_PROC, _GROUP_PROTOS, _CLIP_ERR
    if _LOADED:
        return _CLIP_MODEL is not None
    with _LOCK:
        if _LOADED:
            return _CLIP_MODEL is not None
        try:
            import torch
            from transformers import CLIPModel, CLIPProcessor

            model_id = os.environ.get("OOD_CLIP_MODEL", OOD_CLIP_MODEL)
            proc = CLIPProcessor.from_pretrained(model_id)
            model = CLIPModel.from_pretrained(model_id).to("cpu").eval()

            protos = []
            with torch.no_grad():
                for gname in _GROUP_ORDER:
                    inputs = proc(text=_GROUP_PROMPTS[gname], return_tensors="pt", padding=True)
                    txt_feat = model.get_text_features(**inputs)
                    if not isinstance(txt_feat, torch.Tensor):
                        txt_feat = txt_feat.pooler_output
                    txt_feat = txt_feat / txt_feat.norm(dim=-1, keepdim=True)
                    proto = txt_feat.mean(dim=0, keepdim=True)
                    proto = proto / proto.norm(dim=-1, keepdim=True)
                    protos.append(proto)
            _CLIP_PROC = proc
            _CLIP_MODEL = model
            _GROUP_PROTOS = torch.cat(protos, dim=0)  # (3, D)
            _CLIP_ERR = None
        except Exception as exc:
            _CLIP_MODEL = None
            _CLIP_PROC = None
            _GROUP_PROTOS = None
            _CLIP_ERR = str(exc)
        finally:
            _LOADED = True
        return _CLIP_MODEL is not None


def _is_blank_or_solid(img: Image.Image) -> bool:
    arr = np.asarray(img.convert("L").resize((96, 96)), dtype=np.float32)
    return float(arr.std()) < 3.0


def classify_domain(image_path: str) -> dict:
    """对输入图片做第 1 层域路由判定。"""
    with Image.open(image_path) as im:
        im_rgb = im.convert("RGB")
        if _is_blank_or_solid(im_rgb):
            return {
                "domain": "non_tool",
                "scores": {"microscope_tool": 0.0, "macro_tool": 0.0, "non_tool": 1.0},
                "confidence": 1.0,
                "backend": "pixel-std-guard",
                "reason": "图像内容近似纯色或空白，非有效刀具图像",
            }
        if not _gate_enabled():
            return {
                "domain": "microscope_tool",
                "scores": {"microscope_tool": 1.0, "macro_tool": 0.0, "non_tool": 0.0},
                "confidence": 1.0,
                "backend": "gate-disabled",
                "reason": "第 1 层域外网关已关闭，直接进入第 2 层本地模型",
            }
        if not _ensure_clip_loaded():
            return {
                "domain": "microscope_tool",
                "scores": {"microscope_tool": 1.0, "macro_tool": 0.0, "non_tool": 0.0},
                "confidence": 0.5,
                "backend": "fallback-passthrough",
                "reason": f"CLIP 模型未就绪（{_CLIP_ERR or 'unavailable'}），已降级放行至第 2 层",
            }

        import torch

        inputs = _CLIP_PROC(images=im_rgb, return_tensors="pt")
        with torch.no_grad():
            img_feat = _CLIP_MODEL.get_image_features(**inputs)
            if not isinstance(img_feat, torch.Tensor):
                img_feat = img_feat.pooler_output
            img_feat = img_feat / img_feat.norm(dim=-1, keepdim=True)
            scale = float(_CLIP_MODEL.logit_scale.exp().clamp(max=100.0).item())
            logits = scale * (img_feat @ _GROUP_PROTOS.T)
            probs = torch.softmax(logits, dim=-1)[0].cpu().numpy()

    scores = {name: round(float(probs[i]), 4) for i, name in enumerate(_GROUP_ORDER)}
    non_thr = float(os.environ.get("OOD_NON_TOOL_THRESHOLD", OOD_NON_TOOL_THRESHOLD))
    macro_thr = float(os.environ.get("OOD_MACRO_THRESHOLD", OOD_MACRO_THRESHOLD))
    top_idx = int(np.argmax(probs))
    top_domain = _GROUP_ORDER[top_idx]

    if scores["non_tool"] >= non_thr or top_domain == "non_tool":
        domain = "non_tool"
        reason = f"CLIP 判定为非刀具或无关图像（non_tool={scores['non_tool']:.2f}）"
    elif scores["macro_tool"] >= macro_thr or top_domain == "macro_tool":
        domain = "macro_tool"
        reason = f"CLIP 判定为普通/宏观视角刀具照片（macro_tool={scores['macro_tool']:.2f}）"
    else:
        domain = "microscope_tool"
        reason = f"CLIP 判定为显微刃口视角刀具图像（microscope_tool={scores['microscope_tool']:.2f}）"

    return {
        "domain": domain,
        "scores": scores,
        "confidence": round(float(scores[domain]), 4),
        "backend": "clip",
        "reason": reason,
    }
