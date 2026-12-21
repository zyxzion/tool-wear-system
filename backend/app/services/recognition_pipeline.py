"""三层自动降级识别管道总控（CLIP 域路由 → 本地专精模型 → 云端 VLM）。

路由策略：
  1. 第 1 层（本地 CLIP）：
     - non_tool        → 直接拒识「无法识别」，不触发换刀告警。
     - macro_tool      → 跳过显微专精模型，转第 3 层 VLM 判别；离线/未配置则降级转人工。
     - microscope_tool → 进入第 2 层本地专精模型（可选双视图）。
  2. 第 2 层（本地专精模型）：
     - confidence ≥ τ（默认 0.95）→ 直接「自动判定」。
     - confidence < τ → 转第 3 层 VLM 复核；离线/未配置则保留本地概率与人工复核结论。
  3. 第 3 层（OpenAI 兼容 VLM）：
     - 对宏观刀具或显微边界疑难图给出磨损判定与中文视觉依据。
"""
from typing import Optional

from ..config import REVIEW_CONFIDENCE_THRESHOLD
from . import cnn_infer, ood_gate, vlm_client


def predict_image(path: str, work_path: Optional[str] = None) -> dict:
    gate = ood_gate.classify_domain(path)
    domain = gate["domain"]

    if domain == "non_tool":
        return {
            "wear_level": "无法识别",
            "confidence": gate["confidence"],
            "model": "clip-ood-gate",
            "threshold": REVIEW_CONFIDENCE_THRESHOLD,
            "need_review": True,
            "decision": "无法识别",
            "tier": 1,
            "route": "layer1_reject_non_tool",
            "ood_gate": gate,
            "vlm_reason": gate["reason"],
            "dual_view_used": False,
        }

    if domain == "macro_tool":
        vlm = vlm_client.call_vlm(path, work_path=work_path, context_hint="第1层判定为宏观视角刀具照片")
        if vlm.get("ok"):
            wl = vlm["wear_level"]
            conf = float(vlm["confidence"])
            if wl == "无法识别":
                decision, need_review, route = "无法识别", True, "layer3_vlm_reject"
            elif conf < 0.70:
                decision, need_review, route = "建议人工复核", True, "layer3_vlm_macro"
            else:
                decision, need_review, route = "VLM 增强判定", False, "layer3_vlm_macro"
            return {
                "wear_level": wl,
                "confidence": conf,
                "model": vlm["model"],
                "threshold": REVIEW_CONFIDENCE_THRESHOLD,
                "need_review": need_review,
                "decision": decision,
                "tier": 3,
                "route": route,
                "ood_gate": gate,
                "vlm_reason": vlm["reason"],
                "dual_view_used": False,
            }

        return {
            "wear_level": "无法识别",
            "confidence": gate["confidence"],
            "model": "clip-ood-gate",
            "threshold": REVIEW_CONFIDENCE_THRESHOLD,
            "need_review": True,
            "decision": "建议人工复核",
            "tier": 1,
            "route": "layer1_macro_degraded",
            "ood_gate": gate,
            "degrade_reason": (
                "检测到普通/宏观视角刀具照片，本地专精模型仅适用于显微刃口视角；"
                f"当前未配置云端 VLM 或网络不可用（{vlm.get('error', 'offline')}），已自动降级为建议人工复核。"
            ),
            "dual_view_used": False,
        }

    # domain == "microscope_tool"：进入第 2 层本地专精模型
    local = cnn_infer.predict_local(path, work_path=work_path)
    dual = bool(local.get("dual_view_used"))
    if not local.get("need_review"):
        local["tier"] = 2
        local["route"] = "layer2_local_dual_auto" if dual else "layer2_local_auto"
        local["ood_gate"] = gate
        return local

    hint = (
        f"第2层显微专精模型({local.get('model')})预测「{local.get('wear_level')}」，"
        f"置信度={local.get('confidence')} 低于阈值 {local.get('threshold')}"
    )
    vlm = vlm_client.call_vlm(path, work_path=work_path, context_hint=hint)
    if vlm.get("ok"):
        wl = vlm["wear_level"]
        conf = float(vlm["confidence"])
        need_review = (wl == "无法识别") or (conf < 0.75)
        decision = "无法识别" if wl == "无法识别" else ("建议人工复核" if need_review else "VLM 辅助复核")
        out = {
            "wear_level": wl,
            "confidence": conf,
            "model": vlm["model"],
            "threshold": REVIEW_CONFIDENCE_THRESHOLD,
            "need_review": need_review,
            "decision": decision,
            "tier": 3,
            "route": "layer3_vlm_lowconf",
            "ood_gate": gate,
            "local_prediction": {
                "wear_level": local.get("wear_level"),
                "confidence": local.get("confidence"),
                "model": local.get("model"),
                "probabilities": local.get("probabilities"),
            },
            "probabilities": local.get("probabilities"),
            "vlm_reason": vlm["reason"],
            "dual_view_used": dual,
        }
        if "dual_view_note" in local:
            out["dual_view_note"] = local["dual_view_note"]
        return out

    local["tier"] = 2
    local["route"] = "layer2_local_dual_degraded" if dual else "layer2_local_degraded"
    local["ood_gate"] = gate
    local["degrade_reason"] = (
        f"本地模型置信度低于阈值（τ={local.get('threshold')}），"
        f"云端 VLM 未配置或不可用（{vlm.get('error', 'offline')}），已自动降级为「置信度 + 建议人工复核」。"
    )
    return local
