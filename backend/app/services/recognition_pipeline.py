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
import math
import threading
import time
import uuid
from collections import deque
from typing import Optional

from ..config import REVIEW_CONFIDENCE_THRESHOLD
from . import cnn_infer, ood_gate, vlm_client

_TELEMETRY_WINDOW = 200
_TELEMETRY_LOCK = threading.Lock()
_TELEMETRY = deque(maxlen=_TELEMETRY_WINDOW)


def _ms(t0: float, t1: float) -> float:
    return round(max(0.0, (t1 - t0) * 1000.0), 2)


def _percentile(values, pct: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    idx = max(0, min(len(s) - 1, math.ceil(pct * len(s)) - 1))
    return round(float(s[idx]), 2)


def _finalize(result: dict, trace_id: str, timings_ms: dict) -> dict:
    result["trace_id"] = trace_id
    result["timings_ms"] = dict(timings_ms)
    route = str(result.get("route") or "unknown")
    entry = {
        "trace_id": trace_id,
        "tier": result.get("tier"),
        "route": route,
        "degraded": route.endswith("_degraded"),
        "need_review": bool(result.get("need_review")),
        "timings_ms": dict(timings_ms),
    }
    with _TELEMETRY_LOCK:
        _TELEMETRY.append(entry)
    return result


def reset_pipeline_telemetry() -> None:
    with _TELEMETRY_LOCK:
        _TELEMETRY.clear()


def get_pipeline_telemetry() -> dict:
    with _TELEMETRY_LOCK:
        items = list(_TELEMETRY)
    n = len(items)
    route_dist = {}
    tier_dist = {}
    degraded_count = 0
    review_count = 0
    totals, oods, locals_, vlms = [], [], [], []
    for it in items:
        r = it["route"]
        route_dist[r] = route_dist.get(r, 0) + 1
        tkey = str(it["tier"])
        tier_dist[tkey] = tier_dist.get(tkey, 0) + 1
        if it["degraded"]:
            degraded_count += 1
        if it["need_review"]:
            review_count += 1
        tm = it["timings_ms"]
        totals.append(tm.get("total_ms", 0.0))
        oods.append(tm.get("ood_ms", 0.0))
        locals_.append(tm.get("local_ms", 0.0))
        vlms.append(tm.get("vlm_ms", 0.0))
    return {
        "window_size": _TELEMETRY_WINDOW,
        "sample_count": n,
        "route_dist": route_dist,
        "tier_dist": tier_dist,
        "degraded_count": degraded_count,
        "degraded_rate": round(degraded_count / n, 4) if n else 0.0,
        "review_count": review_count,
        "review_rate": round(review_count / n, 4) if n else 0.0,
        "latency_ms": {
            "avg": round(sum(totals) / n, 2) if n else 0.0,
            "p50": _percentile(totals, 0.50),
            "p95": _percentile(totals, 0.95),
            "ood_avg": round(sum(oods) / n, 2) if n else 0.0,
            "local_avg": round(sum(locals_) / n, 2) if n else 0.0,
            "vlm_avg": round(sum(vlms) / n, 2) if n else 0.0,
        },
    }


def predict_image(path: str, work_path: Optional[str] = None) -> dict:
    trace_id = uuid.uuid4().hex[:12]
    t_start = time.perf_counter()
    ood_ms = 0.0
    local_ms = 0.0
    vlm_ms = 0.0

    def _finish(res: dict) -> dict:
        return _finalize(res, trace_id, {
            "ood_ms": ood_ms,
            "local_ms": local_ms,
            "vlm_ms": vlm_ms,
            "total_ms": _ms(t_start, time.perf_counter()),
        })

    t0 = time.perf_counter()
    gate = ood_gate.classify_domain(path)
    ood_ms = _ms(t0, time.perf_counter())
    domain = gate["domain"]

    if domain == "non_tool":
        return _finish({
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
        })

    if domain == "macro_tool":
        t_vlm = time.perf_counter()
        vlm = vlm_client.call_vlm(path, work_path=work_path, context_hint="第1层判定为宏观视角刀具照片")
        vlm_ms = _ms(t_vlm, time.perf_counter())
        if vlm.get("ok"):
            wl = vlm["wear_level"]
            conf = float(vlm["confidence"])
            if wl == "无法识别":
                decision, need_review, route = "无法识别", True, "layer3_vlm_reject"
            elif conf < 0.70:
                decision, need_review, route = "建议人工复核", True, "layer3_vlm_macro"
            else:
                decision, need_review, route = "VLM 增强判定", False, "layer3_vlm_macro"
            return _finish({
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
            })

        return _finish({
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
        })

    # domain == "microscope_tool"：进入第 2 层本地专精模型
    t_loc = time.perf_counter()
    local = cnn_infer.predict_local(path, work_path=work_path)
    local_ms = _ms(t_loc, time.perf_counter())
    dual = bool(local.get("dual_view_used"))
    if not local.get("need_review"):
        local["tier"] = 2
        local["route"] = "layer2_local_dual_auto" if dual else "layer2_local_auto"
        local["ood_gate"] = gate
        return _finish(local)

    hint = (
        f"第2层显微专精模型({local.get('model')})预测「{local.get('wear_level')}」，"
        f"置信度={local.get('confidence')} 低于阈值 {local.get('threshold')}"
    )
    t_vlm = time.perf_counter()
    vlm = vlm_client.call_vlm(path, work_path=work_path, context_hint=hint)
    vlm_ms = _ms(t_vlm, time.perf_counter())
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
        return _finish(out)

    local["tier"] = 2
    local["route"] = "layer2_local_dual_degraded" if dual else "layer2_local_degraded"
    local["ood_gate"] = gate
    local["degrade_reason"] = (
        f"本地模型置信度低于阈值（τ={local.get('threshold')}），"
        f"云端 VLM 未配置或不可用（{vlm.get('error', 'offline')}），已自动降级为「置信度 + 建议人工复核」。"
    )
    return _finish(local)
