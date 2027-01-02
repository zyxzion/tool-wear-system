"""第 3 层云端 OpenAI 兼容视觉大模型（VLM）适配器。

仅使用 Python 标准库 urllib + base64 发起视觉推理请求，支持通义 Qwen-VL /
智谱 GLM-4V-Flash / 硅基流动 / Gemini OpenAI 兼容端点任意切换。
所有凭据均从环境变量读取（本地 deploy.local.bat 配置，严禁入库或打印）。
"""
import base64
import json
import os
import re
import time
import urllib.error
import urllib.request
from io import BytesIO
from typing import Optional

from PIL import Image

from .. import config as cfg

VALID_LEVELS = {"轻微", "中等", "严重", "无法识别"}
TRANSIENT_HTTP_CODES = {429, 500, 502, 503, 504}

_SYSTEM_PROMPT = (
    "你是 CNC 金属切削刀具磨损视觉检测专家。请严格根据输入图片判断是否属于切削刀具"
    "（含铣刀、钻头、车刀片、镗刀等），以及后刀面/切削刃磨损等级。\n"
    "若图片明显不是刀具或与金属切削无关，请设 is_tool=false 且 wear_level=\"无法识别\"。\n"
    "否则将磨损程度归类为：\"轻微\"（刃口清晰无明显磨耗带）、\"中等\"（出现稳定磨损带或轻度崩刃）、"
    "或 \"严重\"（显著宽磨损带、崩刃缺口、烧伤或磨钝）。\n"
    "仅输出一个 JSON 对象，不要附加 markdown 或多余文字，字段如下：\n"
    "{\"is_tool\": true/false, \"wear_level\": \"轻微|中等|严重|无法识别\", "
    "\"confidence\": 0.0~1.0, \"reason\": \"25~60字中文视觉依据\"}"
)


def _vlm_settings():
    base = (os.environ.get("VLM_API_BASE") or cfg.VLM_API_BASE or "").strip()
    key = (os.environ.get("VLM_API_KEY") or cfg.VLM_API_KEY or "").strip()
    model = (os.environ.get("VLM_MODEL") or cfg.VLM_MODEL or "").strip()
    timeout = float(os.environ.get("VLM_TIMEOUT_SEC") or cfg.VLM_TIMEOUT_SEC or 15)
    return base, key, model, timeout


def _vlm_retry_settings():
    raw_retries = os.environ.get("VLM_MAX_RETRIES")
    raw_backoff = os.environ.get("VLM_RETRY_BACKOFF_S")
    max_retries = int(raw_retries) if raw_retries is not None else int(getattr(cfg, "VLM_MAX_RETRIES", 2))
    backoff_s = float(raw_backoff) if raw_backoff is not None else float(getattr(cfg, "VLM_RETRY_BACKOFF_S", 0.4))
    return max(0, max_retries), max(0.0, backoff_s)


def is_vlm_configured() -> bool:
    base, key, model, _ = _vlm_settings()
    return bool(base and key and model)


def _encode_image_b64(path: str, max_side: int = 1024) -> str:
    with Image.open(path) as im:
        im_rgb = im.convert("RGB")
        w, h = im_rgb.size
        scale = max(w, h) / float(max_side)
        if scale > 1.0:
            im_rgb = im_rgb.resize((max(1, int(w / scale)), max(1, int(h / scale))), Image.BILINEAR)
        buf = BytesIO()
        im_rgb.save(buf, format="JPEG", quality=85)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _parse_vlm_json(text: str) -> dict:
    raw = (text or "").strip()
    if raw.startswith("```"):
        raw = re.sub(r"^```[a-zA-Z]*\s*", "", raw)
        raw = re.sub(r"\s*```$", "", raw)
    m = re.search(r"\{.*\}", raw, flags=re.S)
    if not m:
        raise ValueError("VLM 响应中未包含 JSON 对象")
    obj = json.loads(m.group(0))
    is_tool = bool(obj.get("is_tool", True))
    level = str(obj.get("wear_level", "无法识别")).strip()
    if not is_tool or level not in VALID_LEVELS:
        level = "无法识别"
    conf = float(obj.get("confidence", 0.7 if is_tool else 0.9))
    conf = max(0.0, min(1.0, conf))
    reason = str(obj.get("reason", "")).strip() or "视觉大模型已完成图像分析"
    return {"is_tool": is_tool, "wear_level": level, "confidence": round(conf, 4), "reason": reason}


def call_vlm(image_path: str, work_path: Optional[str] = None, context_hint: str = "") -> dict:
    """调用云端 OpenAI 兼容视觉大模型；未配置或网络/解析异常时安全返回 ok=False。"""
    base, key, model, timeout = _vlm_settings()
    if not (base and key and model):
        return {"ok": False, "error": "VLM_NOT_CONFIGURED", "attempts": 0}

    max_retries, backoff_s = _vlm_retry_settings()

    user_text = "请识别该刀具图片的磨损状态（仅输出 JSON）。"
    if context_hint:
        user_text += f" 参考上下文：{context_hint}。"
    content = [{"type": "text", "text": user_text}, {"type": "image_url", "image_url": {"url": _encode_image_b64(image_path)}}]
    if work_path and os.path.exists(work_path):
        content.append({"type": "text", "text": "补充附图为对应工件表面显微图像，请协同参考："})
        content.append({"type": "image_url", "image_url": {"url": _encode_image_b64(work_path)}})

    payload = {
        "model": model,
        "temperature": 0.1,
        "max_tokens": 512,
        "messages": [
            {"role": "system", "content": _SYSTEM_PROMPT},
            {"role": "user", "content": content},
        ],
    }
    # DeepSeek flash 默认开启思考模式，关闭 thinking 避免 reasoning_content 耗尽输出配额并降低延迟
    if "deepseek" in base.lower() or "deepseek" in model.lower():
        payload["thinking"] = {"type": "disabled"}
    url = base.rstrip("/") + "/chat/completions"
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {key}",
        },
        method="POST",
    )

    last_error = "VLM_ERROR:Unknown"
    for attempt in range(1, max_retries + 2):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                body = json.loads(resp.read().decode("utf-8", errors="replace"))
            msg_content = body["choices"][0]["message"]["content"]
            parsed = _parse_vlm_json(msg_content)
            parsed["ok"] = True
            parsed["model"] = f"vlm:{model}"
            parsed["attempts"] = attempt
            return parsed
        except urllib.error.HTTPError as exc:
            last_error = f"VLM_HTTP_{exc.code}"
            if exc.code in TRANSIENT_HTTP_CODES and attempt <= max_retries:
                if backoff_s > 0:
                    time.sleep(backoff_s * (2 ** (attempt - 1)))
                continue
            return {"ok": False, "error": last_error, "attempts": attempt}
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            last_error = f"VLM_ERROR:{type(exc).__name__}"
            if attempt <= max_retries:
                if backoff_s > 0:
                    time.sleep(backoff_s * (2 ** (attempt - 1)))
                continue
            return {"ok": False, "error": last_error, "attempts": attempt}
        except Exception as exc:
            return {"ok": False, "error": f"VLM_ERROR:{type(exc).__name__}", "attempts": attempt}

    return {"ok": False, "error": last_error, "attempts": max_retries + 1}
