# -*- coding: utf-8 -*-
"""Phase 2 三层自动降级识别管道 + 可选双视图上传离线测试（纯 CPU）。

验证 6 条核心路由与边界守卫：
  1. 第 1 层 non_tool 拒识（纯色图 / 非刀具图表）→ 无法识别，且绝不误触发「待更换」告警
  2. 第 1 层 macro_tool + VLM 可用（Mock）→ 跳过第 2 层，第 3 层增强判定 + 中文依据
  3. 第 1 层 macro_tool + VLM 离线/未配置 → 优雅降级为「建议人工复核 + degrade_reason」
  4. 第 2 层 microscope_tool 高置信 → 真实 CLIP + 本地 ResNet18 集成「自动判定」
  5. 第 2 层 microscope_tool 低置信 + VLM 可用（Mock）→ 附带本地结果并进第 3 层复核
  6. 第 2 层 microscope_tool 低置信 + VLM 离线 → 保留本地概率并优雅降级
  7. 可选 work_file 上传：合法双图留痕与回退提示；非法 work_file 拦截且磁盘零残留
"""
import glob
import io
import os
import sys
import tempfile

from PIL import Image, ImageDraw

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TMP = tempfile.mkdtemp(prefix="bishe_phase2_test_")
os.environ["DATABASE_URL"] = "sqlite:///" + os.path.join(TMP, "phase2_test.db").replace("\\", "/")
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.pop("VLM_API_BASE", None)
os.environ.pop("VLM_API_KEY", None)
os.environ.pop("VLM_MODEL", None)

sys.path.insert(0, os.path.join(ROOT, "backend"))

import app.config as cfg  # noqa: E402
cfg.UPLOAD_DIR = TMP
cfg.VLM_API_BASE = ""
cfg.VLM_API_KEY = ""
cfg.VLM_MODEL = ""

from app.database import Base, SessionLocal, engine  # noqa: E402
Base.metadata.create_all(engine)
import seed  # noqa: E402
seed.run()

import app.routers.records as rec_mod  # noqa: E402
rec_mod.UPLOAD_DIR = TMP

from fastapi.testclient import TestClient  # noqa: E402
from app.main import app  # noqa: E402
from app.models import Alert, Tool  # noqa: E402
from app.services import cnn_infer, ood_gate, vlm_client  # noqa: E402

client = TestClient(app)
ADMIN = client.post("/api/auth/login", json={"username": "admin", "password": "admin123"})
assert ADMIN.status_code == 200
H = {"Authorization": "Bearer " + ADMIN.json()["token"]}


def _make_blank_png():
    buf = io.BytesIO()
    Image.new("RGB", (96, 96), (120, 120, 120)).save(buf, format="PNG")
    return buf.getvalue()


def _make_chart_png():
    im = Image.new("RGB", (320, 240), (255, 255, 255))
    dr = ImageDraw.Draw(im)
    dr.rectangle([16, 16, 304, 224], outline=(0, 0, 0), width=2)
    dr.line([(30, 200), (100, 140), (180, 160), (270, 50)], fill=(20, 80, 210), width=4)
    dr.text((40, 24), "Sales Trend Chart", fill=(0, 0, 0))
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return buf.getvalue()


def _new_tool(code: str) -> int:
    r = client.post("/api/tools", json={"code": code, "rated_life_min": 1000}, headers=H)
    assert r.status_code == 200, r.text
    return r.json()["id"]


def test_vlm_json_parser():
    p1 = vlm_client._parse_vlm_json("```json\n{\"is_tool\": true, \"wear_level\": \"中等\", \"confidence\": 0.88, \"reason\": \"刃口微崩\"}\n```")
    assert p1["wear_level"] == "中等" and p1["confidence"] == 0.88
    p2 = vlm_client._parse_vlm_json("{\"is_tool\": false, \"wear_level\": \"严重\", \"confidence\": 0.99, \"reason\": \"一只猫\"}")
    assert p2["wear_level"] == "无法识别" and p2["is_tool"] is False


def test_layer1_non_tool_reject_and_no_alert():
    tid = _new_tool("P2-NONTOOL-1")
    for fname, raw in [("blank.png", _make_blank_png()), ("chart.png", _make_chart_png())]:
        r = client.post("/api/records/upload-image", data={"tool_id": str(tid)},
                        files={"file": (fname, raw, "image/png")}, headers=H)
        assert r.status_code == 200, r.text
        pred = r.json()["prediction"]
        assert pred["tier"] == 1
        assert pred["route"] == "layer1_reject_non_tool"
        assert pred["wear_level"] == "无法识别"
        assert pred["decision"] == "无法识别"
        assert pred["need_review"] is True
    db = SessionLocal()
    try:
        assert db.get(Tool, tid).status != "待更换"
        assert db.query(Alert).filter(Alert.tool_id == tid).count() == 0
    finally:
        db.close()


def test_layer1_macro_routes_with_and_without_vlm():
    tid = _new_tool("P2-MACRO-1")
    orig_gate = ood_gate.classify_domain
    orig_vlm = vlm_client.call_vlm
    img = _make_chart_png()
    try:
        ood_gate.classify_domain = lambda path: {
            "domain": "macro_tool",
            "scores": {"microscope_tool": 0.02, "macro_tool": 0.97, "non_tool": 0.01},
            "confidence": 0.97,
            "backend": "clip",
            "reason": "CLIP 判定为宏观视角刀具",
        }
        # 1) 离线/未配置 VLM → 优雅降级
        r1 = client.post("/api/records/upload-image", data={"tool_id": str(tid)},
                         files={"file": ("macro.png", img, "image/png")}, headers=H)
        assert r1.status_code == 200, r1.text
        p1 = r1.json()["prediction"]
        assert p1["tier"] == 1 and p1["route"] == "layer1_macro_degraded"
        assert p1["wear_level"] == "无法识别" and p1["decision"] == "建议人工复核"
        assert "degrade_reason" in p1

        # 2) Mock VLM 可用 → 第 3 层增强判定
        vlm_client.call_vlm = lambda path, work_path=None, context_hint="": {
            "ok": True, "is_tool": True, "wear_level": "中等",
            "confidence": 0.86, "reason": "宏观刃口存在稳定亮斑磨耗带，暂未崩缺",
            "model": "vlm:mock-qwen-vl",
        }
        r2 = client.post("/api/records/upload-image", data={"tool_id": str(tid)},
                         files={"file": ("macro.png", img, "image/png")}, headers=H)
        assert r2.status_code == 200, r2.text
        p2 = r2.json()["prediction"]
        assert p2["tier"] == 3 and p2["route"] == "layer3_vlm_macro"
        assert p2["wear_level"] == "中等" and p2["decision"] == "VLM 增强判定"
        assert p2["need_review"] is False and "磨耗带" in p2["vlm_reason"]
    finally:
        ood_gate.classify_domain = orig_gate
        vlm_client.call_vlm = orig_vlm


def test_layer2_microscope_real_and_lowconf_routes():
    # 找一张真实高置信 T10 显微图跑全真实第1+第2层链路
    t10_imgs = sorted(glob.glob(os.path.join(ROOT, "data", "wear_images", "T10", "严重", "*.jpg")))
    if not t10_imgs:
        t10_imgs = sorted(glob.glob(os.path.join(ROOT, "data", "wear_images", "T10", "轻微", "*.jpg")))
    assert t10_imgs, "缺少 T10 显微测试图"
    real_bytes = open(t10_imgs[0], "rb").read()
    tid = _new_tool("P2-MICRO-REAL")
    r_real = client.post("/api/records/upload-image", data={"tool_id": str(tid)},
                         files={"file": ("t10_real.jpg", real_bytes, "image/jpeg")}, headers=H)
    assert r_real.status_code == 200, r_real.text
    pr = r_real.json()["prediction"]
    assert pr["ood_gate"]["domain"] == "microscope_tool"
    assert pr["tier"] == 2
    assert pr["probabilities"] is not None

    # Mock 低置信分支：分别验证 VLM 复核与离线降级
    orig_gate = ood_gate.classify_domain
    orig_local = cnn_infer.predict_local
    orig_vlm = vlm_client.call_vlm
    try:
        ood_gate.classify_domain = lambda path: {
            "domain": "microscope_tool",
            "scores": {"microscope_tool": 0.91, "macro_tool": 0.09, "non_tool": 0.0},
            "confidence": 0.91, "backend": "clip", "reason": "显微图",
        }
        cnn_infer.predict_local = lambda path, work_path=None: {
            "wear_level": "中等", "confidence": 0.68, "model": "resnet18",
            "threshold": 0.95, "need_review": True, "decision": "建议人工复核",
            "probabilities": {"轻微": 0.12, "中等": 0.68, "严重": 0.20},
            "dual_view_used": False,
            **({"dual_view_note": "已接收工件表面图，当前未配置双视图部署权重，已回退单视图本地模型"} if work_path else {}),
        }
        # 1) 离线降级 + 附带 work_file
        r_deg = client.post(
            "/api/records/upload-image", data={"tool_id": str(tid)},
            files=[("file", ("micro.jpg", real_bytes, "image/jpeg")),
                   ("work_file", ("work.png", _make_chart_png(), "image/png"))],
            headers=H,
        )
        assert r_deg.status_code == 200, r_deg.text
        p_deg = r_deg.json()["prediction"]
        assert p_deg["tier"] == 2 and p_deg["route"] == "layer2_local_degraded"
        assert "dual_view_note" in p_deg and "degrade_reason" in p_deg
        assert r_deg.json()["work_image_path"] is not None

        # 2) VLM 复核低置信样本
        vlm_client.call_vlm = lambda path, work_path=None, context_hint="": {
            "ok": True, "is_tool": True, "wear_level": "中等",
            "confidence": 0.89, "reason": "结合工件表面振纹与刃口磨痕判定为稳定中等磨损",
            "model": "vlm:mock-qwen-vl",
        }
        r_vlm = client.post(
            "/api/records/upload-image", data={"tool_id": str(tid)},
            files=[("file", ("micro.jpg", real_bytes, "image/jpeg")),
                   ("work_file", ("work.png", _make_chart_png(), "image/png"))],
            headers=H,
        )
        assert r_vlm.status_code == 200, r_vlm.text
        p_vlm = r_vlm.json()["prediction"]
        assert p_vlm["tier"] == 3 and p_vlm["route"] == "layer3_vlm_lowconf"
        assert p_vlm["local_prediction"]["confidence"] == 0.68
        assert p_vlm["decision"] == "VLM 辅助复核"
    finally:
        ood_gate.classify_domain = orig_gate
        cnn_infer.predict_local = orig_local
        vlm_client.call_vlm = orig_vlm


def test_invalid_work_file_leaves_no_orphan_files():
    before = set(os.listdir(TMP))
    r = client.post(
        "/api/records/upload-image", data={"tool_id": "1"},
        files=[("file", ("ok.png", _make_blank_png(), "image/png")),
               ("work_file", ("bad.txt", b"not-image", "text/plain"))],
        headers=H,
    )
    assert r.status_code == 400, r.text
    assert set(os.listdir(TMP)) == before


if __name__ == "__main__":
    for fn in (
        test_vlm_json_parser,
        test_layer1_non_tool_reject_and_no_alert,
        test_layer1_macro_routes_with_and_without_vlm,
        test_layer2_microscope_real_and_lowconf_routes,
        test_invalid_work_file_leaves_no_orphan_files,
    ):
        fn()
        print("PASS:", fn.__name__)
    print("ALL PHASE 2 TESTS PASSED")
