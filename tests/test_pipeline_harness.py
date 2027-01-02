# -*- coding: utf-8 -*-
"""三层识别管道 Harness / 可观测性 / VLM 重试离线回归测试（无 GPU / 无 torch / 无外网）。

覆盖：
  1. 全部 6 条核心路由均返回 12 位 trace_id 与逐层 timings_ms，并正确计入滚动窗口遥测
  2. VLM 瞬时 HTTP 503 触发有界指数退避重试并成功（attempts=2）；持续超时耗尽重试后安全降级，不误报
  3. _parse_vlm_json 畸形 JSON 抛 ValueError、置信度越界钳制 [0,1]、非法等级/非刀具安全归为「无法识别」
  4. GET /api/pipeline-metrics 未鉴权返回 401，鉴权后准确返回路由分布、降级率、人工复核率与延迟统计

运行：
  pytest -v tests/test_pipeline_harness.py
  python tests/test_pipeline_harness.py
"""
import io
import json
import os
import sys
import tempfile
import urllib.error

from fastapi.testclient import TestClient

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TMP = tempfile.mkdtemp(prefix="bishe_harness_test_")
os.environ["DATABASE_URL"] = "sqlite:///" + os.path.join(TMP, "harness_test.db").replace("\\", "/")
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["VLM_MAX_RETRIES"] = "2"
os.environ["VLM_RETRY_BACKOFF_S"] = "0.0"

sys.path.insert(0, os.path.join(ROOT, "backend"))

import app.config as cfg  # noqa: E402
cfg.UPLOAD_DIR = TMP
cfg.VLM_MAX_RETRIES = 2
cfg.VLM_RETRY_BACKOFF_S = 0.0

from app.database import Base, engine  # noqa: E402
Base.metadata.create_all(engine)
import seed  # noqa: E402
seed.run()

from app.main import app  # noqa: E402
from app.services import cnn_infer, ood_gate, recognition_pipeline, vlm_client  # noqa: E402

client = TestClient(app)


def _assert_trace_and_timings(res: dict):
    tid = res.get("trace_id")
    assert isinstance(tid, str) and len(tid) == 12, f"invalid trace_id: {tid!r}"
    tm = res.get("timings_ms")
    assert isinstance(tm, dict)
    for k in ("ood_ms", "local_ms", "vlm_ms", "total_ms"):
        assert k in tm and isinstance(tm[k], (int, float)) and tm[k] >= 0, f"bad timing {k}: {tm}"


def test_all_six_routes_trace_and_telemetry():
    recognition_pipeline.reset_pipeline_telemetry()
    orig_gate = ood_gate.classify_domain
    orig_local = cnn_infer.predict_local
    orig_vlm = vlm_client.call_vlm
    try:
        # 1) layer1_reject_non_tool
        ood_gate.classify_domain = lambda p: {
            "domain": "non_tool", "confidence": 0.96, "reason": "非刀具",
        }
        r1 = recognition_pipeline.predict_image("fake.png")
        assert r1["route"] == "layer1_reject_non_tool" and r1["tier"] == 1
        _assert_trace_and_timings(r1)

        # 2) layer1_macro_degraded
        ood_gate.classify_domain = lambda p: {
            "domain": "macro_tool", "confidence": 0.88, "reason": "宏观刀具",
        }
        vlm_client.call_vlm = lambda p, work_path=None, context_hint="": {
            "ok": False, "error": "VLM_NOT_CONFIGURED", "attempts": 0,
        }
        r2 = recognition_pipeline.predict_image("fake.png")
        assert r2["route"] == "layer1_macro_degraded" and r2["tier"] == 1
        _assert_trace_and_timings(r2)

        # 3) layer3_vlm_macro
        vlm_client.call_vlm = lambda p, work_path=None, context_hint="": {
            "ok": True, "is_tool": True, "wear_level": "中等",
            "confidence": 0.87, "reason": "宏观刃口磨损带明显", "model": "vlm:mock",
        }
        r3 = recognition_pipeline.predict_image("fake.png")
        assert r3["route"] == "layer3_vlm_macro" and r3["tier"] == 3 and not r3["need_review"]
        _assert_trace_and_timings(r3)

        # 4) layer2_local_auto
        ood_gate.classify_domain = lambda p: {
            "domain": "microscope_tool", "confidence": 0.93, "reason": "显微刀具",
        }
        cnn_infer.predict_local = lambda p, work_path=None: {
            "wear_level": "轻微", "confidence": 0.98, "model": "resnet18-e3",
            "threshold": 0.95, "need_review": False, "decision": "自动判定",
            "probabilities": {"轻微": 0.98, "中等": 0.01, "严重": 0.01},
            "dual_view_used": False,
        }
        r4 = recognition_pipeline.predict_image("fake.png")
        assert r4["route"] == "layer2_local_auto" and r4["tier"] == 2
        _assert_trace_and_timings(r4)

        # 5) layer3_vlm_lowconf
        cnn_infer.predict_local = lambda p, work_path=None: {
            "wear_level": "中等", "confidence": 0.62, "model": "resnet18-e3",
            "threshold": 0.95, "need_review": True, "decision": "建议人工复核",
            "probabilities": {"轻微": 0.15, "中等": 0.62, "严重": 0.23},
            "dual_view_used": False,
        }
        vlm_client.call_vlm = lambda p, work_path=None, context_hint="": {
            "ok": True, "is_tool": True, "wear_level": "严重",
            "confidence": 0.85, "reason": "疑似崩刃缺口", "model": "vlm:mock",
        }
        r5 = recognition_pipeline.predict_image("fake.png")
        assert r5["route"] == "layer3_vlm_lowconf" and r5["tier"] == 3
        _assert_trace_and_timings(r5)

        # 6) layer2_local_degraded
        vlm_client.call_vlm = lambda p, work_path=None, context_hint="": {
            "ok": False, "error": "VLM_ERROR:TimeoutError", "attempts": 3,
        }
        r6 = recognition_pipeline.predict_image("fake.png")
        assert r6["route"] == "layer2_local_degraded" and r6["tier"] == 2 and r6["need_review"]
        _assert_trace_and_timings(r6)

        tel = recognition_pipeline.get_pipeline_telemetry()
        assert tel["sample_count"] == 6
        assert tel["degraded_count"] == 2
        assert tel["review_count"] == 3
        assert tel["degraded_rate"] == round(2 / 6, 4)
        assert tel["review_rate"] == round(3 / 6, 4)
        assert set(tel["route_dist"].keys()) == {
            "layer1_reject_non_tool",
            "layer1_macro_degraded",
            "layer3_vlm_macro",
            "layer2_local_auto",
            "layer3_vlm_lowconf",
            "layer2_local_degraded",
        }
        assert tel["latency_ms"]["p95"] >= tel["latency_ms"]["p50"] >= 0.0
    finally:
        ood_gate.classify_domain = orig_gate
        cnn_infer.predict_local = orig_local
        vlm_client.call_vlm = orig_vlm


def test_vlm_retry_transient_503_and_timeout_degrade():
    orig_urlopen = vlm_client.urllib.request.urlopen
    orig_encode = vlm_client._encode_image_b64
    orig_env = {k: os.environ.get(k) for k in ("VLM_API_BASE", "VLM_API_KEY", "VLM_MODEL")}
    try:
        os.environ["VLM_API_BASE"] = "https://mock.vlm.local/v1"
        os.environ["VLM_API_KEY"] = "test-key"
        os.environ["VLM_MODEL"] = "mock-vl"
        vlm_client._encode_image_b64 = lambda p, max_side=1024: "data:image/jpeg;base64,AA=="

        # 第一次 503，第二次成功
        calls = {"n": 0}

        class _FakeResp:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def read(self):
                return json.dumps({
                    "choices": [{"message": {"content": '{"is_tool": true, "wear_level": "中等", "confidence": 0.91, "reason": "重试成功"}'}}]
                }).encode("utf-8")

        def _flaky_urlopen(req, timeout=15):
            calls["n"] += 1
            if calls["n"] == 1:
                raise urllib.error.HTTPError(req.full_url, 503, "Service Unavailable", {}, io.BytesIO(b"busy"))
            return _FakeResp()

        vlm_client.urllib.request.urlopen = _flaky_urlopen
        ok_res = vlm_client.call_vlm("dummy.jpg")
        assert ok_res["ok"] is True
        assert ok_res["attempts"] == 2
        assert ok_res["wear_level"] == "中等"

        # 持续超时耗尽 retries（1 + 2 = 3 次）→ 安全降级
        calls["n"] = 0

        def _always_timeout(req, timeout=15):
            calls["n"] += 1
            raise TimeoutError("timed out")

        vlm_client.urllib.request.urlopen = _always_timeout
        fail_res = vlm_client.call_vlm("dummy.jpg")
        assert fail_res["ok"] is False
        assert fail_res["error"] == "VLM_ERROR:TimeoutError"
        assert fail_res["attempts"] == 3
        assert calls["n"] == 3
    finally:
        vlm_client.urllib.request.urlopen = orig_urlopen
        vlm_client._encode_image_b64 = orig_encode
        for k, v in orig_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def test_parse_vlm_json_guards():
    # 畸形 JSON 抛 ValueError
    try:
        vlm_client._parse_vlm_json("这不是JSON")
        raise AssertionError("expected ValueError")
    except ValueError:
        pass

    # 越界置信度钳制到 [0, 1]
    hi = vlm_client._parse_vlm_json('{"is_tool": true, "wear_level": "轻微", "confidence": 1.8, "reason": "ok"}')
    assert hi["confidence"] == 1.0 and hi["wear_level"] == "轻微"
    lo = vlm_client._parse_vlm_json('{"is_tool": true, "wear_level": "严重", "confidence": -0.3, "reason": "ok"}')
    assert lo["confidence"] == 0.0 and lo["wear_level"] == "严重"

    # 非法等级或 is_tool=false → 无法识别
    bad_lvl = vlm_client._parse_vlm_json('{"is_tool": true, "wear_level": "爆表", "confidence": 0.9}')
    assert bad_lvl["wear_level"] == "无法识别"
    non_tool = vlm_client._parse_vlm_json('{"is_tool": false, "wear_level": "严重", "confidence": 0.99}')
    assert non_tool["wear_level"] == "无法识别" and non_tool["is_tool"] is False


def test_pipeline_metrics_endpoint_auth_and_payload():
    r_noauth = client.get("/api/pipeline-metrics")
    assert r_noauth.status_code in (401, 403), r_noauth.text

    r_bad = client.get("/api/pipeline-metrics", headers={"Authorization": "Bearer invalid-token"})
    assert r_bad.status_code in (401, 403), r_bad.text

    login = client.post("/api/auth/login", json={"username": "admin", "password": "admin123"})
    assert login.status_code == 200, login.text
    headers = {"Authorization": "Bearer " + login.json()["token"]}

    r_ok = client.get("/api/pipeline-metrics", headers=headers)
    assert r_ok.status_code == 200, r_ok.text
    data = r_ok.json()
    for k in ("window_size", "sample_count", "route_dist", "tier_dist", "degraded_count", "degraded_rate", "review_count", "review_rate", "latency_ms"):
        assert k in data, f"missing field {k}"
    assert data["window_size"] == 200
    assert data["sample_count"] >= 6


if __name__ == "__main__":
    for fn in (
        test_all_six_routes_trace_and_telemetry,
        test_vlm_retry_transient_503_and_timeout_degrade,
        test_parse_vlm_json_guards,
        test_pipeline_metrics_endpoint_auth_and_payload,
    ):
        fn()
        print("PASS:", fn.__name__)
    print("ALL PIPELINE HARNESS TESTS PASSED")
