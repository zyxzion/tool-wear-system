# -*- coding: utf-8 -*-
"""方案 C 优化点离线回归测试。

使用临时 SQLite 库 + 临时上传目录 + FastAPI TestClient，不启动 uvicorn / mysqld。
"""
import io
import os
import sys
import tempfile
from datetime import datetime

from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TMP = tempfile.mkdtemp(prefix="bishe_opt_test_")
os.environ["DATABASE_URL"] = "sqlite:///" + os.path.join(TMP, "opt_test.db").replace("\\", "/")
sys.path.insert(0, os.path.join(ROOT, "backend"))

import app.config as cfg  # noqa: E402
cfg.UPLOAD_DIR = TMP

from app.database import Base, engine, SessionLocal  # noqa: E402
Base.metadata.create_all(engine)
import seed  # noqa: E402
seed.run()

import app.routers.records as rec_mod  # noqa: E402
rec_mod.UPLOAD_DIR = TMP

from fastapi.testclient import TestClient  # noqa: E402
from app.main import app  # noqa: E402
from app.models import Alert, MachiningRecord, Tool  # noqa: E402
from app.services.life_calc import tool_life_summary  # noqa: E402
from app.services.ml_baseline import train_baselines  # noqa: E402

client = TestClient(app)
ADMIN = client.post("/api/auth/login", json={"username": "admin", "password": "admin123"})
assert ADMIN.status_code == 200
H = {"Authorization": "Bearer " + ADMIN.json()["token"]}


def _make_png_bytes(color=(120, 120, 120)):
    buf = io.BytesIO()
    Image.new("RGB", (64, 64), color).save(buf, format="PNG")
    return buf.getvalue()


def test_delete_tool_protection():
    # T-MILL-01 (id=1) 已有加工记录，应拦截删除并返回 400
    r = client.delete("/api/tools/1", headers=H)
    assert r.status_code == 400, r.text

    # 新建无记录刀具应可正常删除
    r = client.post("/api/tools", json={"code": "OPT-DEL-EMPTY", "type": "钻头"}, headers=H)
    assert r.status_code == 200, r.text
    tid = r.json()["id"]
    r = client.delete(f"/api/tools/{tid}", headers=H)
    assert r.status_code == 200 and r.json()["deleted"] == tid, r.text


def test_upload_validation_and_selective_fields():
    before_files = set(os.listdir(TMP))

    # 1. 非法扩展名
    r = client.post("/api/records/upload-image", data={"tool_id": "1"},
                    files={"file": ("note.txt", b"hello", "text/plain")}, headers=H)
    assert r.status_code == 400, r.text

    # 2. 伪装后缀的损坏字节，且磁盘不应残留文件
    r = client.post("/api/records/upload-image", data={"tool_id": "1"},
                    files={"file": ("fake.jpg", b"not-an-image", "image/jpeg")}, headers=H)
    assert r.status_code == 400, r.text
    assert set(os.listdir(TMP)) == before_files

    # 3. 超大文件 -> 413
    orig_max = rec_mod.MAX_UPLOAD_BYTES
    rec_mod.MAX_UPLOAD_BYTES = 16
    try:
        r = client.post("/api/records/upload-image", data={"tool_id": "1"},
                        files={"file": ("big.png", _make_png_bytes(), "image/png")}, headers=H)
        assert r.status_code == 413, r.text
    finally:
        rec_mod.MAX_UPLOAD_BYTES = orig_max

    # 4. 不存在的 record_id -> 404
    r = client.post("/api/records/upload-image", data={"tool_id": "1", "record_id": "999999"},
                    files={"file": ("ok.png", _make_png_bytes(), "image/png")}, headers=H)
    assert r.status_code == 404, r.text

    # 5. 路径穿越文件名应安全落盘在 TMP 根目录，并返回选择性预测字段
    r = client.post("/api/records/upload-image", data={"tool_id": "1"},
                    files={"file": ("../../evil.png", _make_png_bytes(), "image/png")}, headers=H)
    assert r.status_code == 200, r.text
    body = r.json()
    saved_path = body["image_path"]
    assert os.path.dirname(os.path.abspath(saved_path)) == os.path.abspath(TMP)
    assert os.path.exists(saved_path)
    pred = body["prediction"]
    for k in ("wear_level", "confidence", "model", "threshold", "need_review", "decision"):
        assert k in pred, f"missing key {k} in {pred}"
    if pred["model"] == "resnet18":
        assert "probabilities" in pred


def test_severe_alert_sync_and_dedup():
    r1 = client.post("/api/tools", json={"code": "OPT-SEV-HI", "rated_life_min": 1000}, headers=H)
    t_hi = r1.json()["id"]
    r2 = client.post("/api/tools", json={"code": "OPT-SEV-LO", "rated_life_min": 1000}, headers=H)
    t_lo = r2.json()["id"]

    orig_predict = rec_mod.predict_image
    png = _make_png_bytes()
    try:
        rec_mod.predict_image = lambda path: {
            "wear_level": "严重", "confidence": 0.98, "model": "resnet18",
            "threshold": 0.95, "need_review": False, "decision": "自动判定",
            "probabilities": {"轻微": 0.01, "中等": 0.01, "严重": 0.98},
        }
        for _ in range(2):
            res = client.post("/api/records/upload-image", data={"tool_id": str(t_hi)},
                              files={"file": ("sev.png", png, "image/png")}, headers=H)
            assert res.status_code == 200, res.text

        rec_mod.predict_image = lambda path: {
            "wear_level": "严重", "confidence": 0.62, "model": "resnet18",
            "threshold": 0.95, "need_review": True, "decision": "建议人工复核",
            "probabilities": {"轻微": 0.12, "中等": 0.26, "严重": 0.62},
        }
        res = client.post("/api/records/upload-image", data={"tool_id": str(t_lo)},
                          files={"file": ("sev_lo.png", png, "image/png")}, headers=H)
        assert res.status_code == 200, res.text
    finally:
        rec_mod.predict_image = orig_predict

    db = SessionLocal()
    try:
        tool_hi = db.get(Tool, t_hi)
        alerts_hi = db.query(Alert).filter(Alert.tool_id == t_hi, Alert.status == "未处理").all()
        assert tool_hi.status == "待更换"
        assert len(alerts_hi) == 1

        tool_lo = db.get(Tool, t_lo)
        alerts_lo = db.query(Alert).filter(Alert.tool_id == t_lo, Alert.status == "未处理").all()
        assert tool_lo.status == "待更换"
        assert len(alerts_lo) == 1 and "人工复核" in alerts_lo[0].reason
    finally:
        db.close()


def test_same_second_deterministic_order():
    r = client.post("/api/tools", json={"code": "OPT-ORDER-1", "rated_life_min": 500}, headers=H)
    tid = r.json()["id"]
    same_ts = datetime(2026, 12, 7, 12, 0, 0)
    db = SessionLocal()
    try:
        db.add(MachiningRecord(tool_id=tid, cutting_speed=150, feed_rate=0.2,
                               cutting_depth=1.0, duration_min=5.0, wear_vb=0.11, created_at=same_ts))
        db.flush()
        db.add(MachiningRecord(tool_id=tid, cutting_speed=150, feed_rate=0.2,
                               cutting_depth=1.0, duration_min=7.0, wear_vb=0.22, created_at=same_ts))
        db.commit()
        life = tool_life_summary(db, db.get(Tool, tid))
        assert life["latest_vb"] == 0.22, life
    finally:
        db.close()

    tr = client.get(f"/api/trend/{tid}", headers=H)
    assert tr.status_code == 200
    pts = tr.json()
    assert [p["wear_vb"] for p in pts] == [0.11, 0.22], pts


def test_schema_guards():
    r = client.put("/api/tools/1", json={"code": None}, headers=H)
    assert r.status_code == 400, r.text
    r = client.put("/api/tools/1", json={"rated_life_min": -5}, headers=H)
    assert r.status_code == 400, r.text
    r = client.post("/api/records", json={
        "tool_id": 1, "cutting_speed": 150, "feed_rate": 0.2,
        "cutting_depth": 1.0, "duration_min": -1.0,
    }, headers=H)
    assert r.status_code == 422, r.text
    r = client.post("/api/auth/register", json={
        "username": "badrole_user", "password": "pwd", "role": "superadmin",
    })
    assert r.status_code == 422, r.text


def test_ml_baseline_minority_class_guard():
    # 新建独立临时库，写入 8 条记录其中仅 1 条 VB>=0.3
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker

    db_path = os.path.join(TMP, "ml_guard.db").replace("\\", "/")
    eng = create_engine("sqlite:///" + db_path)
    Base.metadata.create_all(eng)
    Local = sessionmaker(bind=eng)
    db = Local()
    try:
        t = Tool(code="ML-T1")
        db.add(t)
        db.flush()
        for i in range(8):
            db.add(MachiningRecord(
                tool_id=t.id, cutting_speed=140 + i * 5, feed_rate=0.2,
                cutting_depth=1.0, duration_min=5.0,
                wear_vb=0.35 if i == 0 else 0.12 + i * 0.01,
            ))
        db.commit()
        res = train_baselines(db)
        assert res["trained"] is True
        assert res["classification"]["LogisticRegression"]["skipped"] is True
    finally:
        db.close()
        eng.dispose()


if __name__ == "__main__":
    for fn in (
        test_delete_tool_protection,
        test_upload_validation_and_selective_fields,
        test_severe_alert_sync_and_dedup,
        test_same_second_deterministic_order,
        test_schema_guards,
        test_ml_baseline_minority_class_guard,
    ):
        fn()
        print("PASS:", fn.__name__)
    print("ALL OPTIMIZATION TESTS PASSED")
