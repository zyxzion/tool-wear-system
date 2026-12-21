# -*- coding: utf-8 -*-
"""离线回归验证：确认三项修复生效且未破坏既有行为。

不启动 uvicorn / mysqld，使用临时 SQLite 库 + FastAPI TestClient。
验证项：
  V-01  PUT 只传一个字段时，其余字段保持原值（修复旧 model_dump 全字段覆盖）
  V-02  PUT 显式传 null 时该字段确实被清空（区分 unset 与显式 None）
  V-03  PUT 改成已存在的刀具编号返回 400
  V-04  录入 VB>=0.30 mm 但剩余额度充足时，仍按人工 VB 通道生成预警
  V-05  新建刀具不传 rated_life_min 时，默认值来自 config.DEFAULT_T0_MIN
  V-06  离线巡检脚本 dry-run 口径与在线判据一致

运行：python scripts/verify_fixes.py
产出：tests/verify_fixes_result.json
"""
import json
import os
import sys
import tempfile
from datetime import datetime

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TMP = tempfile.mkdtemp(prefix="bishe_verify_")
os.environ["DATABASE_URL"] = "sqlite:///" + os.path.join(TMP, "verify.db").replace("\\", "/")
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
from app.models import Alert, Tool  # noqa: E402
from app.services.life_calc import tool_life_summary  # noqa: E402

client = TestClient(app)
ADMIN = client.post("/api/auth/login", json={"username": "admin", "password": "admin123"})
H = {"Authorization": "Bearer " + ADMIN.json()["token"]}

cases = []


def record(cid, name, expected, actual, ok, detail=""):
    cases.append({"id": cid, "name": name, "expected": expected,
                  "actual": str(actual), "result": "通过" if ok else "未通过",
                  "detail": detail})
    print("%-6s %-38s %s" % (cid, name, "PASS" if ok else "FAIL"))


# ---- V-01 / V-02 / V-03：PUT 局部更新 ----
r = client.post("/api/tools", json={
    "code": "VERIFY-PUT-01", "type": "铣刀", "spec": "Φ10 四刃",
    "material": "硬质合金", "rated_life_min": 90, "status": "在用"}, headers=H)
tid = r.json()["id"]

r = client.put("/api/tools/%d" % tid, json={"status": "待更换"}, headers=H)
d = r.json()
ok = (d["status"] == "待更换" and d["type"] == "铣刀" and d["spec"] == "Φ10 四刃"
      and d["material"] == "硬质合金" and d["rated_life_min"] == 90)
record("V-01", "PUT 只传 status，其余字段不重置", "其余 5 个字段保持原值",
       {k: d.get(k) for k in ("status", "type", "spec", "material", "rated_life_min")}, ok)

r = client.put("/api/tools/%d" % tid, json={"spec": None}, headers=H)
record("V-02", "PUT 显式传 null 清空 spec", "spec 变为 None，status 仍为待更换",
       {"spec": r.json().get("spec"), "status": r.json().get("status")},
       r.json().get("spec") is None and r.json().get("status") == "待更换")

r = client.post("/api/tools", json={"code": "VERIFY-DUP", "type": "钻头"}, headers=H)
r = client.put("/api/tools/%d" % tid, json={"code": "VERIFY-DUP"}, headers=H)
record("V-03", "PUT 改成重复编号被拒绝", "HTTP 400", "HTTP %d" % r.status_code,
       r.status_code == 400)

# ---- V-04：人工 VB 通道预警 ----
r = client.post("/api/tools", json={
    "code": "VERIFY-VB-01", "type": "车刀", "rated_life_min": 100000}, headers=H)
vb_tid = r.json()["id"]
r = client.post("/api/records", json={
    "tool_id": vb_tid, "cutting_speed": 150.0, "feed_rate": 0.2,
    "cutting_depth": 1.0, "duration_min": 1.0, "wear_vb": 0.35}, headers=H)
db = SessionLocal()
try:
    life = tool_life_summary(db, db.query(Tool).get(vb_tid))
    alerts = (db.query(Alert).filter(Alert.tool_id == vb_tid,
                                     Alert.status == "未处理").all())
    reasons = [a.reason for a in alerts]
finally:
    db.close()
ok = (not life["low_life"] and life["severe_wear"] and len(alerts) == 1
      and "VB" in reasons[0])
record("V-04", "额度充足但 VB=0.35 触发换刀预警", "仅额度通道不触发，人工 VB 通道触发 1 条预警",
       {"low_life": life["low_life"], "severe_wear": life["severe_wear"],
        "alerts": len(alerts), "reasons": reasons}, ok)

# ---- V-05：默认值来自 config ----
r = client.post("/api/tools", json={"code": "VERIFY-DEFAULT-01", "type": "钻头"}, headers=H)
record("V-05", "不传额定寿命时取 config.DEFAULT_T0_MIN",
       cfg.DEFAULT_T0_MIN, r.json().get("rated_life_min"),
       abs(float(r.json().get("rated_life_min")) - cfg.DEFAULT_T0_MIN) < 1e-9)

# ---- V-06：巡检 dry-run 口径一致 ----
db = SessionLocal()
try:
    tools = db.query(Tool).all()
    need_online = sum(1 for t in tools
                      if (lambda l: l["low_life"] or l["severe_wear"])(tool_life_summary(db, t)))
finally:
    db.close()
import subprocess  # noqa: E402
p = subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "patrol_alerts.py"),
                    "--dry-run"], capture_output=True, text=True, encoding="utf-8",
                   env={**os.environ, "DATABASE_URL": os.environ["DATABASE_URL"]},
                   cwd=ROOT)
try:
    patrol = json.loads(p.stdout[:p.stdout.rfind("}") + 1])
    patrol_need = patrol["need_alert_count"]
except Exception:
    patrol_need = -1
record("V-06", "离线巡检 dry-run 判据与在线一致", need_online,
       {"online_need": need_online, "patrol_need": patrol_need,
        "returncode": p.returncode},
       p.returncode == 0 and patrol_need == need_online)

passed = sum(1 for c in cases if c["result"] == "通过")
result = {
    "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    "method": "临时 SQLite 库 + FastAPI TestClient，进程内调用；不启动 uvicorn / mysqld，不改动项目数据。",
    "default_t0_min": cfg.DEFAULT_T0_MIN,
    "total": len(cases), "passed": passed,
    "cases": cases,
}
out = os.path.join(ROOT, "tests", "verify_fixes_result.json")
with open(out, "w", encoding="utf-8") as f:
    json.dump(result, f, ensure_ascii=False, indent=2)
print("\n通过 %d/%d，已写出 %s" % (passed, len(cases), out))
if passed != len(cases):
    raise SystemExit(1)
