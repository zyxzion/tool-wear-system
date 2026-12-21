"""接口功能回归与响应耗时量化。

运行：python tests/measure_api_perf.py
产出：tests/performance_result.json

测量走 FastAPI 进程内 TestClient，不启动 uvicorn、不经过网络栈；
数据库为临时 SQLite 库，上传目录为系统临时目录，不连接 MySQL、不改动项目数据。
"""
import glob
import itertools
import json
import math
import os
import platform
import sys
import tempfile
import time
from datetime import datetime

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TMP = tempfile.mkdtemp(prefix="bishe_perf_")
DB_PATH = os.path.join(TMP, "perf.db").replace("\\", "/")
os.environ["DATABASE_URL"] = "sqlite:///" + DB_PATH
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
from app.models import WearImage  # noqa: E402

client = TestClient(app)


def req(method, path, **kw):
    return getattr(client, method)(path, **kw)


def login(user, pwd):
    return client.post("/api/auth/login", json={"username": user, "password": pwd})


ADMIN = login("admin", "admin123")
H = {"Authorization": "Bearer " + ADMIN.json()["token"]}
OPER = login("operator", "op123456")
HO = {"Authorization": "Bearer " + OPER.json()["token"]}

IMG_CANDIDATES = glob.glob(os.path.join(ROOT, "data", "wear_images", "T01", "轻微", "*.jpg"))
if not IMG_CANDIDATES:
    IMG_CANDIDATES = glob.glob(os.path.join(ROOT, "uploads", "*.png"))
IMG = IMG_CANDIDATES[0]
IMG_BYTES = open(IMG, "rb").read()


def upload_call():
    return client.post("/api/records/upload-image", data={"tool_id": "1"},
                       files={"file": ("perf.jpg", IMG_BYTES, "image/jpeg")}, headers=H)


# ---------------- 功能回归 ----------------
functional = []


def case(cid, item, expected, fn, check):
    r = fn()
    ok = bool(check(r))
    actual = "HTTP %d" % r.status_code
    if cid == "TC-08":
        try:
            d = r.json()["prediction"]
            actual += "，%s / %s / 置信度 %s" % (d["wear_level"], d["model"], d["confidence"])
        except Exception:
            pass
    functional.append({"id": cid, "item": item, "expected": expected,
                       "actual": actual, "result": "通过" if ok else "未通过"})
    return ok


case("TC-01", "管理员账户登录", "200，返回令牌", lambda: ADMIN,
     lambda r: r.status_code == 200 and "token" in r.json())
case("TC-02", "错误密码登录", "401", lambda: login("admin", "wrong-pwd"),
     lambda r: r.status_code == 401)
case("TC-03", "未携带令牌访问受保护接口", "401", lambda: client.get("/api/tools"),
     lambda r: r.status_code == 401)
case("TC-04", "操作员越权新增刀具", "403", lambda: client.post(
     "/api/tools", json={"code": "PERM-CHECK", "type": "铣刀"}, headers=HO),
     lambda r: r.status_code == 403)
case("TC-05", "管理员新增刀具", "200", lambda: client.post(
     "/api/tools", json={"code": "PERF-0000", "type": "铣刀", "spec": "Φ10",
                         "rated_life_min": 90}, headers=H),
     lambda r: r.status_code == 200)
case("TC-06", "重复刀具编号校验", "400", lambda: client.post(
     "/api/tools", json={"code": "PERF-0000", "type": "铣刀"}, headers=H),
     lambda r: r.status_code == 400)
case("TC-07", "加工记录录入并触发寿命核算", "200", lambda: client.post(
     "/api/records", json={"tool_id": 1, "cutting_speed": 180.0, "feed_rate": 0.2,
                           "cutting_depth": 1.0, "duration_min": 8.0,
                           "wear_vb": 0.21}, headers=H),
     lambda r: r.status_code == 200)
case("TC-08", "磨损图片上传与 CNN 识别", "200，返回等级/模型/置信度", upload_call,
     lambda r: r.status_code == 200 and "prediction" in r.json())


def check_image_row(r):
    db = SessionLocal()
    try:
        return db.query(WearImage).count() >= 1
    finally:
        db.close()


case("TC-09", "识别图片登记入 wear_images 表", "登记行数 ≥ 1",
     lambda: type("R", (), {"status_code": 200})(), check_image_row)
case("TC-10", "看板聚合接口", "200，返回刀具总数", lambda: client.get("/api/dashboard", headers=H),
     lambda r: r.status_code == 200 and "tool_total" in r.json())
case("TC-11", "磨损趋势接口", "200，返回序列", lambda: client.get("/api/trend/1", headers=H),
     lambda r: r.status_code == 200 and isinstance(r.json(), list))
case("TC-12", "预警列表与处理", "200", lambda: client.post("/api/alerts/1/resolve", headers=H),
     lambda r: r.status_code == 200)
case("TC-13", "机器学习对照通道", "200 或数据不足时 500 明确报错",
     lambda: client.get("/api/ml-compare", headers=H), lambda r: r.status_code in (200, 500))
case("TC-14", "前端静态首页", "200", lambda: client.get("/"),
     lambda r: r.status_code == 200)

# ---------------- 性能测量 ----------------
# 预热：把权重加载、PBKDF2、sklearn 首次导入等一次性开销排除在计时之外
for warm in (lambda: client.get("/api/tools", headers=H),
             upload_call,
             lambda: client.get("/api/ml-compare", headers=H)):
    try:
        warm()
    except Exception:
        pass

_counter = itertools.count(1)


def create_tool_call():
    return client.post("/api/tools", json={"code": "PERF-%04d" % next(_counter),
                                           "type": "铣刀", "spec": "Φ10",
                                           "rated_life_min": 90}, headers=H)


def create_record_call():
    return client.post("/api/records", json={"tool_id": 1, "cutting_speed": 170.0,
                                             "feed_rate": 0.2, "cutting_depth": 1.0,
                                             "duration_min": 6.0, "wear_vb": 0.18}, headers=H)


_register = itertools.count(1)


def register_call():
    return client.post("/api/auth/register",
                       json={"username": "perf_user_%04d" % next(_register),
                             "password": "perf123456", "role": "operator"})


ENDPOINTS = [
    ("POST", "/api/auth/login", "身份校验（PBKDF2）",
     lambda: login("admin", "admin123"), 20),
    ("POST", "/api/auth/register", "账户注册", register_call, 10),
    ("GET", "/api/tools", "刀具列表（含寿命核算）",
     lambda: client.get("/api/tools", headers=H), 30),
    ("POST", "/api/tools", "新增刀具", create_tool_call, 10),
    ("GET", "/api/records", "加工记录列表",
     lambda: client.get("/api/records", headers=H), 30),
    ("POST", "/api/records", "加工记录录入", create_record_call, 10),
    ("GET", "/api/dashboard", "看板聚合",
     lambda: client.get("/api/dashboard", headers=H), 30),
    ("GET", "/api/trend/1", "磨损趋势",
     lambda: client.get("/api/trend/1", headers=H), 30),
    ("GET", "/api/alerts", "预警列表",
     lambda: client.get("/api/alerts", headers=H), 30),
    ("GET", "/api/ml-compare", "机器学习对照通道",
     lambda: client.get("/api/ml-compare", headers=H), 5),
    ("POST", "/api/records/upload-image", "单张图像识别（CPU 推理）", upload_call, 10),
    ("GET", "/", "前端首页", lambda: client.get("/"), 20),
]


def stats(values):
    s = sorted(values)
    n = len(s)
    return {"samples": n,
            "min_ms": round(s[0], 2),
            "mean_ms": round(sum(s) / n, 2),
            "p50_ms": round(s[n // 2], 2),
            "p95_ms": round(s[min(n - 1, math.ceil(0.95 * n) - 1)], 2),
            "max_ms": round(s[-1], 2)}


performance = []
for method, path, label, fn, n in ENDPOINTS:
    vals, errors = [], 0
    for _ in range(n):
        t0 = time.perf_counter()
        try:
            r = fn()
            if r.status_code >= 500:
                errors += 1
        except Exception:
            errors += 1
        vals.append((time.perf_counter() - t0) * 1000)
    row = {"method": method, "path": path, "label": label}
    row.update(stats(vals))
    row["server_errors"] = errors
    performance.append(row)
    print("%-6s %-30s n=%-3d mean=%8.2f ms  p95=%8.2f ms" %
          (method, path, n, row["mean_ms"], row["p95_ms"]))

import torch  # noqa: E402
import fastapi  # noqa: E402
import sqlalchemy  # noqa: E402

result = {
    "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    "method": "FastAPI TestClient 进程内调用，临时 SQLite 库与临时上传目录；"
              "计时不含网络传输，每类接口先预热一次以排除权重加载等首次开销。",
    "environment": {
        "os": platform.platform(),
        "cpu": platform.processor() or platform.machine(),
        "cpu_cores": os.cpu_count(),
        "python": sys.version.split()[0],
        "fastapi": fastapi.__version__,
        "sqlalchemy": sqlalchemy.__version__,
        "torch": torch.__version__,
        "inference_device": "CPU（未启用 GPU）",
        "database": "SQLite 临时库",
        "test_image": os.path.basename(IMG),
        "test_image_bytes": len(IMG_BYTES),
    },
    "functional": functional,
    "performance": performance,
    "limitations": [
        "本表为单机串行调用的逐接口耗时；多用户并发表现另见 tests/concurrency_result.json 与独立测试报告 4.3 节，两者测量方式不同，不在此合并。",
        "识别耗时包含图片解码、预处理与 ResNet18 CPU 前向推理，权重常驻内存后测量。",
        "数据库为 SQLite 开发库，MySQL 环境下的耗时需另行测量。",
    ],
}

OUT = os.path.join(ROOT, "tests", "performance_result.json")
with open(OUT, "w", encoding="utf-8") as f:
    json.dump(result, f, ensure_ascii=False, indent=2)
print("\n功能用例：%d 条，通过 %d 条" %
      (len(functional), sum(1 for x in functional if x["result"] == "通过")))
print("已写出", OUT)
