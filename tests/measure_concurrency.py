# -*- coding: utf-8 -*-
"""多用户并发访问压测（开题 4.1.3）。

走 FastAPI 进程内 ASGI 客户端，不启动 uvicorn、不监听端口、不连接 MySQL；
数据库为临时 SQLite 库（WAL 模式 + busy_timeout），上传目录为系统临时目录。
对识别接口与混合业务负载分别在 1/5/10/20 并发下记录 p50/p95/max、吞吐与成功率。

运行：python tests/measure_concurrency.py
产出：tests/concurrency_result.json
"""
import asyncio
import glob
import json
import math
import os
import platform
import statistics
import sys
import tempfile
import time
from datetime import datetime

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TMP = tempfile.mkdtemp(prefix="bishe_conc_")
DB_PATH = os.path.join(TMP, "conc.db").replace(chr(92), "/")
os.environ["DATABASE_URL"] = "sqlite:///" + DB_PATH
sys.path.insert(0, os.path.join(ROOT, "backend"))

import app.config as cfg  # noqa: E402
cfg.UPLOAD_DIR = TMP

from app.database import Base, engine, SessionLocal  # noqa: E402
from sqlalchemy import event  # noqa: E402


@event.listens_for(engine, "connect")
def _sqlite_pragmas(conn, rec):
    cur = conn.cursor()
    cur.execute("PRAGMA journal_mode=WAL")
    cur.execute("PRAGMA busy_timeout=10000")
    cur.close()


Base.metadata.create_all(engine)
import seed  # noqa: E402
seed.run()
import app.routers.records as rec_mod  # noqa: E402
rec_mod.UPLOAD_DIR = TMP

import httpx  # noqa: E402
from app.main import app  # noqa: E402

IMGS = glob.glob(os.path.join(ROOT, "data", "wear_images", "T01", "轻微", "*.jpg"))
if not IMGS:
    IMGS = glob.glob(os.path.join(ROOT, "uploads", "*.png"))
IMG_BYTES = open(IMGS[0], "rb").read()

TRANSPORT = httpx.ASGITransport(app=app, raise_app_exceptions=False)
BASE = "http://testserver"


def pct(values, q):
    s = sorted(values)
    if not s:
        return 0.0
    idx = min(len(s) - 1, math.ceil(q * len(s)) - 1)
    return round(s[idx], 2)


async def login(client):
    r = await client.post("/api/auth/login",
                          json={"username": "admin", "password": "admin123"})
    assert r.status_code == 200, r.text
    return {"Authorization": "Bearer " + r.json()["token"]}


async def one(client, headers, kind, i):
    t0 = time.perf_counter()
    status, err = 0, ""
    try:
        if kind == "recognize":
            r = await client.post(
                "/api/records/upload-image", data={"tool_id": "1"},
                files={"file": ("conc.jpg", IMG_BYTES, "image/jpeg")},
                headers=headers)
        elif kind == "tools":
            r = await client.get("/api/tools", headers=headers)
        elif kind == "dashboard":
            r = await client.get("/api/dashboard", headers=headers)
        elif kind == "records":
            r = await client.get("/api/records", headers=headers)
        else:
            r = await client.get("/api/alerts", headers=headers)
        status = r.status_code
    except Exception as e:
        err = type(e).__name__ + ": " + str(e)[:80]
    return (time.perf_counter() - t0) * 1000, status, err


async def run_level(headers, level, kind, total):
    """用固定大小的信号量维持 level 个在途请求，共发 total 个。"""
    sem = asyncio.Semaphore(level)

    async with httpx.AsyncClient(transport=TRANSPORT, base_url=BASE,
                                 timeout=60.0) as client:
        async def task(i):
            async with sem:
                return await one(client, headers, kind, i)

        t0 = time.perf_counter()
        results = await asyncio.gather(*[task(i) for i in range(total)])
        wall = time.perf_counter() - t0

    lat, statuses, errs = [], [], []

    for ms, st, err in results:
        lat.append(ms)
        statuses.append(st)
        if err:
            errs.append(err)
    ok = sum(1 for s in statuses if 200 <= s < 400)
    server_err = sum(1 for s in statuses if s >= 500)
    return {
        "concurrency": level,
        "total_requests": total,
        "success": ok,
        "success_rate": round(ok / total, 4),
        "server_errors": server_err,
        "client_errors": len(errs),
        "error_samples": errs[:3],
        "wall_s": round(wall, 3),
        "throughput_rps": round(total / wall, 2),
        "latency_mean_ms": round(statistics.mean(lat), 2),
        "latency_p50_ms": pct(lat, 0.50),
        "latency_p95_ms": pct(lat, 0.95),
        "latency_max_ms": round(max(lat), 2),
    }


async def warmup(headers):
    async with httpx.AsyncClient(transport=TRANSPORT, base_url=BASE,
                                 timeout=60.0) as client:
        for _ in range(3):
            await one(client, headers, "recognize", 0)
            await one(client, headers, "tools", 0)


async def main():
    async with httpx.AsyncClient(transport=TRANSPORT, base_url=BASE,
                                 timeout=60.0) as client:
        headers = await login(client)
    await warmup(headers)

    # A. 纯识别接口并发（最重的一条链路）
    recognize = []
    for level, total in [(1, 20), (5, 40), (10, 60), (20, 80)]:
        r = await run_level(headers, level, "recognize", total)
        r["scenario"] = "纯识别接口（POST /api/records/upload-image）"
        recognize.append(r)
        print("识别并发 %2d: p50=%7.2f p95=%7.2f max=%7.2f ms  吞吐=%6.2f req/s  成功率=%.3f" %
              (level, r["latency_p50_ms"], r["latency_p95_ms"],
               r["latency_max_ms"], r["throughput_rps"], r["success_rate"]))

    # B. 混合业务负载（识别 20% + 查询 80%）
    mixed = []
    for level, total in [(1, 50), (5, 100), (10, 150), (20, 200)]:
        sem = asyncio.Semaphore(level)
        lat, statuses, errs = [], [], []
        kinds = (["recognize"] * 1 + ["tools"] * 2 + ["dashboard"] +
                 ["records"] + ["alerts"])
        async with httpx.AsyncClient(transport=TRANSPORT, base_url=BASE,
                                     timeout=60.0) as client:
            async def task(i):
                async with sem:
                    return await one(client, headers, kinds[i % len(kinds)], i)
            t0 = time.perf_counter()
            results = await asyncio.gather(*[task(i) for i in range(total)])
            wall = time.perf_counter() - t0
        for ms, st, err in results:
            lat.append(ms); statuses.append(st)
            if err:
                errs.append(err)
        ok = sum(1 for s in statuses if 200 <= s < 400)
        mixed.append({
            "concurrency": level, "total_requests": total, "success": ok,
            "success_rate": round(ok / total, 4),
            "server_errors": sum(1 for s in statuses if s >= 500),
            "client_errors": len(errs), "error_samples": errs[:3],
            "wall_s": round(wall, 3),
            "throughput_rps": round(total / wall, 2),
            "latency_mean_ms": round(statistics.mean(lat), 2),
            "latency_p50_ms": pct(lat, 0.50),
            "latency_p95_ms": pct(lat, 0.95),
            "latency_max_ms": round(max(lat), 2),
            "scenario": "混合负载（识别 20% + 查询 80%）",
        })
        r = mixed[-1]
        print("混合并发 %2d: p50=%7.2f p95=%7.2f max=%7.2f ms  吞吐=%6.2f req/s  成功率=%.3f" %
              (level, r["latency_p50_ms"], r["latency_p95_ms"],
               r["latency_max_ms"], r["throughput_rps"], r["success_rate"]))

    import torch
    result = {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "method": "FastAPI 进程内 ASGI 客户端 + asyncio 并发，固定并发数信号量；"
                  "临时 SQLite 库开启 WAL 与 busy_timeout=10s，临时上传目录；"
                  "不启动 uvicorn、不经过网络栈、不连接 MySQL。每组测试前已预热权重加载。",
        "environment": {
            "os": platform.platform(),
            "cpu": platform.processor() or platform.machine(),
            "cpu_cores": os.cpu_count(),
            "python": sys.version.split()[0],
            "httpx": httpx.__version__,
            "torch": torch.__version__,
            "inference_device": "CPU（未启用 GPU）",
            "database": "SQLite 临时库（WAL）",
            "test_image": os.path.basename(IMGS[0]),
            "test_image_bytes": len(IMG_BYTES),
        },
        "recognize_only": recognize,
        "mixed_workload": mixed,
        "limitations": [
            "并发在单进程内以协程模拟，未跨多进程/多机，也不含网络传输与反向代理开销。",
            "SQLite 写并发能力有限，MySQL 生产环境下的并发表现需另行测量。",
            "识别为 CPU 推理，线程间存在算力竞争，并发下的耗时上升属预期现象。",
        ],
    }
    out = os.path.join(ROOT, "tests", "concurrency_result.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print("\n已写出", out)


if __name__ == "__main__":
    asyncio.run(main())
