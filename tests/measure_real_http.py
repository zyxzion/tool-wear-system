# -*- coding: utf-8 -*-
"""真实网络栈 + MySQL 环境下的接口耗时与并发补测。

与既有 tests/measure_api_perf.py（进程内 TestClient + 临时 SQLite）、
tests/measure_concurrency.py（进程内 ASGI 协程 + 临时 SQLite）口径不同：
本脚本经 httpx -> 真实 HTTP/1.1 -> uvicorn -> MySQL 8.0.28，
单独存放结果，不替换、不改写任何既有 JSON 数值。

前置：mysqld 与 uvicorn 已启动，且 DATABASE_URL 指向独立基准库（避免污染交付库）。
运行：
    python tests/measure_real_http.py --password <演示管理员口令>
产出：tests/real_http_result.json
"""
import argparse
import asyncio
import glob
import json
import math
import os
import platform
import statistics
import sys
import time
from datetime import datetime

import httpx

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def pct(values, q):
    s = sorted(values)
    if not s:
        return 0.0
    return round(s[min(len(s) - 1, math.ceil(q * len(s)) - 1)], 2)


def stats(vals):
    s = sorted(vals)
    return {"samples": len(s), "min_ms": round(s[0], 2),
            "mean_ms": round(sum(s) / len(s), 2),
            "p50_ms": round(s[len(s) // 2], 2),
            "p95_ms": pct(s, 0.95), "max_ms": round(s[-1], 2)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8000")
    ap.add_argument("--password", default=os.environ.get("SEED_ADMIN_PASSWORD", ""),
                    help="演示管理员口令；脚本内不内置任何明文凭据")
    ap.add_argument("--out", default=os.path.join(ROOT, "tests", "real_http_result.json"))
    args = ap.parse_args()
    if not args.password:
        raise SystemExit("请用 --password 或环境变量 SEED_ADMIN_PASSWORD 提供演示管理员口令")

    imgs = glob.glob(os.path.join(ROOT, "data", "wear_images", "T01", "轻微", "*.jpg"))
    if not imgs:
        imgs = glob.glob(os.path.join(ROOT, "uploads", "*.png"))
    img_bytes = open(imgs[0], "rb").read()

    with httpx.Client(base_url=args.base_url, timeout=60.0) as c:
        r = c.post("/api/auth/login",
                   json={"username": "admin", "password": args.password})
        if r.status_code != 200:
            raise SystemExit("登录失败：HTTP %d %s" % (r.status_code, r.text[:200]))
        H = {"Authorization": "Bearer " + r.json()["token"]}

        def upload():
            return c.post("/api/records/upload-image", data={"tool_id": "1"},
                          files={"file": ("bench.jpg", img_bytes, "image/jpeg")},
                          headers=H)

        endpoints = [
            ("POST", "/api/auth/login", "身份校验（PBKDF2）",
             lambda: c.post("/api/auth/login",
                            json={"username": "admin", "password": args.password}), 20),
            ("GET", "/api/tools", "刀具列表（含寿命核算）",
             lambda: c.get("/api/tools", headers=H), 30),
            ("GET", "/api/records", "加工记录列表",
             lambda: c.get("/api/records", headers=H), 30),
            ("GET", "/api/dashboard", "看板聚合",
             lambda: c.get("/api/dashboard", headers=H), 30),
            ("GET", "/api/trend/1", "磨损趋势",
             lambda: c.get("/api/trend/1", headers=H), 30),
            ("GET", "/api/alerts", "预警列表",
             lambda: c.get("/api/alerts", headers=H), 30),
            ("GET", "/api/ml-compare", "机器学习对照通道",
             lambda: c.get("/api/ml-compare", headers=H), 5),
            ("POST", "/api/records/upload-image", "单张图像识别（CPU 推理）", upload, 10),
            ("GET", "/", "前端首页", lambda: c.get("/"), 20),
        ]
        # 预热：排除权重加载、PBKDF2、sklearn 首次导入等一次性开销
        for fn in (lambda: c.get("/api/tools", headers=H), upload,
                   lambda: c.get("/api/ml-compare", headers=H)):
            try:
                fn()
            except Exception:
                pass

        serial = []
        for method, path, label, fn, n in endpoints:
            vals, errors = [], 0
            for _ in range(n):
                t0 = time.perf_counter()
                try:
                    resp = fn()
                    if resp.status_code >= 500:
                        errors += 1
                except Exception:
                    errors += 1
                vals.append((time.perf_counter() - t0) * 1000)
            row = {"method": method, "path": path, "label": label}
            row.update(stats(vals))
            row["server_errors"] = errors
            serial.append(row)
            print("串行 %-30s n=%-3d mean=%8.2f ms  p95=%8.2f ms" %
                  (path, n, row["mean_ms"], row["p95_ms"]))

    async def one(client, kind, headers):
        t0 = time.perf_counter()
        status, err = 0, ""
        try:
            if kind == "recognize":
                r = await client.post("/api/records/upload-image",
                                      data={"tool_id": "1"},
                                      files={"file": ("bench.jpg", img_bytes, "image/jpeg")},
                                      headers=headers)
            else:
                r = await client.get(kind, headers=headers)
            status = r.status_code
        except Exception as e:
            err = type(e).__name__ + ": " + str(e)[:100]
        return (time.perf_counter() - t0) * 1000, status, err

    async def run_level(headers, level, kind, total):
        sem = asyncio.Semaphore(level)
        async with httpx.AsyncClient(base_url=args.base_url, timeout=90.0) as client:
            async def task(i):
                async with sem:
                    return await one(client, kind, headers)
            t0 = time.perf_counter()
            results = await asyncio.gather(*[task(i) for i in range(total)])
            wall = time.perf_counter() - t0
        lat = [x[0] for x in results]
        statuses = [x[1] for x in results]
        errs = [x[2] for x in results if x[2]]
        ok = sum(1 for s in statuses if 200 <= s < 400)
        return {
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
        }

    async def run_all():
        async with httpx.AsyncClient(base_url=args.base_url, timeout=90.0) as client:
            r = await client.post("/api/auth/login",
                                  json={"username": "admin", "password": args.password})
            headers = {"Authorization": "Bearer " + r.json()["token"]}
            # 预热
            for _ in range(3):
                await one(client, "/api/tools", headers)
                await one(client, "recognize", headers)
        recognize, mixed = [], []
        for level, total in [(1, 20), (5, 40), (10, 60), (20, 80)]:
            r = await run_level(headers, level, "recognize", total)
            r["scenario"] = "纯识别接口（POST /api/records/upload-image）"
            recognize.append(r)
            print("识别并发 %2d: p95=%8.2f ms 吞吐=%6.2f req/s 成功率=%.3f" %
                  (level, r["latency_p95_ms"], r["throughput_rps"], r["success_rate"]))
        for level, total in [(1, 50), (5, 100), (10, 150), (20, 200)]:
            sem = asyncio.Semaphore(level)
            kinds = (["recognize"] + ["/api/tools"] * 2 + ["/api/dashboard"] +
                     ["/api/records"] + ["/api/alerts"])
            lat, statuses, errs = [], [], []
            async with httpx.AsyncClient(base_url=args.base_url, timeout=90.0) as client:
                async def task(i):
                    async with sem:
                        return await one(client, kinds[i % len(kinds)], headers)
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
            print("混合并发 %2d: p95=%8.2f ms 吞吐=%6.2f req/s 成功率=%.3f" %
                  (level, r["latency_p95_ms"], r["throughput_rps"], r["success_rate"]))
        return recognize, mixed

    recognize, mixed = asyncio.run(run_all())

    result = {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "method": "httpx 真实 HTTP/1.1 -> uvicorn -> MySQL 8.0.28；"
                  "服务端连接独立基准库 tool_wear_bench（避免污染交付库 tool_wear），"
                  "不记录数据库连接串原文。并发用固定信号量维持在途请求数；每组测试前已预热。",
        "environment": {
            "os": platform.platform(),
            "cpu": platform.processor() or platform.machine(),
            "cpu_cores": os.cpu_count(),
            "python": sys.version.split()[0],
            "httpx": httpx.__version__,
            "base_url": args.base_url,
            "transport": "真实 TCP/HTTP（非进程内 ASGI）",
            "database": "MySQL 8.0.28（独立基准库，seed 初始化）",
            "inference_device": "CPU",
            "test_image": os.path.basename(imgs[0]),
            "test_image_bytes": len(img_bytes),
        },
        "serial": serial,
        "recognize_only": recognize,
        "mixed_workload": mixed,
        "limitations": [
            "与 tests/performance_result.json、tests/concurrency_result.json 的进程内 ASGI + 临时 SQLite 口径不同，数值不可直接相减或互相替代；两组结果分别引用。",
            "基准库为独立库，表结构与交付库一致但数据量较少；MySQL 为单机免安装版，未测主从/连接池参数调优。",
            "识别为 CPU 推理，单进程 uvicorn；并发下的耗时上升包含 GIL 与算力竞争。",
            "基准库在补测结束后删除，交付库 tool_wear 未被写入。",
        ],
    }
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print("\n已写出", args.out)


if __name__ == "__main__":
    main()
