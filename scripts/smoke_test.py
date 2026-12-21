# -*- coding: utf-8 -*-
"""接口冒烟测试，按"登录 → 看板 → 刀具 → 记录 → ML 对照 → 图像识别 → 预警"把主链路走一遍。"""
import json, urllib.request

BASE = "http://127.0.0.1:8000"


def call(path, method="GET", body=None, token=None, raw=False):
    import urllib.request
    data = None
    if body is not None:
        data = json.dumps(body).encode()
    req = urllib.request.Request(BASE + path, method=method, data=data)
    if token:
        req.add_header("Authorization", "Bearer " + token)
    if body is not None:
        req.add_header("Content-Type", "application/json")
    with urllib.request.urlopen(req) as r:
        payload = r.read()
        return payload if raw else json.loads(payload)


def main():
    login = call("/api/auth/login", "POST", {"username": "admin", "password": "admin123"})
    token = login["token"]
    print("[1] login ok:", login["username"], login["role"])

    dash = call("/api/dashboard", token=token)
    print("[2] dashboard: tools=%d records=%d alerts=%d" % (
        dash["tool_total"], dash["record_total"], dash["alert_unresolved"]))

    tools = call("/api/tools", token=token)
    t0 = tools[0]
    print("[3] tools:", [t["code"] for t in tools])
    print("    life of %s: used=%.1fmin remaining=%.1fmin (%.0f%%)" % (
        t0["code"], t0["life"]["used_min"], t0["life"]["remaining_min"],
        t0["life"]["remaining_ratio"] * 100))

    rec = call("/api/records", "POST", {
        "tool_id": t0["id"], "cutting_speed": 180.0, "feed_rate": 0.2,
        "cutting_depth": 1.0, "duration_min": 8.0, "wear_vb": 0.28}, token=token)
    print("[4] new record id=%d" % rec["id"])

    ml = call("/api/ml-compare", token=token)
    print("[5] ml-compare:", json.dumps(ml, ensure_ascii=False)[:200])

    # 图像识别（无权重时走降级通道）
    import os, tempfile
    import numpy as np
    from PIL import Image
    img = Image.fromarray(np.random.default_rng(1).integers(0, 255, (224, 224), dtype=np.uint8))
    tmp = os.path.join(tempfile.gettempdir(), "wear_test.png")
    img.save(tmp)
    boundary = "----smoketest"
    with open(tmp, "rb") as f:
        filedata = f.read()
    parts = []
    for k, v in [("tool_id", str(t0["id"]))]:
        parts.append(f"--{boundary}\r\nContent-Disposition: form-data; name=\"{k}\"\r\n\r\n{v}\r\n".encode())
    parts.append(f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"wear_test.png\"\r\nContent-Type: image/png\r\n\r\n".encode() + filedata + b"\r\n")
    parts.append(f"--{boundary}--\r\n".encode())
    body = b"".join(parts)
    req = urllib.request.Request(BASE + "/api/records/upload-image", data=body, method="POST")
    req.add_header("Authorization", "Bearer " + token)
    req.add_header("Content-Type", f"multipart/form-data; boundary={boundary}")
    with urllib.request.urlopen(req) as r:
        pred = json.loads(r.read())["prediction"]
    print("[6] predict:", pred)

    alerts = call("/api/alerts", token=token)
    print("[7] alerts:", len(alerts), "unresolved:",
          sum(1 for a in alerts if a["status"] == "未处理"))
    print("ALL SMOKE TESTS PASSED")


if __name__ == "__main__":
    main()
