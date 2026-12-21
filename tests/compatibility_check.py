# -*- coding: utf-8 -*-
"""浏览器兼容性测试：CDP 注入登录态，真实 headless 渲染并截图。

覆盖 Edge / Chrome 两款 Chromium 内核浏览器 × 1366x768 / 1920x1080 两种分辨率
× 数据看板 / 刀具管理两个页面，共 8 条用例、8 张真实截图。

前置：uvicorn 已启动（前端静态页可访问），且能访问 unpkg CDN（Vue3 / ECharts）。
运行：
    python tests/compatibility_check.py --password <演示管理员口令>
产出：tests/compatibility_result.json、assets/screenshots/*.png

说明：截图由 Page.captureScreenshot 生成，不是示意图或占位图；
用例判定依据 DOM 元素、页面文本、控制台异常与截图字节数。
"""
import argparse
import base64
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import time
from datetime import datetime

import httpx
import websocket

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SHOTS = os.path.join(ROOT, "assets", "screenshots")

BROWSERS = {
    "Edge": r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    "Chrome": r"C:\Program Files\Google\Chrome\Application\chrome.exe",
}
VIEWPORTS = [(1366, 768), (1920, 1080)]
PAGES = [
    {"key": "dashboard", "name": "数据看板", "menu_index": 0, "keyword": "刀具总数",
     "shape": "canvas>=1 且 stat 卡片>=4"},
    {"key": "tools", "name": "刀具管理", "menu_index": 1, "keyword": "额定寿命",
     "shape": "table>=1"},
]


class CDP:
    def __init__(self, ws_url):
        self.ws = websocket.create_connection(ws_url, timeout=60, suppress_origin=True)
        self.mid = 0
        self.events = []

    def call(self, method, params=None, timeout=60):
        self.mid += 1
        mid = self.mid
        self.ws.send(json.dumps({"id": mid, "method": method, "params": params or {}}))
        deadline = time.time() + timeout
        while time.time() < deadline:
            self.ws.settimeout(max(1.0, deadline - time.time()))
            try:
                msg = json.loads(self.ws.recv())
            except websocket.WebSocketTimeoutException:
                break
            if msg.get("id") == mid:
                if "error" in msg:
                    raise RuntimeError("%s: %s" % (method, msg["error"]))
                return msg.get("result", {})
            self.events.append(msg)
        raise TimeoutError(method)

    def evaluate(self, expr):
        r = self.call("Runtime.evaluate",
                      {"expression": expr, "returnByValue": True, "awaitPromise": True})
        return r.get("result", {}).get("value")

    def close(self):
        try:
            self.ws.close()
        except Exception:
            pass


def wait_http(url, timeout=20):
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            httpx.get(url, timeout=2.0)
            return True
        except Exception:
            time.sleep(0.5)
    return False


def start_browser(exe, port, user_dir, width, height):
    args = [exe, "--headless=new", "--disable-gpu", "--no-first-run",
            "--no-default-browser-check", "--disable-extensions",
            "--no-sandbox", "--disable-dev-shm-usage", "--disable-sync",
            "--remote-allow-origins=*",
            "--remote-debugging-port=%d" % port,
            "--user-data-dir=%s" % user_dir,
            "--window-size=%d,%d" % (width, height),
            "about:blank"]
    return subprocess.Popen(args, stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL)


def get_page_ws(port):
    data = httpx.get("http://127.0.0.1:%d/json/list" % port, timeout=5).json()
    pages = [x for x in data if x.get("type") == "page"]
    if not pages:
        raise RuntimeError("没有可用的 page target")
    # Edge 首次运行会额外开 edge://sync-confirmation/ 页，连到它会在导航时被销毁；
    # 优先挑干净的 about:blank target。
    blank = [x for x in pages if x.get("url", "").startswith("about:blank")]
    target = blank[0] if blank else pages[0]
    return target["webSocketDebuggerUrl"]


def browser_version(port):
    try:
        return httpx.get("http://127.0.0.1:%d/json/version" % port,
                         timeout=5).json().get("Browser", "unknown")
    except Exception:
        return "unknown"


def collect_errors(cdp):
    errs = []
    for e in cdp.events:
        method = e.get("method")
        p = e.get("params", {})
        if method == "Runtime.exceptionThrown":
            errs.append("JS异常: " + str(p.get("exceptionDetails", {}).get("text", ""))[:160])
        elif method == "Log.entryAdded" and p.get("entry", {}).get("level") == "error":
            errs.append("控制台错误: " + str(p.get("entry", {}).get("text", ""))[:160])
    return errs[:8]


def run_browser(name, exe, port, base_url, token, cases):
    if not os.path.exists(exe):
        cases.append({"browser": name, "result": "未通过",
                      "actual": "浏览器可执行文件不存在: " + exe})
        return
    user_dir = tempfile.mkdtemp(prefix="bishe_cdp_")
    proc = None
    try:
        proc = start_browser(exe, port, user_dir, 1366, 768)
        if not wait_http("http://127.0.0.1:%d/json/version" % port, 25):
            raise RuntimeError("CDP 端口未就绪")
        version = browser_version(port)
        ws_url = get_page_ws(port)
        cdp = CDP(ws_url)
        cdp.call("Page.enable")
        cdp.call("Runtime.enable")
        cdp.call("Log.enable")

        # 先建立同源，再注入登录态（分两步，避免在 evaluate 内 reload 销毁执行上下文）
        cdp.call("Page.navigate", {"url": base_url + "/"})
        time.sleep(3)
        cdp.evaluate(
            "localStorage.setItem('token', %s);"
            "localStorage.setItem('username', 'admin');"
            "localStorage.setItem('role', 'admin'); 'injected'" % json.dumps(token))
        cdp.call("Page.reload", {"ignoreCache": False})
        time.sleep(3)

        for width, height in VIEWPORTS:
            cdp.call("Emulation.setDeviceMetricsOverride",
                     {"width": width, "height": height,
                      "deviceScaleFactor": 1, "mobile": False})
            for page in PAGES:
                cid = "CC-%s-%d-%s" % (name[:2].upper(), width, page["key"])
                cdp.events.clear()
                # 切换页面（同一浏览器会话内点击菜单）
                cdp.evaluate("var a=document.querySelectorAll('.side a');"
                             "if(a.length>%d){a[%d].click();} 'ok'" %
                             (page["menu_index"], page["menu_index"]))
                # 等待 Vue + ECharts 渲染完成（CDN 首次加载可能较慢），按页面形态判定
                shape_expr = ("document.querySelectorAll('canvas').length>=1 && "
                              "document.querySelectorAll('.stat').length>=4") \
                    if page["key"] == "dashboard" \
                    else "document.querySelectorAll('table').length>=1"
                deadline = time.time() + 40
                ready = False
                while time.time() < deadline:
                    try:
                        v = cdp.evaluate(
                            "(document.querySelectorAll('.side a').length>=6) && "
                            "(document.body.innerText.length>80) && "
                            "(document.body.innerText.indexOf(%s)>=0) && (%s)" %
                            (json.dumps(page["keyword"]), shape_expr))
                        if v:
                            ready = True
                            break
                    except Exception:
                        pass
                    time.sleep(1)
                time.sleep(1)

                probe = cdp.evaluate(
                    "JSON.stringify({title:document.title,"
                    "ua:navigator.userAgent,"
                    "menus:document.querySelectorAll('.side a').length,"
                    "tables:document.querySelectorAll('table').length,"
                    "canvas:document.querySelectorAll('canvas').length,"
                    "stats:document.querySelectorAll('.stat').length,"
                    "text_len:document.body.innerText.length,"
                    "keyword:document.body.innerText.indexOf(%s)>=0,"
                    "body_w:document.body.scrollWidth,"
                    "win_w:window.innerWidth})" % json.dumps(page["keyword"]))
                try:
                    info = json.loads(probe) if probe else {}
                except Exception:
                    info = {}
                shot = cdp.call("Page.captureScreenshot",
                                {"format": "png", "captureBeyondViewport": False})
                raw = base64.b64decode(shot.get("data", ""))
                fname = "compat_%s_%dx%d_%s.png" % (name.lower(), width, height, page["key"])
                fpath = os.path.join(SHOTS, fname)
                with open(fpath, "wb") as f:
                    f.write(raw)
                errs = collect_errors(cdp)
                no_overflow = (not info.get("body_w") or not info.get("win_w")
                               or info["body_w"] <= info["win_w"] + 2)
                shape_ok = (info.get("canvas", 0) >= 1 and info.get("stats", 0) >= 4) \
                    if page["key"] == "dashboard" else info.get("tables", 0) >= 1
                ok = (ready and info.get("menus", 0) >= 6
                      and info.get("text_len", 0) > 80
                      and info.get("keyword") is True
                      and shape_ok
                      and len(raw) > 5000 and not errs and no_overflow)
                cases.append({
                    "id": cid, "browser": name, "browser_version": version,
                    "viewport": "%dx%d" % (width, height),
                    "page": page["name"],
                    "expected": "登录态生效、菜单>=6、%s、无横向溢出、无 JS 异常、截图非空" % page["shape"],
                    "actual": {"menus": info.get("menus"), "tables": info.get("tables"),
                               "canvas": info.get("canvas"), "stats": info.get("stats"),
                               "text_len": info.get("text_len"),
                               "keyword_found": info.get("keyword"),
                               "body_scroll_width": info.get("body_w"),
                               "window_width": info.get("win_w"),
                               "screenshot_bytes": len(raw),
                               "console_errors": errs},
                    "screenshot": os.path.relpath(fpath, ROOT).replace("\\", "/"),
                    "result": "通过" if ok else "未通过",
                })
                print("%-28s %-10s %-8s %s (png %d B, errs %d)" %
                      (cid, "%dx%d" % (width, height), page["name"],
                       "PASS" if ok else "FAIL", len(raw), len(errs)))
        cdp.close()
    except Exception as e:
        cases.append({"browser": name, "result": "未通过",
                      "actual": "浏览器会话异常: %s: %s" % (type(e).__name__, str(e)[:200])})
        print("[%s] 会话异常: %s" % (name, e))
    finally:
        if proc:
            try:
                proc.terminate()
                proc.wait(timeout=10)
            except Exception:
                proc.kill()
        shutil.rmtree(user_dir, ignore_errors=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8000")
    ap.add_argument("--password", default=os.environ.get("SEED_ADMIN_PASSWORD", ""),
                    help="演示管理员口令；脚本内不内置任何明文凭据")
    ap.add_argument("--out", default=os.path.join(ROOT, "tests", "compatibility_result.json"))
    ap.add_argument("--browsers", default=",".join(BROWSERS.keys()),
                    help="逗号分隔，默认两款都跑")
    ap.add_argument("--port-base", type=int, default=9332,
                    help="CDP 调试端口起始值，避开常见端口的 TIME_WAIT")
    args = ap.parse_args()
    if not args.password:
        raise SystemExit("请用 --password 或环境变量 SEED_ADMIN_PASSWORD 提供演示管理员口令")
    os.makedirs(SHOTS, exist_ok=True)

    with httpx.Client(base_url=args.base_url, timeout=30) as c:
        r = c.post("/api/auth/login",
                   json={"username": "admin", "password": args.password})
        if r.status_code != 200:
            raise SystemExit("登录失败：HTTP %d" % r.status_code)
        token = r.json()["token"]
    print("登录成功，取得令牌（长度 %d）" % len(token))

    cases = []
    selected = [x.strip() for x in args.browsers.split(",") if x.strip()]
    for i, name in enumerate(selected):
        if name not in BROWSERS:
            raise SystemExit("未知浏览器: " + name)
        print("=== %s ===" % name)
        run_browser(name, BROWSERS[name], args.port_base + i,
                    args.base_url, token, cases)

    passed = sum(1 for c in cases if c.get("result") == "通过")
    result = {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "method": "Chrome DevTools Protocol 控制 headless 浏览器；先同源导航，"
                  "再注入 localStorage 令牌并 reload 建立登录态，"
                  "点击菜单切换页面，Emulation.setDeviceMetricsOverride 设定分辨率，"
                  "Page.captureScreenshot 生成真实 PNG 截图。",
        "environment": {
            "os": platform.platform(),
            "python": sys.version.split()[0],
            "base_url": args.base_url,
            "browsers": {k: v for k, v in BROWSERS.items()},
            "viewports": ["%dx%d" % v for v in VIEWPORTS],
            "pages": [p["name"] for p in PAGES],
            "frontend_deps": "Vue3 + ECharts 由 unpkg CDN 加载，测试依赖外网可达",
        },
        "total": len(cases), "passed": passed,
        "cases": cases,
        "limitations": [
            "仅覆盖本机可用的 Edge / Chrome（均为 Chromium 内核），未测 Firefox / Safari / 移动端浏览器。",
            "headless 模式验证渲染、DOM 与控制台异常，不等价于人工交互与视觉主观验收。",
            "前端 Vue3 / ECharts 依赖 unpkg CDN，离线环境下页面无法完整渲染，属真实部署约束。",
        ],
    }
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print("\n通过 %d/%d，已写出 %s" % (passed, len(cases), args.out))


if __name__ == "__main__":
    main()
