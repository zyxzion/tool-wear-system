# -*- coding: utf-8 -*-
"""抓取 Mendeley Nonastreda 的 work（工件表面）图像清单并批量下载。

API 不支持按文件夹过滤，需整树分页（100/页）后按 folder_id==WORK_FOLDER 筛选。
增量落盘 data/mdl_pages/page_N.json，可断点重跑；下载到 data/nonastreda_raw/work/。

红线：只写 data/ 目录，不动既有数据与结果。
"""
import json
import os
import subprocess
import sys
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
PAGES = os.path.join(ROOT, "data", "mdl_pages")
WORK_DIR = os.path.join(ROOT, "data", "nonastreda_raw", "work")
WORK_FOLDER = "b5ff3905-6b04-4980-b05d-6fc8c197e62f"   # 512×512 灰度工件表面
API = "https://data.mendeley.com/api/datasets/m892d2wtzh/files?folder=root&limit=100&offset={off}"
UA = "Mozilla/5.0"


def fetch_page(off):
    path = os.path.join(PAGES, f"page_{off:05d}.json")
    if os.path.exists(path) and os.path.getsize(path) > 2:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    for attempt in range(5):
        try:
            req = urllib.request.Request(API.format(off=off), headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=60) as r:
                data = json.load(r)
            with open(path, "w", encoding="utf-8") as f:
                json.dump(data, f)
            return data
        except Exception as e:
            print(f"[page {off}] attempt {attempt + 1} 失败: {e}", flush=True)
            time.sleep(3 * (attempt + 1))
    raise SystemExit(f"page {off} 连续失败，中止（已抓的页保留在 {PAGES}）")


def main():
    os.makedirs(PAGES, exist_ok=True)
    os.makedirs(WORK_DIR, exist_ok=True)
    all_files, off = [], 0
    while True:
        page = fetch_page(off)
        all_files += page
        print(f"[list] offset={off} 累计 {len(all_files)}", flush=True)
        if len(page) < 100:
            break
        off += 100
    work = [f for f in all_files if f.get("folder_id") == WORK_FOLDER]
    print(f"[list] 全部 {len(all_files)} 文件，work 文件夹 {len(work)} 个", flush=True)
    with open(os.path.join(ROOT, "data", "mdl_work_files.json"), "w", encoding="utf-8") as f:
        json.dump([dict(id=x["id"], filename=x["filename"], size=x["size"],
                        dl=x["content_details"]["download_url"]) for x in work],
                  f, ensure_ascii=False, indent=1)

    done = fail = 0
    for i, w in enumerate(work):
        dest = os.path.join(WORK_DIR, w["filename"])
        if os.path.exists(dest) and os.path.getsize(dest) == w["size"]:
            done += 1
            continue
        ok = False
        for attempt in range(4):
            rc = subprocess.call(["curl", "-sL", "--max-time", "120", "-A", UA,
                                  "-o", dest + ".part", w["content_details"]["download_url"]])
            if rc == 0 and os.path.exists(dest + ".part") and os.path.getsize(dest + ".part") > 1000:
                os.replace(dest + ".part", dest)
                ok = True
                break
            time.sleep(2 * (attempt + 1))
        if ok:
            done += 1
        else:
            fail += 1
            print(f"[dl] 失败 {w['filename']}", flush=True)
        if (i + 1) % 50 == 0:
            print(f"[dl] 进度 {i + 1}/{len(work)} 成功 {done} 失败 {fail}", flush=True)
    print(f"[done] work 下载完成 {done}/{len(work)}，失败 {fail}", flush=True)


if __name__ == "__main__":
    main()
