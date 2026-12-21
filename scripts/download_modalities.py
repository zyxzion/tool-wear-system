"""下载 Nonastreda 数据集的附加模态：切屑图、工件表面图与两向频谱图。

直接经 hf-mirror 镜像 HTTP 拉取文件，不经 huggingface_hub 的 local_dir
机制——那套机制会不断新建和清理 tmp/lock 文件，在批量下载时容易和
外层文件监控打架。这里每张图一个 GET 请求，已存在的直接跳过。

    python scripts/download_modalities.py              # 全量补齐 4 组
    python scripts/download_modalities.py --only spec_x spec_y
"""
import argparse
import os
import sys
import time

import pandas as pd

try:
    import requests
except ImportError:
    requests = None
    import urllib.request
    import urllib.error

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "data", "nonastreda_raw")
BASE = "https://hf-mirror.com/datasets/hubtru/nonastreda/resolve/main"

GROUPS = {
    "chip": "chip/{sid}.jpg",
    "work": "work/{sid}.png",
    "spec_x": "spec/x/{sid}.jpg",
    "spec_y": "spec/y/{sid}.jpg",
}


def http_get(url, dst, tries=4):
    if requests is not None:
        for i in range(tries):
            try:
                with requests.get(url, timeout=60, stream=True) as r:
                    r.raise_for_status()
                    tmp = dst + ".part"
                    with open(tmp, "wb") as f:
                        for chunk in r.iter_content(1 << 16):
                            f.write(chunk)
                os.replace(tmp, dst)
                return True
            except Exception:
                if i == tries - 1:
                    return False
                time.sleep(2 * (i + 1))
        return False
    for i in range(tries):
        try:
            urllib.request.urlretrieve(url, dst)
            return True
        except (urllib.error.URLError, OSError):
            if i == tries - 1:
                return False
            time.sleep(2 * (i + 1))
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", choices=list(GROUPS), help="只下载指定模态")
    ap.add_argument("--shard", default="0/1", help="分片，形如 1/3 表示 3 路并行中的第 1 路"
                                                  "（单文件请求延迟高时开多路能显著提速）")
    args = ap.parse_args()
    only = set(args.only or []) or None
    idx, tot = (int(v) for v in args.shard.split("/"))

    meta = pd.read_csv(os.path.join(RAW, "metadata.csv"))
    ids = meta["sample_id"].astype(str).unique().tolist()
    jobs = []
    for group, tpl in GROUPS.items():
        if only and group not in only:
            continue
        for sid in ids:
            jobs.append((group, tpl.format(sid=sid)))

    jobs = jobs[idx::tot]
    ok, miss = 0, []
    t0 = time.time()
    for i, (group, rel) in enumerate(jobs, 1):
        dst = os.path.join(RAW, rel.replace("/", os.sep))
        if os.path.exists(dst):
            ok += 1
            continue
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        if http_get(f"{BASE}/{rel}", dst):
            ok += 1
        else:
            miss.append(rel)
        if i % 50 == 0:
            rate = i / max(time.time() - t0, 1e-6)
            print(f"  进度 {i}/{len(jobs)}（{rate:.1f} 张/秒），失败 {len(miss)}", flush=True)

    print(f"完成：{ok} 成功，{len(miss)} 失败，耗时 {time.time()-t0:.0f}s")
    if miss:
        print("失败文件前 10 个：", miss[:10])
        sys.exit(1)


if __name__ == "__main__":
    main()
