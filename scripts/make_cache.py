# -*- coding: utf-8 -*-
"""把原始显微图预处理一遍并缓存到磁盘。

3100×1000 的原图每张解码要 30ms 上下，加上 ROI 定位和大幅缩放，一轮训练光在
CPU 上就要花二十多秒，GPU 反而闲着。这里按指定的 ROI 方式和归一尺寸把图缩放
好存成小图（默认高 448），训练时只读小图再做增强，一轮降到两三秒。

缓存目录结构与原数据一致，训练脚本用 --cache 指过去即可。

用法：
  python scripts/make_cache.py --data data/wear_images --out data/cache_band --roi band
  python scripts/make_cache.py --data data/wear_images --out data/cache_full --roi none
"""
import argparse
import os
import sys

from PIL import Image

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "backend"))
from app.services.preprocess import RoiCrop  # noqa: E402

EXTS = (".jpg", ".jpeg", ".png", ".bmp")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--roi", default="band", choices=["none", "band"])
    ap.add_argument("--height", type=int, default=448)
    ap.add_argument("--quality", type=int, default=92)
    args = ap.parse_args()

    crop = RoiCrop(args.roi)
    n = 0
    for root, _, files in os.walk(args.data):
        for f in files:
            if not f.lower().endswith(EXTS):
                continue
            src = os.path.join(root, f)
            rel = os.path.relpath(src, args.data)
            dst = os.path.join(args.out, os.path.splitext(rel)[0] + ".jpg")
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            with Image.open(src) as im:
                im = crop(im.convert("RGB"))
                h = args.height
                w = max(1, round(im.width * h / im.height))
                im.resize((w, h), Image.BICUBIC).save(dst, quality=args.quality)
            n += 1
            if n % 100 == 0:
                print(f"已处理 {n} 张", flush=True)
    print(f"完成：{n} 张 → {args.out}（高 {args.height}）")


if __name__ == "__main__":
    main()
