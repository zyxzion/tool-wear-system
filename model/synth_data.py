# -*- coding: utf-8 -*-
"""合成磨损图像，先把训练流程跑通用（不是真实数据，仅作冒烟）。

轻微=平滑刃口纹理；中等=少量崩缺斑块；严重=大面积崩缺与高对比纹理。
"""
import os, sys
import numpy as np
from PIL import Image

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "wear_synth")
rng = np.random.default_rng(42)


def make_img(level: str) -> np.ndarray:
    base = rng.normal(140, 8, (224, 224)).clip(0, 255)
    yy, xx = np.mgrid[0:224, 0:224]
    edge = (xx * 0.4 + yy * 0.1)
    img = base + edge
    n_blobs = {"轻微": 2, "中等": 10, "严重": 40}[level]
    amp = {"轻微": 15, "中等": 45, "严重": 110}[level]
    for _ in range(n_blobs):
        cx, cy = rng.integers(0, 224, 2)
        r = rng.integers(3, 12 if level != "严重" else 25)
        mask = (xx - cx) ** 2 + (yy - cy) ** 2 < r ** 2
        img[mask] += rng.normal(amp, 10)
    return img.clip(0, 255).astype(np.uint8)


def main():
    tools = [f"T{i:02d}" for i in range(1, 5)]  # 4 把刀，满足留一刀验证
    for t in tools:
        for level in ["轻微", "中等", "严重"]:
            d = os.path.join(ROOT, t, level)
            os.makedirs(d, exist_ok=True)
            for k in range(8):
                Image.fromarray(make_img(level)).save(os.path.join(d, f"{k:02d}.png"))
    print("synthetic dataset ready:", os.path.abspath(ROOT))


if __name__ == "__main__":
    main()
