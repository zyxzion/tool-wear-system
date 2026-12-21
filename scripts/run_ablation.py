# -*- coding: utf-8 -*-
"""消融实验批量运行器。

按预设的几组配置依次调用 model/train.py，每组跑完整的留一刀交叉验证，
结果由 train.py 自己追加进 weights/ablation.json；这个脚本只负责排队和
最后把 ablation.json 汇总成一张对照表。

配置分两段：stage1 全用 224×224 方图，单组十分钟以内，先筛掉没用的因素；
stage2 只跑筛出来的组合，输入换成 224×672 宽幅，单组四十分钟上下。

图片统一从预处理缓存读（scripts/make_cache.py 产出），省掉大图解码开销。

用法：
  python scripts/run_ablation.py stage1
  python scripts/run_ablation.py stage2
  python scripts/run_ablation.py baseline roi
"""
import json
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PY = sys.executable
EPOCHS = "10"
# 筛因素阶段只跑奇数号的五折：每折照样是 9 把刀训练、留 1 把刀测试，协议不变，
# 只是评估的折数减半。这块 4GB 移动卡跑满 10 折一组要十几分钟，五折能把
# 五组配置压到四十分钟以内，胜出的组合再上完整 10 折复核。
FOLDS = "T01,T03,T05,T07,T09"
CACHE_BAND = os.path.join(ROOT, "data", "cache_band")
CACHE_FULL = os.path.join(ROOT, "data", "cache_full")
DATA = os.path.join(ROOT, "data", "wear_images")

CONFIGS = {
    # —— stage1：方图，快速筛因素 ——
    "baseline": ["--roi", "none", "--size", "224", "224", "--aug", "base",
                 "--cache", CACHE_FULL, "--batch", "32", "--workers", "0"],
    "roi": ["--roi", "band", "--size", "224", "224", "--aug", "base",
            "--cache", CACHE_BAND, "--batch", "32", "--workers", "0"],
    "cw": ["--roi", "none", "--size", "224", "224", "--aug", "base", "--cw",
           "--cache", CACHE_FULL, "--batch", "32", "--workers", "0"],
    "strong": ["--roi", "none", "--size", "224", "224", "--aug", "strong",
               "--cache", CACHE_FULL, "--batch", "32", "--workers", "0"],
    "roi_cw_strong": ["--roi", "band", "--size", "224", "224", "--aug", "strong", "--cw", "--tta",
                      "--cache", CACHE_BAND, "--batch", "32", "--workers", "0"],
    # —— stage2：宽幅，验证横向细节是否值得那三倍算力 ——
    # 宽幅图解码和缩放更费 CPU，开两个加载进程并行处理（再多会触发页面文件不足）
    "wide": ["--roi", "none", "--size", "224", "672", "--aug", "base",
             "--cache", CACHE_FULL, "--batch", "16", "--workers", "2"],
    "wide_best": ["--roi", "band", "--size", "224", "672", "--aug", "strong", "--cw", "--tta",
                  "--cache", CACHE_BAND, "--batch", "16", "--workers", "2"],
}
STAGES = {
    "stage1": ["baseline", "roi", "cw", "strong", "roi_cw_strong"],
    "stage2": ["wide", "wide_best"],
}


def run(tag):
    # 筛因素阶段不带 SVM+HOG：它跟训练配置无关，一遍就够，正式训练里再跑
    cmd = [PY, os.path.join(ROOT, "model", "train.py"), "--data", DATA,
           "--epochs", EPOCHS, "--folds", FOLDS, "--no-svm", "--tag", tag] + CONFIGS[tag]
    print(f"\n=== [{tag}]", flush=True)
    r = subprocess.run(cmd, cwd=ROOT)
    if r.returncode != 0:
        print(f"!!! {tag} 失败，退出码 {r.returncode}", flush=True)


def report():
    p = os.path.join(ROOT, "model", "weights", "ablation.json")
    if not os.path.exists(p):
        return
    with open(p, encoding="utf-8") as f:
        hist = json.load(f)
    hdr = f"{'配置':<14}{'ROI':<6}{'尺寸':<9}{'增强':<8}{'CW':<5}{'TTA':<5}{'ResNet18':<10}{'F1':<8}{'SVM+HOG':<9}轻量CNN"
    print("\n" + hdr)
    print("-" * len(hdr))
    for tag, d in hist.items():
        c = d.get("_config", {})
        r18 = d.get("resnet18", {})
        print(f"{tag:<14}{c.get('roi'):<6}{'x'.join(map(str, c.get('size', []))):<9}"
              f"{c.get('aug'):<8}{str(c.get('class_weight')):<5}{str(c.get('tta')):<5}"
              f"{r18.get('mean_acc'):<10}{r18.get('f1_macro'):<8}"
              f"{d.get('svm_hog', {}).get('mean_acc'):<9}{d.get('tinycnn', {}).get('mean_acc')}")


if __name__ == "__main__":
    tags = STAGES.get(sys.argv[1], sys.argv[1:]) if len(sys.argv) > 1 else list(CONFIGS)
    for t in tags:
        run(t)
    report()
