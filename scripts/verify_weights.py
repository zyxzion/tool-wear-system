# -*- coding: utf-8 -*-
"""核验部署权重的实际识别效果。

训练脚本最后保存的那份权重，是“训练时没见过最后一把刀”的模型，正好可以
拿那把刀的全部图片当留出集做一次端到端实测——走的是后端推理服务同一条
路径（含 ROI 裁剪、尺寸缩放、可选的 TTA），不另写一套预处理。

用法：
  python scripts/verify_weights.py                # 默认测 T10
  python scripts/verify_weights.py --tool T07
"""
import argparse
import json
import os
import sys
from collections import Counter

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "backend"))

from app.services.cnn_infer import predict_image  # noqa: E402

CLASSES = ["轻微", "中等", "严重"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join(HERE, "data", "wear_images"))
    ap.add_argument("--tool", default="T10")
    args = ap.parse_args()

    root = os.path.join(args.data, args.tool)
    if not os.path.isdir(root):
        raise SystemExit(f"找不到刀具目录：{root}")

    cm = [[0] * 3 for _ in range(3)]
    conf = []
    for label in CLASSES:
        d = os.path.join(root, label)
        if not os.path.isdir(d):
            continue
        for f in sorted(os.listdir(d)):
            if not f.lower().endswith((".jpg", ".jpeg", ".png", ".bmp")):
                continue
            r = predict_image(os.path.join(d, f))
            cm[CLASSES.index(label)][CLASSES.index(r["wear_level"])] += 1
            conf.append(r["confidence"])

    total = sum(sum(row) for row in cm)
    ok = sum(cm[i][i] for i in range(3))
    per_cls = []
    for i in range(3):
        tp = cm[i][i]
        fp = sum(cm[j][i] for j in range(3)) - tp
        fn = sum(cm[i]) - tp
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        per_cls.append({"precision": round(p, 4), "recall": round(r, 4),
                        "f1": round(2 * p * r / (p + r), 4) if p + r else 0.0})

    out = {"tool": args.tool, "samples": total, "accuracy": round(ok / total, 4) if total else 0.0,
           "mean_confidence": round(sum(conf) / len(conf), 4) if conf else 0.0,
           "confusion_matrix": cm, "per_class": per_cls}
    print(json.dumps(out, ensure_ascii=False, indent=2))

    with open(os.path.join(HERE, "model", "weights", "deploy_verify.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
