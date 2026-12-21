# -*- coding: utf-8 -*-
"""跨配方集成：把 boost_predictions.json 中若干 run_key 的逐样本概率平均，
重算 LOTO 口径指标（折均 / 合并矩阵 / macro P·R·F1），写回 cv_metrics_boost.json。

用法：
  python model/combine_boost.py A_strong_mix04 B_base_nomix C_base_mix02
"""
import json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from train import fold_metrics  # noqa: E402

OUT = os.path.join(HERE, "weights")


def main():
    keys = sys.argv[1:]
    if len(keys) < 2:
        raise SystemExit("至少给两个 run_key")
    preds = json.load(open(os.path.join(OUT, "boost_predictions.json"), encoding="utf-8"))
    missing = [k for k in keys if k not in preds]
    if missing:
        raise SystemExit(f"boost_predictions.json 里没有：{missing}")
    by_sid = {}
    for k in keys:
        for r in preds[k]:
            rec = by_sid.setdefault(r["sid"], {"y": r["y"], "tool": r["tool"], "prob": []})
            rec["prob"].append(r["prob"])
    sids = sorted(by_sid, key=lambda s: (by_sid[s]["tool"], s))
    labels, final = [], []
    for s in sids:
        rec = by_sid[s]
        pred = int(np.mean(rec["prob"], axis=0).argmax())
        labels.append(rec["y"])
        final.append(pred)
    acc = float((np.array(final) == np.array(labels)).mean())
    cm, (p, r, f1) = fold_metrics(final, labels)
    tools = [by_sid[s]["tool"] for s in sids]
    fold_accs = []
    for t in sorted(set(tools)):
        idx = [i for i, tt in enumerate(tools) if tt == t]
        fold_accs.append(round(float((np.array(final)[idx] == np.array(labels)[idx]).mean()), 4))
    entry = {
        "mean_acc": round(float(np.mean(fold_accs)), 4),
        "folds": len(fold_accs),
        "fold_accs": fold_accs,
        "precision_macro": round(p, 4),
        "recall_macro": round(r, 4),
        "f1_macro": round(f1, 4),
        "confusion_matrix": cm.tolist(),
        "merged_acc": round(acc, 4),
        "_config": {"recipe_ensemble": keys,
                    "protocol": "LOTO 同口径；跨 run_key 概率平均后 argmax"},
        "_baseline_ref": 0.7168,
    }
    name = "recipe_ens_" + "+".join(keys)
    path = os.path.join(OUT, "cv_metrics_boost.json")
    hist = json.load(open(path, encoding="utf-8")) if os.path.exists(path) else {}
    hist[name] = entry
    json.dump(hist, open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(json.dumps(entry, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
