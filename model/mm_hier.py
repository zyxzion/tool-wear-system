# -*- coding: utf-8 -*-
"""MM_work_s2 层级选择性预测分析（与 r1_strengthen.py 同协议）。

两道闸：第一层三分类高置信自动判定，拒绝样本进第二层二分类（轻微 vs 非轻微），
各自保证 ≥0.90 精度。输出全局 τ 与留一刀 τ 两版工作点。

只读 multimodal_predictions.json，结果写 model/weights/mm_hier.json。
不触碰 cv_metrics.json / cv_metrics_multimodal.json。红线：不编造数据。
"""
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "weights")
TARGET = 0.90
RUN_KEY = "MM_work_s2_pc"


def load_run(key=RUN_KEY):
    preds = json.load(open(os.path.join(OUT, "multimodal_predictions.json"), encoding="utf-8"))
    recs = preds[key]
    y = np.array([r["y"] for r in recs])
    p = np.array([r["prob"] for r in recs], dtype=np.float64)
    tools = np.array([r["tool"] for r in recs])
    return y, p, tools


def tier_masks(y, p):
    """全局阈值两道闸，返回 (第一层mask, 第二层mask)。"""
    conf, pred = p.max(1), p.argmax(1)
    ok3 = pred == y
    order = np.argsort(-conf)
    cum = np.cumsum(ok3[order])
    ks = [k for k in range(1, len(y) + 1) if cum[k - 1] / k >= TARGET]
    if not ks:
        return np.zeros(len(y), bool), np.zeros(len(y), bool)
    t1 = max(ks)
    m1 = np.zeros(len(y), bool)
    m1[order[:t1]] = True
    rej = ~m1
    yb = (y[rej] == 0).astype(int)
    pb = np.stack([p[rej][:, 0], p[rej][:, 1] + p[rej][:, 2]], 1)
    pb /= pb.sum(1, keepdims=True)
    okb = ((pb.argmax(1) == 0).astype(int) == yb)
    o2 = np.argsort(-pb.max(1))
    cu2 = np.cumsum(okb[o2])
    ks2 = [k for k in range(1, int(rej.sum()) + 1) if cu2[k - 1] / k >= TARGET]
    m2 = np.zeros(len(y), bool)
    if ks2:
        tau2 = pb.max(1)[o2][max(ks2) - 1]
        idx = np.where(rej)[0]
        m2[idx[pb.max(1) >= tau2]] = True
    return m1, m2


def pick_taus(yy, pp):
    """在给定样本集（train 侧）上选两层阈值。返回 (tau1, tau2 or None)。"""
    c, pr = pp.max(1), pp.argmax(1)
    o = np.argsort(-c)
    cu = np.cumsum((pr == yy)[o])
    ks = [k for k in range(1, len(yy) + 1) if cu[k - 1] / k >= TARGET]
    if not ks:
        return None, None
    tau1 = float(c[o][max(ks) - 1])
    m1 = np.zeros(len(yy), bool)
    m1[o[:max(ks)]] = True
    rj = ~m1
    yb = (yy[rj] == 0).astype(int)
    p2 = np.stack([pp[rj][:, 0], pp[rj][:, 1] + pp[rj][:, 2]], 1)
    p2 /= p2.sum(1, keepdims=True)
    c2m, pr2 = p2.max(1), (p2.argmax(1) == 0).astype(int)
    o2 = np.argsort(-c2m)
    cu2 = np.cumsum((pr2 == yb)[o2])
    ks2 = [k for k in range(1, int(rj.sum()) + 1) if cu2[k - 1] / k >= TARGET]
    tau2 = float(c2m[o2][max(ks2) - 1]) if ks2 else None
    return tau1, tau2


def score(y, p, m1, m2):
    hits = int((p.argmax(1)[m1] == y[m1]).sum())
    yb = (y == 0).astype(int)
    bin_pred = (p[:, 0] >= p[:, 1] + p[:, 2]).astype(int)
    hits += int((bin_pred[m2] == yb[m2]).sum())
    n = int(m1.sum() + m2.sum())
    return {
        "n": n,
        "coverage": round(n / len(y), 4),
        "acc": round(hits / n, 4) if n else None,
        "tier1_n": int(m1.sum()),
        "tier2_n": int(m2.sum()),
    }


def loto_hier(y, p, tools):
    m1 = np.zeros(len(y), bool)
    m2 = np.zeros(len(y), bool)
    conf, pred = p.max(1), p.argmax(1)
    for t in np.unique(tools):
        tr = tools != t
        tau1, tau2 = pick_taus(y[tr], p[tr])
        if tau1 is None:
            continue
        idx = np.where(tools == t)[0]
        c1 = conf[idx] >= tau1
        m1[idx[c1]] = True
        if tau2 is not None:
            rj = idx[~c1]
            p2 = np.stack([p[rj][:, 0], p[rj][:, 1] + p[rj][:, 2]], 1)
            p2 /= p2.sum(1, keepdims=True)
            m2[rj[p2.max(1) >= tau2]] = True
    return score(y, p, m1, m2)


def single_tier(y, p):
    conf, pred = p.max(1), p.argmax(1)
    ok = pred == y
    order = np.argsort(-conf)
    cum = np.cumsum(ok[order])
    ks = [k for k in range(1, len(y) + 1) if cum[k - 1] / k >= TARGET]
    if not ks:
        return None
    t1 = max(ks)
    return {"n": t1, "coverage": round(t1 / len(y), 4),
            "acc": round(float(cum[t1 - 1] / t1), 4)}


def main():
    y, p, tools = load_run()
    merged = float((p.argmax(1) == y).mean())
    m1, m2 = tier_masks(y, p)
    hier = score(y, p, m1, m2)
    hier_loto = loto_hier(y, p, tools)
    single = single_tier(y, p)
    out = {
        "run_key": RUN_KEY,
        "merged_acc": round(merged, 4),
        "target": TARGET,
        "single_tier_global_tau": single,
        "hierarchical_global_tau": hier,
        "hierarchical_loto_tau": hier_loto,
        "note": "第二层为二分类（轻微 vs 非轻微）粒度；与 r1_strengthen.py 同协议",
    }
    with open(os.path.join(OUT, "mm_hier.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print("merged=%.4f" % merged)
    for k in ("single_tier_global_tau", "hierarchical_global_tau", "hierarchical_loto_tau"):
        v = out[k]
        if v is None:
            print(k, "None")
        else:
            print("%s: acc=%.4f cov=%.4f (t1=%s t2=%s)" % (
                k, v["acc"], v["coverage"], v.get("tier1_n", v.get("n")), v.get("tier2_n", "-")))
    print("已写 model/weights/mm_hier.json")


if __name__ == "__main__":
    main()
