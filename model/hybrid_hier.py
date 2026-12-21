# -*- coding: utf-8 -*-
"""跨模型混搭层级工作点：tier1=E3+E5a 三分类高置信层，tier2=MM_work 二分类层。

与 r1_strengthen.py / mm_hier.py 同协议（各自保证 ≥0.90 精度，全局 τ 与留一刀 τ 两版）。
只读概率文件，结果写 model/weights/hybrid_hier.json。红线：不编造数据。
"""
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "weights")
TARGET = 0.90
T1_KEYS = ["E3_s2_tta_drop_vb", "E5a_coral"]
T2_KEY = "MM_work_s2_pc"


def load_boost(keys):
    bp = json.load(open(os.path.join(OUT, "boost_predictions.json"), encoding="utf-8"))
    recs = [bp[k] for k in keys]
    y = np.array([r["y"] for r in recs[0]])
    p = sum(np.array([r["prob"] for r in r_], float) for r_ in recs) / len(recs)
    sids = [r["sid"] for r in recs[0]]
    tools = np.array([r["tool"] for r in recs[0]])
    return sids, y, p, tools


def load_mm(sids):
    mm = {r["sid"]: r for r in
          json.load(open(os.path.join(OUT, "multimodal_predictions.json"), encoding="utf-8"))[T2_KEY]}
    p = np.array([mm[s]["prob"] for s in sids], float)
    y = np.array([mm[s]["y"] for s in sids])
    return p, y


def pick_taus(yy, pp1, pp2):
    """train 侧选两层阈值：tier1 在 pp1 上选三分类 τ，tier2 在 pp2 拒绝集上选二分类 τ。"""
    c, pr = pp1.max(1), pp1.argmax(1)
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
    q = np.stack([pp2[rj][:, 0], pp2[rj][:, 1] + pp2[rj][:, 2]], 1)
    q /= q.sum(1, keepdims=True)
    c2, pr2 = q.max(1), (q.argmax(1) == 0).astype(int)
    o2 = np.argsort(-c2)
    cu2 = np.cumsum((pr2 == yb)[o2])
    ks2 = [k for k in range(1, int(rj.sum()) + 1) if cu2[k - 1] / k >= TARGET]
    tau2 = float(c2[o2][max(ks2) - 1]) if ks2 else None
    return tau1, tau2


def apply_tiers(y, p1, p2, tau1, tau2, idx):
    conf, pred = p1.max(1), p1.argmax(1)
    m1 = np.zeros(len(y), bool)
    m2 = np.zeros(len(y), bool)
    c1 = conf[idx] >= tau1
    m1[idx[c1]] = True
    if tau2 is not None:
        rj = idx[~c1]
        q = np.stack([p2[rj][:, 0], p2[rj][:, 1] + p2[rj][:, 2]], 1)
        q /= q.sum(1, keepdims=True)
        m2[rj[q.max(1) >= tau2]] = True
    return m1, m2


def score(y, p1, p2, m1, m2):
    pred = p1.argmax(1)
    hits = int((pred[m1] == y[m1]).sum())
    binpred = (p2[:, 0] >= p2[:, 1] + p2[:, 2]).astype(int)
    hits += int((binpred[m2] == (y == 0).astype(int)[m2]).sum())
    n = int(m1.sum() + m2.sum())
    return {"n": n, "coverage": round(n / len(y), 4),
            "acc": round(hits / n, 4) if n else None,
            "tier1_n": int(m1.sum()), "tier2_n": int(m2.sum())}


def main():
    sids, y, p1, tools = load_boost(T1_KEYS)
    p2, y_mm = load_mm(sids)
    assert (y_mm == y).all(), "sid 对齐失败"

    # 全局 τ
    conf, pred = p1.max(1), p1.argmax(1)
    ok = pred == y
    o = np.argsort(-conf)
    cum = np.cumsum(ok[o])
    ks = [k for k in range(1, len(y) + 1) if cum[k - 1] / k >= TARGET]
    t1 = max(ks)
    tau1_g = float(conf[o][t1 - 1])
    rej = ~np.isin(np.arange(len(y)), o[:t1])
    yb = (y[rej] == 0).astype(int)
    q = np.stack([p2[rej][:, 0], p2[rej][:, 1] + p2[rej][:, 2]], 1)
    q /= q.sum(1, keepdims=True)
    okb = ((q.argmax(1) == 0).astype(int) == yb)
    o2 = np.argsort(-q.max(1))
    cu2 = np.cumsum(okb[o2])
    t2 = max(k for k in range(1, int(rej.sum()) + 1) if cu2[k - 1] / k >= TARGET)
    tau2_g = float(q.max(1)[o2][t2 - 1])
    m1 = np.zeros(len(y), bool)
    m1[o[:t1]] = True
    m2 = np.zeros(len(y), bool)
    m2[np.where(rej)[0][q.max(1) >= tau2_g]] = True
    hier = score(y, p1, p2, m1, m2)
    hier["tier1_acc"] = round(float(cum[t1 - 1] / t1), 4)
    hier["tier2_acc"] = round(float(cu2[t2 - 1] / t2), 4)
    hier["tau1"] = round(tau1_g, 4)
    hier["tau2"] = round(tau2_g, 4)

    # 留一刀 τ
    u1 = np.zeros(len(y), bool)
    u2 = np.zeros(len(y), bool)
    for t in np.unique(tools):
        tr = tools != t
        tau1, tau2 = pick_taus(y[tr], p1[tr], p2[tr])
        if tau1 is None:
            continue
        m1f, m2f = apply_tiers(y, p1, p2, tau1, tau2, np.where(tools == t)[0])
        u1 |= m1f
        u2 |= m2f
    hier_loto = score(y, p1, p2, u1, u2)

    out = {
        "tier1_runs": T1_KEYS, "tier2_run": T2_KEY,
        "target": TARGET,
        "hierarchical_global_tau": hier,
        "hierarchical_loto_tau": hier_loto,
        "note": "tier1 三分类（E3+E5a 集成）；tier2 二分类轻微 vs 非轻微（MM_work）；与 r1_strengthen 同协议",
    }
    with open(os.path.join(OUT, "hybrid_hier.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    for k in ("hierarchical_global_tau", "hierarchical_loto_tau"):
        v = out[k]
        print("%s: acc=%.4f cov=%.4f (t1=%d t2=%d)" % (
            k, v["acc"], v["coverage"], v["tier1_n"], v["tier2_n"]))
    print("已写 model/weights/hybrid_hier.json")


if __name__ == "__main__":
    main()
