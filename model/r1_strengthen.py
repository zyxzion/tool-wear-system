# -*- coding: utf-8 -*-
"""R1 口径强化：多 run 概率集成 + 留一刀温度校准 → 重扫选择性预测工作点。

输入：model/weights/boost_predictions.json（各 run 的 TTA 集成逐样本概率）
输出：model/weights/r1_strengthen.json（各组合七工作点 + 最宽 ≥0.90 工作点），
     并打印与论文现值（E2 τ=0.9498 / 0.9022@43.95%）的对比。

协议说明（保持与 accuracy_remedy.json / 论文补充表 6-2 同口径）：
  - 工作点 τ 在全部 512 张上扫（事后操作点分析，论文已如实披露）；
  - 温度校准 T 严格留一刀：对每一折（刀具），用其余 9 折样本拟合 T，再作用到该折，
    池化后得到校准概率，不接触被校准折的标签。
红线：只读既有预测，不训练、不改 cv_metrics.json / 已披露数值。
"""
import itertools
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "weights")
PRED = os.path.join(OUT, "boost_predictions.json")
PAPER_TAU, PAPER_ACC, PAPER_COV = 0.949780, 0.9022, 0.4395
TARGET = 0.90


def load_runs():
    with open(PRED, encoding="utf-8") as f:
        return json.load(f)


def as_arrays(records, prob_key="prob"):
    y = np.array([r["y"] for r in records])
    p = np.array([r[prob_key] for r in records], dtype=np.float64)
    tools = np.array([r["tool"] for r in records])
    return y, p, tools


def temp_scale(probs, T):
    logits = np.log(np.clip(probs, 1e-12, 1.0)) / T
    e = np.exp(logits - logits.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


def fit_T_loto(y, p, tools):
    """留一刀温度校准：每一折用其余刀具拟合 T（NLL 最小），作用到该折。"""
    out = np.zeros_like(p)
    Ts = []
    for t in np.unique(tools):
        m = tools != t
        best_T, best_nll = 1.0, np.inf
        for T in np.linspace(0.25, 4.0, 76):
            q = temp_scale(p[m], T)
            nll = -np.log(np.clip(q[np.arange(m.sum()), y[m]], 1e-12, 1.0)).mean()
            if nll < best_nll:
                best_nll, best_T = nll, float(T)
        out[~m] = temp_scale(p[~m], best_T)
        Ts.append(best_T)
    return out, Ts


def workpoint_sweep_loto_tau(y, p, tools, target=TARGET):
    """留一刀工作点：每折 τ 由其余 9 折样本选出（该子集上最宽 ≥target），
    应用到留出折；池化得全量自动判定数/精度/覆盖。完全无泄漏。"""
    conf = p.max(1)
    pred = p.argmax(1)
    auto = np.zeros(len(y), dtype=bool)
    taus = {}
    for t in np.unique(tools):
        m = tools != t
        c, ok = conf[m], (pred == y)[m]
        best_tau = None
        for k in range(1, m.sum() + 1):
            order = np.argsort(-c)
            acc = ok[order][:k].mean()
            if acc >= target:
                best_tau = float(c[order][k - 1])
        taus[str(t)] = None if best_tau is None else round(best_tau, 4)
        if best_tau is not None:
            auto[~m] = conf[~m] >= best_tau
    n_auto = int(auto.sum())
    if n_auto == 0:
        return None, taus
    acc_auto = float((pred[auto] == y[auto]).mean())
    return {"tau_policy": "per-fold LOTO", "n": n_auto, "coverage": round(n_auto / len(y), 4),
            "acc": round(acc_auto, 4), "fold_taus": taus}, taus


def hierarchical_sweep(y, p, target=TARGET):
    """层级选择：第一层三分类高置信自动判定；被拒样本进第二层二分类
    （轻微 vs 中等+严重），两层各自在池化口径上保证 ≥target。
    返回两层合计覆盖率（各自 ≥target 时合计精度亦 ≥target）。"""
    conf = p.max(1)
    pred = p.argmax(1)
    ok3 = pred == y
    order = np.argsort(-conf)
    n = len(y)
    # 第一层：最宽 ≥target 的三分类工作点
    tier1 = None
    cum_ok = np.cumsum(ok3[order])
    for k in range(1, n + 1):
        if cum_ok[k - 1] / k >= target:
            tier1 = k
    if tier1 is None:
        return None
    tau1 = float(conf[order][tier1 - 1])
    m1 = np.zeros(n, dtype=bool)
    m1[order[:tier1]] = True
    # 第二层：在被拒样本上做二分类（轻微 vs 非轻微）
    rej = ~m1
    yb = (y[rej] == 0).astype(int)          # 1=轻微 0=非轻微
    pb = np.stack([p[rej][:, 0], p[rej][:, 1] + p[rej][:, 2]], 1)  # [轻微, 非轻微]
    pb = pb / pb.sum(1, keepdims=True)
    cb = pb.max(1)
    pred_b = (pb.argmax(1) == 0).astype(int)   # 1=轻微（与 yb 同向）
    okb = pred_b == yb
    order2 = np.argsort(-cb)
    nr = int(rej.sum())
    tier2 = 0
    cum2 = np.cumsum(okb[order2])
    for k in range(1, nr + 1):
        if cum2[k - 1] / k >= target:
            tier2 = k
    tau2 = float(cb[order2][tier2 - 1]) if tier2 else None
    n_auto = int(m1.sum()) + tier2
    # 合计精度（两层各自 ≥target ⇒ 合计 ≥target）
    hits = int(cum_ok[tier1 - 1])
    if tier2:
        hits += int(cum2[tier2 - 1])
    return {
        "tier1": {"tau": round(tau1, 4), "n": int(m1.sum()),
                  "coverage": round(m1.sum() / n, 4), "acc": round(cum_ok[tier1 - 1] / tier1, 4)},
        "tier2_binary": {"tau": tau2, "n": tier2,
                         "coverage": round(tier2 / n, 4),
                         "acc": None if not tier2 else round(cum2[tier2 - 1] / tier2, 4)},
        "combined_n": n_auto,
        "combined_coverage": round(n_auto / n, 4),
        "combined_acc": round(hits / n_auto, 4),
    }


def hierarchical_sweep_loto(y, p, tools, target=TARGET):
    """层级选择的留一刀版：每折两层阈值均由其余 9 折样本选出，应用到留出折。"""
    conf = p.max(1)
    pred = p.argmax(1)
    n = len(y)
    use1 = np.zeros(n, dtype=bool)
    use2 = np.zeros(n, dtype=bool)
    for t in np.unique(tools):
        m = tools != t
        h = hierarchical_sweep(y[m], p[m], target)
        if h is None:
            continue
        tau1 = h["tier1"]["tau"]
        tau2 = h["tier2_binary"]["tau"]
        idx = np.where(~m)[0]
        c1 = conf[idx] >= tau1
        use1[idx[c1]] = True
        if tau2 is not None:
            rej = idx[~c1]
            pb = np.stack([p[rej][:, 0], p[rej][:, 1] + p[rej][:, 2]], 1)
            pb = pb / pb.sum(1, keepdims=True)
            c2 = pb.max(1) >= tau2
            use2[rej[c2]] = True
    n_auto = int(use1.sum() + use2.sum())
    if n_auto == 0:
        return None
    hits = int((pred[use1] == y[use1]).sum())
    yb_all = (y == 0).astype(int)
    pred_b = (p[:, 0] >= p[:, 1] + p[:, 2]).astype(int)
    hits += int((pred_b[use2] == yb_all[use2]).sum())
    return {"policy": "per-fold LOTO 两层阈值", "n": n_auto,
            "coverage": round(n_auto / n, 4), "acc": round(hits / n_auto, 4),
            "tier1_n": int(use1.sum()), "tier2_n": int(use2.sum())}


def workpoint_sweep(y, p, target=TARGET):
    conf = p.max(1)
    pred = p.argmax(1)
    ok = pred == y
    order = np.argsort(-conf)
    n = len(y)
    rows, best = [], None
    cum_ok = np.cumsum(ok[order])
    for k in range(1, n + 1):
        acc = cum_ok[k - 1] / k
        tau = float(conf[order[k - 1]])
        rows.append((tau, k, k / n, acc))
    # 最宽 ≥target 的工作点（覆盖最大且精度≥target）
    cand = [r for r in rows if r[3] >= target]
    if cand:
        best = max(cand, key=lambda r: (r[2], r[3]))
    # 七工作点：按覆盖 20/30/40/50/60/70/80% 取该覆盖下精度最高的阈值（等价于该 k 的前缀）
    seven = []
    for cov in (0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80):
        k = max(1, int(round(cov * n)))
        tau, kk, cc, aa = rows[k - 1]
        seven.append({"tau": round(tau, 4), "n": kk, "coverage": round(cc, 4), "acc": round(aa, 4)})
    merged = round(float(ok.mean()), 4)
    return best, seven, merged


def analyze(runs, combos, prob_key):
    results = {}
    for name, keys in combos.items():
        if any(k not in runs for k in keys):
            print("[%-12s] %-18s 跳过（run_key 未落盘）" % (prob_key, name))
            continue
        recs = [runs[k] for k in keys]
        if prob_key not in recs[0][0]:
            continue
        y, p0, tools = as_arrays(recs[0], prob_key)
        for r in recs[1:]:
            y2, p2, t2 = as_arrays(r, prob_key)
            assert (y2 == y).all() and (t2 == tools).all(), name
            p0 = p0 + p2
        p_raw = p0 / len(recs)
        best, seven, merged = workpoint_sweep(y, p_raw)
        p_cal, Ts = fit_T_loto(y, p_raw, tools)
        best_c, seven_c, _ = workpoint_sweep(y, p_cal)
        loto_wp, _ = workpoint_sweep_loto_tau(y, p_raw, tools)
        hier = hierarchical_sweep(y, p_raw)
        hier_loto = hierarchical_sweep_loto(y, p_raw, tools)
        results[name] = {
            "runs": keys,
            "merged_acc_raw": merged,
            "best_workpoint_raw": None if best is None else
                {"tau": round(best[0], 4), "n": best[1], "coverage": round(best[2], 4), "acc": round(best[3], 4)},
            "best_workpoint_calibrated": None if best_c is None else
                {"tau": round(best_c[0], 4), "n": best_c[1], "coverage": round(best_c[2], 4), "acc": round(best_c[3], 4)},
            "loto_tau_workpoint": loto_wp,
            "hierarchical": hier,
            "hierarchical_loto": hier_loto,
            "seven_raw": seven,
            "seven_calibrated": seven_c,
            "fold_Ts": [round(t, 2) for t in Ts],
        }
        bw = results[name]["best_workpoint_raw"]
        bc = results[name]["best_workpoint_calibrated"]
        lw = results[name]["loto_tau_workpoint"]
        hw = results[name]["hierarchical"]
        hl = results[name]["hierarchical_loto"]
        def fmt(w):
            return "None" if not w else "%.4f@%.4f" % (w["acc"], w["coverage"])
        hstr = "None" if not hw else "%.4f@%.4f (二层补 %d 张)" % (
            hw["combined_acc"], hw["combined_coverage"], hw["tier2_binary"]["n"])
        lstr = "None" if not hl else "%.4f@%.4f" % (hl["acc"], hl["coverage"])
        print("[%-12s] %-18s merged=%.4f | raw %s | calib %s | loto-τ %s | 层级 %s | 层级loto %s"
              % (prob_key, name, merged, fmt(bw), fmt(bc), fmt(lw), hstr, lstr))
    return results


def main():
    runs = load_runs()
    combos = {
        "E2_paper": ["E2_s2_tta_drop"],
        "E3": ["E3_s2_tta_drop_vb"],
        "E3b_rep": ["E3b_probcollect"],
        "E5a": ["E5a_coral"],
        "E5ab_rep": ["E5ab_probcollect"],
        "E3+E5a": ["E3_s2_tta_drop_vb", "E5a_coral"],
        "E3b+E5ab": ["E3b_probcollect", "E5ab_probcollect"],
        "E3+E5a+E5c": ["E3_s2_tta_drop_vb", "E5a_coral", "E5c_focal"],
        "E1+E2+E3+E5a": ["E1_base_s2_tta", "E2_s2_tta_drop", "E3_s2_tta_drop_vb", "E5a_coral"],
        "ALL_improved": ["E1_base_s2_tta", "E2_s2_tta_drop", "E3_s2_tta_drop_vb",
                          "E4_s2_tta_drop_vb_r320ep30", "E5a_coral", "E5c_focal"],
    }
    out = {
        "paper_reference": {"tau": PAPER_TAU, "acc": PAPER_ACC, "coverage": PAPER_COV,
                            "source": "E2_s2_tta_drop TTA 集成概率（update_r2_metrics.py）"},
        "protocol": "τ 全量扫描（与补充表 6-2 同口径）；温度校准严格留一刀",
    }
    for pk in ("prob", "prob_plain"):
        sec = analyze(runs, combos, pk)
        if sec:
            out["tta_probs" if pk == "prob" else "plain_probs"] = sec
    with open(os.path.join(OUT, "r1_strengthen.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print("\n已写 model/weights/r1_strengthen.json")


if __name__ == "__main__":
    main()
