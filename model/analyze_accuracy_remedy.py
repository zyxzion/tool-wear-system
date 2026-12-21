"""90% 精度差距的决策层提分路径实测（只读分析，不训练、不改任何既有结果）。

数据源：model/weights/loto_predictions.json —— 论文 6.5 节「独立重跑组」的
10 折留一刀逐样本预测，图像级命中 356/512 = 0.6953。
注意：这不是 6.4 节部署配置（0.7168 折均 / 0.7188 合并矩阵）那批预测，
两批不混用、不相减、不互相替代。本脚本只做口径内的决策层分析。

输出：model/weights/accuracy_remedy.json（独立文件，不覆盖任何既有 JSON）。

用法：
    python model/analyze_accuracy_remedy.py
    python model/analyze_accuracy_remedy.py --target 0.90
"""
import argparse
import collections
import json
import os
import re

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WEIGHTS = os.path.join(ROOT, "model", "weights")
LOTO = os.path.join(WEIGHTS, "loto_predictions.json")
BIN = os.path.join(WEIGHTS, "binary_predictions.json")
OUT = os.path.join(WEIGHTS, "accuracy_remedy.json")


def load(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def acc(rows):
    return (sum(1 for x in rows if x["y"] == x["pred"]) / len(rows)) if rows else 0.0


def unit_key(sid):
    """采集单元：sid 形如 T1R2B1，取 T1R2（同一刀具同一采集轮的 4 帧）。
    该边界来自采集编号，不依赖真值标签，部署时可知。"""
    m = re.match(r"^(T\d+R\d+)", sid)
    return m.group(1) if m else sid


def selective_curve(rows, target):
    """选择性预测 risk-coverage：按 conf 降序逐步纳入，自动判定精度-覆盖率曲线。
    返回若干门限点，以及『自动判定精度 >= target 时的最大覆盖率』工作点。"""
    ordered = sorted(rows, key=lambda x: x["conf"], reverse=True)
    n = len(ordered)
    hits = 0
    points = []
    best = None
    for i, x in enumerate(ordered, 1):
        hits += 1 if x["y"] == x["pred"] else 0
        a = hits / i
        cov = i / n
        if a >= target:
            best = {"rank": i, "tau": round(x["conf"], 4),
                    "coverage": round(cov, 4), "auto_n": i,
                    "auto_acc": round(a, 4), "manual_n": n - i}
    for tau in (0.80, 0.90, 0.95, 0.98, 0.99, 0.995):
        sub = [x for x in rows if x["conf"] >= tau]
        points.append({"tau": tau, "coverage": round(len(sub) / n, 4),
                       "auto_n": len(sub), "auto_acc": round(acc(sub), 4),
                       "manual_n": n - len(sub),
                       "auto_errors": sum(1 for x in sub if x["y"] != x["pred"])})
    return {"target": target, "n": n,
            "best_workpoint": best,
            "threshold_points": points,
            "note": "auto_acc 为被自动判定子集上的精度；其余样本转人工复核，"
                    "不计入模型自动精度。人工复核精度不可假设 100%（见 F），"
                    "故不据此推算系统闭环达标精度。"}


def unit_aggregate(rows):
    """按采集单元做 4 帧多数投票。平局取较严重等级（工业过判优先）。"""
    g = collections.defaultdict(list)
    for x in rows:
        g[unit_key(x["sid"])].append(x)

    def majority(vals, tie_severe=True):
        c = collections.Counter(vals)
        top = max(c.values())
        cand = [k for k, v in c.items() if v == top]
        return max(cand) if (tie_severe and len(cand) > 1) else cand[0]

    pure, tie_units, rows_u = 0, 0, []
    for k, v in sorted(g.items()):
        ys = [x["y"] for x in v]
        if len(set(ys)) == 1:
            pure += 1
        c = collections.Counter(ys)
        if max(c.values()) == len(ys) / 2 and len(c) == 2 and len(ys) % 2 == 0:
            tie_units += 1
        rows_u.append({"unit": k, "frames": len(v),
                       "y": majority(ys), "pred": majority([x["pred"] for x in v]),
                       "pure_label": len(set(ys)) == 1,
                       "unanimous_pred": len({x["pred"] for x in v}) == 1})
    pure_rows = [u for u in rows_u if u["pure_label"]]
    unan_rows = [u for u in rows_u if u["unanimous_pred"]]
    return {
        "units": len(rows_u), "frames_per_unit": sorted({u["frames"] for u in rows_u}),
        "pure_label_units": pure, "tie_units": tie_units,
        "unit_level_acc": round(acc(rows_u), 4),
        "unit_level_hit": sum(1 for u in rows_u if u["y"] == u["pred"]),
        "pure_subset_acc": round(acc(pure_rows), 4),
        "pure_subset_n": len(pure_rows),
        "unanimous_pred_units": len(unan_rows),
        "unanimous_coverage": round(len(unan_rows) / len(rows_u), 4),
        "unanimous_acc": round(acc(unan_rows), 4),
        "note": "单元边界取自 sid 的 T_R 前缀（不依赖真值）；单元真值取帧内多数标注，"
                "平局取较严重等级。整把刀具标签跨三阶段，故『整刀投票』不成立，未采用。",
    }


def vb_band_scan(rows, target):
    """扫描 VB 过渡带：带外自动判定、带内转人工 VB 复核，
    找『自动判定精度 >= target 且人工复核量最小』的区间。"""
    los = list(range(40, 111, 5))
    his = list(range(95, 181, 5))
    best = None
    for lo in los:
        for hi in his:
            if hi <= lo:
                continue
            outside = [x for x in rows if x["vb"] < lo or x["vb"] >= hi]
            if len(outside) < 100:
                continue
            a = acc(outside)
            if a >= target:
                manual = len(rows) - len(outside)
                cand = {"lo_um": lo, "hi_um": hi,
                        "band": "[%d, %d) um" % (lo, hi),
                        "auto_coverage": round(len(outside) / len(rows), 4),
                        "auto_n": len(outside), "auto_acc": round(a, 4),
                        "manual_n": manual}
                if best is None or cand["auto_coverage"] > best["auto_coverage"]:
                    best = cand
    # 固定几个物理含义明确的区间做展示
    fixed = []
    for lo, hi in ((70, 120), (65, 130), (60, 140), (70, 150)):
        outside = [x for x in rows if x["vb"] < lo or x["vb"] >= hi]
        fixed.append({"band": "[%d, %d) um" % (lo, hi),
                      "auto_coverage": round(len(outside) / len(rows), 4),
                      "auto_n": len(outside), "auto_acc": round(acc(outside), 4),
                      "manual_n": len(rows) - len(outside)})
    # 按 VB 分箱的错误率
    bins = [(0, 50), (50, 70), (70, 90), (90, 110), (110, 130), (130, 150), (150, 999)]
    profile = []
    for lo, hi in bins:
        sub = [x for x in rows if lo <= x["vb"] < hi]
        profile.append({"vb_um": "[%d,%d)" % (lo, hi), "n": len(sub),
                        "errors": sum(1 for x in sub if x["y"] != x["pred"]),
                        "acc": round(acc(sub), 4) if sub else None})
    return {"target": target, "best_band": best, "fixed_bands": fixed,
            "error_profile_by_vb": profile,
            "note": "VB 为数据集自带的后刀面磨损实测值(um)。带内样本转人工实测复核；"
                    "auto_acc 只统计带外自动判定样本。按 VB 复核与形貌三阶段标签体系"
                    "不对应，不可假设复核 100% 正确（见 F）。"}


def criteria_mismatch(rows):
    """任务书 ISO 3685 阈值(<0.15 / 0.15-0.3 / >=0.3 mm = 150/300 um)与数据集标注的兼容性。"""
    c = collections.Counter()
    for x in rows:
        vb = x["vb"]
        lv = 0 if vb < 150 else (1 if vb < 300 else 2)
        c[(x["image_label"], lv)] += 1
    by_task = collections.Counter(0 if x["vb"] < 150 else (1 if x["vb"] < 300 else 2)
                                  for x in rows)
    return {
        "task_thresholds_um": [150, 300],
        "task_level_counts": {"轻微(<150um)": by_task[0],
                               "中等(150-300um)": by_task[1],
                               "严重(>=300um)": by_task[2]},
        "task_level_ratios": {k: round(v / len(rows), 4) for k, v in
                              {"轻微": by_task[0], "中等": by_task[1], "严重": by_task[2]}.items()},
        "dataset_label_counts": dict(collections.Counter(x["image_label"] for x in rows)),
        "cross_table": [{"image_label": k[0], "task_level": k[1], "n": v}
                        for k, v in sorted(c.items())],
        "note": "按任务书 VB 阈值切分，93.6% 样本落入『轻微』，且 >=150um 的 33 张全部"
                "是 dulled；数据集标签实为形貌三阶段(sharp/used/dulled)，与 VB 阈值"
                "判据不兼容，无法形成可学习的三分类。此为任务设定冲突，非模型能力问题。",
    }


def sync_and_errors(rows):
    s = {}
    for flag in (True, False):
        sub = [x for x in rows if x["sync"] is flag]
        s["sync_%s" % str(flag).lower()] = {
            "n": len(sub), "hit": sum(1 for x in sub if x["y"] == x["pred"]),
            "acc": round(acc(sub), 4)}
    errs = [x for x in rows if x["y"] != x["pred"]]
    adj = sum(1 for x in errs if abs(x["y"] - x["pred"]) == 1)
    per_class = {}
    for y in (0, 1, 2):
        sub = [x for x in rows if x["y"] == y]
        per_class[str(y)] = {"n": len(sub),
                             "errors": sum(1 for x in sub if x["y"] != x["pred"]),
                             "acc": round(acc(sub), 4)}
    return {"sync_effect": s, "total_errors": len(errs),
            "adjacent_errors": adj,
            "adjacent_ratio": round(adj / len(errs), 4) if errs else None,
            "cross_two_level_errors": len(errs) - adj,
            "per_class": per_class,
            "note": "sync=False 的 71 条为 phase 与 image_label 不同步的标注冲突样本。"}


def label_noise_reference():
    """只读引用 external_validation.json：标注体系本身的一致性上限。"""
    d = load(os.path.join(WEIGHTS, "external_validation.json"))
    cm = d.get("cross_modal_reference", {})
    return {
        "source": "model/weights/external_validation.json",
        "observed_agreement_force_vs_image": cm.get("observed_agreement"),
        "cohen_kappa_vs_force_phase": cm.get("cohen_kappa_vs_force_phase"),
        "cohen_kappa_vs_image_label": cm.get("cohen_kappa_vs_image_label"),
        "sync_subset_acc": cm.get("sync_subset", {}).get("acc_vs_image_label"),
        "nosync_subset_acc": cm.get("nosync_subset", {}).get("acc_vs_image_label"),
        "note": "连力信号阶段与形貌标签这两个『客观』标注源之间观测一致率也仅 0.6836、"
                "kappa 约 0.52-0.54，说明标注体系噪声大、存在不可约的贝叶斯误差。"
                "因此人工复核不可假设 100% 正确，不能据此推算『系统闭环达标精度』。",
    }


def recommendations():
    """分级办法清单：性质、依据、代价、是否建议。"""
    return [
        {"id": "R1", "name": "选择性预测（高置信自动 + 低置信转人工 VB 复核）",
         "nature": "工程决策层，人机协同服务等级约定",
         "evidence": "A/A2",
         "effect": "三分类自动判定精度 0.9016 时覆盖 35.74%；二分类 0.9003 时覆盖 58.79%",
         "cost": "分别需 64.26% / 41.21% 样本转人工；人工复核精度不可假设 100%",
         "recommended": "可作为答辩中的工程兜底方案，但须明示覆盖率代价，"
                        "不得表述为『模型识别率达到 90%』"},
        {"id": "R2", "name": "改用二分类换刀判据（需换刀 / 不需换刀）",
         "nature": "任务定义变更，需导师认可",
         "evidence": "binary_metrics.json（已完成补充实验）",
         "effect": "折均 0.7918、合并矩阵 0.7988，仍低于 90%",
         "cost": "改变任务书三分类定义，只能另列补充指标",
         "recommended": "已完成，作为补充指标另列；不能替换主指标"},
        {"id": "R3", "name": "多帧/采集单元多数投票",
         "nature": "决策层聚合",
         "evidence": "B",
         "effect": "单元级 0.6797（低于图像级）、纯标签单元 0.8148、全票一致 0.8077",
         "cost": "47/128 单元内部标签混合，整刀标签跨三阶段",
         "recommended": "实测不成立，不采用"},
        {"id": "R4", "name": "VB 过渡带剔除 + 人工实测复核",
         "nature": "工程决策层",
         "evidence": "C / external_validation.vb_stratified",
         "effect": "最优区间 [45,130) um 下自动精度 0.9000，仅覆盖 35.16%",
         "cost": "64.84% 转人工；VB 阈值与形貌标签体系不对应",
         "recommended": "与 R1 同价，可作为机理佐证，不作为独立达标手段"},
        {"id": "R5", "name": "按任务书 ISO 3685 VB 阈值重新标注后重训",
         "nature": "数据/标注层改动",
         "evidence": "D",
         "effect": "按 150/300 um 切分为 479/30/3，93.6% 落入『轻微』",
         "cost": "近乎单类，无法形成可学习三分类",
         "recommended": "不可行；仅用于 6.3 节差距归因"},
        {"id": "R6", "name": "硬提三分类模型（VB 回归再分箱 / 更深骨干 / 多模态 / 扩充刀具）",
         "nature": "模型与数据层攻坚",
         "evidence": "6.4 消融（ROI 0.7008、强增强 0.7017 均低于基线）、"
                     "train_fusion.py 已放弃、CPU+460 张/折过拟合",
         "effect": "理论有空间，现有 512 张/10 把刀 + 标注噪声下无可靠增益",
         "cost": "需新增带 VB 金标的工况数据集与更多刀具，超出毕设周期",
         "recommended": "本周期不做；写入论文展望"},
        {"id": "R7", "name": "改为样本随机划分评估口径",
         "nature": "评估口径变更",
         "evidence": "train.py 注释自陈『评估结果会明显虚高』",
         "effect": "可轻松超过 90%",
         "cost": "同一把刀图像同时进入训练与测试，直接违反任务书 LOTO 协议",
         "recommended": "明确不做（数据泄漏、违反任务书、破坏已披露一致性）"},
    ]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", type=float, default=0.90)
    ap.add_argument("--out", default=OUT)
    args = ap.parse_args()

    loto = load(LOTO)
    binp = load(BIN)

    result = {
        "title": "90% 精度差距：决策层提分路径实测",
        "source": {
            "file": "model/weights/loto_predictions.json",
            "group": "论文 6.5 节『独立重跑组』10 折 LOTO 逐样本预测",
            "n": len(loto),
            "image_level_hit": sum(1 for x in loto if x["y"] == x["pred"]),
            "image_level_acc": round(acc(loto), 4),
            "label_definition": "y 与 image_label 一一对应：0=sharp / 1=used / 2=dulled（形貌三阶段）",
            "warning": "本批预测不是 6.4 节部署配置(0.7168 折均 / 0.7188 合并矩阵)。"
                       "两批不混用、不相减、不互相替代；以下所有数值均为本批口径内的"
                       "决策层分析，不改写任何已披露实验数值。",
        },
        "A_selective_prediction_3class": selective_curve(loto, args.target),
        "A2_selective_prediction_binary": selective_curve(binp, args.target),
        "B_multiframe_unit_aggregation": unit_aggregate(loto),
        "C_vb_transition_band_review": vb_band_scan(loto, args.target),
        "D_criteria_mismatch_evidence": criteria_mismatch(loto),
        "E_sync_and_error_structure": sync_and_errors(loto),
        "F_label_system_noise": label_noise_reference(),
        "G_recommendations": recommendations(),
        "notes": [
            "A/A2 为选择性预测：高置信样本自动判定，其余转人工复核；报告的是自动判定"
            "子集精度与覆盖率，不是全量图像级精度。",
            "B 以采集单元(4 帧)为判定单位，边界来自 sid 编号、不依赖真值；整刀标签跨"
            "三阶段，整刀投票不成立。",
            "C 把 VB 过渡带转人工实测复核，带外自动判定；人工复核视为按 ISO 3685 实测"
            "判定，不计入模型自动精度。",
            "以上 A/B/C 均为『工程决策层』办法：以覆盖率或人工复核成本换取自动判定"
            "精度，属人机协同服务等级约定，不等于三分类模型本身达到 90%。",
            "D 为任务书 VB 判据与数据集标注体系不兼容的量化证据，用于差距归因，"
            "不是提分手段。",
            "重要：人工复核不可假设 100% 正确（见 F）。external_validation.json 显示"
            "力信号阶段与形貌标签观测一致率仅 0.6836、kappa 约 0.52-0.54，且 VB 阈值"
            "与形貌三阶段标签体系不对应。故本报告只给『自动判定子集精度 + 覆盖率』，"
            "不推算任何『系统闭环达标精度』，也不宣称模型识别率达到 90%。",
            "本脚本只读，不训练、不启动服务、不修改任何既有结果文件。",
        ],
    }

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    a = result["A_selective_prediction_3class"]["best_workpoint"]
    a2 = result["A2_selective_prediction_binary"]["best_workpoint"]
    c = result["C_vb_transition_band_review"]["best_band"]
    print("=== 基线（6.5 独立重跑组，图像级） ===")
    print("  ", result["source"]["image_level_hit"], "/", len(loto),
          "=", result["source"]["image_level_acc"])
    print("=== A 三分类置信度分流：精度>=%.2f 的最大覆盖率工作点 ===" % args.target)
    print("  ", a)
    print("=== A2 二分类重训置信度分流 ===")
    print("  ", a2)
    print("=== B 4 帧单元聚合 ===")
    b = result["B_multiframe_unit_aggregation"]
    print("   单元级", b["unit_level_acc"], "纯标签子集", b["pure_subset_acc"],
          "全票一致覆盖率", b["unanimous_coverage"], "全票精度", b["unanimous_acc"])
    print("=== C VB 过渡带复核最优区间 ===")
    print("  ", c)
    print("=== D 任务书阈值切分 ===")
    print("  ", result["D_criteria_mismatch_evidence"]["task_level_counts"])
    print("=== E 错误结构 ===")
    e = result["E_sync_and_error_structure"]
    print("   相邻等级误判", e["adjacent_errors"], "/", e["total_errors"],
          "=", e["adjacent_ratio"], " sync=true 精度",
          e["sync_effect"]["sync_true"]["acc"])
    print("=== F 标注体系一致性上限 ===")
    f = result["F_label_system_noise"]
    print("   力信号 vs 形貌标签一致率", f["observed_agreement_force_vs_image"],
          "kappa", f["cohen_kappa_vs_image_label"])
    print("=== G 办法清单 ===", len(result["G_recommendations"]), "条")
    print("=== 输出 ===", args.out)


if __name__ == "__main__":
    main()
