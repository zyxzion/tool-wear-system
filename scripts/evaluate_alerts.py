"""寿命预警效果考核实验（对应开题 4.1.3）。

评估四个指标：预警与实际磨损等级吻合率、预警提前量、误报率、漏报率。
数据分两部分：
  A. 现有演示库（SQLite）中 4 把刀的横截面核对，只读、不改动；
  B. 按 ISO 3685 磨钝趋势构造的 8 把仿真刀具渐进磨损序列，用于回放预警
     逻辑、计算提前量并扫描机理预警阈值。

B 部分为演示构造数据，不是真实工况采集；结论只用于检验预警逻辑与
阈值敏感性，不代表现场部署效果。

运行：python scripts/evaluate_alerts.py
产出：model/weights/alert_evaluation.json
"""
import json
import os
import random
import sqlite3
import sys
from datetime import datetime

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "backend"))
from app.config import BASE_SPEED_V0, TAYLOR_N, DEFAULT_T0_MIN  # noqa: E402
from app.services.life_calc import corrected_life  # noqa: E402

VB_BLUNT = 0.30          # ISO 3685 磨钝标准
VB_MID = 0.15
LEVELS = ("轻微", "中等", "严重")


def vb_level(v):
    return "严重" if v >= VB_BLUNT else ("中等" if v >= VB_MID else "轻微")


# ---------------- A. 演示库横截面核对 ----------------
def demo_snapshot():
    path = os.path.join(ROOT, "data", "tool_wear.db")
    if not os.path.exists(path):
        return {"available": False, "reason": "演示库不存在"}
    con = sqlite3.connect("file:" + path.replace("\\", "/") + "?mode=ro", uri=True)
    rows = []
    for tid, code, rated in con.execute("select id, code, rated_life_min from tools order by id"):
        recs = con.execute(
            "select cutting_speed, duration_min, wear_vb from machining_records "
            "where tool_id=? order by created_at, id", (tid,)).fetchall()
        used = sum(r[1] or 0 for r in recs)
        speeds = [r[0] for r in recs if r[0]]
        avg_speed = sum(speeds) / len(speeds) if speeds else BASE_SPEED_V0
        T = corrected_life(rated or DEFAULT_T0_MIN, avg_speed)
        R = max(T - used, 0.0)
        ratio = R / T if T > 0 else 0.0
        latest_vb = next((r[2] for r in reversed(recs) if r[2] is not None), None)
        rows.append({
            "code": code, "record_count": len(recs),
            "used_min": round(used, 2), "avg_speed": round(avg_speed, 2),
            "corrected_life_min": round(T, 2), "remaining_min": round(R, 2),
            "remaining_ratio": round(ratio, 4),
            "latest_vb": latest_vb,
            "actual_level": vb_level(latest_vb) if latest_vb is not None else "未测量",
            "life_alert": bool(ratio < 0.2),
            "vb_alert": bool(latest_vb is not None and latest_vb >= VB_BLUNT),
        })
    con.close()
    return {"available": True, "tools": rows,
            "note": "机理预警按剩余额度低于 20% 判定；磨损量预警按 VB≥0.30 mm 判定。"}


# ---------------- B. 渐进磨损序列回放 ----------------
def build_tool(idx):
    random.seed(1000 + idx)
    # 修正寿命刻意分布在磨钝工时两侧：太短的刀必然提前预警，足够长的刀
    # 到序列结束也不触发，这样阈值扫描才能体现灵敏度与误报的权衡
    rated = [150, 140, 220, 130, 240, 170, 120, 180][idx]
    speed = [150, 155, 145, 160, 148, 152, 142, 158][idx]
    gamma = [1.0, 1.1, 0.9, 1.3, 1.0, 1.2, 0.95, 1.15][idx]
    # 两把刀终点 VB 低于磨钝标准，用于检验误报
    end_vb = [0.34, 0.38, 0.29, 0.36, 0.27, 0.40, 0.33, 0.31][idx]
    recs, cum = [], 0.0
    for i in range(20):
        dur = round(random.uniform(5, 10), 1)
        cum += dur
        vb = 0.04 + (end_vb - 0.04) * ((i / 19.0) ** gamma)
        vb += random.uniform(-0.006, 0.006)
        recs.append({"i": i, "dur": dur, "cum": round(cum, 2),
                     "vb": round(max(0.02, vb), 4)})
    return {"code": "SIM-%02d" % (idx + 1), "rated": rated, "speed": speed,
            "gamma": gamma, "end_vb": end_vb, "records": recs}


def replay(tool, ratio, channels):
    """逐条回放加工记录，返回首次预警与真实磨钝事件。"""
    T = corrected_life(tool["rated"], tool["speed"])
    first_alert = None
    for r in tool["records"]:
        used = r["cum"]
        R = max(T - used, 0.0)
        low_life = (R / T) < ratio if T > 0 else False
        severe = r["vb"] >= VB_BLUNT
        fire = ((channels == "life" and low_life)
                or (channels == "vb" and severe)
                or (channels == "both" and (low_life or severe)))
        if fire and first_alert is None:
            first_alert = {"i": r["i"], "cum": r["cum"], "vb": r["vb"],
                           "channel": "机理寿命" if low_life else "磨损量"}
    event = next((r for r in tool["records"] if r["vb"] >= VB_BLUNT), None)
    return {"T": round(T, 2), "first_alert": first_alert, "event": event}


def evaluate(tools, ratio, channels):
    tp = fp = fn = tn = early = 0
    leads_min, leads_steps, alert_vbs, channels_used = [], [], [], []
    per_tool = []
    for t in tools:
        r = replay(t, ratio, channels)
        y = r["event"] is not None
        a = r["first_alert"] is not None
        if a and r["first_alert"]["vb"] < VB_MID:
            early += 1
        timely = a and y and r["first_alert"]["cum"] <= r["event"]["cum"]
        if y and timely:
            tp += 1
            leads_min.append(round(r["event"]["cum"] - r["first_alert"]["cum"], 2))
            leads_steps.append(r["event"]["i"] - r["first_alert"]["i"])
            alert_vbs.append(r["first_alert"]["vb"])
            channels_used.append(r["first_alert"]["channel"])
        elif (not y) and (not a):
            tn += 1
        elif (not y) and a:
            fp += 1
            alert_vbs.append(r["first_alert"]["vb"])
            channels_used.append(r["first_alert"]["channel"])
        else:
            fn += 1  # 需换刀但无预警，或预警晚于磨钝事件
        per_tool.append({
            "code": t["code"], "end_vb": t["end_vb"],
            "needs_change": y, "alerted": a, "timely": timely,
            "event_cum_min": round(r["event"]["cum"], 2) if r["event"] else None,
            "alert_cum_min": round(r["first_alert"]["cum"], 2) if r["first_alert"] else None,
            "lead_min": round(r["event"]["cum"] - r["first_alert"]["cum"], 2)
            if timely else None,
            "alert_vb": r["first_alert"]["vb"] if r["first_alert"] else None,
        })

    n = len(tools)
    out = {
        "alert_ratio": ratio, "channels": channels,
        "n_tools": n,
        "confusion": {"TP": tp, "FP": fp, "FN": fn, "TN": tn},
        "match_rate": round((tp + tn) / n, 4),
        "false_alarm_rate": round(fp / (fp + tn), 4) if (fp + tn) else None,
        "miss_rate": round(fn / (fn + tp), 4) if (fn + tp) else None,
        "precision": round(tp / (tp + fp), 4) if (tp + fp) else None,
        "lead_min_mean": round(sum(leads_min) / len(leads_min), 2) if leads_min else None,
        "lead_min_min": round(min(leads_min), 2) if leads_min else None,
        "lead_min_max": round(max(leads_min), 2) if leads_min else None,
        "lead_steps_mean": round(sum(leads_steps) / len(leads_steps), 2) if leads_steps else None,
        "alert_vb_mean": round(sum(alert_vbs) / len(alert_vbs), 4) if alert_vbs else None,
        "early_warning_count": early,
        "early_warning_ratio": round(early / (tp + fp), 4) if (tp + fp) else None,
        "channel_mix": {k: channels_used.count(k) for k in set(channels_used)},
        "per_tool": per_tool,
    }
    return out


def main():
    tools = [build_tool(i) for i in range(8)]
    ratios = [0.10, 0.20, 0.30, 0.40]
    sweep = [evaluate(tools, r, "both") for r in ratios]
    default = [evaluate(tools, 0.20, c) for c in ("life", "vb", "both")]

    result = {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "definitions": {
            "actual_level": "按人工测量 VB 分档：<0.15 轻微，0.15~0.30 中等，≥0.30 严重（ISO 3685 磨钝标准）",
            "positive": "序列中出现 VB≥0.30 mm，判定为需要换刀",
            "prediction": "回放过程中任一通道首次触发预警",
            "match_rate": "(TP+TN)/刀具数，预警状态与实际是否需要换刀一致的比例",
            "false_alarm_rate": "FP/(FP+TN)，实际无需换刀却发出预警的比例",
            "miss_rate": "FN/(FN+TP)，需要换刀却未预警或预警晚于磨钝的比例",
            "lead": "首次预警到 VB 首次达到 0.30 mm 之间的累计加工时长差（min）与记录条数差",
            "early_warning": "预警触发时实测 VB 仍低于 0.15 mm（轻微）的样本，"
                             "用于反映机理寿命额度与实际磨损量不同步带来的保守预警",
            "channels": "life=仅机理寿命额度；vb=仅磨损量；both=双通道任一触发",
        },
        "constants": {"taylor_n": TAYLOR_N, "base_speed_v0": BASE_SPEED_V0,
                      "vb_blunt_mm": VB_BLUNT, "vb_mid_mm": VB_MID},
        "data_note": "8 把仿真刀具、每把 20 条渐进磨损记录，VB 由 0.04 mm 起单调增长并叠加小幅噪声；"
                     "其中 2 把终点 VB 未达磨钝标准。数据为按磨钝趋势构造的演示序列，非真实工况采集，"
                     "仅用于检验预警逻辑正确性与阈值敏感性。",
        "demo_snapshot": demo_snapshot(),
        "threshold_sweep": sweep,
        "channel_comparison": default,
        "default_setting": evaluate(tools, 0.20, "both"),
    }
    out = os.path.join(ROOT, "model", "weights", "alert_evaluation.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print("=== 阈值扫描（双通道）===")
    for s in sweep:
        print("ratio=%.2f  吻合率=%s  误报率=%s  漏报率=%s  提前量均值=%s min  TP/FP/FN/TN=%s" %
              (s["alert_ratio"], s["match_rate"], s["false_alarm_rate"],
               s["miss_rate"], s["lead_min_mean"],
               "/".join(str(s["confusion"][k]) for k in ("TP", "FP", "FN", "TN"))))
    print("=== 默认阈值 0.20 的通道对比 ===")
    for s in default:
        print("%-6s 吻合率=%s 误报率=%s 漏报率=%s 提前量=%s min" %
              (s["channels"], s["match_rate"], s["false_alarm_rate"],
               s["miss_rate"], s["lead_min_mean"]))
    print("=== 演示库横截面 ===")
    for t in result["demo_snapshot"].get("tools", []):
        print("  %s VB=%s(%s) 剩余=%s 机理预警=%s 磨损量预警=%s" %
              (t["code"], t["latest_vb"], t["actual_level"],
               t["remaining_ratio"], t["life_alert"], t["vb_alert"]))
    print("已写出", out)


if __name__ == "__main__":
    main()
