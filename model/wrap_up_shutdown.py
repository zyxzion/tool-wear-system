# -*- coding: utf-8 -*-
"""收尾看门狗：等 A/B/C 三组冲刺配方训练完 → 跨配方集成 → 写结果汇总 → 自动关机。

用法（后台运行）：
  "C:\\Users\\z1887\\miniconda3\\envs\\bishe\\python.exe" model/wrap_up_shutdown.py
  可选 --dry-run：只打印当前状态，不等待、不集成、不关机。

行为：
  1. 每 60s 轮询 weights/cv_metrics_boost.json，等 A_strong_mix04 / B_base_nomix /
     C_base_mix02 三个 run_key 全部落盘（每个 run_key 在整组 10 折跑完后才写入）。
  2. 保护：boost_progress.json 超过 45 分钟无更新视为训练中断；总等待超 6 小时强制收尾。
     中断/超时会用已完成的部分结果照常汇总并关机。
  3. 全部（或部分）完成后：调 model/combine_boost.py 做跨配方概率集成（≥2 个 run_key 才做）。
  4. 写《冲刺实验结果汇总_20261122.md》（毕设根目录）+ weights/wrap_up.log，
     并向 项目交接说明.md 第 10 节表尾追加一行变更记录。
  5. 执行 shutdown /s /t 60 /f 关机（60 秒内可 shutdown /a 取消）。

只读训练产物；不触碰 cv_metrics.json、部署权重与既有 docx。
"""
import argparse
import datetime
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
W = os.path.join(HERE, "weights")
PROG = os.path.join(W, "boost_progress.json")
MET = os.path.join(W, "cv_metrics_boost.json")
COMBINE = os.path.join(HERE, "combine_boost.py")
LOG = os.path.join(W, "wrap_up.log")
SUMMARY = r"C:\Users\z1887\Desktop\毕设\冲刺实验结果汇总_20261122.md"
HANDOVER = r"C:\Users\z1887\Desktop\毕设\项目交接说明.md"
PY = sys.executable

TARGET = ["A_strong_mix04", "B_base_nomix", "C_base_mix02"]
BASELINE = 0.7168          # 已披露基线折均（cv_metrics.json，本轮不改动）
GOAL = 0.90                # 开题报告 1.2 目标
POLL_S = 60
STALL_S = 45 * 60
MAX_WAIT_S = 6 * 3600
CLASS_ORDER = "轻微 / 中等 / 严重"


def log(msg):
    line = f"[{datetime.datetime.now():%F %T}] {msg}"
    print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def load(path):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


def progress_age():
    try:
        return time.time() - os.path.getmtime(PROG)
    except OSError:
        return float("inf")


def wait_all():
    t0 = time.time()
    while True:
        met = load(MET)
        got = [k for k in TARGET if k in met]
        if len(got) == len(TARGET):
            log("三组配方全部完成: " + ", ".join(got))
            return "completed", got
        age = progress_age()
        if age > STALL_S:
            log(f"进度文件 {age/60:.1f} 分钟未更新（仅完成 {len(got)}/3），判定训练中断，提前收尾")
            return f"stalled（仅完成 {len(got)}/3）", got
        if time.time() - t0 > MAX_WAIT_S:
            log(f"总等待超 {MAX_WAIT_S/3600:.0f} 小时（仅完成 {len(got)}/3），强制收尾")
            return f"timeout（仅完成 {len(got)}/3）", got
        log(f"等待中：已完成 {len(got)}/3（{','.join(got) or '无'}），进度文件 {age/60:.1f} 分钟前更新")
        time.sleep(POLL_S)


def run_combine(done):
    if len(done) < 2:
        log(f"仅 {len(done)} 个 run_key，跳过跨配方集成")
        return None
    r = subprocess.run([PY, COMBINE] + done, capture_output=True, text=True)
    log(f"combine_boost rc={r.returncode}")
    if r.returncode != 0:
        log("combine stderr: " + (r.stderr or "")[-400:])
        return None
    return "recipe_ens_" + "+".join(done)


def fmt(v):
    return "—" if v is None else f"{v:.4f}"


def write_summary(status, ens_name):
    met = load(MET)
    now = datetime.datetime.now()
    L = []
    L.append("# 90% 冲刺实验结果汇总（自动生成）\n")
    L.append(f"- 生成时间：{now:%F %T}")
    L.append(f"- 收尾状态：{status}")
    L.append("- 触发：用户要求「等结果出来了，帮我关机」")
    L.append("- 口径：LOTO 留一刀 10 折（与 `model/train.py` 同一 `scan_dataset` 划分）；"
             "mean_acc = 10 折准确率算术均值；merged_acc = 512 张合并计数")
    L.append(f"- 红线：`cv_metrics.json` 与部署权重**未改动**；R7 随机划分未做；无任何编造数据；类序 {CLASS_ORDER}\n")

    L.append("## 1. 各 run_key 主指标\n")
    L.append("| run_key | 折均 mean_acc | 合并 merged_acc | macro F1 | 距 0.90（折均） |")
    L.append("|---|---|---|---|---|")
    best_key, best = None, -1.0
    for k in TARGET + ([ens_name] if ens_name else []) + \
             [k for k in met if k not in TARGET and k != ens_name]:
        if k not in met or k is None:
            continue
        e = met[k]
        m = e.get("mean_acc")
        if m is not None and k != "baseline_check" and m > best:
            best_key, best = k, m
        gap = "—" if m is None else f"{(GOAL - m) * 100:.2f} pp"
        L.append(f"| {k} | {fmt(m)} | {fmt(e.get('merged_acc'))} | {fmt(e.get('f1_macro'))} | {gap} |")
    L.append("")

    L.append("## 2. 折明细（fold_accs，按 T01→T10）\n")
    for k in TARGET:
        if k not in met:
            continue
        fa = met[k].get("fold_accs")
        if fa:
            L.append(f"- **{k}**：{fa}")
    L.append("")

    L.append("## 3. 合并混淆矩阵（类序：轻微 / 中等 / 严重）\n")
    for k in TARGET + ([ens_name] if ens_name else []):
        if k not in met:
            continue
        cm = met[k].get("confusion_matrix")
        if not cm:
            continue
        L.append(f"### {k}\n")
        L.append("| 真\\预 | 轻微 | 中等 | 严重 |")
        L.append("|---|---|---|---|")
        for i, row in enumerate(cm):
            L.append(f"| {['轻微', '中等', '严重'][i]} | {row[0]} | {row[1]} | {row[2]} |")
        L.append("")

    L.append("## 4. 对照与结论\n")
    L.append(f"- 已披露基线（`cv_metrics.json`，未改动）：mean **{BASELINE:.4f}** / merged 0.7188")
    L.append(f"- 开题报告 1.2 目标：**≥ {GOAL:.2f}**")
    if best_key and best >= 0:
        L.append(f"- 本轮最优：**{best_key}**（mean {best:.4f}），距 0.90 **{(GOAL - best) * 100:.2f} pp**"
                 + ("——达标" if best >= GOAL else "——未达标，如实报告差距"))
    L.append("- 对照口径：折均与合并双口径并列，不互相替换；跨配方集成仅在 ≥2 个 run_key 时计算。")
    L.append("- 若未达标，后续弹药（VB 辅助多任务 `--vb-aux`、剔除不同步标注 `--drop-unsynced`、"
             "ResNet50 骨干探针）仍在 `model/train_boost.py` 中未动用。")
    L.append("")
    L.append("---")
    L.append("生成脚本：`model/wrap_up_shutdown.py`（只读训练产物，不改 cv_metrics.json）。")

    with open(SUMMARY, "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    log(f"已写汇总：{SUMMARY}")


def append_handover(status, ens_name):
    met = load(MET)
    got = [k for k in TARGET if k in met]
    cand = [k for k in met if k != "baseline_check"] or list(met)
    best = max((met[k].get("mean_acc") or 0) for k in cand) if met else 0
    best_m = max((met[k].get("merged_acc") or 0) for k in cand) if met else 0
    row = (f"| {datetime.datetime.now():%F %H:%M} | 收尾看门狗自动执行（用户要求「等结果出来了，帮我关机」）："
           f"新增 `model/wrap_up_shutdown.py`；训练收尾状态 **{status}**（完成 {','.join(got) or '无'}），"
           f"最优折均 **{best:.4f}**，最优合并 **{best_m:.4f}**"
           + (f"，跨配方集成 `{ens_name}` 已写入 `cv_metrics_boost.json`" if ens_name else "，未做跨配方集成（<2 组）")
           + "；结果汇总写至毕设根目录《冲刺实验结果汇总_20261122.md》；随后 `shutdown /s /t 60 /f` 关机。"
             "`cv_metrics.json` 与部署权重仍未改动 |\n")
    try:
        with open(HANDOVER, "a", encoding="utf-8") as f:
            f.write(row)
        log("已向项目交接说明.md 第 10 节追加变更记录")
    except Exception as e:
        log(f"交接说明追加失败（不影响关机）：{e!r}")


def shutdown_machine():
    log("发起关机：shutdown /s /t 60 /f（60 秒内可 shutdown /a 取消）")
    r = subprocess.run(
        ["shutdown", "/s", "/t", "60", "/f",
         "/c", "训练收尾完成，60 秒后关机。取消：shutdown /a"],
        capture_output=True,
    )
    log(f"shutdown rc={r.returncode} {(r.stderr or b'').decode('gbk', errors='replace')[:200]}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true", help="只打印状态，不等待/集成/关机")
    ap.add_argument("--finalize-now", action="store_true",
                    help="跳过等待，立即用现有结果汇总并关机（兜底定时任务用）")
    args = ap.parse_args()

    if args.dry_run:
        met = load(MET)
        print("cv_metrics_boost.json keys:", list(met.keys()))
        print("progress age(s):", progress_age())
        for k in TARGET:
            print(f"  {k}: {'OK' if k in met else 'pending'}")
        return

    log("=" * 20 + " wrap_up_shutdown 启动 " + "=" * 20)
    if args.finalize_now:
        met = load(MET)
        status, done = "finalize-now（兜底触发）", [k for k in TARGET if k in met]
        log(f"兜底模式：不等待，现有 run_key = {done}")
    else:
        status, done = wait_all()
    ens_name = run_combine(done)
    write_summary(status, ens_name)
    append_handover(status, ens_name)
    shutdown_machine()
    log("收尾完成，进程退出")


if __name__ == "__main__":
    main()
