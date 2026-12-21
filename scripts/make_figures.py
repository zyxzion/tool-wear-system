# -*- coding: utf-8 -*-
"""生成论文、测试报告与操作手册所需的插图。

全部基于项目内真实结果 JSON 绘制，白色背景、中文标注、300 dpi。
运行：python scripts/make_figures.py
产出：assets/figures/*.png
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import (FancyBboxPatch, FancyArrowPatch, Rectangle,
                                Wedge)
import numpy as np

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.facecolor"] = "white"
plt.rcParams["axes.facecolor"] = "white"

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# 论文版图内自带「图 x-y」编号；测试报告与操作手册用无标题版，题注写在 docx 里
NO_TITLE = os.environ.get("FIG_NO_TITLE") == "1"
OUT = os.path.join(ROOT, "assets", "figures_notitle" if NO_TITLE else "figures")
os.makedirs(OUT, exist_ok=True)

BLUE = "#2F5597"
LBLUE = "#D9E2F3"
TEAL = "#1F7A6B"
LTEAL = "#D6EBE6"
ORANGE = "#B85C22"
LORANGE = "#FBE5D6"
GREY = "#5A5A5A"
LGREY = "#EEF0F3"
DARK = "#1F2933"


def load(rel):
    with open(os.path.join(ROOT, rel), encoding="utf-8") as f:
        return json.load(f)


def save(fig, name):
    if NO_TITLE:
        sp = getattr(fig, "_suptitle", None)
        if sp is not None:
            sp.set_text("")          # 多子图：只去总标题，保留子图说明
        else:
            for ax in fig.axes:
                ax.set_title("")     # 单图：去掉图编号标题
    p = os.path.join(OUT, name)
    fig.savefig(p, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("  ", name)


def box(ax, x, y, w, h, text, fc=LBLUE, ec=BLUE, fs=10, tc=DARK, lw=1.4,
        style="round,pad=0.02,rounding_size=0.06"):
    p = FancyBboxPatch((x, y), w, h, boxstyle=style,
                       facecolor=fc, edgecolor=ec, linewidth=lw)
    ax.add_patch(p)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
            fontsize=fs, color=tc, linespacing=1.45)
    return p


def arrow(ax, x1, y1, x2, y2, color=GREY, lw=1.5, style="-|>", ls="-"):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style,
                                 mutation_scale=13, linewidth=lw,
                                 color=color, linestyle=ls,
                                 shrinkA=2, shrinkB=2))


# ---------------------------------------------------------------- 图 4-1 架构
def fig_architecture():
    fig, ax = plt.subplots(figsize=(9.2, 6.2))
    ax.set_xlim(0, 12); ax.set_ylim(0, 10.6); ax.axis("off")

    layers = [
        (7.9, "表现层  浏览器 / Vue3 + ECharts", LORANGE, ORANGE,
         ["登录与权限", "刀具与记录录入", "识别上传", "寿命看板", "预警列表"]),
        (5.55, "应用层  六大功能模块", LBLUE, BLUE,
         ["刀具信息管理", "加工记录管理", "磨损图像识别", "寿命管理与提醒", "数据可视化", "用户与权限"]),
        (3.2, "服务层  FastAPI REST 接口", LTEAL, TEAL,
         ["令牌鉴权\nPBKDF2+HMAC", "ResNet18\n图像推理", "泰勒方程\n寿命核算", "ML 对照\n回归/分类", "预警判定\n双通道"]),
        (0.85, "数据层  MySQL 8.0 / SQLite（七张表）", LGREY, GREY,
         ["users / roles", "tools", "machining_records", "wear_images", "predictions / alerts"]),
    ]
    h = 1.9
    for y, title, fc, ec, mods in layers:
        ax.add_patch(FancyBboxPatch((0.25, y), 11.5, h,
                                    boxstyle="round,pad=0.02,rounding_size=0.08",
                                    facecolor="#FAFBFC", edgecolor=ec,
                                    linewidth=1.3, linestyle=(0, (4, 2))))
        ax.text(0.48, y + h - 0.24, title, fontsize=10.2, color=ec,
                fontweight="bold", va="center", ha="left")
        n = len(mods)
        gap = 0.16
        bw = (11.0 - gap * (n - 1)) / n
        for i, m in enumerate(mods):
            box(ax, 0.5 + i * (bw + gap), y + 0.16, bw, h - 0.6,
                m, fc=fc, ec=ec, fs=9.2)

    for y, lab in [(7.9, "HTTP / JSON"), (5.55, "路由分发"), (3.2, "SQLAlchemy ORM")]:
        arrow(ax, 6.0, y + 0.02, 6.0, y - 0.42, color=BLUE, lw=1.7)
        ax.text(6.18, y - 0.2, lab, fontsize=8.5, color=GREY, va="center")

    ax.text(11.7, 0.42, "文件侧：显微图、模型权重 *.pt 存放于服务端目录",
            fontsize=8.6, color=GREY, ha="right", va="center")
    ax.set_title("图 4-1  系统总体分层架构", fontsize=12.5, color=DARK,
                 fontweight="bold", pad=10)
    save(fig, "fig_4-1_architecture.png")


# ---------------------------------------------------------------- 图 4-2 E-R
def fig_er():
    fig, ax = plt.subplots(figsize=(9.6, 6.2))
    ax.set_xlim(0, 12); ax.set_ylim(0, 9.2); ax.axis("off")

    tables = {
        "roles": (0.30, 7.05, 2.55, 1.30, "roles", "角色字典表",
                  "id PK · code\nname · description", LORANGE, ORANGE),
        "users": (9.15, 7.05, 2.55, 1.30, "users", "用户表",
                  "id PK · username\npassword_hash · role", LORANGE, ORANGE),
        "machining": (0.30, 4.30, 2.55, 1.55, "machining_records", "加工记录表",
                      "id PK · tool_id FK\nwear_vb · image_path", LTEAL, TEAL),
        "tools": (4.72, 4.20, 2.56, 1.75, "tools", "刀具信息表",
                  "id PK · code\nrated_life_min · status", LBLUE, BLUE),
        "predictions": (9.15, 4.30, 2.55, 1.55, "predictions", "预测结果表",
                        "id PK · tool_id FK\nrecord_id FK · wear_level", LTEAL, TEAL),
        "wear": (0.30, 1.25, 2.55, 1.55, "wear_images", "磨损图片登记表",
                 "id PK · tool_id FK\nrecord_id · file_path", LGREY, GREY),
        "alerts": (9.15, 1.25, 2.55, 1.55, "alerts", "预警记录表",
                   "id PK · tool_id FK\nreason · level · status", LGREY, GREY),
    }
    for key, (x, y, w, h, en, cn, fields, fc, ec) in tables.items():
        ax.add_patch(FancyBboxPatch((x, y), w, h,
                                    boxstyle="round,pad=0.02,rounding_size=0.06",
                                    facecolor="white", edgecolor=ec, linewidth=1.6))
        ax.add_patch(Rectangle((x, y + h - 0.56), w, 0.56,
                               facecolor=fc, edgecolor=ec, linewidth=0))
        ax.text(x + w / 2, y + h - 0.19, en, ha="center", va="center",
                fontsize=9.0, fontweight="bold", color=ec)
        ax.text(x + w / 2, y + h - 0.42, cn, ha="center", va="center",
                fontsize=8.4, color=ec)
        ax.text(x + w / 2, y + (h - 0.56) / 2, fields, ha="center", va="center",
                fontsize=8.2, color=DARK, linespacing=1.55)

    t = tables["tools"]
    tx, ty = t[0], t[1] + t[3] / 2
    links = [
        ("roles", tables["roles"][0] + 2.55, 7.45, 4.72, 5.55, "role → code", ORANGE, "-", 0.0),
        ("machining", 2.85, 5.05, 4.72, 5.05, "tool_id", TEAL, (0, (3, 2)), 0.16),
        ("predictions", 9.15, 5.05, 7.28, 5.05, "tool_id", TEAL, (0, (3, 2)), 0.16),
        ("wear", 2.85, 2.05, 4.72, 4.35, "tool_id", GREY, (0, (3, 2)), 0.0),
        ("alerts", 9.15, 2.05, 7.28, 4.35, "tool_id", GREY, (0, (3, 2)), 0.0),
        ("users", 9.15, 7.70, 2.85, 7.70, "role 引用", ORANGE, (0, (1, 2)), 0.0),
    ]
    for _, x1, y1, x2, y2, lab, col, ls, dy in links:
        arrow(ax, x1, y1, x2, y2, color=col, lw=1.25, style="-", ls=ls)
        if lab:
            ax.text((x1 + x2) / 2, (y1 + y2) / 2 + dy + 0.13, lab, fontsize=7.9,
                    color=col, ha="center", va="bottom")
    ax.text(6.0, 0.45, "实线：字段级逻辑关联   虚线：外键引用（指向 tools.id）   "
                       "wear_images 的 record_id / prediction_id 与对应表关联，图中从简",
            fontsize=8.4, color=GREY, ha="center")
    ax.set_title("图 4-2  数据库七张表关系（E-R 简图）", fontsize=12.5,
                 color=DARK, fontweight="bold", pad=10)
    save(fig, "fig_4-2_er.png")


# ---------------------------------------------------------------- 图 5-1 流程
def fig_flow():
    fig, ax = plt.subplots(figsize=(10.6, 4.4))
    ax.set_xlim(0, 12.9); ax.set_ylim(0, 6); ax.axis("off")
    steps = [
        ("刀具入库\n基础信息登记", LBLUE, BLUE),
        ("加工记录录入\n切削参数 / VB", LTEAL, TEAL),
        ("磨损图像上传\nResNet18 分类", LORANGE, ORANGE),
        ("寿命核算\n泰勒方程修正", LTEAL, TEAL),
        ("预警判定\n额度 / 磨损量\n双通道", LORANGE, ORANGE),
        ("看板可视化\n趋势 / 状态分布", LBLUE, BLUE),
    ]
    bw, gap, y = 1.66, 0.42, 2.35
    for i, (t, fc, ec) in enumerate(steps):
        x = 0.35 + i * (bw + gap)
        box(ax, x, y, bw, 1.5, t, fc=fc, ec=ec, fs=9.2)
        if i < len(steps) - 1:
            arrow(ax, x + bw, y + 0.75, x + bw + gap, y + 0.75,
                  color=BLUE, lw=1.7)
    box(ax, 0.35, 0.35, 12.1, 0.95,
        "持久层：MySQL / SQLite 七张表  ·  显微图与模型权重以文件形式存放于服务端目录",
        fc=LGREY, ec=GREY, fs=9.4)
    for i in (0, 1, 2, 3, 4, 5):
        x = 0.35 + i * (bw + gap) + bw / 2
        arrow(ax, x, 2.3, x, 1.35, color=GREY, lw=1.0, style="-",
              ls=(0, (3, 2)))
    ax.text(6.45, 5.25, "业务数据链路：录入 → 识别 → 核算 → 预警 → 可视化",
            fontsize=11, color=DARK, ha="center", fontweight="bold")
    save(fig, "fig_5-1_workflow.png")


# ---------------------------------------------------------------- 图 6-1 混淆矩阵
def _draw_cm(cm, title, name, n_note):
    labels = ["轻微 sharp", "中等 used", "严重 dulled"]
    fig, ax = plt.subplots(figsize=(6.1, 4.9))
    im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=cm.max() * 1.15)
    ax.set_xticks(range(3)); ax.set_yticks(range(3))
    ax.set_xticklabels(labels, fontsize=10)
    ax.set_yticklabels(labels, fontsize=10)
    ax.set_xlabel("预测类别", fontsize=11)
    ax.set_ylabel("真实类别", fontsize=11)
    for i in range(3):
        for j in range(3):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    fontsize=13, fontweight="bold",
                    color="white" if cm[i, j] > cm.max() * 0.55 else DARK)
    acc = np.trace(cm) / cm.sum()
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="样本数")
    # 0.7188 是 10 折预测合并后的矩阵命中率（trace/总样本），
    # 与正文采用的 10 折折均准确率 0.7168 口径不同，标题里明确写出以免混读
    ax.set_title("%s（%s，n=%d，合并矩阵命中率 %.4f）" % (title, n_note, cm.sum(), acc),
                 fontsize=11.5, color=DARK, fontweight="bold", pad=12)
    save(fig, name)
    return {"confusion_matrix": cm.tolist(), "samples": int(cm.sum()),
            "accuracy": round(float(acc), 4)}


def fig_confusion_loto():
    """部署配置（类别加权 12 轮）在 10 折留一刀上的合并混淆矩阵（512 张）。"""
    d = load("model/weights/cv_metrics.json")["resnet18"]
    return _draw_cm(np.array(d["confusion_matrix"], dtype=int),
                    "图 6-1  部署配置的 10 折合并混淆矩阵",
                    "fig_6-1_confusion_loto.png", "类别加权")


def fig_confusion_t10():
    """部署权重在完全未参与训练的留出刀具 T10 上的实测矩阵（56 张）。"""
    d = load("model/weights/deploy_verify.json")
    return _draw_cm(np.array(d["confusion_matrix"], dtype=int),
                    "图 6-2  留出刀具 T10 实测混淆矩阵",
                    "fig_6-2_confusion_t10.png", "部署权重")


# ---------------------------------------------------------------- 图 6-2 接口耗时
def fig_perf():
    d = load("tests/performance_result.json")
    rows = d["performance"]
    names = [r["label"] for r in rows]
    mean = [r["mean_ms"] for r in rows]
    p95 = [r["p95_ms"] for r in rows]
    order = np.argsort(mean)[::-1]
    names = [names[i] for i in order]; mean = [mean[i] for i in order]
    p95 = [p95[i] for i in order]
    y = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(8.6, 5.4))
    ax.barh(y, p95, color=LBLUE, edgecolor=BLUE, height=0.62, label="P95")
    ax.barh(y, mean, color=BLUE, height=0.62, label="平均")
    ax.set_yticks(y); ax.set_yticklabels(names, fontsize=9.2)
    ax.invert_yaxis()
    ax.set_xlabel("响应耗时（ms）", fontsize=10.5)
    ax.set_xlim(0, max(p95) * 1.18)
    for i, (m, p) in enumerate(zip(mean, p95)):
        ax.text(p + 1.2, i, "%.2f / %.2f" % (m, p), va="center", fontsize=8.3,
                color=GREY)
    ax.legend(loc="lower right", fontsize=9.5, frameon=False)
    ax.grid(axis="x", linestyle=(0, (3, 3)), alpha=0.5)
    ax.set_title("图 6-3  各接口响应耗时（单客户端串行，单位 ms）",
                 fontsize=12, color=DARK, fontweight="bold", pad=12)
    save(fig, "fig_6-3_api_latency.png")


# ---------------------------------------------------------------- 图 6-3 预警阈值
def fig_alert():
    d = load("model/weights/alert_evaluation.json")
    sw = d["threshold_sweep"]
    x = [s["alert_ratio"] for s in sw]
    lead = [s["lead_min_mean"] for s in sw]
    vb = [s["alert_vb_mean"] for s in sw]
    fpr = [s["false_alarm_rate"] for s in sw]
    fnr = [s["miss_rate"] for s in sw]
    fig, ax = plt.subplots(figsize=(8.0, 4.7))
    ax.plot(x, lead, "o-", color=BLUE, lw=2, label="平均预警提前量（min，左轴）")
    ax.plot(x, [v * 100 if v else 0 for v in vb], "s--", color=ORANGE, lw=2,
            label="触发时平均 VB（×0.01 mm，左轴）")
    ax.set_xlabel("机理预警阈值（剩余额度比例）", fontsize=10.5)
    ax.set_ylabel("提前量 / VB 标度", fontsize=10.5)
    ax.set_xticks(x)
    ax.grid(linestyle=(0, (3, 3)), alpha=0.5)
    ax2 = ax.twinx()
    ax2.plot(x, fpr, "^:", color=GREY, lw=1.6, label="误报率")
    ax2.plot(x, fnr, "v:", color=TEAL, lw=1.6, label="漏报率")
    ax2.set_ylim(-0.05, 1.05); ax2.set_ylabel("比率", fontsize=10.5)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.set_ylim(6, 52)
    ax.legend(h1 + h2, l1 + l2, fontsize=8.4, loc="upper left",
              frameon=True, framealpha=0.92, edgecolor="none",
              labelspacing=0.55)
    ax.set_title("图 6-5  预警阈值对提前量与误判率的影响（双通道，8 把仿真刀具）",
                 fontsize=11.5, color=DARK, fontweight="bold", pad=12)
    save(fig, "fig_6-5_alert_threshold.png")


# ---------------------------------------------------------------- 图 6-4 并发
def fig_concurrency():
    p = os.path.join(ROOT, "tests", "concurrency_result.json")
    if not os.path.exists(p):
        print("   (skip 并发图：结果尚未生成)")
        return
    d = load("tests/concurrency_result.json")
    scenarios = [(d["recognize_only"], "纯识别接口"),
                 (d["mixed_workload"], "混合负载（识别 20% + 查询 80%）")]
    fig, axes = plt.subplots(2, 2, figsize=(10.0, 6.6))
    for row, (data, name) in enumerate(scenarios):
        x = [r["concurrency"] for r in data]
        ax = axes[row][0]
        ax.plot(x, [r["latency_p50_ms"] for r in data], "o-", color=BLUE,
                lw=2, label="P50")
        ax.plot(x, [r["latency_p95_ms"] for r in data], "s--", color=ORANGE,
                lw=2, label="P95")
        ax.set_xticks(x); ax.set_xlabel("并发用户数", fontsize=9.5)
        ax.set_ylabel("响应耗时（ms）", fontsize=9.5)
        ax.grid(linestyle=(0, (3, 3)), alpha=0.45)
        ax.legend(fontsize=8.8, frameon=False, loc="upper left")
        ax.set_title(name + " · 响应耗时", fontsize=10, color=DARK)

        ax2 = axes[row][1]
        bars = ax2.bar([str(v) for v in x], [r["throughput_rps"] for r in data],
                       color=LTEAL, edgecolor=TEAL, width=0.55)
        ax2.set_xlabel("并发用户数", fontsize=9.5)
        ax2.set_ylabel("吞吐（req/s）", fontsize=9.5, color=TEAL)
        ax2.grid(axis="y", linestyle=(0, (3, 3)), alpha=0.45)
        ax2.set_ylim(0, max(r["throughput_rps"] for r in data) * 1.25)
        ax2.tick_params(axis="y", colors=TEAL)
        for b, r in zip(bars, data):
            ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.2,
                     "%.1f\n%.0f%%" % (r["throughput_rps"], r["success_rate"] * 100),
                     ha="center", va="bottom", fontsize=7.8, color=DARK)
        ax2.set_title(name + " · 吞吐与成功率", fontsize=10, color=DARK)
    fig.suptitle("图 6-4  并发访问下的响应耗时、吞吐与成功率", fontsize=12,
                 color=DARK, fontweight="bold", y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    save(fig, "fig_6-4_concurrency.png")


# ---------------------------------------------------------------- 界面示意图
def fig_ui():
    fig, ax = plt.subplots(figsize=(9.2, 5.2))
    ax.set_xlim(0, 12); ax.set_ylim(0, 7); ax.axis("off")
    ax.add_patch(Rectangle((0.2, 0.2), 11.6, 6.6, facecolor="#FBFCFD",
                           edgecolor=GREY, linewidth=1.4))
    ax.add_patch(Rectangle((0.2, 5.95), 11.6, 0.85, facecolor=BLUE))
    ax.text(0.55, 6.37, "CNC 车间刀具寿命预测与管理系统", fontsize=12,
            color="white", va="center", fontweight="bold")
    ax.text(11.4, 6.37, "admin  |  退出", fontsize=9.5, color="white",
            va="center", ha="right")
    ax.add_patch(Rectangle((0.2, 0.2), 2.1, 5.75, facecolor=LGREY,
                           edgecolor=GREY, linewidth=0.8))
    for i, t in enumerate(["数据看板", "刀具信息", "加工记录", "图像识别",
                           "寿命与预警", "磨损趋势", "用户管理"]):
        y = 5.5 - i * 0.72
        ax.add_patch(Rectangle((0.35, y - 0.26), 1.8, 0.52,
                               facecolor="white" if i else LBLUE,
                               edgecolor=BLUE if i else GREY, linewidth=0.8))
        ax.text(1.25, y, t, fontsize=9, ha="center", va="center",
                color=BLUE if i == 0 else DARK)
    cards = [("刀具总数", "8"), ("预警待处理", "3"), ("本月识别次数", "126"),
             ("平均剩余寿命", "42%")]
    for i, (k, v) in enumerate(cards):
        x = 2.55 + i * 2.3
        ax.add_patch(FancyBboxPatch((x, 4.85), 2.1, 0.95,
                                    boxstyle="round,pad=0.02,rounding_size=0.06",
                                    facecolor="white", edgecolor=GREY, linewidth=1))
        ax.text(x + 1.05, 5.5, k, fontsize=8.4, ha="center", color=GREY)
        ax.text(x + 1.05, 5.12, v, fontsize=14, ha="center", color=BLUE,
                fontweight="bold")
    ax.add_patch(FancyBboxPatch((2.55, 1.05), 4.4, 3.5,
                                boxstyle="round,pad=0.02,rounding_size=0.05",
                                facecolor="white", edgecolor=GREY, linewidth=1))
    ax.text(4.75, 4.3, "剩余寿命分布（ECharts 柱状）", fontsize=9.2,
            ha="center", color=DARK)
    xs = np.arange(6); hs = [0.8, 1.35, 1.9, 1.2, 2.2, 1.55]
    ax.bar(xs + 2.95, hs, width=0.52, color=LBLUE, edgecolor=BLUE, bottom=1.35)
    ax.add_patch(FancyBboxPatch((7.2, 1.05), 4.35, 3.5,
                                boxstyle="round,pad=0.02,rounding_size=0.05",
                                facecolor="white", edgecolor=GREY, linewidth=1))
    ax.text(9.38, 4.3, "磨损状态占比（ECharts 饼图）", fontsize=9.2,
            ha="center", color=DARK)
    start = 90.0
    for frac, col, lab in [(45, LBLUE, "轻微"), (33, LTEAL, "中等"),
                           (22, LORANGE, "严重")]:
        ang = frac / 100 * 360
        ax.add_patch(Wedge((9.38, 2.55), 1.02, start - ang, start,
                           facecolor=col, edgecolor="white", linewidth=1.3))
        mid = np.deg2rad(start - ang / 2)
        ax.text(9.38 + 1.22 * np.cos(mid), 2.55 + 1.22 * np.sin(mid), lab,
                fontsize=8.6, ha="center", va="center", color=DARK)
        start -= ang
    ax.text(6.0, 0.02, "界面布局示意（用于说明模块位置，非运行时截图）",
            fontsize=8.6, color=GREY, ha="center")
    save(fig, "fig_ui_layout.png")


def main():
    print("生成插图到", OUT)
    fig_architecture()
    fig_er()
    fig_flow()
    cm_t10 = fig_confusion_t10()
    cm_loto = fig_confusion_loto()
    fig_perf()
    fig_alert()
    fig_ui()
    fig_concurrency()
    with open(os.path.join(ROOT, "assets", "figures", "manifest.json"),
              "w", encoding="utf-8") as f:
        json.dump({"t10": cm_t10, "loto_full": cm_loto,
                   "note": "插图均由 scripts/make_figures.py 依据项目结果 JSON 生成",
                   "accuracy_note": (
                       "loto_full.accuracy 0.7188 为 10 折预测合并后的混淆矩阵命中率"
                       "（对角线 368 / 总样本 512），非折均准确率。"
                       "README 与论文正文采用的 0.7168 出自 cv_metrics.json 的 "
                       "resnet18.mean_acc，是 10 个折各自准确率的算术平均。"
                       "两者均为真实结果，统计口径不同，不可互相替代或直接比较。")},
                  f, ensure_ascii=False, indent=2)
    print("完成")


if __name__ == "__main__":
    main()
