# -*- coding: utf-8 -*-
"""论文同步第二轮：七张表、量化性能、预警效果考核。

基于「毕业设计论文_定稿版.docx」生成「毕业设计论文_答辩版.docx」的基线版，
不覆盖定稿版。只用 python-docx 读写，不注册编辑器实例、不打开预览。

注意：交付前须按 README 流水线补跑 scripts/insert_figures.py 插入 9 张图并
把 6.7 节与第 7 章展望段改写为并发实测结论；单独重跑本脚本会还原为基线版。

用法：python scripts/update_thesis_v2.py
"""
import copy
import json
import os
import sys

from docx import Document
from docx.text.paragraph import Paragraph

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from update_thesis import (clone_para, clone_table, set_para_text, fmt)  # noqa: E402

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
THESIS_DIR = r"C:/Users/z1887/Desktop/毕设"
SRC = os.path.join(THESIS_DIR, "毕业设计论文_定稿版.docx")
DST = os.environ.get("BISHE_V2_DST",
                     os.path.join(THESIS_DIR, "毕业设计论文_答辩版.docx"))


def load(rel):
    with open(os.path.join(BASE, rel), encoding="utf-8") as f:
        return json.load(f)


PERF = load("tests/performance_result.json")
ALERT = load("model/weights/alert_evaluation.json")


def find(doc, needle, exact=False):
    for p in doc.paragraphs:
        t = p.text.strip()
        if (t == needle) if exact else (needle in t):
            return p
    raise KeyError("未找到段落：" + needle)


def replace(par, old, new):
    """精确子串替换，未命中时抛错，避免静默失效。"""
    if old not in par.text:
        raise KeyError("未命中文本：%s（段落：%s）" % (old[:40], par.text[:60]))
    set_para_text(par, par.text.replace(old, new))


def append(par, text):
    set_para_text(par, par.text + text)


def pct(v):
    return "—" if v is None else "%.2f%%" % (v * 100)


def main():
    doc = Document(SRC)
    perf = PERF["performance"]
    up = next(r for r in perf if r["path"] == "/api/records/upload-image")
    dash = next(r for r in perf if r["path"] == "/api/dashboard")
    queries = [r for r in perf if r["method"] == "GET" and r["path"] != "/api/ml-compare"]
    ml = next(r for r in perf if r["path"] == "/api/ml-compare")
    sweeps = ALERT["threshold_sweep"]
    channels = {s["channels"]: s for s in ALERT["channel_comparison"]}
    snap = ALERT["demo_snapshot"]

    # ---- 固定模板与锚点对象（插入后索引会漂移）----
    toc_perf = find(doc, "6.7 性能与兼容性测试")
    head_tpl = find(doc, "6.7 性能与兼容性测试", exact=True)
    body_tpl = find(doc, "在演示数据库的加工记录样本上验证了对照通道的可用性")
    cap_tpl = find(doc, "表 6-7")
    tbl_3col = doc.tables[4]
    tbl_5col = doc.tables[6]
    anchor_42 = find(doc, "4.3 磨损图像识别模型设计", exact=True)._p
    anchor_68 = find(doc, "7 总结与展望", exact=True)._p

    # ---- 1. 文本修正 ----
    append(find(doc, "刀具剩余寿命估算采用机理定额核算模型"),
           "接口响应耗时与双通道预警效果另作量化考核，测试内容单独成文。")
    append(find(doc, "An ablation study shows that"),
           " Interface latency and the dual-channel warning behaviour are further "
           "quantified in a standalone test report.")

    replace(find(doc, "数据库共设计五张核心业务表"),
            "数据库共设计五张核心业务表，主要结构如表 4-1 至表 4-3 所示，均采用 utf8mb4 字符集。",
            "数据库共设计七张核心业务表，表 4-1 至表 4-5 给出主要字段结构，均采用 utf8mb4 "
            "字符集。users、tools、machining_records、predictions、alerts 五张表承载业务数据，"
            "roles 与 wear_images 两张表分别集中维护角色字典与登记磨损图片元数据；"
            "用户表继续保留 role 字符串字段，既有鉴权接口无需改动。")

    replace(find(doc, "识别结果表 predictions"),
            "磨损图片以文件形式存储于服务端上传目录，数据库仅记录路径，避免大对象入库影响查询性能。",
            "磨损图片本体仍以文件形式存放于服务端上传目录，不把大对象写入数据库，"
            "路径与关联信息改由 wear_images 表统一登记，角色名称与权限说明集中在 roles 表维护，"
            "既避免大对象入库影响查询性能，也让角色与图片两类信息都有独立的数据结构承载。")

    replace(find(doc, "测试工作从功能、性能、兼容性与模型评估"),
            "性能测试关注识别接口响应与并发能力",
            "性能测试按接口逐项记录毫秒级响应耗时")
    append(find(doc, "测试工作从功能、性能、兼容性与模型评估"),
           "定稿阶段的功能回归、量化性能与预警考核另按开题要求单独成文，形成独立测试报告与系统操作手册。")

    append(find(doc, "针对核心功能设计了 12 个测试用例"),
           "定稿阶段另以自动化脚本执行 14 条接口回归用例，覆盖权限边界、重复编号校验与图片登记写入，全部通过，逐项结果见独立测试报告。")

    set_para_text(find(doc, "识别接口在 CPU 推理环境下单张图片响应时间为秒级"),
                  ("性能测量在进程内测试客户端上完成，使用临时 SQLite 库与系统临时上传目录，"
                   "先预热以排除权重加载等一次性开销，再对每类接口串行重复调用并记录耗时（表 6-8）。"
                   "单张真实磨损显微图（约 %d KB）的识别平均耗时 %.2f ms，P95 为 %.2f ms，"
                   "包含图片解码、预处理与 ResNet18 的 CPU 前向推理；多数查询接口平均耗时在 "
                   "%.2f 至 %.2f ms 之间，机器学习对照通道为 %.2f ms，看板聚合为 %.2f ms，"
                   "登录与注册因 PBKDF2 迭代约需 46 ms。测量为单客户端串行调用，未做并发压测，"
                   "MySQL 环境下的耗时需服务启动后另行测量。前端页面在 Chrome、Edge 等主流浏览器下"
                   "显示与交互正常，MySQL 与 SQLite 双数据源切换验证通过，业务代码无需修改。") %
                  (PERF["environment"]["test_image_bytes"] // 1024,
                   up["mean_ms"], up["p95_ms"],
                   min(r["mean_ms"] for r in queries),
                   max(r["mean_ms"] for r in queries),
                   ml["mean_ms"], dash["mean_ms"]))

    append(find(doc, "本文面向 CNC 车间刀具管理的实际痛点"),
           "工程交付层面补齐了角色字典与磨损图片登记两张数据表，完成 Git 版本控制初始化与首次提交，"
           "并把功能回归、量化性能与预警考核整理为独立测试报告与系统操作手册。")
    append(find(doc, "受时间与数据条件所限"),
           "工程测试方面，接口耗时为单客户端串行测量，缺少并发压测与 MySQL 生产环境下的量化记录；"
           "预警效果考核基于按磨钝趋势构造的演示序列，其零漏报结论受规则设计影响，"
           "仍需在真实工况记录上复核。")

    # ---- 2. 目录新增 6.8 ----
    k = next(i for i, r in enumerate(toc_perf.runs)
             if "6.7 性能与兼容性测试" in r.text)
    new_toc = Paragraph(copy.deepcopy(toc_perf._p), doc._body)
    toc_perf._p.addnext(new_toc._p)
    new_toc.runs[k].text = "6.8 寿命预警效果考核"

    # ---- 3. 4.2 节补两张字段表 ----
    roles_tbl = [
        ["字段", "类型", "说明"],
        ["id", "int", "主键"],
        ["code", "varchar(32)", "角色编码，admin / operator"],
        ["name", "varchar(32)", "角色名称"],
        ["description", "varchar(256)", "权限说明"],
        ["created_at", "datetime", "创建时间"],
    ]
    images_tbl = [
        ["字段", "类型", "说明"],
        ["id", "int", "主键"],
        ["tool_id", "int", "关联刀具"],
        ["record_id", "int", "关联加工记录，可空"],
        ["prediction_id", "int", "关联识别结果，可空"],
        ["file_path", "varchar(256)", "图片文件路径"],
        ["source", "varchar(32)", "来源：upload / record / prediction"],
        ["wear_level", "varchar(16)", "识别得到的磨损等级"],
        ["created_at", "datetime", "登记时间"],
    ]
    clone_para(doc, cap_tpl, "表 4-4 roles（角色字典表）", anchor_42)
    clone_table(doc, tbl_3col, roles_tbl, anchor_42)
    clone_para(doc, cap_tpl, "表 4-5 wear_images（磨损图片登记表）", anchor_42)
    clone_table(doc, tbl_3col, images_tbl, anchor_42)

    # ---- 4. 6.7 性能表与 6.8 预警效果考核 ----
    perf_tbl = [["接口", "说明", "样本数", "平均(ms)", "P95(ms)"]]
    for r in perf:
        perf_tbl.append([r["method"] + " " + r["path"], r["label"],
                         r["samples"], "%.2f" % r["mean_ms"], "%.2f" % r["p95_ms"]])

    sweep_tbl = [["预警阈值", "吻合率", "误报率", "漏报率", "平均提前量(min)"]]
    for s in sweeps:
        sweep_tbl.append(["%.2f" % s["alert_ratio"], pct(s["match_rate"]),
                          pct(s["false_alarm_rate"]), pct(s["miss_rate"]),
                          "%.2f" % s["lead_min_mean"]])

    chan_tbl = [["预警通道", "吻合率", "误报率", "漏报率", "平均提前量(min)"]]
    for key, name in (("life", "仅机理寿命"), ("vb", "仅磨损量判据"),
                      ("both", "双通道")):
        s = channels[key]
        chan_tbl.append([name, pct(s["match_rate"]), pct(s["false_alarm_rate"]),
                         pct(s["miss_rate"]),
                         "%.2f" % s["lead_min_mean"] if s["lead_min_mean"] is not None else "—"])

    s0, s3 = sweeps[0], sweeps[-1]
    p1 = ("开题 4.1.3 要求以预警与实际磨损等级吻合率、预警提前量、误报率与漏报率考核寿命"
          "管理效果。本节按人工测量的 VB 分档给出实际等级：小于 0.15 mm 为轻微，0.15 至 "
          "0.30 mm 为中等，达到或超过 0.30 mm 按 ISO 3685 磨钝标准判为严重并记为需要换刀。"
          "把预警状态与实际是否需要换刀组成四格表，吻合率取 (TP+TN)/N，误报率取 "
          "FP/(FP+TN)，漏报率取 FN/(FN+TP)，提前量取首次预警到 VB 首次达到 0.30 mm 之间的"
          "累计加工时长差。实验用 8 把仿真刀具、每把 20 条渐进磨损记录回放预警逻辑，其中 "
          "2 把终点 VB 未达磨钝标准；另取 seed 演示库的 4 把刀作横截面核对。这组数据按磨钝"
          "趋势构造，不是现场采集的工况记录。")

    p2 = ("机理预警阈值由 0.10 提高到 0.40 时（表 6-9），平均提前量从 %.2f min 增至 %.2f min，"
          "首次预警时的平均 VB 由 %.4f mm 降到 %.4f mm，0.40 阈值下还出现 %d 例 VB 低于 "
          "0.15 mm 的过早预警。四组阈值下吻合率均为 100%%、误报率与漏报率均为 0，原因是双"
          "通道中的磨损量判据必然在 VB 达到 0.30 mm 时触发；阈值调整改变的是机理通道提前多久"
          "介入，而不是是否命中。放宽阈值换来更早的提醒，代价是预警时刻越来越偏离实际磨损"
          "状态，系统默认取 0.20。") % (s0["lead_min_mean"], s3["lead_min_mean"],
                                    s0["alert_vb_mean"], s3["alert_vb_mean"],
                                    s3["early_warning_count"])

    mismatch = ""
    if snap.get("available"):
        odd = [t for t in snap["tools"] if t["life_alert"] and not t["vb_alert"]]
        if odd:
            mismatch = ("演示库横截面给出了另一侧证据：" +
                        "、".join("%s 的最新 VB 为 %.3f mm（%s）" %
                                 (t["code"], t["latest_vb"], t["actual_level"])
                                 for t in odd[:2]) +
                        "，寿命额度却都已耗尽而触发机理预警，说明寿命额度与磨损量并不同步，"
                        "机理通道给出的是保守提醒，需要图像识别等级加以校准。")
    p3 = ("在默认阈值 0.20 下对比三种通道配置（表 6-10）：仅用磨损量判据要等 VB 达到 "
          "0.30 mm 才报警，提前量为 0；仅用机理寿命额度能提前约 %.2f min，但在这组序列上"
          "漏报率为 %s；双通道把漏报降为 0，同时保留 %.2f min 的平均提前量。%s"
          "需要说明的是，双通道在构造序列上的零漏报部分是规则设计的必然结果，不能当作现场"
          "泛化证据；本节结论只确认预警逻辑的正确性与阈值敏感性，真实工况记录上的复核仍属"
          "必要。详细用例与逐刀结果见独立测试报告第 6 章。") % (
              channels["life"]["lead_min_mean"],
              pct(channels["life"]["miss_rate"]),
              channels["both"]["lead_min_mean"], mismatch)

    clone_para(doc, cap_tpl, "表 6-8 接口响应耗时量化结果（单位：ms）", anchor_68)
    clone_table(doc, tbl_5col, perf_tbl, anchor_68)
    clone_para(doc, head_tpl, "6.8 寿命预警效果考核", anchor_68)
    clone_para(doc, body_tpl, p1, anchor_68)
    clone_para(doc, cap_tpl, "表 6-9 机理预警阈值扫描（双通道，8 把仿真刀具）", anchor_68)
    clone_table(doc, tbl_5col, sweep_tbl, anchor_68)
    clone_para(doc, body_tpl, p2, anchor_68)
    clone_para(doc, cap_tpl, "表 6-10 默认阈值 0.20 下的预警通道对比", anchor_68)
    clone_table(doc, tbl_5col, chan_tbl, anchor_68)
    clone_para(doc, body_tpl, p3, anchor_68)

    doc.save(DST)
    print("已生成：%s" % DST)
    print("段落 %d，表格 %d" % (len(doc.paragraphs), len(doc.tables)))


if __name__ == "__main__":
    main()
