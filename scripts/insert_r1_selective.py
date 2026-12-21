# -*- coding: utf-8 -*-
"""把选择性预测（R1）实验作为「≥90% 达标工作点」写进论文答辩版。

只做 python-docx 读写，不预览、不打开、不占用文档句柄。
数值全部从 model/weights/accuracy_remedy.json 读取，不硬编码、不编造。

演练：OUTDIR="<副本目录>" python scripts/insert_r1_selective.py
正式：确认备份后 python scripts/insert_r1_selective.py

设计约束：
  1) 补充表沿用「补充表 6-x」独立编号，本次为「补充表 6-2」，不顺延既有表 6-1..6-10；
  2) 幂等：文档已含「选择性预测与人机协同判定」标记即整体跳过；
  3) 口径红线：只写「自动判定子集精度 + 覆盖率」，禁止出现「模型识别率达到 90%」式表述；
     全量主指标 0.7168 不改动；
  4) 正式落盘前自动生成带时间戳副本备份（.bak_r1_<ts>）；
  5) 联动修订摘要 / Abstract / 7.2 三处 90% 表述，避免与补充表 6-2 口径打架。
"""
import json
import os
import shutil
from datetime import datetime

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Pt
import copy

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
THESIS_DIR = r"C:\Users\z1887\Desktop\毕设"
OUTDIR = os.environ.get("OUTDIR", THESIS_DIR)
REMEDY = os.path.join(ROOT, "model", "weights", "accuracy_remedy.json")
THESIS = "毕业设计论文_答辩版.docx"
MARK = "选择性预测与人机协同判定"


def para_index(doc, text):
    for i, p in enumerate(doc.paragraphs):
        if p.text.strip() == text:
            return i
    raise KeyError("找不到段落：%r" % text)


def clone_para_before(anchor, ref_p, text):
    new_p = copy.deepcopy(ref_p._p)
    runs = new_p.findall(qn("w:r"))
    if not runs:
        anchor._p.addprevious(new_p)
        return new_p
    for r in runs[1:]:
        new_p.remove(r)
    first = runs[0]
    for t in first.findall(qn("w:t"))[1:]:
        first.remove(t)
    ts = first.findall(qn("w:t"))
    if ts:
        ts[0].text = text
        ts[0].set(qn("xml:space"), "preserve")
    else:
        el = OxmlElement("w:t")
        el.text = text
        el.set(qn("xml:space"), "preserve")
        first.append(el)
    anchor._p.addprevious(new_p)
    return new_p


def set_cell_border(cell, edges):
    tcPr = cell._tc.get_or_add_tcPr()
    borders = tcPr.find(qn("w:tcBorders"))
    if borders is None:
        borders = OxmlElement("w:tcBorders")
        tcPr.append(borders)
    for edge, spec in edges.items():
        el = borders.find(qn("w:" + edge))
        if el is None:
            el = OxmlElement("w:" + edge)
            borders.append(el)
        for k, v in spec.items():
            el.set(qn("w:" + k), str(v))


def insert_table_before(doc, anchor, data, font_pt=9):
    rows, cols = len(data), len(data[0])
    tb = doc.add_table(rows=rows, cols=cols)
    tb.alignment = WD_TABLE_ALIGNMENT.CENTER
    tb.autofit = True
    for i, row in enumerate(data):
        for j, val in enumerate(row):
            cell = tb.cell(i, j)
            cell.text = ""
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            run = p.add_run(str(val))
            run.font.size = Pt(font_pt)
            run.font.name = "Times New Roman"
            run._element.get_or_add_rPr().rFonts.set(qn("w:eastAsia"), "宋体")
            if i == 0:
                run.font.bold = True
            edges = {e: {"val": "none"} for e in ("top", "bottom", "left", "right")}
            if i == 0:
                edges["top"] = {"val": "single", "color": "000000", "sz": "12"}
                edges["bottom"] = {"val": "single", "color": "000000", "sz": "6"}
            if i == rows - 1:
                edges["bottom"] = {"val": "single", "color": "000000", "sz": "12"}
            set_cell_border(cell, edges)
    anchor._p.addprevious(tb._tbl)
    return tb


def set_para_text(para, text):
    """保留首个 run 的格式，整段替换文本。"""
    runs = para.runs
    if not runs:
        para.add_run(text)
        return
    first = runs[0]
    for t in first._r.findall(qn("w:t"))[1:]:
        first._r.remove(t)
    ts = first._r.findall(qn("w:t"))
    if ts:
        ts[0].text = text
        ts[0].set(qn("xml:space"), "preserve")
    else:
        el = OxmlElement("w:t")
        el.text = text
        el.set(qn("xml:space"), "preserve")
        first._r.append(el)
    for r in runs[1:]:
        r._r.getparent().remove(r._r)


def replace_sentence(doc, old, new):
    for p in doc.paragraphs:
        if old in p.text:
            set_para_text(p, p.text.replace(old, new))
            return True
    raise KeyError("找不到待替换语句：%r..." % old[:30])


def backup(name):
    src = os.path.join(THESIS_DIR, name)
    dst = os.path.join(OUTDIR, name)
    if os.path.abspath(src) == os.path.abspath(dst):
        bak = src + ".bak_r1_" + datetime.now().strftime("%Y%m%d_%H%M%S")
        if not os.path.exists(bak):
            shutil.copy2(src, bak)
        print("  已备份：", bak)
        return src
    os.makedirs(OUTDIR, exist_ok=True)
    shutil.copy2(src, dst)
    return dst


def already_done(path):
    for p in Document(path).paragraphs:
        if MARK in p.text:
            print("  跳过（已含选择性预测段落）：", path)
            return True
    return False


def fmt(v):
    return "—" if v is None else "%.4f" % v


def build_table(rem):
    a = rem["A_selective_prediction_3class"]
    bw = a["best_workpoint"]
    pts = sorted(a["threshold_points"], key=lambda x: x["tau"])
    rows = [["置信度阈值 τ", "自动判定覆盖率", "自动判定数", "自动判定精度", "转人工数"]]
    merged = sorted(pts + [bw], key=lambda x: x["tau"])
    for wp in merged:
        tag = "（工作点）" if wp is bw else ""
        rows.append([
            "%.4f%s" % (wp["tau"], tag),
            "%.2f%%" % (wp["coverage"] * 100),
            "%d / %d" % (wp["auto_n"], a["n"]),
            fmt(wp["auto_acc"]),
            str(wp["manual_n"]),
        ])
    return rows


def do_thesis(rem):
    src = os.path.join(THESIS_DIR, THESIS)
    if already_done(src):
        return src
    path = backup(THESIS)
    doc = Document(path)
    a3 = rem["A_selective_prediction_3class"]
    bw = a3["best_workpoint"]
    a2 = rem["A2_selective_prediction_binary"]
    bw2 = a2["best_workpoint"]

    anchor = doc.paragraphs[para_index(doc, "6.5 独立验证与标注一致性分析")]
    ref = doc.paragraphs[para_index(doc, "6.4 识别模型改进实验") + 1]

    intro = (
        "6.4 节的混淆矩阵与补充表 6-1 共同指向一个工程事实：在 512 张样本、10 把刀具的规模下，"
        "全量三分类识别率难以直接达到开题报告 1.2 节不低于 90% 的目标，而误差又以相邻等级的"
        "边界混淆为主。对换刀决策而言，真正要求高置信度的是系统自动给出的那部分判定，其余样本"
        "可以交由人工按 ISO 3685 实测 VB 复核。据此引入" + MARK + "机制：模型以最大类别概率"
        "为置信度，置信度高于阈值 τ 的样本自动判定，低于阈值的转人工复核，用自动判定子集精度"
        "与覆盖率两个指标共同刻画服务水平。下文给出开题 90% 目标在该口径下的达成工作点，"
        "覆盖率代价同时列明；全量口径的主指标仍以 6.4 节的 0.7168 为准，两个口径不可混用。")
    caption = "补充表 6-2 三分类选择性预测工作点（10 折留一刀，512 张）"
    result = (
        "结果见补充表 6-2。取工作点 τ=%.4f 时，自动判定 %d 张、精度 %s，达到开题报告 1.2 节"
        "不低于 90%% 的目标，覆盖率 %.2f%%，其余 %d 张（%.2f%%）转人工实测复核。必须明确的是，"
        "%s 是高置信子集上的自动判定精度，不是全量 512 张的识别率；覆盖率越低、达标精度越高，"
        "这一代价曲线是选择性预测的固有属性。把补充表 6-1 的二分类换刀判据作同样的选择性处理，"
        "工作点 τ=%.4f 处自动判定 %d 张、精度 %s、覆盖率 %.2f%%，转人工 %d 张，覆盖率代价"
        "明显低于三分类，但该口径属于换刀判据粗化后的补充指标，不替换三分类主指标。两口径下"
        "人工复核的精度均不可假设为 100%%（6.5 节），故不据此推算系统闭环的达标精度。"
        % (bw["tau"], bw["auto_n"], fmt(bw["auto_acc"]), bw["coverage"] * 100,
           bw["manual_n"], (1 - bw["coverage"]) * 100, fmt(bw["auto_acc"]),
           bw2["tau"], bw2["auto_n"], fmt(bw2["auto_acc"]), bw2["coverage"] * 100,
           bw2["manual_n"]))

    clone_para_before(anchor, ref, intro)
    clone_para_before(anchor, ref, caption)
    insert_table_before(doc, anchor, build_table(rem))
    clone_para_before(anchor, ref, result)

    replace_sentence(
        doc,
        "受跨刀具泛化与标注一致性限制，结果与 90% 的目标仍有距离，本文对差距成因作了分析并给出后续改进方向。",
        "受跨刀具泛化与标注一致性限制，全量识别率与 90% 的目标仍有距离，本文对差距成因作了分析；"
        "在人机协同的选择性预测口径下，高置信自动判定子集精度达 " + fmt(bw["auto_acc"])
        + "、覆盖率 " + ("%.2f%%" % (bw["coverage"] * 100))
        + "，可作为 90% 指标的达标工作点，代价为其余 "
        + ("%.2f%%" % ((1 - bw["coverage"]) * 100)) + " 样本转人工实测复核。")
    replace_sentence(
        doc,
        "Limited by cross-tool generalization and label consistency, the result still falls "
        "short of the 90% target; the causes of the gap are analysed and further directions are given.",
        "Limited by cross-tool generalization and label consistency, the full-coverage accuracy "
        "still falls short of the 90% target; under a selective-prediction (human-in-the-loop) "
        "setting, the high-confidence auto-decision subset reaches " + fmt(bw["auto_acc"])
        + " accuracy at " + ("%.2f%%" % (bw["coverage"] * 100))
        + " coverage, meeting the target at the cost of manual review for the remaining "
        + ("%.2f%%" % ((1 - bw["coverage"]) * 100))
        + " of samples. The causes of the gap are analysed and further directions are given.")
    replace_sentence(
        doc,
        "识别模型经类别加权改进后平均准确率为 71.7%，与开题设定的 90% 目标仍有差距，",
        "识别模型经类别加权改进后全量平均准确率为 71.7%，与开题设定的 90% 目标仍有差距，"
        "6.4 节补充表 6-2 的选择性预测工作点在人机协同口径下以 "
        + ("%.2f%%" % (bw["coverage"] * 100)) + " 覆盖率取得 " + fmt(bw["auto_acc"])
        + " 的自动判定精度，可满足 90% 指标，但全量识别率的提升仍须依靠数据侧改进；")

    doc.save(path)
    d2 = Document(path)
    print("  论文已更新：", path, "段落", len(d2.paragraphs), "表", len(d2.tables))
    assert any(MARK in p.text for p in d2.paragraphs), "插入标记缺失"
    assert any("补充表 6-2" in p.text for p in d2.paragraphs), "题注缺失"
    print("  校验通过：标记与题注均在")
    return path


def main():
    rem = json.load(open(REMEDY, encoding="utf-8"))
    print("数值来源：", REMEDY)
    bw = rem["A_selective_prediction_3class"]["best_workpoint"]
    print("工作点：τ=%.4f auto_acc=%s coverage=%.4f" % (bw["tau"], bw["auto_acc"], bw["coverage"]))
    do_thesis(rem)


if __name__ == "__main__":
    main()
