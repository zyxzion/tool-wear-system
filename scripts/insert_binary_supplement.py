# -*- coding: utf-8 -*-
"""把二分类补充实验结果作为「补充指标」另列进论文与独立测试报告。

只做 python-docx 读写，不预览、不打开、不占用文档句柄。
数值全部从 model/weights/binary_metrics.json 读取，不硬编码、不编造。

演练：OUTDIR="<副本目录>" python scripts/insert_binary_supplement.py
正式：确认备份后 python scripts/insert_binary_supplement.py

设计约束：
  1) 不改既有的 表 6-1..6-10 / 表 1..9 编号，补充表用「补充表 6-1」独立编号，
     避免顺延 10 处题注与目录、正文交叉引用；
  2) 不重跑 generate_deliverables.py / insert_figures.py 流水线（会把定稿覆盖回旧状态）；
  3) 幂等：文档已含「二分类换刀判据补充实验」标记即整段跳过；
  4) 正式落盘前自动生成带时间戳的完整副本备份（已有 .bak_figures 是插图前旧版，
     不能作为当前 1.47 MB 定稿的回滚）。
"""
import copy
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

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
THESIS_DIR = r"C:\Users\z1887\Desktop\毕设"
OUTDIR = os.environ.get("OUTDIR", THESIS_DIR)
METRICS = os.path.join(ROOT, "model", "weights", "binary_metrics.json")

THESIS = "毕业设计论文_答辩版.docx"
REPORT = "独立测试报告.docx"
MARK = "二分类换刀判据补充实验"


def para_index(doc, text):
    for i, p in enumerate(doc.paragraphs):
        if p.text.strip() == text:
            return i
    raise KeyError("找不到段落：%r" % text)


def clone_para_before(anchor, ref_p, text):
    """克隆 ref_p 的段落格式，替换为 text，插到 anchor 之前。"""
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
    """按单元格写 tcBorders；答辩版 docx 无 Table Grid 样式，需复刻既有三线表。"""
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
    """插入三线表：顶线 1.5pt、表头底线 0.75pt、底线 1.5pt，左右无竖线。"""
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


def backup(name):
    src = os.path.join(THESIS_DIR, name)
    dst = os.path.join(OUTDIR, name)
    if os.path.abspath(src) == os.path.abspath(dst):
        bak = src + ".bak_binary_" + datetime.now().strftime("%Y%m%d_%H%M%S")
        if not os.path.exists(bak):
            shutil.copy2(src, bak)
        print("  已备份：", bak)
        return src
    os.makedirs(OUTDIR, exist_ok=True)
    shutil.copy2(src, dst)
    return dst


def already_done(doc, name):
    for p in doc.paragraphs:
        if MARK in p.text:
            print("  跳过（已含补充实验）：", name)
            return True
    return False


def fmt(v):
    return "—" if v is None else "%.4f" % v


def build_table(a, b):
    return [
        ["指标", "A 决策级粗化", "B 重训二分类"],
        ["折均准确率", fmt(a["mean_acc"]), fmt(b["mean_acc"])],
        ["合并矩阵命中率", fmt(a["pooled_acc"]), fmt(b["pooled_acc"])],
        ["macro F1", fmt(a["f1_macro"]), fmt(b["f1_macro"])],
        ["需换刀类精确率", fmt(a["positive_class"]["precision"]), fmt(b["positive_class"]["precision"])],
        ["需换刀类召回率", fmt(a["positive_class"]["recall"]), fmt(b["positive_class"]["recall"])],
        ["需换刀类 F1", fmt(a["positive_class"]["f1"]), fmt(b["positive_class"]["f1"])],
        ["折数 / 测试样本", "%d / %d" % (a["folds"], a["n_test"]),
         "%d / %d" % (b["folds"], b["n_test"])],
    ]


def do_thesis(m):
    # 先按正式源文件判重，避免重复执行时先生成多余备份；演练时源文件仍为未改原件
    if already_done(Document(os.path.join(THESIS_DIR, THESIS)), THESIS):
        return os.path.join(THESIS_DIR, THESIS)
    path = backup(THESIS)
    doc = Document(path)
    a, b = m["A_decision_coarsening"], m["B_retrained_binary"]

    anchor = doc.paragraphs[para_index(doc, "6.5 独立验证与标注一致性分析")]
    # 用 6.4 节正文段落作格式参照，保持字体/行距一致
    ref = doc.paragraphs[para_index(doc, "6.4 识别模型改进实验") + 1]

    intro = (
        "6.4 节的混淆矩阵显示，156 条误判中有 127 条落在相邻等级之间，占比 0.8141，"
        "而系统实际触发换刀提醒的判据是识别结果是否为「严重」。为考察这一业务判据下的"
        "可用程度，另做一组" + MARK + "：把轻微与中等合并为"
        "「不需换刀」，严重单独作为「需换刀」，依据任务书中 CNN 判定为严重即提醒更换刀具"
        "的规则，在既有形貌三分类标签上作决策级合并，而非按 ISO 3685 的 VB 阈值重新标注；"
        "形貌分级与 VB 判据分属不同环节，这一点已在 4.3 节说明。评估仍按刀具编号做 10 折"
        "留一刀，训练配置与 6.4 节一致。本组为补充指标，不参与 6.4 节主指标 0.7168 的"
        "达标判定，也不作为开题 90% 目标达成的依据。")
    caption = "补充表 6-1 " + MARK + "结果（10 折留一刀，512 张）"
    result = (
        "结果见补充表 6-1。A 线由 6.4 节部署配置的 3×3 合并混淆矩阵按类别合并直接推导，"
        "不额外训练，对应部署链路中三分类取 argmax 后再判断是否严重的流程；该次训练未"
        "保存逐样本预测，故 A 线只报合并矩阵口径，折均一列以「—」标注。B 线把输出层改为 "
        "2 类后重新训练 ResNet18，其余配置与 6.4 节一致，10 折折均准确率为 "
        + fmt(b["mean_acc"]) + "。两线合并混淆矩阵命中率分别为 "
        + fmt(a["pooled_acc"]) + " 与 " + fmt(b["pooled_acc"]) + "，需换刀类召回率分别为 "
        + fmt(a["positive_class"]["recall"]) + " 与 " + fmt(b["positive_class"]["recall"])
        + "。由于轻微与中等被合并，原本占误判 0.8141 的相邻等级混淆在这一口径下不再计入"
        "错误，二分类数值高于三分类主指标属于评估口径变化，不代表模型判别能力提高。"
        "工程上更值得关注的是需换刀类召回率，它对应换刀提醒的漏报风险。B 线的合并"
        "命中率未超过 A 线，说明在 512 张样本规模下直接以换刀判据为训练目标并未带来"
        "额外收益，类别合并所得提升主要来自评估口径而非输出层形式；结合 6.4 节消融"
        "结论，瓶颈仍在样本量与类别边界。B 线重训在有 CUDA 的环境完成，与 6.3、6.4 节"
        "记录的 CPU 训练环境不同，两线比较只作趋势参考，不改写任何既有实验数值。")

    clone_para_before(anchor, ref, intro)
    clone_para_before(anchor, ref, caption)
    insert_table_before(doc, anchor, build_table(a, b))
    clone_para_before(anchor, ref, result)
    doc.save(path)
    print("  论文已更新：", path, "表数", len(Document(path).tables))
    return path


def do_report(m):
    if already_done(Document(os.path.join(THESIS_DIR, REPORT)), REPORT):
        return os.path.join(THESIS_DIR, REPORT)
    path = backup(REPORT)
    doc = Document(path)
    a, b = m["A_decision_coarsening"], m["B_retrained_binary"]

    anchor = doc.paragraphs[para_index(doc, "6 寿命预警效果考核")]
    # 第 5 节标题 +2 才是正文段落（+1 是表 5 题注）；用正文格式避免新段落变成题注
    ref = doc.paragraphs[para_index(doc, "5 识别模型评估结果") + 2]
    text = (
        "另据论文 6.4 节" + MARK + "（补充表 6-1），把轻微与中等合并为「不需换刀」、"
        "严重作为「需换刀」后，10 折留一刀下由部署配置混淆矩阵推导的合并命中率为 "
        + fmt(a["pooled_acc"]) + "、需换刀类召回率为 " + fmt(a["positive_class"]["recall"])
        + "；重训二分类的折均准确率为 " + fmt(b["mean_acc"])
        + "、需换刀类召回率为 " + fmt(b["positive_class"]["recall"])
        + "。该组数值由类别合并带来的口径变化所致，为补充指标，不替换表 5 中的三分类"
        "主指标 0.7168，也不作为达标依据。")
    clone_para_before(anchor, ref, text)
    doc.save(path)
    print("  报告已更新：", path, "表数", len(Document(path).tables))
    return path


def main():
    if not os.path.exists(METRICS):
        raise SystemExit("缺少实验结果：" + METRICS)
    m = json.load(open(METRICS, encoding="utf-8"))
    if "B_retrained_binary" not in m:
        raise SystemExit("结果文件缺少 B 线（重训二分类），请先跑完 model/train_binary.py")
    sc = m.get("source_check", {})
    if sc.get("deploy_pooled_hit") != 368 or sc.get("deploy_n") != 512:
        raise SystemExit("自检未通过：部署配置合并矩阵应为 368/512，终止")
    print("数据自检通过：部署配置", sc["deploy_pooled_hit"], "/", sc["deploy_n"],
          "；逐样本文件", sc["independent_pooled_hit"], "/", sc["independent_n"],
          "（不同批次，未混用）")
    print("A 合并命中率", m["A_decision_coarsening"]["pooled_acc"],
          "B 折均", m["B_retrained_binary"]["mean_acc"])
    print("输出目录：", OUTDIR)
    do_thesis(m)
    do_report(m)
    print("完成")


if __name__ == "__main__":
    main()
