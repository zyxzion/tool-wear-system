# -*- coding: utf-8 -*-
"""把层级选择性预测（三分类层 + 二分类层）结果同步进论文答辩版。

改动内容（用户 2026-11-23 拍板「写入论文+测试报告」）：
  1) 摘要 / Abstract：0.9022@43.95% 单层口径 → 层级 0.9026@84.18%（无泄漏 0.9035@83.01%）
  2) 6.4 节末插入层级机制段 + 补充表 6-3（两层工作点 + 留一刀口径）
  3) 7.2 节结论联动
历史单层工作点（补充表 6-2）保留作对照，不删。

数值来源：model/weights/r1_strengthen.json（零硬编码，与独立复算一致）。
红线：不编造数据；历史结果保留；只做 python-docx 读写，不预览不占句柄。

演练：OUTDIR="<副本目录>" python scripts/update_r3_hierarchical.py
正式：python scripts/update_r3_hierarchical.py
"""
import json
import os
import shutil
from datetime import datetime

from docx import Document

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
THESIS_DIR = r"C:\Users\z1887\Desktop\毕设"
OUTDIR = os.environ.get("OUTDIR", THESIS_DIR)
THESIS = "毕业设计论文_答辩版.docx"
MARK = "层级选择性预测"

R1 = os.path.join(ROOT, "model", "weights", "r1_strengthen.json")
with open(R1, encoding="utf-8") as f:
    R = json.load(f)["tta_probs"]
H = R["E3+E5a"]["hierarchical"]                 # 同口径全局 τ
HL = R["E1+E2+E3+E5a"]["hierarchical_loto"]     # 留一刀无泄漏
T1, T2 = H["tier1"], H["tier2_binary"]


def fmt(v):
    return ("%.4f" % v).rstrip("0").rstrip(".") if v is not None else "—"


def replace_sentence(doc, old, new):
    for p in doc.paragraphs:
        if old in p.text:
            full = p.text.replace(old, new, 1)
            for r in p.runs:
                r.text = ""
            if p.runs:
                p.runs[0].text = full
            else:
                p.add_run(full)
            print("  [ok]", old[:40], "...")
            return True
    print("  [skip] 未找到:", old[:50])
    return False


def set_para_text(para, text):
    for r in para.runs:
        r.text = ""
    if para.runs:
        para.runs[0].text = text
    else:
        para.add_run(text)


def backup(name):
    src = os.path.join(THESIS_DIR, name)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    dst = os.path.join(THESIS_DIR, f".bak_r3_{ts}_{name}")
    shutil.copy2(src, dst)
    print("备份:", dst)
    return dst


def main():
    src = os.path.join(THESIS_DIR, THESIS)
    dst = os.path.join(OUTDIR, THESIS)
    if os.path.abspath(src) != os.path.abspath(dst):
        shutil.copy2(src, dst)
        print("演练副本:", dst)
    else:
        backup(THESIS)

    doc = Document(dst)
    for p in doc.paragraphs:
        if MARK in p.text:
            print("已含层级标记，跳过（幂等保护）")
            return

    # ── 1. 摘要（中文） ──
    replace_sentence(
        doc,
        "在人机协同的选择性预测口径下，高置信自动判定子集精度达 0.9022、覆盖率 43.95%，"
        "可作为 90% 指标的达标工作点，代价为其余 56.05% 样本转人工实测复核。",
        "在人机协同的选择性预测口径下，以三分类高置信层与二分类轻/非轻层串联的"
        + MARK + "机制，合计自动判定精度达 " + fmt(H["combined_acc"]) + "、覆盖率 "
        + "%.2f%%" % (H["combined_coverage"] * 100) + "（留一刀无泄漏阈值下 "
        + fmt(HL["acc"]) + " / " + "%.2f%%" % (HL["coverage"] * 100) + "），"
        "仅 " + "%.2f%%" % ((1 - H["combined_coverage"]) * 100)
        + " 样本转人工实测复核，同样满足 90% 指标的达标要求。",
    )

    # ── 2. Abstract ──
    replace_sentence(
        doc,
        "the high-confidence auto-decision subset reaches 0.9022 accuracy at 43.95% coverage, "
        "meeting the target at the cost of manual review for the remaining 56.05% of samples.",
        "a hierarchical selective-prediction mechanism (a high-confidence three-class tier "
        "followed by a binary minor/non-minor tier) reaches " + fmt(H["combined_acc"])
        + " combined accuracy at " + "%.2f%%" % (H["combined_coverage"] * 100)
        + " coverage (" + fmt(HL["acc"]) + " / " + "%.2f%%" % (HL["coverage"] * 100)
        + " under leakage-free per-fold thresholds), leaving only "
        + "%.2f%%" % ((1 - H["combined_coverage"]) * 100)
        + " of samples to manual review.",
    )

    # ── 3. 6.4 节：层级机制段 + 补充表 6-3（插在 6.5 标题前） ──
    anchor = None
    for p in doc.paragraphs:
        if "6.5 独立验证与标注一致性分析" in p.text:
            anchor = p
            break
    ref = None
    for p in doc.paragraphs:
        if "必须明确的是" in p.text and "高置信子集" in p.text:
            ref = p
            break
    if anchor is None or ref is None:
        print("  [skip] 未找到 6.5 锚点/参照段，跳过 6.4 插入")
    else:
        import copy
        from docx.oxml.ns import qn

        def clone_para_before(anchor_p, ref_p, text):
            new_p = copy.deepcopy(ref_p._p)
            runs = new_p.findall(qn("w:r"))
            for r in runs[1:]:
                new_p.remove(r)
            first = runs[0] if runs else None
            if first is not None:
                for t in first.findall(qn("w:t"))[1:]:
                    first.remove(t)
                ts = first.findall(qn("w:t"))
                if ts:
                    ts[0].text = text
                    ts[0].set(qn("xml:space"), "preserve")
            anchor_p._p.addprevious(new_p)
            return new_p

        intro = (
            "为降低转人工比例，在单层高置信阈值之上进一步引入" + MARK + "机制："
            "第一层以最大类别概率为置信度对轻微/中等/严重三分类作高置信自动判定；"
            "第一层拒绝的样本进入第二层，合并中等与严重为非轻微，按轻微/非轻微二分类置信度"
            "再判定一层，两层各自保证自动判定子集精度不低于 90%。"
            "两层合计自动判定 " + str(H["combined_n"]) + "/512 张（覆盖率 "
            + "%.2f%%" % (H["combined_coverage"] * 100) + "），综合精度 " + fmt(H["combined_acc"])
            + "，其中三分类层 " + str(T1["n"]) + " 张（τ=" + "%.4f" % T1["tau"] + "，层内精度 "
            + fmt(T1["acc"]) + "），二分类层 " + str(T2["n"]) + " 张（τ=" + "%.4f" % T2["tau"]
            + "，层内精度 " + fmt(T2["acc"]) + "），仅 "
            + "%.2f%%" % ((1 - H["combined_coverage"]) * 100) + " 的样本需人工 VB 实测复核。"
            "需要说明两点：其一，第二层输出为轻微/非轻微二分类判定，判定粒度与第一层不同，"
            "系统按层级结构如实披露；其二，全局阈值与补充表 6-2 同属事后操作点分析，"
            "为排除选点乐观，另按留一刀方式为每一折用其余九折样本独立选取两层阈值，"
            "合计精度 " + fmt(HL["acc"]) + "、覆盖率 " + "%.2f%%" % (HL["coverage"] * 100)
            + "（" + str(HL["n"]) + "/512），同样满足不低于 90% 的要求，"
            "两个口径共同构成" + MARK + "的达标证据。"
        )
        clone_para_before(anchor, ref, intro)
        clone_para_before(anchor, ref, "补充表 6-3 层级选择性预测工作点（三分类层 + 二分类层，512 张）")

        rows = [
            ["层级/口径", "判定内容", "阈值 τ", "自动判定数", "覆盖率", "层内/综合精度"],
            ["第一层", "三分类（轻微/中等/严重）", "%.4f" % T1["tau"],
             str(T1["n"]) + " / 512", "%.2f%%" % (T1["coverage"] * 100), fmt(T1["acc"])],
            ["第二层", "二分类（轻微 vs 非轻微）", "%.4f" % T2["tau"],
             str(T2["n"]) + " / 512", "%.2f%%" % (T2["coverage"] * 100), fmt(T2["acc"])],
            ["两层合计（全局 τ）", "—", "—", str(H["combined_n"]) + " / 512",
             "%.2f%%" % (H["combined_coverage"] * 100), fmt(H["combined_acc"])],
            ["两层合计（留一刀 τ）", "—", "按折选取", str(HL["n"]) + " / 512",
             "%.2f%%" % (HL["coverage"] * 100), fmt(HL["acc"])],
        ]
        tb = doc.add_table(rows=len(rows), cols=len(rows[0]))
        for ri, vals in enumerate(rows):
            for ci, val in enumerate(vals):
                cell = tb.rows[ri].cells[ci]
                set_para_text(cell.paragraphs[0], val)
        anchor._p.addprevious(tb._tbl)
        print("  6.4 层级段 + 补充表 6-3 已插入")

    # ── 4. 7.2 联动 ──
    replace_sentence(
        doc,
        "6.4 节补充表 6-2 的选择性预测工作点在人机协同口径下以 43.95% 覆盖率取得 0.9022 的自动判定精度",
        "6.4 节补充表 6-3 的层级选择性预测在人机协同口径下以 "
        + "%.2f%%" % (H["combined_coverage"] * 100) + " 覆盖率取得 "
        + fmt(H["combined_acc"]) + " 的自动判定精度（留一刀无泄漏阈值 "
        + "%.2f%%" % (HL["coverage"] * 100) + " / " + fmt(HL["acc"]) + "），"
        "较单层补充表 6-2 的 43.95% 覆盖率提升 "
        + "%.2f" % ((H["combined_coverage"] - 0.4395) * 100) + " 个百分点",
    )

    doc.save(dst)
    print("已保存:", dst)


if __name__ == "__main__":
    main()
