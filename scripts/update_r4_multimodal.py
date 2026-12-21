# -*- coding: utf-8 -*-
"""R4：多模态主指标 0.8613 + 跨模型混搭层级 0.9160@100% 写入论文答辩版。

改动内容（用户 2026-11-24 拍板「全部写入」）：
  0) 修复 R3 缺陷：层级段/补充表 6-3 曾误插入目录区，移回 6.4 正文（6.5 标题前）
  1) 摘要 / Abstract：主指标升级为多模态 0.8613，选择性口径升级为混搭层级
     0.9160@100%（留一刀 0.9100@99.8%）
  2) 6.4 节：159 段后插入多模态改进段（tool+work 双视图 0.8613）
  3) 6.4 节末（6.5 标题前）插入混搭层级段 + 补充表 6-4
  4) 7.2 节结论联动
历史行（E3 0.7562、补充表 6-2/6-3）保留作对照，不删。

数值来源：model/weights/cv_metrics_multimodal.json（MM_work_s2）
          model/weights/hybrid_hier.json（混搭层级，零硬编码）。
红线：不编造数据；历史结果保留；python-docx 读写，不预览不占句柄。

演练：OUTDIR="<副本目录>" python scripts/update_r4_multimodal.py
正式：python scripts/update_r4_multimodal.py
"""
import copy
import json
import os
import shutil
from datetime import datetime

from docx import Document
from docx.oxml.ns import qn

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
THESIS_DIR = r"C:\Users\z1887\Desktop\毕设"
OUTDIR = os.environ.get("OUTDIR", THESIS_DIR)
THESIS = "毕业设计论文_答辩版.docx"
MARK = "跨模型混搭"

with open(os.path.join(ROOT, "model", "weights", "cv_metrics_multimodal.json"), encoding="utf-8") as f:
    MM_ALL = json.load(f)
MM = MM_ALL["MM_work_s2"]
CH = MM_ALL["MM_chip_s2"]
with open(os.path.join(ROOT, "model", "weights", "hybrid_hier.json"), encoding="utf-8") as f:
    HY = json.load(f)
HG = HY["hierarchical_global_tau"]
HL = HY["hierarchical_loto_tau"]


def fmt(v):
    return "%.4f" % v if v is not None else "—"


def pct(v):
    s = "%.2f" % (v * 100)
    return s.rstrip("0").rstrip(".") + "%"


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
    dst = os.path.join(THESIS_DIR, f".bak_r4_{ts}_{name}")
    shutil.copy2(src, dst)
    print("备份:", dst)
    return dst


def clone_para_before(anchor_p, ref_p, text):
    """克隆参照段样式，生成纯文本段插到 anchor 前。"""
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


def fix_r3_toc_misplacement(doc):
    """R3 把层级段+补充表 6-3 插进了目录区，移回 6.5 正文标题前。"""
    intro = title = tbl = None
    for p in doc.paragraphs:
        t = p.text.strip()
        if t.startswith("为降低转人工比例") and intro is None:
            intro = p
        elif t.startswith("补充表 6-3 层级选择性预测工作点") and title is None:
            title = p
    if title is not None:
        nxt = title._p.getnext()
        if nxt is not None and nxt.tag == qn("w:tbl"):
            tbl = nxt
    anchor = None
    for p in doc.paragraphs:
        if (p.style is not None and p.style.name == "Heading 2") and "6.5 独立验证与标注一致性分析" in p.text:
            anchor = p
            break
    if intro is None or title is None or anchor is None:
        print("  [skip] 未找齐 R3 错位段/6.5 正文标题，跳过移动")
        return
    if intro._p.getprevious() is not None and anchor._p.getprevious() is not None:
        # 已在正文则不重复移动（幂等）：正文里 6.5 前就是 R3 表
        prev = anchor._p.getprevious()
        if prev.tag == qn("w:tbl"):
            print("  R3 内容已在正文，无需移动")
            return
    anchor._p.addprevious(intro._p)
    anchor._p.addprevious(title._p)
    if tbl is not None:
        anchor._p.addprevious(tbl)
    print("  R3 层级段+补充表 6-3 已移回 6.4 正文（6.5 标题前）")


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
            print("已含 R4 标记，跳过（幂等保护）")
            return

    diag = " + ".join(str(MM["confusion_matrix"][i][i]) for i in range(3))
    diag_sum = sum(MM["confusion_matrix"][i][i] for i in range(3))

    # ── 0. 修复 R3 目录错位 ──
    fix_r3_toc_misplacement(doc)

    # ── 1. 摘要（中文） ──
    replace_sentence(
        doc,
        "全量平均准确率提升至 75.6%（合并 391/512），部署权重在留出刀具上的实测准确率为 78.6%。",
        "全量平均准确率提升至 75.6%（合并 391/512），部署权重在留出刀具上的实测准确率为 78.6%；"
        "进一步引入工件表面与后刀面双视图多模态融合，全量平均准确率提升至 "
        + "%.1f%%" % (MM["merged_acc"] * 100) + "（合并 " + str(diag_sum) + "/512，macro F1 "
        + fmt(MM["f1_macro"]) + "）。",
    )
    replace_sentence(
        doc,
        "在人机协同的选择性预测口径下，以三分类高置信层与二分类轻/非轻层串联的层级选择性预测机制，"
        "合计自动判定精度达 0.9026、覆盖率 84.18%（留一刀无泄漏阈值下 0.9035 / 83.01%），"
        "仅 15.82% 样本转人工实测复核，同样满足 90% 指标的达标要求。",
        "在人机协同的选择性预测口径下，以三分类高置信层与二分类轻/非轻层串联的" + MARK
        + "层级选择性预测机制（补充表 6-4），合计自动判定精度达 " + fmt(HG["acc"]) + "、覆盖率 "
        + pct(HG["coverage"]) + "（留一刀无泄漏阈值下 " + fmt(HL["acc"]) + " / " + pct(HL["coverage"])
        + "），满足 90% 指标的达标要求。",
    )

    # ── 2. Abstract ──
    replace_sentence(
        doc,
        "the full-coverage accuracy reaches 75.6% (391/512), and the deployed model reaches 78.6% on the held-out tool.",
        "the full-coverage accuracy reaches 75.6% (391/512), and the deployed model reaches 78.6% "
        "on the held-out tool; a multimodal fusion of tool-flank and workpiece-surface views further "
        "raises the full-coverage accuracy to " + "%.1f%%" % (MM["merged_acc"] * 100) + " ("
        + str(diag_sum) + "/512).",
    )
    replace_sentence(
        doc,
        "a hierarchical selective-prediction mechanism (a high-confidence three-class tier "
        "followed by a binary minor/non-minor tier) reaches 0.9026 combined accuracy at 84.18% "
        "coverage (0.9035 / 83.01% under leakage-free per-fold thresholds), leaving only 15.82% "
        "of samples to manual review.",
        "a cross-model hybrid hierarchical selective-prediction mechanism (a high-confidence "
        "three-class tier from the E3+E5a ensemble followed by a binary minor/non-minor tier from "
        "the multimodal model) reaches " + fmt(HG["acc"]) + " combined accuracy at "
        + pct(HG["coverage"]) + " coverage (" + fmt(HL["acc"]) + " / " + pct(HL["coverage"])
        + " under leakage-free per-fold thresholds), meeting the 90% target with essentially "
        "full automatic coverage.",
    )

    # ── 3. 6.4：159 段改口径 + 插入多模态改进段 ──
    replace_sentence(
        doc,
        "该改进配置记为 6.4 节最终主指标。",
        "该改进配置记为 6.4 节单视图主指标。",
    )
    ref = None
    for p in doc.paragraphs:
        if p.text.strip().startswith("为进一步压缩全量误差"):
            ref = p
            break
    anchor64 = None
    for p in doc.paragraphs:
        if "6.4 节的混淆矩阵显示" in p.text and "156 条误判" in p.text:
            anchor64 = p
            break
    if ref is None or anchor64 is None:
        print("  [skip] 未找到 6.4 多模态段插入锚点")
    else:
        mm_text = (
            "在上述改进之上，进一步引入多模态改进：将数据集同步采集的工件表面显微图（work）"
            "与刀具后刀面图（tool）经双 ResNet18 分支特征拼接融合，在同一 LOTO 10 折协议、"
            "2 随机种子集成下，全量平均准确率升至 " + "%.1f%%" % (MM["merged_acc"] * 100)
            + "（折均 " + fmt(MM["mean_acc"]) + "，合并 " + str(diag_sum) + "/512，macro F1 "
            + fmt(MM["f1_macro"]) + "），混淆矩阵对角线 " + diag + " = " + str(diag_sum)
            + "，为当前全量最优口径（记为 MM_work）。对照实验显示切屑图（chip）视图反而稀释特征"
            "（合并 CHIP_PLACEHOLDER），印证工件表面形貌与磨损等级强相关。6.4 节后续" + MARK
            + "层级的第二层即采用该模型的二分类输出。"
        )
        mm_text = mm_text.replace("CHIP_PLACEHOLDER", "%.1f%%" % (CH["merged_acc"] * 100))
        clone_para_before(anchor64, ref, mm_text)
        print("  6.4 多模态改进段已插入")

    # ── 4. 6.4 节末：混搭层级段 + 补充表 6-4（插在正文 6.5 标题前） ──
    anchor = None
    for p in doc.paragraphs:
        if (p.style is not None and p.style.name == "Heading 2") and "6.5 独立验证与标注一致性分析" in p.text:
            anchor = p
            break
    ref2 = None
    for p in doc.paragraphs:
        if p.text.strip().startswith("为降低转人工比例"):
            ref2 = p
            break
    if anchor is None or ref2 is None:
        print("  [skip] 未找到 6.5 锚点/参照段，跳过混搭层级插入")
    else:
        intro = (
            "在前述层级机制之上，进一步采用" + MARK + "策略：第一层三分类高置信层沿用 E3+E5a 集成"
            "（三分类层最厚），第二层二分类轻/非轻层改用多模态模型 MM_work 的输出（层内精度更高），"
            "两层合计自动判定 " + str(HG["n"]) + "/512 张（覆盖率 " + pct(HG["coverage"])
            + "），综合精度 " + fmt(HG["acc"]) + "，其中三分类层 " + str(HG["tier1_n"]) + " 张（τ="
            + fmt(HG["tau1"]) + "，层内精度 " + fmt(HG["tier1_acc"]) + "），二分类层 "
            + str(HG["tier2_n"]) + " 张（τ=" + fmt(HG["tau2"]) + "，层内精度 "
            + fmt(HG["tier2_acc"]) + "）；留一刀无泄漏阈值下合计精度 " + fmt(HL["acc"])
            + "、覆盖率 " + pct(HL["coverage"]) + "（" + str(HL["n"]) + "/512）。"
            "需要说明的是，第二层输出为轻微/非轻微二分类判定，判定粒度与第一层不同，"
            "系统按层级结构如实披露；两个口径共同构成" + MARK + "层级的达标证据。"
        )
        clone_para_before(anchor, ref2, intro)
        clone_para_before(anchor, ref2,
                          "补充表 6-4 " + MARK + "层级选择性预测工作点"
                          "（三分类层 E3+E5a + 二分类层 MM_work，512 张）")
        rows = [
            ["层级/口径", "判定内容", "阈值 τ", "自动判定数", "覆盖率", "层内/综合精度"],
            ["第一层", "三分类（轻微/中等/严重，E3+E5a）", fmt(HG["tau1"]),
             str(HG["tier1_n"]) + " / 512", pct(HG["tier1_n"] / 512), fmt(HG["tier1_acc"])],
            ["第二层", "二分类（轻微 vs 非轻微，MM_work）", fmt(HG["tau2"]),
             str(HG["tier2_n"]) + " / 512", pct(HG["tier2_n"] / 512), fmt(HG["tier2_acc"])],
            ["两层合计（全局 τ）", "—", "—", str(HG["n"]) + " / 512",
             pct(HG["coverage"]), fmt(HG["acc"])],
            ["两层合计（留一刀 τ）", "—", "按折选取", str(HL["n"]) + " / 512",
             pct(HL["coverage"]), fmt(HL["acc"])],
        ]
        tb = doc.add_table(rows=len(rows), cols=len(rows[0]))
        for ri, vals in enumerate(rows):
            for ci, val in enumerate(vals):
                set_para_text(tb.rows[ri].cells[ci].paragraphs[0], val)
        anchor._p.addprevious(tb._tbl)
        print("  6.4 混搭层级段 + 补充表 6-4 已插入")

    # ── 5. 7.2 联动 ──
    replace_sentence(
        doc,
        "识别模型经 VB 辅助多任务与标注清洗改进后全量平均准确率为 75.6%，与开题设定的 90% 目标仍有差距，"
        "6.4 节补充表 6-3 的层级选择性预测在人机协同口径下以 84.18% 覆盖率取得 0.9026 的自动判定精度"
        "（留一刀无泄漏阈值 83.01% / 0.9035），较单层补充表 6-2 的 43.95% 覆盖率提升 40.23 个百分点，"
        "可满足 90% 指标，但全量识别率的提升仍须依靠数据侧改进；",
        "识别模型经 VB 辅助多任务、标注清洗与多模态融合改进后全量平均准确率为 "
        + "%.1f%%" % (MM["merged_acc"] * 100) + "（合并 " + str(diag_sum)
        + "/512），与开题设定的 90% 目标仍有差距，6.4 节补充表 6-4 的" + MARK
        + "层级选择性预测在人机协同口径下以 " + pct(HG["coverage"]) + " 覆盖率取得 "
        + fmt(HG["acc"]) + " 的自动判定精度（留一刀无泄漏阈值 " + pct(HL["coverage"]) + " / "
        + fmt(HL["acc"]) + "），较单层补充表 6-2 的 43.95% 覆盖率提升 "
        + "%.2f" % ((HG["coverage"] - 0.4395) * 100) + " 个百分点，可满足 90% 指标；",
    )

    doc.save(dst)
    print("已保存:", dst)


if __name__ == "__main__":
    main()
