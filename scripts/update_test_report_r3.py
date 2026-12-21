# -*- coding: utf-8 -*-
"""独立测试报告同步 R3：层级选择性预测口径。

改动内容（用户 2026-11-23 拍板「写入论文+测试报告」）：
  1) 第 5 节正文：选择性预测段升级为层级口径（0.9026@84.18%，无泄漏 0.9035@83.01%）
  2) 表 5 新增层级选择性预测行
  3) 缺陷表 D-01 处理栏补层级口径

数值来源：model/weights/r1_strengthen.json（零硬编码）。
红线：历史行/历史数值保留；python-docx 读写，不预览不占句柄。

演练：OUTDIR="<副本目录>" python scripts/update_test_report_r3.py
正式：python scripts/update_test_report_r3.py
"""
import copy
import json
import os
import shutil
from datetime import datetime

from docx import Document
from docx.table import _Row

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
THESIS_DIR = r"C:\Users\z1887\Desktop\毕设"
OUTDIR = os.environ.get("OUTDIR", THESIS_DIR)
REPORT = "独立测试报告.docx"
MARK = "层级选择性预测"

with open(os.path.join(ROOT, "model", "weights", "r1_strengthen.json"), encoding="utf-8") as f:
    R = json.load(f)["tta_probs"]
H = R["E3+E5a"]["hierarchical"]
HL = R["E1+E2+E3+E5a"]["hierarchical_loto"]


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


def update_table5(doc):
    for tb in doc.tables:
        head = [c.text.strip() for c in tb.rows[0].cells]
        if "评估项目" in head[0] and "样本量" in head[1]:
            target_ri = None
            for ri, row in enumerate(tb.rows):
                if "VB 辅助" in row.cells[0].text:
                    target_ri = ri
                    break
            if target_ri is None:
                print("  [skip] 表 5 未找到改进配置行")
                return False
            ref_row = tb.rows[target_ri]
            new_tr = copy.deepcopy(ref_row._tr)
            ref_row._tr.addnext(new_tr)
            new_row = _Row(new_tr, tb)
            vals = [
                "层级选择性预测（三分类层+二分类层）",
                "512",
                "自动判定精度 " + fmt(H["combined_acc"]) + "，覆盖率 "
                + "%.2f%%" % (H["combined_coverage"] * 100)
                + "（留一刀 τ：" + fmt(HL["acc"]) + " / "
                + "%.2f%%" % (HL["coverage"] * 100) + "）",
            ]
            for ci, val in enumerate(vals):
                for para in new_row.cells[ci].paragraphs:
                    for r in para.runs:
                        r.text = ""
                    if para.runs:
                        para.runs[0].text = val
                    else:
                        para.add_run(val)
            print("  表 5 已新增层级行")
            return True
    print("  [skip] 未找到表 5")
    return False


def update_table9(doc):
    for tb in doc.tables:
        for row in tb.rows:
            cells = [c.text.strip() for c in row.cells]
            if cells and cells[0] == "D-01":
                for para in row.cells[3].paragraphs:
                    full = para.text.replace(
                        "改进后 0.7562、选择性预测 0.9022@43.95% 已写入论文补充表 6-2",
                        "改进后 0.7562、选择性预测 0.9022@43.95% 已写入论文补充表 6-2；"
                        "层级选择性预测 " + fmt(H["combined_acc"]) + "@"
                        + "%.2f%%" % (H["combined_coverage"] * 100)
                        + "（留一刀 " + fmt(HL["acc"]) + "@"
                        + "%.2f%%" % (HL["coverage"] * 100)
                        + "）已写入论文补充表 6-3",
                    )
                    for r in para.runs:
                        r.text = ""
                    if para.runs:
                        para.runs[0].text = full
                    else:
                        para.add_run(full)
                print("  表 9 D-01 已更新")
                return True
    print("  [skip] 未找到 D-01")
    return False


def main():
    src = os.path.join(THESIS_DIR, REPORT)
    dst = os.path.join(OUTDIR, REPORT)
    if os.path.abspath(src) != os.path.abspath(dst):
        shutil.copy2(src, dst)
        print("演练副本:", dst)
    else:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        bak = os.path.join(THESIS_DIR, f".bak_r3_{ts}_{REPORT}")
        shutil.copy2(src, bak)
        print("备份:", bak)

    doc = Document(dst)
    for p in doc.paragraphs:
        if MARK in p.text and "补充表 6-3" in p.text:
            print("已含 R3 同步标记，跳过（幂等保护）")
            return

    replace_sentence(
        doc,
        "在人机协同的选择性预测口径下，高置信自动判定子集精度达 0.9022、覆盖率 43.95%"
        "（论文补充表 6-2 工作点 τ=0.9498），可满足 90% 指标，代价为 56.05% 样本转人工复核。",
        "在人机协同的选择性预测口径下，单层高置信自动判定子集精度达 0.9022、覆盖率 43.95%"
        "（论文补充表 6-2 工作点 τ=0.9498）；进一步采用三分类层+二分类层串联的"
        + MARK + "后，合计自动判定精度 " + fmt(H["combined_acc"]) + "、覆盖率 "
        + "%.2f%%" % (H["combined_coverage"] * 100) + "（论文补充表 6-3，留一刀无泄漏阈值 "
        + fmt(HL["acc"]) + " / " + "%.2f%%" % (HL["coverage"] * 100)
        + "），仅 " + "%.2f%%" % ((1 - H["combined_coverage"]) * 100)
        + " 样本转人工复核，同样满足 90% 指标。",
    )

    update_table5(doc)
    update_table9(doc)
    doc.save(dst)
    print("已保存:", dst)


if __name__ == "__main__":
    main()
