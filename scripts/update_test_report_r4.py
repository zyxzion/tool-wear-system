# -*- coding: utf-8 -*-
"""独立测试报告同步 R4：多模态主指标 0.8613 + 跨模型混搭层级 0.9160@100%。

改动内容（用户 2026-11-24 拍板「全部写入」）：
  1) 第 5 节正文：主指标升级为多模态 0.8613，选择性口径升级为混搭层级
     0.9160@100%（留一刀 0.9100@99.8%）
  2) 表 5 新增多模态融合行 + 跨模型混搭层级行（历史行保留）
  3) 二分类段主指标引用 0.7562 → 0.8613
  4) 缺陷表 D-01 处理栏补多模态与混搭层级口径

数值来源：model/weights/cv_metrics_multimodal.json、model/weights/hybrid_hier.json（零硬编码）。
红线：历史行/历史数值保留；python-docx 读写，不预览不占句柄。

演练：OUTDIR="<副本目录>" python scripts/update_test_report_r4.py
正式：python scripts/update_test_report_r4.py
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
MARK = "跨模型混搭"

with open(os.path.join(ROOT, "model", "weights", "cv_metrics_multimodal.json"), encoding="utf-8") as f:
    MM = json.load(f)["MM_work_s2"]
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


def add_row_after(tb, ref_row, vals):
    new_tr = copy.deepcopy(ref_row._tr)
    ref_row._tr.addnext(new_tr)
    new_row = _Row(new_tr, tb)
    for ci, val in enumerate(vals):
        for para in new_row.cells[ci].paragraphs:
            for r in para.runs:
                r.text = ""
            if para.runs:
                para.runs[0].text = val
            else:
                para.add_run(val)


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
            add_row_after(tb, ref_row, [
                "多模态融合（tool+work 双视图，MM_work）",
                "512",
                "准确率 " + fmt(MM["merged_acc"]) + "（折均 " + fmt(MM["mean_acc"])
                + "），macro F1 " + fmt(MM["f1_macro"]),
            ])
            # 层级行之后再插混搭层级行：找层级行
            hier_ri = None
            for ri, row in enumerate(tb.rows):
                if "层级选择性预测" in row.cells[0].text and "三分类层+二分类层" in row.cells[0].text:
                    hier_ri = ri
                    break
            if hier_ri is not None:
                add_row_after(tb, tb.rows[hier_ri], [
                    MARK + "层级（三分类 E3+E5a + 二分类 MM_work）",
                    "512",
                    "自动判定精度 " + fmt(HG["acc"]) + "，覆盖率 " + pct(HG["coverage"])
                    + "（留一刀 τ：" + fmt(HL["acc"]) + " / " + pct(HL["coverage"]) + "）",
                ])
            print("  表 5 已增多模态行与混搭层级行")
            return True
    print("  [skip] 未找到表 5")
    return False


def update_table9(doc):
    for tb in doc.tables:
        for row in tb.rows:
            cells = [c.text.strip() for c in row.cells]
            if cells and cells[0] == "D-01":
                for para in row.cells[1].paragraphs:
                    full = para.text.replace(
                        "识别准确率 0.7562（VB 辅助+标注清洗改进后），仍未达开题 90% 目标",
                        "识别准确率 " + fmt(MM["merged_acc"]) + "（多模态融合改进后），仍未达开题 90% 目标",
                    )
                    for r in para.runs:
                        r.text = ""
                    if para.runs:
                        para.runs[0].text = full
                    else:
                        para.add_run(full)
                for para in row.cells[3].paragraphs:
                    full = para.text.replace(
                        "层级选择性预测 0.9026@84.18%（留一刀 0.9035@83.01%）已写入论文补充表 6-3",
                        "层级选择性预测 0.9026@84.18%（留一刀 0.9035@83.01%）已写入论文补充表 6-3；"
                        "多模态融合 " + fmt(MM["merged_acc"]) + " 与" + MARK + "层级 "
                        + fmt(HG["acc"]) + "@" + pct(HG["coverage"]) + "（留一刀 "
                        + fmt(HL["acc"]) + "@" + pct(HL["coverage"]) + "）已写入论文 6.4 节与补充表 6-4",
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
        bak = os.path.join(THESIS_DIR, f".bak_r4_{ts}_{REPORT}")
        shutil.copy2(src, bak)
        print("备份:", bak)

    doc = Document(dst)
    for p in doc.paragraphs:
        if MARK in p.text:
            print("已含 R4 同步标记，跳过（幂等保护）")
            return

    diag_sum = sum(MM["confusion_matrix"][i][i] for i in range(3))
    replace_sentence(
        doc,
        "全量平均准确率提升至 0.7562（合并 391/512），macro F1 0.7565，为当前最优主指标，"
        "仍低于开题设定的 90% 目标。",
        "全量平均准确率提升至 0.7562（合并 391/512），macro F1 0.7565；"
        "进一步引入工件表面与后刀面双视图多模态融合（MM_work），全量平均准确率提升至 "
        + fmt(MM["merged_acc"]) + "（折均 " + fmt(MM["mean_acc"]) + "，合并 "
        + str(diag_sum) + "/512，macro F1 " + fmt(MM["f1_macro"]) + "），为当前最优主指标，"
        "仍低于开题设定的 90% 目标。",
    )
    replace_sentence(
        doc,
        "进一步采用三分类层+二分类层串联的层级选择性预测后，合计自动判定精度 0.9026、"
        "覆盖率 84.18%（论文补充表 6-3，留一刀无泄漏阈值 0.9035 / 83.01%），"
        "仅 15.82% 样本转人工复核，同样满足 90% 指标。",
        "进一步采用三分类层+二分类层串联的层级选择性预测后，合计自动判定精度 0.9026、"
        "覆盖率 84.18%（论文补充表 6-3，留一刀无泄漏阈值 0.9035 / 83.01%）；"
        "再升级为" + MARK + "层级（三分类层 E3+E5a + 二分类层 MM_work，论文补充表 6-4），"
        "合计自动判定精度 " + fmt(HG["acc"]) + "、覆盖率 " + pct(HG["coverage"])
        + "（留一刀无泄漏阈值 " + fmt(HL["acc"]) + " / " + pct(HL["coverage"]) + "），"
        "满足 90% 指标。",
    )
    replace_sentence(
        doc,
        "为补充指标，不替换表 5 中的三分类主指标 0.7562，也不作为达标依据。",
        "为补充指标，不替换表 5 中的三分类主指标（多模态融合 " + fmt(MM["merged_acc"])
        + "），也不作为达标依据。",
    )

    update_table5(doc)
    update_table9(doc)
    doc.save(dst)
    print("已保存:", dst)


if __name__ == "__main__":
    main()
