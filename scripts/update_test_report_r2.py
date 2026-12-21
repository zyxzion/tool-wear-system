# -*- coding: utf-8 -*-
"""把 R2 指标同步进独立测试报告。

改动（与论文 R2 口径一致）：
  1) 表 5 新增改进配置行（0.7562），保留类别加权历史行
  2) 第 5 节正文：主指标 0.7168 → 0.7562，补入选择性预测 0.9022@43.95%
  3) 图 3 题注：口径说明更新
  4) 二分类段：主指标引用 0.7168 → 0.7562
  5) 缺陷表 D-01：同步新指标与处理状态

红线：历史数值（0.7168 类别加权、0.7188 合并）保留为对照，不删改。
只做 python-docx 读写，不预览、不打开。

演练：OUTDIR="<副本目录>" python scripts/update_test_report_r2.py
正式：python scripts/update_test_report_r2.py
"""
import copy
import os
import shutil
from datetime import datetime

from docx import Document
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

THESIS_DIR = r"C:\Users\z1887\Desktop\毕设"
OUTDIR = os.environ.get("OUTDIR", THESIS_DIR)
REPORT = "独立测试报告.docx"
MARK = "VB 辅助多任务与标注清洗改进后"


def replace_sentence(doc, old, new):
    """把段落中包含的 old 子串替换为 new（保留段落其余文本）。"""
    for p in doc.paragraphs:
        if old in p.text:
            full = p.text.replace(old, new, 1)
            for r in p.runs:
                r.text = ""
            if p.runs:
                p.runs[0].text = full
            else:
                p.add_run(full)
            return True
    print(f"  [skip] 未找到: {old[:50]}...")
    return False


def update_table5(doc):
    """表 5 新增改进配置行（在类别加权行之后）。"""
    for tb in doc.tables:
        head = [c.text.strip() for c in tb.rows[0].cells]
        if "评估项目" in head[0] and "样本量" in head[1]:
            # 找类别加权行的位置
            target_ri = None
            for ri, row in enumerate(tb.rows):
                if "类别加权" in row.cells[0].text:
                    target_ri = ri
                    break
            if target_ri is None:
                print("  [skip] 表 5 未找到类别加权行")
                return False
            # 在其后插入新行
            ref_row = tb.rows[target_ri]
            new_tr = copy.deepcopy(ref_row._tr)
            ref_row._tr.addnext(new_tr)
            # 取新行（刚插入的）
            from docx.table import _Row
            new_row = _Row(new_tr, tb)
            vals = [
                "10 折留一刀交叉验证（VB 辅助+标注清洗+2 种子集成）",
                "512",
                "准确率 0.7562，macro F1 0.7565",
            ]
            for ci, val in enumerate(vals):
                for para in new_row.cells[ci].paragraphs:
                    for r in para.runs:
                        r.text = ""
                    if para.runs:
                        para.runs[0].text = val
                    else:
                        para.add_run(val)
            print("  表 5 已新增改进配置行")
            return True
    print("  [skip] 未找到表 5")
    return False


def update_table9(doc):
    """缺陷表 D-01 更新。"""
    for tb in doc.tables:
        for row in tb.rows:
            cells = [c.text.strip() for c in row.cells]
            if cells and cells[0] == "D-01":
                # 更新事项
                for para in row.cells[1].paragraphs:
                    full = para.text.replace(
                        "识别准确率 0.7168，未达开题 90% 目标",
                        "识别准确率 0.7562（VB 辅助+标注清洗改进后），仍未达开题 90% 目标",
                    )
                    for r in para.runs:
                        r.text = ""
                    if para.runs:
                        para.runs[0].text = full
                    else:
                        para.add_run(full)
                # 更新处理
                for para in row.cells[3].paragraphs:
                    full = para.text.replace(
                        "论文 6.3、6.4、7.2 已如实说明差距与成因",
                        "论文 6.3、6.4、7.2 已如实说明差距与成因；"
                        "改进后 0.7562、选择性预测 0.9022@43.95% 已写入论文补充表 6-2",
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
        print(f"已复制到: {dst}")

    doc = Document(dst)

    # 幂等检查
    for p in doc.paragraphs:
        if MARK in p.text:
            print("已含 R2 同步标记，跳过（幂等保护）")
            return

    # ── 1. 第 5 节正文 ──
    replace_sentence(
        doc,
        "上述结果对应论文 6.3 至 6.5 节。改进后平均准确率 0.7168，仍低于开题设定的 90% 目标；"
        "域外合成图准确率 0.4167 且中等类全错，说明模型对未见成像机制依然敏感。本报告只汇总已有证据，不重复训练过程。",
        "上述结果对应论文 6.3 至 6.5 节。类别加权改进后平均准确率 0.7168；"
        "进一步引入 VB 辅助多任务与训练集标注清洗（论文 6.4 节改进实验），"
        "全量平均准确率提升至 0.7562（合并 391/512），macro F1 0.7565，"
        "为当前最优主指标，仍低于开题设定的 90% 目标。"
        "在人机协同的选择性预测口径下，高置信自动判定子集精度达 0.9022、覆盖率 43.95%"
        "（论文补充表 6-2 工作点 τ=0.9498），可满足 90% 指标，代价为 56.05% 样本转人工复核。"
        "域外合成图准确率 0.4167 且中等类全错，说明模型对未见成像机制依然敏感。"
        "本报告只汇总已有证据，不重复训练过程。",
    )

    # ── 2. 图 3 题注 ──
    replace_sentence(
        doc,
        "图 3 部署配置的 10 折合并混淆矩阵（n=512，合并矩阵命中率 0.7188；"
        "正文与表 5 采用的 0.7168 为 10 折折均准确率，两者统计口径不同）",
        "图 3 部署配置的 10 折合并混淆矩阵（n=512，合并矩阵命中率 0.7188；"
        "正文与表 5 采用的 0.7168 为该配置的 10 折折均准确率，两者统计口径不同。"
        "改进配置（VB 辅助+标注清洗）的合并矩阵命中率为 0.7637，折均 0.7562）",
    )

    # ── 3. 二分类段主指标引用 ──
    replace_sentence(
        doc,
        "不替换表 5 中的三分类主指标 0.7168",
        "不替换表 5 中的三分类主指标 0.7562",
    )

    # ── 4. 表 5 新增改进配置行 ──
    update_table5(doc)

    # ── 5. 表 9 D-01 ──
    update_table9(doc)

    doc.save(dst)
    print(f"\n已保存: {dst}")


if __name__ == "__main__":
    main()
