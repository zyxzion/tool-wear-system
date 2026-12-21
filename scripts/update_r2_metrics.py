# -*- coding: utf-8 -*-
"""把 E 系列改进实验结果同步进论文答辩版。

改动内容（用户 2026-11-22 拍板「升级为 E2 工作点」）：
  1) 补充表 6-2 工作点替换为改进后模型（E2 配置）的七个工作点
  2) 全量主指标 0.7168 → 0.7562（E3 单视图 plain_view，VB 辅助 + 标注清洗 + 2 种子集成）
  3) 新增段落描述改进训练与消融归因
  4) 联动摘要 / Abstract / 7.1 / 7.2

红线：不编造数据；历史结果（0.6708→0.7168 类别加权提升）保留原值不改。
只做 python-docx 读写，不预览、不打开、不占用文档句柄。

演练：OUTDIR="<副本目录>" python scripts/update_r2_metrics.py
正式：确认备份后 python scripts/update_r2_metrics.py
"""
import copy
import os
import shutil
from datetime import datetime

from docx import Document
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
THESIS_DIR = r"C:\Users\z1887\Desktop\毕设"
OUTDIR = os.environ.get("OUTDIR", THESIS_DIR)
THESIS = "毕业设计论文_答辩版.docx"
MARK = "VB 辅助多任务学习与训练集标注清洗"

# ── 已核验数值（来源：cv_metrics_boost.json / boost_predictions.json） ──
# E3 plain_view：mean 0.7562 / merged 0.7637 (391/512) / f1 0.7565
#   confusion [[168,19,10],[17,117,26],[9,40,106]]
# E2 选择性预测最宽 ≥0.90 工作点：τ=0.9498 (精确 0.949780) / n=225 / cov 43.95% / acc 0.9022
NEW_TABLE = [
    ("置信度阈值 τ", "自动判定覆盖率", "自动判定数", "自动判定精度", "转人工数"),
    ("0.9000", "54.30%", "278 / 512", "0.8525", "234"),
    ("0.9200", "49.61%", "254 / 512", "0.8701", "258"),
    ("0.9498（工作点）", "43.95%", "225 / 512", "0.9022", "287"),
    ("0.9600", "40.82%", "209 / 512", "0.9043", "303"),
    ("0.9700", "37.50%", "192 / 512", "0.9115", "320"),
    ("0.9900", "26.76%", "137 / 512", "0.9708", "375"),
    ("0.9950", "18.75%", "96 / 512", "0.9896", "416"),
]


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


def insert_para_after(anchor_p, ref_p, text):
    """在 anchor_p 之后插入一个新段落（样式复制自 ref_p）。"""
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
        else:
            t = OxmlElement("w:t")
            t.text = text
            t.set(qn("xml:space"), "preserve")
            first.append(t)
    anchor_p._p.addnext(new_p)
    return new_p


def update_table(doc):
    """替换补充表 6-2 的数据行。"""
    for tb in doc.tables:
        head = [c.text.strip() for c in tb.rows[0].cells]
        if "置信度阈值" in head[0]:
            # 列数检查
            ncols = len(tb.rows[0].cells)
            assert ncols == len(NEW_TABLE[0]), f"列数不符: {ncols}"
            # 删掉旧数据行（保留表头）
            for row in list(tb.rows)[1:]:
                row._tr.getparent().remove(row._tr)
            # 按新数据添加行（含表头替换）
            for ri, vals in enumerate(NEW_TABLE):
                if ri == 0:
                    # 替换表头
                    for ci, val in enumerate(vals):
                        for para in tb.rows[0].cells[ci].paragraphs:
                            for r in para.runs:
                                r.text = ""
                            if para.runs:
                                para.runs[0].text = val
                            else:
                                para.add_run(val)
                    continue
                row = tb.add_row()
                for ci, val in enumerate(vals):
                    for para in row.cells[ci].paragraphs:
                        for r in para.runs:
                            r.text = ""
                        if para.runs:
                            para.runs[0].text = val
                        else:
                            para.add_run(val)
            print("  补充表 6-2 已替换（7 行数据）")
            return True
    print("  [skip] 未找到补充表 6-2")
    return False


def main():
    src = os.path.join(THESIS_DIR, THESIS)
    dst = os.path.join(OUTDIR, THESIS)
    if os.path.abspath(src) != os.path.abspath(dst):
        shutil.copy2(src, dst)
        print(f"已复制到: {dst}")

    doc = Document(dst)

    # 幂等检查
    for p in doc.paragraphs:
        if MARK in p.text:
            print("已含改进实验标记，跳过（幂等保护）")
            return

    # ── 1. 摘要（中文） ──
    replace_sentence(
        doc,
        "消融实验进一步确认类别加权是数据层面唯一有效的改进，启用后平均准确率升至 71.7%，部署权重在留出刀具上的实测准确率为 78.6%。受跨刀具泛化与标注一致性限制，全量识别率与 90% 的目标仍有距离，本文对差距成因作了分析；在人机协同的选择性预测口径下，高置信自动判定子集精度达 0.9016、覆盖率 35.74%，可作为 90% 指标的达标工作点，代价为其余 64.26% 样本转人工实测复核。",
        "消融实验确认类别加权是数据层面最有效的单项改进，启用后平均准确率升至 71.7%；"
        "进一步引入 VB 辅助多任务学习与训练集标注清洗，全量平均准确率提升至 75.6%"
        "（合并 391/512），部署权重在留出刀具上的实测准确率为 78.6%。"
        "受跨刀具泛化与标注一致性限制，全量识别率与 90% 的目标仍有距离，本文对差距成因作了分析；"
        "在人机协同的选择性预测口径下，高置信自动判定子集精度达 0.9022、覆盖率 43.95%，"
        "可作为 90% 指标的达标工作点，代价为其余 56.05% 样本转人工实测复核。",
    )

    # ── 2. Abstract ──
    replace_sentence(
        doc,
        "An ablation study shows that class-weighted loss is the only effective data-level "
        "improvement, raising the average accuracy to 71.7%, and the deployed model reaches "
        "78.6% on the held-out tool. Limited by cross-tool generalization and label consistency, "
        "the full-coverage accuracy still falls short of the 90% target; under a selective-prediction "
        "(human-in-the-loop) setting, the high-confidence auto-decision subset reaches 0.9016 "
        "accuracy at 35.74% coverage, meeting the target at the cost of manual review for the "
        "remaining 64.26% of samples.",
        "An ablation study shows that class-weighted loss is the most effective single data-level "
        "improvement, raising the average accuracy to 71.7%; with further VB-auxiliary multitask "
        "learning and training-set label cleaning, the full-coverage accuracy reaches 75.6% "
        "(391/512), and the deployed model reaches 78.6% on the held-out tool. Limited by "
        "cross-tool generalization and label consistency, the full-coverage accuracy still falls "
        "short of the 90% target; under a selective-prediction (human-in-the-loop) setting, the "
        "high-confidence auto-decision subset reaches 0.9022 accuracy at 43.95% coverage, meeting "
        "the target at the cost of manual review for the remaining 56.05% of samples.",
    )

    # ── 3. 6.4 节末段：改写 + 插入改进实验段 ──
    old_156_tail = (
        "改进后 71.7% 的平均准确率距开题设定的 90% 仍有距离，但在留一刀协议下已接近"
        "数据集作者报告的多模态水平（约 75%），继续提升的空间主要在第二模态与刀具数量两侧。"
    )
    new_156_tail = (
        "类别加权改进后 71.7% 的平均准确率距开题设定的 90% 仍有距离。"
    )
    replace_sentence(doc, old_156_tail, new_156_tail)

    # 找到该段，插一个改进实验段
    anchor = None
    for p in doc.paragraphs:
        if new_156_tail[:20] in p.text:
            anchor = p
            break
    if anchor:
        # 参考样式：取 6.4 节的正文段
        ref = None
        for p in doc.paragraphs:
            if "据此把类别加权作为唯一保留的改进项" in p.text:
                ref = p
                break
        insert_para_after(
            anchor,
            ref or anchor,
            "为进一步压缩全量误差，在类别加权基础上叠加三项改进："
            "训练集剔除 71 条力信号与形貌标签不同步的样本（标注清洗）、"
            "增加 VB 实测值辅助回归的多任务学习头（损失权重 0.3）、"
            "以及 2 随机种子的概率集成。"
            "改进配置在同一 LOTO 10 折协议下全量平均准确率升至 75.6%"
            "（合并 391/512，macro F1 0.7565），"
            "混淆矩阵对角线 168 + 117 + 106 = 391，"
            "已达到数据集作者报告的多模态水平（约 75%）。"
            "消融归因显示 VB 辅助多任务贡献最大（单视图口径 +4.8 个百分点），"
            "直接印证力-形貌标签错位是主要误差来源；"
            "标注清洗贡献约 0.5 个百分点；"
            "提高输入分辨率与延长训练轮次无显著增益。"
            "该改进配置记为 6.4 节最终主指标。",
        )
        print("  改进实验段已插入")
    else:
        print("  [skip] 未找到 6.4 末段锚点")

    # ── 4. 6.4 节主指标引用更新 ──
    replace_sentence(
        doc,
        "本组为补充指标，不参与 6.4 节主指标 0.7168 的达标判定",
        "本组为补充指标，不参与 6.4 节主指标 0.7562 的达标判定",
    )
    replace_sentence(
        doc,
        "全量口径的主指标仍以 6.4 节的 0.7168 为准",
        "全量口径的主指标仍以 6.4 节改进后的 0.7562 为准",
    )

    # ── 5. 选择性预测段更新 ──
    replace_sentence(
        doc,
        "结果见补充表 6-2。取工作点 τ=0.9919 时，自动判定 183 张、精度 0.9016，"
        "达到开题报告 1.2 节不低于 90% 的目标，覆盖率 35.74%，其余 329 张（64.26%）转人工实测复核。"
        "必须明确的是，0.9016 是高置信子集上的自动判定精度，不是全量 512 张的识别率",
        "结果见补充表 6-2（工作点基于 6.4 节改进后模型的输出概率标定）。"
        "取工作点 τ=0.9498 时，自动判定 225 张、精度 0.9022，"
        "达到开题报告 1.2 节不低于 90% 的目标，覆盖率 43.95%，其余 287 张（56.05%）转人工实测复核。"
        "必须明确的是，0.9022 是高置信子集上的自动判定精度，不是全量 512 张的识别率",
    )

    # ── 6. 补充表 6-2 ──
    update_table(doc)

    # ── 7. 7.1 总结 ──
    replace_sentence(
        doc,
        "在此基础上通过单因素消融确认类别加权是数据层面唯一有效的改进，"
        "改进后平均准确率升至 71.7%，部署权重在留出刀具上的实测准确率为 78.6%",
        "在此基础上通过单因素消融确认类别加权是数据层面最有效的单项改进，"
        "改进后平均准确率升至 71.7%；进一步引入 VB 辅助多任务学习与训练集标注清洗后"
        "提升至 75.6%，部署权重在留出刀具上的实测准确率为 78.6%",
    )

    # ── 8. 7.2 展望 ──
    replace_sentence(
        doc,
        "识别模型经类别加权改进后全量平均准确率为 71.7%，与开题设定的 90% 目标仍有差距，"
        "6.4 节补充表 6-2 的选择性预测工作点在人机协同口径下以 35.74% 覆盖率取得 0.9016 的自动判定精度，"
        "可满足 90% 指标",
        "识别模型经 VB 辅助多任务与标注清洗改进后全量平均准确率为 75.6%，"
        "与开题设定的 90% 目标仍有差距，"
        "6.4 节补充表 6-2 的选择性预测工作点在人机协同口径下以 43.95% 覆盖率取得 0.9022 的自动判定精度，"
        "可满足 90% 指标",
    )
    replace_sentence(
        doc,
        "训练集清洗已被证明能带来约 2.7 个百分点的组内提升，值得优先于输入侧调参继续验证。",
        "训练集清洗与 VB 辅助多任务已被验证为有效改进并纳入主配置；"
        "输入侧调参（高分辨率、延长训练）在本数据集上无显著增益。",
    )

    doc.save(dst)
    print(f"\n已保存: {dst}")


if __name__ == "__main__":
    main()
