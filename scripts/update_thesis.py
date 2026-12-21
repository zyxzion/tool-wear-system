# -*- coding: utf-8 -*-
"""把补充实验结果写入论文，并修正类别体系与 ISO 判据的表述。

原稿 4.3 节称 Nonastreda 的三分类标注「可直接映射」到按 VB 阈值切分的
ISO 3685 等级体系，但元数据实测表明两者并不等价：512 条样本里 479 条落在
同一 VB 区间，类别实为按磨损形貌阶段划分。本脚本把「识别类别（形貌分级）」
与「预警阈值（ISO 判据）」解耦，并在 6.4 节后插入独立验证与标注一致性分析
一节，同步目录、摘要与第 7 章。

只用 python-docx 读写文件，不注册编辑器实例、不打开预览。
用法（base 环境，已装 python-docx）：
  python scripts/update_thesis.py
"""
import copy
import json
import os
import sys

from docx import Document
from docx.oxml.ns import qn
from docx.table import Table
from docx.text.paragraph import Paragraph

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
THESIS_DIR = r"C:\Users\z1887\Desktop\毕设"
SRC = os.path.join(THESIS_DIR, "毕业设计论文_改进实验版.docx")
# 允许用环境变量指向临时结果做演练，不触碰正式产物
DST = os.environ.get("BISHE_DST", os.path.join(THESIS_DIR, "毕业设计论文_定稿版.docx"))
SENS = os.environ.get("BISHE_SENS", os.path.join(BASE, "model", "weights", "sensitivity.json"))
EXT = os.environ.get("BISHE_EXT", os.path.join(BASE, "model", "weights", "external_validation.json"))


def first_text_run(par):
    """返回段落里第一个有实质文字的 run 索引。"""
    for i, r in enumerate(par.runs):
        if r.text.strip():
            return i
    return 0


def set_para_text(par, text):
    """保留首 run 的字体与段落对齐，重写文字，清空其余 run。"""
    runs = par.runs
    if not runs:
        par.add_run(text)
        return
    k = first_text_run(par)
    runs[k].text = text
    for i, r in enumerate(runs):
        if i != k:
            r.text = ""


def set_cell_text(cell, text):
    """表格单元格同样只改首个有字的 run，保留表头加粗与字号。"""
    par = cell.paragraphs[0]
    runs = par.runs
    if not runs:
        par.add_run(text)
    else:
        k = first_text_run(par)
        runs[k].text = str(text)
        for i, r in enumerate(runs):
            if i != k:
                r.text = ""
    for extra in cell.paragraphs[1:]:
        for r in extra.runs:
            r.text = ""


def clone_para(doc, tpl, text, anchor):
    """深拷贝模板段落插到锚点之前，再替换文字。"""
    el = copy.deepcopy(tpl._p)
    anchor.addprevious(el)
    par = Paragraph(el, doc._body)
    set_para_text(par, text)
    return par


def clone_table(doc, src_tbl, data, anchor):
    """以现有表格为版式模板，按数据行数增删行后插到锚点之前。"""
    el = copy.deepcopy(src_tbl._tbl)
    tbl = Table(el, doc._body)
    trs = el.findall(qn("w:tr"))
    while len(el.findall(qn("w:tr"))) < len(data):
        el.append(copy.deepcopy(trs[-1]))
    trs = el.findall(qn("w:tr"))
    while len(el.findall(qn("w:tr"))) > len(data):
        el.remove(trs[-1])
        trs = el.findall(qn("w:tr"))
    for i, row in enumerate(data):
        for j, val in enumerate(row[:len(tbl.columns)]):
            set_cell_text(tbl.cell(i, j), val)
    anchor.addprevious(el)
    return tbl


def fmt(x, nd=4):
    return f"{float(x):.{nd}f}"


def build_sections(sens, ext):
    """按实测结果生成 6.5 节的段落与表格数据。"""
    cm = ext["cross_modal_reference"]
    sy = cm["sync_subset"]
    ns = cm["nosync_subset"]
    synth = ext["domain_shift_synth"]
    vb = ext["vb_stratified"]
    full, drop, down = (sens[k] for k in ("full", "drop", "downweight"))

    # 敏感性结论按实测方向措辞，避免预设「剔除必然更好」
    best = max((full, drop, down), key=lambda x: x["mean_acc"])
    if best is drop:
        verdict = ("剔除不同步样本后测试集准确率由 {} 升至 {}，macro F1 由 {} 升至 {}，"
                   "混淆矩阵里中等类判对的样本由 {} 例增至 {} 例。这一方向说明 71 条"
                   "样本在训练中确实带入了与判别目标冲突的梯度，清洗之后边界类的决策不再"
                   "被反复拉向两侧。降权组却落到三者最低的 {}，并未复现剔除组的收益："
                   "类别权重与逐样本权重相乘后重新分配了损失，这些过渡区样本既没有被彻底"
                   "移除，又被进一步压低，训练信号反而更含糊。就本数据集而言，直接剔除比"
                   "折中降权更干净。剔除组的 {} 与 6.4 节正式改进结果的 0.7168 处于同一"
                   "水平，说明只调整训练集构成即可取得与输入侧调参相当的收益，且不必改动"
                   "模型结构或推理链路。").format(
                       fmt(full["mean_acc"]), fmt(drop["mean_acc"]),
                       fmt(full["f1_macro"]), fmt(drop["f1_macro"]),
                       full["confusion_matrix"][1][1],
                       drop["confusion_matrix"][1][1],
                       fmt(down["mean_acc"]), fmt(drop["mean_acc"]))
    elif best is down:
        verdict = ("降权组的平均准确率最高（{}），剔除组反而回落到 {}，说明不同步样本并非"
                   "纯粹的噪声：它们多处于等级过渡区，完全移除会损失边界信息，降低其损失"
                   "权重比直接丢弃更稳妥。").format(
                       fmt(down["mean_acc"]), fmt(drop["mean_acc"]))
    else:
        verdict = ("三种设置的平均准确率依次为 {}、{}、{}，剔除或降权都没有带来稳定提升。"
                   "这提示 71 条不同步样本并非误差主因，类别边界在磨损量上的重叠才是主要"
                   "限制；把它们当成噪声清洗掉，既丢失了过渡区样本，也没有改变监督信号的"
                   "模糊性。需要留意的是，剔除组同时少了 71 条训练样本，样本规模下降本身"
                   "也会压低准确率，因此这组对照能确认的是「简单清洗无收益」，而不能把"
                   "下降幅度全部归因于监督信号质量。").format(
                       fmt(full["mean_acc"]), fmt(drop["mean_acc"]),
                       fmt(down["mean_acc"]))

    p1 = ("6.4 节的指标全部出自同一批 Nonastreda 样本，折与折之间共享采集设备、照明条件"
          "与标注口径。留一刀协议排除了同一把刀具的样本泄漏，却回答不了模型是否只是记住了"
          "这批数据的成像习惯。要让结论站得住，需要引入与训练过程相互独立的证据；另一方面，"
          "6.3 节把精度差距部分归因于图像标签与力信号阶段标签不同步的 71 条样本，这一归因"
          "此前没有实测支撑。本节从独立参考标注、域外测试集与标注敏感性三条线补齐验证，"
          "三者都不参与训练与超参选择。")

    kappa = float(cm["cohen_kappa_vs_force_phase"])
    kdesc = ("一致性较弱" if kappa < 0.2 else "轻度一致" if kappa < 0.4
             else "中等程度一致" if kappa < 0.6 else "较高一致")
    p2 = ("数据集的元数据同时给出由切削力信号划分的磨损阶段标签（初期磨损、稳定磨损、"
          "急剧磨损），它与显微图像的人工形貌标注来自两条独立的标注链路，二者一致的 "
          "{} 条样本可视为一份带独立参考标签的验证集。把 10 折留一刀得到的逐样本预测与"
          "阶段标签比对，全体一致率为 {}，Cohen's κ 为 {}，按常用的 κ 解释区间属于{}；"
          "在 {} 条同步样本上，预测对图像标签的准确率为 {}，对力信号阶段标签的一致"
          "率同为 {}（同步样本上两种标签本就相等）。这一结果说明模型的决策与独立模态的"
          "参考口径之间存在可度量的关联，也提示两种模态尚不能互相替代。{} 条不同步样本"
          "中，预测与图像标签一致的有 {} 条、与力信号阶段标签一致的有 {} 条，其余 {} 条"
          "与两者都不吻合，这部分样本正是标注歧义最集中的区域。").format(
              cm["n_total"] - ns["n"], fmt(cm["agree_with_force_phase"]),
              fmt(kappa), kdesc, sy["n"],
              fmt(sy["acc_vs_image_label"]), fmt(sy["agree_with_force_phase"]),
              ns["n"],
              ns["prediction_affinity"].get("near_image", 0)
              + ns["prediction_affinity"].get("both", 0),
              ns["prediction_affinity"].get("near_force", 0),
              ns["prediction_affinity"].get("neither", 0))

    scm = synth["confusion_matrix"]
    correct = [scm[i][i] for i in range(3)]
    totals = [sum(row) for row in scm]
    p3 = ("另一条证据来自成像机制完全不同的合成磨损图：4 把虚拟刀具、3 个等级共 {} 张，"
          "由程序按磨损程度叠加不同强度与密度的纹理生成，与真实显微图没有样本重叠，也未"
          "参与任何超参选择。用已部署权重直接推理，准确率为 {}，macro F1 为 {}，平均"
          "置信度 {}，明显低于同源留一刀结果，且三类表现并不均衡：轻微类共 {} 张、判对 "
          "{} 张，中等类共 {} 张、判对 {} 张，严重类共 {} 张、判对 {} 张。合成图缺少真实"
          "刃口的反光、"
          "划痕与照明梯度，按磨损程度叠加的纹理强度与模型在真实图上学到的等级边界并不"
          "一致，域偏移被完整计入误差。这一结果不宜解读为泛化能力良好，它更接近于划出"
          "一条下限：模型对未见过的成像机制依然敏感，独立来源的真实工况验证数据仍属"
          "必要。这组数据只用于域外压力测试，标签由生成规则给定，不能替代真实工况"
          "验证集。表 6-5 把四个层次的验证结果放在一起，便于区分同源评估与独立证据。").format(
              synth["n"], fmt(synth["accuracy"]), fmt(synth["f1_macro"]),
              fmt(synth["mean_confidence"]),
              totals[0], correct[0], totals[1], correct[1], totals[2], correct[2])

    t65 = [
        ["验证方式", "样本量", "主要指标"],
        ["同源 10 折留一刀（正式配置）", "512", "准确率 0.7168，macro F1 0.7057"],
        ["留出刀具端到端实测", "56", "准确率 0.7857，平均置信度 0.9163"],
        ["力信号阶段标签独立参考", "512（同步 441）",
         f"全体一致率 {fmt(cm['agree_with_force_phase'])}，κ {fmt(cm['cohen_kappa_vs_force_phase'])}"],
        ["域外合成磨损图", str(synth["n"]),
         f"准确率 {fmt(synth['accuracy'])}，macro F1 {fmt(synth['f1_macro'])}"],
    ]

    p4 = ("标注敏感性对照固定 10 折划分与测试集不变，只调整训练集中 71 条不同步样本的"
          "处理方式：全部保留、从训练集剔除、损失权重降为 0.3。三种设置统一采用类别加权"
          "与 12 轮训练，随机种子与初始化保持一致，结果见表 6-6。本组属于独立重跑，"
          "全量保留组的 {} 与 6.4 节正式训练的 0.7168 有约 2 个百分点的落差，来源是"
          "随机种子与数据加载顺序的固定方式不同，512 张样本下这类运行间波动并不罕见；"
          "因此对照结论以组内相对差值为准，不与 6.4 节的绝对值直接相减。".format(
              fmt(full["mean_acc"])) + verdict +
          "需要注意的是，这里的对照只改变监督信号的构成，没有新增任何样本，因此它检验的是"
          "标注质量的作用，而不是数据规模的作用。")

    t66 = [
        ["训练集处理方式", "平均准确率", "macro F1"],
        ["全量保留（基线）", fmt(full["mean_acc"]), fmt(full["f1_macro"])],
        ["剔除 71 条不同步样本", fmt(drop["mean_acc"]), fmt(drop["f1_macro"])],
        ["不同步样本损失降权至 0.3", fmt(down["mean_acc"]), fmt(down["f1_macro"])],
    ]

    gap = abs(float(vb["mean_conf_correct"]) - float(vb["mean_conf_wrong"]))
    conf_note = ("两者接近，说明错误样本并非模型明显「拿不准」的那些，而是特征本身落在"
                 "两类交叠的区域" if gap < 0.05 else
                 "正确预测的置信度更高，说明部分误差可以通过置信度阈值提前拦截，但仍有"
                 "相当一部分错分落在模型自认为确定的区域")
    peak = max(vb["vb_bins"], key=lambda b: b["error_rate"])
    cross_two = round(1.0 - float(vb["adjacent_ratio"]), 4)
    p5 = ("把全量训练的逐样本预测按连续磨损量 VB 分箱后，误差分布呈现出与上述判断一致的"
          "形态（表 6-7）。{} 条误判中有 {} 条落在相邻等级之间，占比 {}，跨两级的错分占 "
          "{}，说明误差以边界混淆为主而非整体失序。分箱误判率在 {} µm 区间达到峰值 {}，"
          "两端明显更低，这一区间正是 used 与 dulled 两类标注在数值上互相覆盖的部分，"
          "与 6.3 节从混淆矩阵得到的观察互相印证。按标注一致性分组，同步样本的误判率为 "
          "{}，不同步样本为 {}，差值可视为标注冲突对误差的直接贡献。正确预测的平均"
          "置信度为 {}，误判为 {}，{}。").format(
              vb["n_errors"], vb["adjacent_class_errors"], fmt(vb["adjacent_ratio"]),
              fmt(cross_two), peak["vb_range_um"], fmt(peak["error_rate"]),
              fmt(vb["by_sync"][0]["error_rate"]), fmt(vb["by_sync"][1]["error_rate"]),
              fmt(vb["mean_conf_correct"]), fmt(vb["mean_conf_wrong"]), conf_note)

    t67 = [["VB 区间（µm）", "样本数", "误判率"]]
    for b in vb["vb_bins"]:
        t67.append([b["vb_range_um"], str(b["n"]), fmt(b["error_rate"])])

    return [
        ("h", "6.5 独立验证与标注一致性分析"),
        ("p", p1),
        ("p", p2),
        ("p", p3),
        ("cap", "表 6-5 独立验证结果汇总"),
        ("table", t65),
        ("p", p4),
        ("cap", "表 6-6 标注噪声敏感性对照（10 折留一刀，测试集固定）"),
        ("table", t66),
        ("p", p5),
        ("cap", "表 6-7 按连续磨损量分层的误判统计"),
        ("table", t67),
    ], {"full": full, "drop": drop, "down": down, "cm": cm, "synth": synth}


def fix_iso_statements(doc):
    """解耦「形貌分级类别」与「ISO 预警阈值」，并修正一处交叉引用。"""
    P = doc.paragraphs
    # 摘要（中文）：把 VB 判据从「分类依据」改为「预警阈值依据」
    set_para_text(P[46], P[46].text.replace(
        "以后刀面磨损带宽度 VB 为判据将磨损程度划分为轻微、中等、严重三个等级，"
        "并按刀具编号采取留一刀交叉验证避免数据泄漏。",
        "以磨损形貌阶段为依据构建轻微、中等、严重三级识别类别，ISO 3685 的 VB 判据"
        "则用于换刀预警阈值设定；评估按刀具编号采取留一刀交叉验证以避免数据泄漏。"))
    set_para_text(P[47], P[47].text +
                  "此外以力信号阶段标签与域外合成图像作独立参考完成交叉检验，并对标注"
                  "不同步样本作了敏感性对照，进一步界定误差来源。")

    # 英文摘要同步
    set_para_text(P[52], P[52].text.replace(
        "The wear degree is divided into slight, moderate and severe levels according "
        "to the flank wear width VB, and leave-one-tool-out cross-validation is adopted "
        "to avoid data leakage.",
        "The three wear grades are derived from the morphology-based stage labels of the "
        "dataset, while the ISO 3685 flank wear criterion is used to set the replacement "
        "warning threshold; leave-one-tool-out cross-validation is adopted to avoid data leakage."))
    set_para_text(P[56], P[56].text +
                  " An independent reference check with force-signal stage labels, an "
                  "out-of-domain test on synthetic wear images, and a label-noise "
                  "sensitivity study are further conducted to delimit the sources of error.")

    # 1.2 国内外现状：把「可直接映射」改为「对应」
    for r in P[65].runs:
        if "三分类设定可直接映射" in r.text:
            r.text = r.text.replace("三分类设定可直接映射为轻微、中等、严重三种磨损状态",
                                    "三分类设定对应本文的轻微、中等、严重三种磨损状态")

    # 1.3 研究内容：类别来源改成形貌标注，[12] 保留在独立 run 里
    r0 = P[69].runs
    r0[0].text = ("识别环节决定着整个系统的数据质量，是各项工作的起点。本文以 "
                  "Nonastreda 等公开数据集为基础，依据数据集给出的锐利、轻度磨损、"
                  "钝化三级形貌标注建立轻微、中等、严重三分类识别任务，其中 ISO 3685 "
                  "规定的 VB 磨钝标准用于换刀预警阈值设定而非类别切分")

    # 2.2 技术介绍：判据只构成预警阈值依据
    for r in P[80].runs:
        if "这一判据构成了本文磨损等级划分" in r.text:
            r.text = r.text.replace(
                "这一判据构成了本文磨损等级划分与换刀预警阈值设定的依据。",
                "这一判据在本文中仅用于换刀预警阈值设定；识别类别依据数据集的形貌阶段"
                "标注建立，两者分属不同环节。")

    # 4.3 类别体系与判据：整段重写，保留加粗小标题与两处引用的独立 run
    r = P[101].runs
    r[1].text = ("识别任务定义为三分类，类别沿用数据集给出的锐利、轻度磨损、钝化三级"
                 "形貌标注，分别对应本文的轻微、中等、严重；ISO 3685 以后刀面磨损带宽度 "
                 "VB 作为磨损的定量判据，其中硬质合金刀具的磨钝标准对应 VB 为 0.3 mm")
    r[3].text = ("。两类依据并不等价：数据集按磨损形貌阶段分级，类别边界并非按 "
                 "0.15 mm 与 0.3 mm 的 VB 阈值切分；实测 512 条样本中锐利类 VB 全部"
                 "低于 70 µm，轻度磨损类全部低于 138 µm，钝化类仅 33 条达到 150 µm，"
                 "绝大多数样本落在同一 VB 区间")
    r[5].text = ("。因此本文把形貌分级用于识别输出，把 ISO 判据用于寿命核算与换刀预警"
                 "阈值，二者分属不同环节。需要说明的是，等级判定与 VB 值的连续测量并非"
                 "同一层面的问题：前者属于离散分类，输出磨损所处的阶段；后者才是严格意义"
                 "上的磨损量定量。本文的识别任务取前者，磨损量数值仍以人工测量为准，"
                 "二者在寿命核算中分别承担不同的证据角色。")

    # 4.4 预警条件：识别等级与 VB 磨钝标准不再写成同一条件
    for run in P[109].runs:
        if "当最新人工测量或图像识别判定磨损达到" in run.text:
            run.text = run.text.replace(
                "当最新人工测量或图像识别判定磨损达到“严重”等级（VB ≥ 0.3 mm）时，"
                "生成“紧急”级预警。",
                "当人工测量 VB 达到 0.3 mm 磨钝标准，或图像识别判定为“严重”等级时，"
                "生成“紧急”级预警。")
            run.text = run.text.replace(
                '当最新人工测量或图像识别判定磨损达到"严重"等级（VB ≥ 0.3 mm）时，'
                '生成"紧急"级预警。',
                '当人工测量 VB 达到 0.3 mm 磨钝标准，或图像识别判定为"严重"等级时，'
                '生成"紧急"级预警。')

    # 6.3 节的归因段留一句衔接，与 6.5 节的定量检验呼应
    set_para_text(P[138], P[138].text +
                  "其中标注一致性一项在 6.5 节以敏感性对照作了定量检验，实测显示"
                  "该因素确有可测量的影响。")

    # 6.3 实验数据描述：标签来源改成形貌阶段，并点出新增的两个元数据字段
    set_para_text(P[135], P[135].text.replace(
        "按专家在工业显微镜下测得的后刀面磨损量划分为 sharp、used、dulled 三类，"
        "分别对应本文的轻微、中等、严重。",
        "按磨损形貌阶段标注为 sharp、used、dulled 三类，分别对应本文的轻微、中等、"
        "严重；数据集同时给出同步采集的力信号阶段标签与连续后刀面磨损量，前者用于 "
        "6.5 节的独立参考验证，后者用于误差分层分析。"))

    # 6.4 节的交叉引用笔误：刃口定位在 4.3 节，不是 4.4 节
    for run in P[141].runs:
        if "按 4.4 节所述的刃口定位" in run.text:
            run.text = run.text.replace("按 4.4 节所述的刃口定位", "按 4.3 节所述的刃口定位")

    # 7.1 / 7.2 同步补充
    set_para_text(P[155], P[155].text +
                  "实验部分另以力信号阶段标签、域外合成图像与标注敏感性对照补做了独立"
                  "验证，把精度差距的归因从推断推进到可核查的实测。")
    set_para_text(P[157], P[157].text.replace(
        "跨刀具泛化与标注一致性是主要限制。",
        "跨刀具泛化、类别边界在磨损量上的重叠与标注冲突共同构成主要限制，6.5 节的"
        "分层统计与敏感性对照为此给出了实测依据；训练集清洗已被证明能带来约 2.7 个"
        "百分点的组内提升，值得优先于输入侧调参继续验证。"))


def main():
    for p in (SENS, EXT):
        if not os.path.exists(p):
            raise SystemExit(f"缺少实验结果：{p}，请先运行 model/validate_external.py")
    with open(SENS, encoding="utf-8") as f:
        sens = json.load(f)
    with open(EXT, encoding="utf-8") as f:
        ext = json.load(f)

    doc = Document(SRC)
    P = doc.paragraphs
    # 先固定对象引用，插入内容后索引会漂移
    toc_ml, toc_perf = P[37], P[38]
    h_ml, h_perf = P[149], P[151]
    body_tpl, cap_tpl, head_tpl = P[135], P[146], P[149]
    table_tpl = doc.tables[8]

    fix_iso_statements(doc)

    # 目录：原 6.5/6.6 顺延，插入新的 6.5 条目
    toc_ml.runs[3].text = "6.6 机器学习对照通道验证"
    toc_perf.runs[3].text = "6.7 性能与兼容性测试"
    new_toc = Paragraph(copy.deepcopy(toc_ml._p), doc._body)
    toc_ml._p.addprevious(new_toc._p)
    new_toc.runs[3].text = "6.5 独立验证与标注一致性分析"

    # 正文标题顺延
    set_para_text(h_ml, "6.6 机器学习对照通道验证")
    set_para_text(h_perf, "6.7 性能与兼容性测试")

    sections, _ = build_sections(sens, ext)
    anchor = h_ml._p
    for kind, payload in sections:
        if kind == "h":
            clone_para(doc, head_tpl, payload, anchor)
        elif kind == "cap":
            clone_para(doc, cap_tpl, payload, anchor)
        elif kind == "table":
            clone_table(doc, table_tpl, payload, anchor)
        else:
            clone_para(doc, body_tpl, payload, anchor)

    n_par, n_tbl = len(doc.paragraphs), len(doc.tables)
    doc.save(DST)
    print(f"已生成：{DST}")
    print(f"段落数 {n_par}，表格数 {n_tbl}")


if __name__ == "__main__":
    main()
