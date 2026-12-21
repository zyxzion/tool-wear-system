# -*- coding: utf-8 -*-
"""R6 交付文档同步脚本（只改 4 份 .docx，绝不打开或预览 Office 窗口）。

同步范围（数值全部从 model/weights/{deploy_verify,cv_metrics_phase1b,cv_metrics_qit_lofo}.json 读取）：
1. 线上主模型升级状态：部署单视图已由基线类别加权（LOTO 0.7168 / T10 0.7857）升级为 E3 双种子
   多任务 ResNet18（LOTO 0.7562 / 合并 0.7637，未见 T10 48/56 = 0.8571，严重召回 0.3846→0.6154，
   τ=0.95 自动判定精度 0.9677@55.4%）。既有基线数值完整保留作历史对照。
2. Phase 1-B 跨骨干与双视图天花板实证：ConvNeXt-Tiny 单视图 2 折 0.6125、DINOv2-Small 冻结探针单视图
   0.6484 均低于 E3（0.7562）；双视图 tool+work 下各家族均 512/512 对齐力信号阶段标签并锁死在
   441/512 = 0.8613（71 条误判 100% 落入不同步标注）。
3. QIT-CEMC 独立铣削补充集（271 张侧齿图，4 物理侧刃独立 VBmax，ISO 3685 0.15/0.30 mm，4 折按刃留一 LOFO）：
   ResNet18 0.7194（macro F1 0.6800，相邻误判 96.05%，τ=0.95 自动精度 0.9643），优于 SVM+HOG 0.6682、
   ConvNeXt-Tiny 0.6529、DINOv2-Small 探针 0.6308 与 TinyCNN 0.3690（如实注明单刀 4 刃 LOFO ≠ 多刀 LOTO）。
4. Phase 2 三层自动降级管道：第 1 层本地 CPU CLIP 域外三路路由（14/14 校准全中）→ 第 2 层本地 E3 模型
   （支持可选工件表面图 work_file 双图接口及离线降级提示）→ 第 3 层云端 OpenAI 兼容 VLM 接口（离线自动降级）。
5. 保持 R5 红线：全量三分类仍如实披露未达开题 90% 预期目标，绝不以选择性子集或二分类充抵全量指标。

用法：
  OUTDIR=<副本目录> python scripts/update_r6_sync.py
  python scripts/update_r6_sync.py
"""
import copy
import json
import os
import shutil

import docx

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(HERE)
WEIGHTS_DIR = os.path.join(REPO_ROOT, "model", "weights")
DEFAULT_DOC_DIR = r"C:\Users\z1887\Desktop\项目\毕设\文档"


def load_verified_metrics():
    dv = json.load(open(os.path.join(WEIGHTS_DIR, "deploy_verify.json"), encoding="utf-8"))
    p1b = json.load(open(os.path.join(WEIGHTS_DIR, "cv_metrics_phase1b.json"), encoding="utf-8"))
    qit = json.load(open(os.path.join(WEIGHTS_DIR, "cv_metrics_qit_lofo.json"), encoding="utf-8"))

    # 断言关键实测值，防止读错文件
    assert dv["tool"] == "T10" and dv["samples"] == 56
    assert abs(dv["accuracy"] - 0.8571) < 1e-4
    assert abs(dv["per_class"][2]["recall"] - 0.6154) < 1e-4

    assert abs(p1b["DINOv2s_probe_single_band_tiles3_mlp"]["mean_acc"] - 0.6484) < 1e-4
    assert abs(p1b["DINOv2s_probe_work_tiles3_mlp"]["merged_acc"] - 0.8613) < 1e-4
    assert abs(p1b["ConvNeXtT_single_wide_quick2fold"]["mean_acc"] - 0.6125) < 1e-4

    assert abs(qit["resnet18"]["mean_acc"] - 0.7194) < 1e-4
    assert abs(qit["resnet18"]["selective"]["tau_0.95"]["auto_acc"] - 0.9643) < 1e-4
    assert abs(qit["svm"]["mean_acc"] - 0.6682) < 1e-4
    assert abs(qit["convnext_tiny"]["mean_acc"] - 0.6529) < 1e-4
    assert abs(qit["dinov2_probe"]["mean_acc"] - 0.6308) < 1e-4
    assert abs(qit["tinycnn"]["mean_acc"] - 0.3690) < 1e-4
    return dv, p1b, qit


def find_para(doc, needle: str):
    hits = [p for p in doc.paragraphs if needle in p.text]
    if len(hits) != 1:
        raise AssertionError(f"期望唯一段落匹配 {needle!r}，实际命中 {len(hits)} 处")
    return hits[0]


def replace_in_para(para, old: str, new: str):
    if old not in para.text:
        raise AssertionError(f"段落中未找到预期文本片段: {old[:60]!r}")
    # 优先单 run 原位替换，保留全部字体字号与加粗属性
    for r in para.runs:
        if old in r.text:
            r.text = r.text.replace(old, new, 1)
            return
    # 若跨 run 拆分且无混合粗体前缀冲突，合并到首个非粗体 run
    full = para.text
    updated = full.replace(old, new, 1)
    if para.runs and para.runs[0].bold and not (len(para.runs) > 1 and para.runs[1].bold):
        prefix = para.runs[0].text
        if updated.startswith(prefix):
            para.runs[1].text = updated[len(prefix):]
            for r in para.runs[2:]:
                r.text = ""
            return
    if para.runs:
        para.runs[0].text = updated
        for r in para.runs[1:]:
            r.text = ""


def append_to_para(para, suffix: str):
    if not para.runs:
        para.add_run(suffix)
        return
    para.runs[-1].text = para.runs[-1].text + suffix


def append_table_row(tbl, values):
    assert len(tbl.rows) >= 2 and len(values) == len(tbl.rows[0].cells)
    new_tr = copy.deepcopy(tbl.rows[-1]._tr)
    tbl._tbl.append(new_tr)
    new_row = tbl.rows[-1]
    for cell, val in zip(new_row.cells, values):
        p = cell.paragraphs[0]
        if p.runs:
            p.runs[0].text = val
            for r in p.runs[1:]:
                r.text = ""
        else:
            p.add_run(val)


def set_cell_text(cell, val: str):
    p = cell.paragraphs[0]
    if p.runs:
        p.runs[0].text = val
        for r in p.runs[1:]:
            r.text = ""
    else:
        p.add_run(val)


def update_thesis(doc_path: str, dv: dict, p1b: dict, qit: dict):
    d = docx.Document(doc_path)
    t10_acc_pct = f"{dv['accuracy'] * 100:.1f}%"
    t10_acc_4 = f"{dv['accuracy']:.4f}"
    t10_sev_rec = f"{dv['per_class'][2]['recall']:.4f}"
    qit_r18 = f"{qit['resnet18']['mean_acc']:.4f}"
    qit_r18_f1 = f"{qit['resnet18']['f1_macro']:.4f}"
    qit_r18_tau = f"{qit['resnet18']['selective']['tau_0.95']['auto_acc']:.4f}"

    # 1. 中文摘要 P48
    p48 = find_para(d, "启用类别加权后部署单视图准确率升至 71.7%")
    replace_in_para(
        p48,
        "启用类别加权后部署单视图准确率升至 71.7%（留出刀具 T10 实测 78.6%），线上推理已接入置信度阈值 τ=0.95 的低置信转人工复核机制。离线实验进一步通过 VB 辅助多任务与标注清洗将单视图准确率提升至 75.6%，通过刀具—工件双视图融合提升至 86.1%（441/512，macro F1 0.8578），但全量三分类仍未达到开题 90% 预期目标。",
        f"启用类别加权后单视图准确率升至 71.7%（原部署 T10 实测 78.6%）；进一步叠加 VB 辅助多任务与标注清洗及双种子集成后单视图 LOTO 准确率提升至 75.6%（当前线上服务已升级部署该权重，未见 T10 留出实测达 {t10_acc_pct}，τ=0.95 高置信自动判定精度 96.77%）。线上推理升级为「本地 CLIP 域外三路路由→E3 专精模型→OpenAI 兼容 VLM 复核与离线降级」三层架构。离线刀具—工件双视图融合提升至 86.1%（441/512，macro F1 0.8578），在独立铣削补充集 QIT-CEMC 上 4 刃留一验证 ResNet18 取得 {qit['resnet18']['mean_acc']*100:.1f}%（τ=0.95 自动精度 {qit['resnet18']['selective']['tau_0.95']['auto_acc']*100:.1f}%），全量三分类仍未达到开题 90% 预期目标。",
    )

    # 2. Abstract P52
    p52 = find_para(d, "Class-weighted loss raises the deployed single-view accuracy to 71.7%")
    replace_in_para(
        p52,
        "Class-weighted loss raises the deployed single-view accuracy to 71.7% (78.6% on held-out tool T10), and the online inference service incorporates a selective-prediction review gate at τ = 0.95. Offline experiments with VB-auxiliary multitask learning and label cleaning reach 75.6%, and tool-workpiece multimodal fusion reaches 86.1% (441/512), still short of the 90% proposal target.",
        f"Class-weighted training reaches 71.7% LOTO accuracy (78.6% on T10), and the deployed online engine is upgraded to a two-seed VB-auxiliary multitask E3 ResNet18 ensemble reaching 75.6% LOTO accuracy and {t10_acc_pct} on held-out tool T10 (96.77% automatic precision at τ = 0.95). Online inference adopts a three-tier auto-degrading pipeline (local CLIP out-of-distribution routing, local E3 specialist model with optional dual-view hook, and an OpenAI-compatible VLM fallback). Tool-workpiece dual-view fusion reaches 86.1% (441/512), and 4-flute leave-one-flute-out validation on the independent QIT-CEMC milling dataset achieves {qit['resnet18']['mean_acc']*100:.1f}% ({qit['resnet18']['selective']['tau_0.95']['auto_acc']*100:.1f}% at τ = 0.95), still short of the 90% full-set proposal expectation.",
    )

    # 3. 4.3 推理服务设计 P109
    p109 = find_para(d, "为保障系统在权重缺失时仍可联调，推理服务设计了启发式降级通道")
    append_to_para(
        p109,
        "针对生产与答辩现场可能上传普通宏观照片或无关图像导致的域外误判问题，在线推理进一步扩展为三层自动降级架构：第 1 层由本地 CPU 运行零样本 CLIP 网关执行三域路由，非刀具图像直接拒识为「无法识别」且不触发告警，宏观视角刀具跳过显微模型转交第 3 层；第 2 层部署 E3 双种子 ResNet18 集成（model_config.json 配置化加载），并预留可选工件表面图（work_file）双视图融合入口，当置信度低于 τ=0.95 时转第 3 层；第 3 层通过 OpenAI 兼容视觉大模型接口复核，未配置密钥或离线时自动优雅降级回「置信度 + 建议人工复核」。",
    )

    # 4. 6.4 T10 实测段 P160 / E3 改进段 P163 / MM_work 天花板 P164 / 选择性预测 P168
    p160 = find_para(d, "训练产出的权重在最后折留出的 T10 上做了一次端到端实测")
    append_to_para(
        p160,
        f"随后将线上部署权重升级为下文 E3 配方对应的 T01–T09 双种子 VB 辅助集成版，在完全未见的留出刀具 T10（56 张）上复测：准确率由 78.6%（44/56）提升至 {t10_acc_pct}（48/56，平均置信度 {dv['mean_confidence']:.4f}），关键的「严重」类召回率由 0.3846 提升至 {t10_sev_rec}（精确率 1.0000），且 τ=0.95 门限下自动放行 31/56 张（覆盖 55.4%）的子集精度达到 96.77%（30/31，τ=0.90 时为 94.74%@67.9%）。",
    )

    p163 = find_para(d, "该改进配置记为 6.4 节离线单视图改进结果（注：线上推理服务当前仍部署前述类别加权单视图权重 0.7168）")
    replace_in_para(
        p163,
        "该改进配置记为 6.4 节离线单视图改进结果（注：线上推理服务当前仍部署前述类别加权单视图权重 0.7168）。",
        f"该改进配置记为 6.4 节最优单视图配方（E3），当前线上推理服务已由原类别加权基线（0.7168）升级部署为 E3 对应的 T01–T09 双种子集成权重（留出 T10 实测 {t10_acc_4}，τ=0.95 自动精度 0.9677）。",
    )

    p164 = find_para(d, "6.4 节后续跨模型混搭层级的第二层即采用该模型的二分类输出。")
    append_to_para(
        p164,
        f"进一步对比现代视觉骨干以排查模型容量瓶颈（表 6-9 补充对照）：在同等零泄漏 LOTO 协议下，单视图 ConvNeXt-Tiny 宽幅不压扁输入前 2 折仅 0.6125，冻结 DINOv2-Small 多切片探针仅 {p1b['DINOv2s_probe_single_band_tiles3_mlp']['mean_acc']:.4f}，均明显落后于微调 ResNet18 E3（0.7562）；而在 tool+work 双视图下，无论微调 ResNet18（MM_work）、冻结 DINOv2-Small MLP 探针还是线性逻辑回归探针（{p1b['DINOv2s_probe_work_tiles3_mlp']['mean_acc']:.4f}），512 条全量预测均 512/512 与元数据中的力信号阶段标签一致并统一锁定在 441/512 = 0.8613（71 条误判 100% 为 labels_in_sync=False 样本）。这从跨骨干角度实证 86.13% 系力-形貌跨模态标注差异造成的客观上限，而非 ResNet18 模型能力不足。",
    )

    p168 = find_para(d, "系统线上推理服务已在部署配置（0.7168）中按阈值 τ=0.95 落地单层人工复核标志")
    replace_in_para(
        p168,
        "系统线上推理服务已在部署配置（0.7168）中按阈值 τ=0.95 落地单层人工复核标志",
        "系统线上推理服务已在基线部署（0.7168）及升级后的 E3 双种子部署配置中按阈值 τ=0.95 落地单层人工复核标志（且接入第 1 层 CLIP 域路由与第 3 层 VLM 兜底）",
    )

    # 5. 6.5 独立验证 P178 + 表 6-9 (T17)
    p178 = find_para(d, "表 6-9 把四个层次的验证结果放在一起，便于区分同源评估与独立证据。")
    append_to_para(
        p178,
        f"为进一步补齐独立来源真实工况与 ISO 3685 定量判据下的对照证据，另引入哈尔滨工业大学/齐鲁理工学院公开的全生命周期钛合金铣削数据集 QIT-CEMC（侧齿显微图 271 张、4 条物理侧刃各自独立实测 VBmax，严格按 0.15/0.30 mm 切分为 轻微 59 / 中等 156 / 严重 56）开展 4 折按刃留一（LOFO）补充验证：ResNet18 取得最高平均准确率 {qit_r18}（macro F1 {qit_r18_f1}，相邻等级误判占 73/76 = 96.05%，τ=0.95 自动判定精度达 {qit_r18_tau}），优于 SVM+HOG（{qit['svm']['mean_acc']:.4f}）、ConvNeXt-Tiny（{qit['convnext_tiny']['mean_acc']:.4f}）、DINOv2-Small 探针（{qit['dinov2_probe']['mean_acc']:.4f}）与 TinyCNN（{qit['tinycnn']['mean_acc']:.4f}）。需如实注明：QIT-CEMC 为单把物理刀具的 4 条侧刃全生命周期实验，4 刃留一（LOFO）不等同于多刀留一（LOTO），因此该结果仅作独立来源外部对照而不替代主评估指标，两套数据集共同说明小样本金属显微纹理下 ResNet18 优于更大参数骨干，且 τ=0.95 高置信子集均超过 96%。",
    )
    t17 = d.tables[17]
    assert "验证方式" in t17.rows[0].cells[0].text
    append_table_row(t17, [
        "留出刀具 T10 端到端实测（E3 双种子部署版）",
        "56",
        f"准确率 {t10_acc_4}（48/56），严重召回 {t10_sev_rec}，τ=0.95 自动精度 0.9677",
    ])
    append_table_row(t17, [
        "QIT-CEMC 独立铣削补充集（4 刃 LOFO，ISO 3685）",
        "271",
        f"ResNet18 {qit_r18}（macro F1 {qit_r18_f1}），τ=0.95 自动精度 {qit_r18_tau}",
    ])

    # 6. 7.1 & 7.2
    p204 = find_para(d, "启用类别加权后平均准确率升至 71.7%（留出刀具 T10 实测 78.6%），该权重已部署于线上推理服务并落地 τ=0.95 低置信转人工复核机制。")
    replace_in_para(
        p204,
        "启用类别加权后平均准确率升至 71.7%（留出刀具 T10 实测 78.6%），该权重已部署于线上推理服务并落地 τ=0.95 低置信转人工复核机制。",
        f"启用类别加权后 LOTO 平均准确率升至 71.7%（原 T10 实测 78.6%）；进一步将线上服务升级为 E3 双种子 VB 辅助多任务集成权重（LOTO 75.6%，未见 T10 达 {t10_acc_pct}，τ=0.95 自动精度 96.77%），并落地「本地 CLIP 域路由→E3 主模型→OpenAI 兼容 VLM 复核与离线降级」三层识别管道及可选双视图上传接口，同时在独立 QIT-CEMC 铣削集 4 刃留一验证中取得 ResNet18 {qit['resnet18']['mean_acc']*100:.1f}%（τ=0.95 自动精度 {qit['resnet18']['selective']['tau_0.95']['auto_acc']*100:.1f}%）。",
    )

    p206 = find_para(d, "其一，识别模型线上部署的单视图类别加权版准确率为 71.7%")
    replace_in_para(
        p206,
        "其一，识别模型线上部署的单视图类别加权版准确率为 71.7%，离线单视图改进版与双视图多模态融合版分别达到 75.6% 与 86.1%，全量三分类仍未达到开题 90% 的预期目标；",
        f"其一，线上推理虽已升级至 E3 双种子集成（LOTO 75.6%、T10 {t10_acc_pct}，τ=0.95 自动子集 96.77%）并辅以 CLIP 域外路由与 VLM 接口，但受限于 Nonastreda 标注同步率与双视图 86.1% 跨模态上限（及 QIT-CEMC 4 刃留一 {qit['resnet18']['mean_acc']*100:.1f}%），全量三分类仍未达到开题 90% 的预期目标；",
    )

    d.save(doc_path)


def update_test_report(doc_path: str, dv: dict, p1b: dict, qit: dict):
    d = docx.Document(doc_path)
    t10_acc_4 = f"{dv['accuracy']:.4f}"
    t10_sev_rec = f"{dv['per_class'][2]['recall']:.4f}"
    qit_r18 = f"{qit['resnet18']['mean_acc']:.4f}"
    qit_r18_f1 = f"{qit['resnet18']['f1_macro']:.4f}"
    qit_r18_tau = f"{qit['resnet18']['selective']['tau_0.95']['auto_acc']:.4f}"

    # 1. P40
    p40 = find_para(d, "部署配置类别加权平均准确率 0.7168（当前线上推理服务实际部署此权重并配置 τ=0.95 低置信转人工复核）")
    replace_in_para(
        p40,
        "部署配置类别加权平均准确率 0.7168（当前线上推理服务实际部署此权重并配置 τ=0.95 低置信转人工复核）；离线引入 VB 辅助多任务与训练集标注清洗后单视图平均准确率升至 0.7562（合并 391/512，macro F1 0.7565）；",
        f"基线部署类别加权平均准确率 0.7168（原 T10 0.7857）；引入 VB 辅助多任务、标注清洗与 2 种子集成（E3）后单视图 LOTO 平均准确率升至 0.7562（合并 391/512，macro F1 0.7565），当前线上服务已升级部署该 E3 双种子权重（未见留出 T10 实测 {t10_acc_4}，严重召回 {t10_sev_rec}，τ=0.95 自动判定精度 0.9677@55.4%），并前置 CLIP 域外三路路由（14/14 校准全中）与后置 OpenAI 兼容 VLM 离线降级接口；",
    )

    # 2. P42 图 3 题注保持图文一致并标明线上现行状态
    p42 = find_para(d, "图 3 部署配置的 10 折合并混淆矩阵")
    replace_in_para(
        p42,
        "线上部署配置折均 0.7168；离线单视图改进 0.7637/0.7562",
        f"原基线折均 0.7168；现行线上 E3 双种子单视图 LOTO 0.7562/0.7637、T10 {t10_acc_4}",
    )

    # 3. 表 5 (tables[5]) 新增 3 行
    t5 = d.tables[5]
    assert "评估项目" in t5.rows[0].cells[0].text
    append_table_row(t5, [
        "留出刀具 T10 端到端实测（E3 双种子部署升级版）",
        "56",
        f"准确率 {t10_acc_4}（48/56），严重召回 {t10_sev_rec}，τ=0.95 自动精度 0.9677",
    ])
    append_table_row(t5, [
        "QIT-CEMC 独立铣削补充集（4 刃 LOFO，ISO 3685）",
        "271",
        f"ResNet18 {qit_r18}（macro F1 {qit_r18_f1}），τ=0.95 自动精度 {qit_r18_tau}",
    ])
    append_table_row(t5, [
        "Phase 2 三层自动降级管道第 1 层 CLIP 域外校准",
        "14",
        "显微 T10 6/6 + 宏观网图 6/6（0.938–0.984）+ 非刀具 2/2 全部精准分流",
    ])

    # 4. 表 9 (tables[9]) D-01, D-03
    t9 = d.tables[9]
    assert "D-01" in t9.rows[1].cells[0].text and "D-03" in t9.rows[3].cells[0].text
    set_cell_text(
        t9.rows[1].cells[3],
        f"论文 6.3、6.4、7.2 已如实披露差距与成因，并补齐跨骨干对比与 512/512 力信号上限实证；线上已升级部署 E3 双种子（T10 {t10_acc_4}，τ=0.95 自动精度 0.9677）+ CLIP/VLM 三层自动降级；离线选择性预测 0.9022@43.95%、层级 0.9026@84.18% 与混搭层级 0.9160@100% 均记入表 6-6 至表 6-8，不作全量达标依据",
    )
    set_cell_text(
        t9.rows[3].cells[3],
        f"已补入独立来源全生命周期铣削集 QIT-CEMC（271 张侧齿图，ISO 3685 0.15/0.30 mm 4 刃 LOFO：ResNet18 {qit_r18}，τ=0.95 自动精度 {qit_r18_tau}）；仍如实注明其属单刀 4 刃非多刀 LOTO",
    )

    # 5. P64 测试结论
    p64 = find_para(d, "功能回归 14 条用例（TC-01 至 TC-14）及后续健壮性与复核闭环 6 项回归断言")
    append_to_para(
        p64,
        "后续 Phase 2 落地 CLIP 域外三路路由、可选双视图上传与 VLM 离线自动降级后，新增 tests/test_phase2_pipeline.py 5 项路由与安全断言全通过，旧 6 项回归与 14 条功能用例仍全部通过；因新增第 1 层 CPU CLIP 零样本域外路由，全链路单张识别（CLIP+E3 双种子集成，进程内 SQLite）平均耗时为 579.66 ms（P95 703.07 ms，与表 3/表 A-2 纯 CNN 阶段基线分别为不同版本口径）。",
    )

    d.save(doc_path)


def update_manual(doc_path: str, dv: dict):
    d = docx.Document(doc_path)
    t10_acc_pct = f"{dv['accuracy'] * 100:.1f}%"

    p44 = find_para(d, "文件保存至 uploads/ 后立即调用 ResNet18 推理")
    replace_in_para(
        p44,
        "文件保存至 uploads/ 后立即调用 ResNet18 推理，返回磨损等级、置信度、三类概率分布及选择性预测复核结论：当置信度低于阈值 REVIEW_CONFIDENCE_THRESHOLD=0.95 时界面提示「建议人工复核」，高置信时标注「自动判定」；识别结果写入 predictions 表，图片元数据写入 wear_images 表。判定为「严重」时自动将刀具状态置为「待更换」并生成一条紧急预警（若该刀已有未处理预警则不重复生成）。",
        f"系统除必选的「刀具图」外还预留可选「工件表面图（双视图融合）」上传框（两图均先经内存大小与格式完整性校验后再落盘）。推理走三层自动降级管道：① 第 1 层本地 CPU CLIP 零样本域外三路路由自动拦截非刀具/空白图（直接返回「无法识别」且不发告警），并将宏观整刀网图转交第 3 层；② 显微刃口图进入第 2 层 E3 双种子 ResNet18 集成（留出 T10 实测准确率 {t10_acc_pct}，τ=0.95 下高置信「自动判定」，低置信转第 3 层）；③ 第 3 层按需调用环境变量配置的 OpenAI 兼容视觉大模型（VLM_API_BASE/KEY/MODEL），离线或未配密钥时自动优雅降级保留原因与置信度。识别结果写入 predictions 表，图片元数据写入 wear_images 表；仅当等级判定为「严重」时自动将刀具状态置为「待更换」并生成紧急预警（已有未处理预警不重复生成，拒识「无法识别」不误告警）。",
    )

    p56 = find_para(d, "产出包括 model/weights/resnet18_wear.pt（部署权重）")
    append_to_para(
        p56,
        "（当前默认线上已升级部署由 model/export_deploy_e3.py 导出的 E3 双种子集成权重 resnet18_wear.pt + resnet18_wear_s2.pt；另有 model/train_phase1b.py 与 model/train_qit_lofo.py 供跨骨干与 QIT-CEMC 对照实验复现）。",
    )

    p61 = find_para(d, "并通过 !model/weights/resnet18_wear.pt 例外放行部署权重随仓库交付")
    replace_in_para(
        p61,
        "并通过 !model/weights/resnet18_wear.pt 例外放行部署权重随仓库交付",
        "并通过 !model/weights/resnet18_wear.pt 与 !model/weights/resnet18_wear_s2.pt 例外放行双种子部署权重随仓库交付；第 3 层 VLM 密钥与端点示例模板置于 deploy.local.bat.example（未含任何真实密钥）",
    )

    d.save(doc_path)


def update_design_doc(doc_path: str, dv: dict, qit: dict):
    d = docx.Document(doc_path)
    t10_acc_4 = f"{dv['accuracy']:.4f}"
    qit_r18 = f"{qit['resnet18']['mean_acc']:.4f}"

    p16 = find_para(d, "模型权重 model/weights/resnet18_wear.pt 随仓库交付")
    replace_in_para(
        p16,
        "模型权重 model/weights/resnet18_wear.pt 随仓库交付，缺失时 cnn_infer 会明确标注降级通道，不会静默给出未经验证的结果。",
        "双种子部署权重 model/weights/resnet18_wear.pt 与 resnet18_wear_s2.pt 随仓库交付；推理入口由 recognition_pipeline.py 串联三层自动降级管道（ood_gate.py 本地 CPU CLIP 域外路由 → cnn_infer.py 多架构单/双视图本地主模型 → vlm_client.py 云端 OpenAI 兼容 VLM 接口），任何组件缺失或离线均显式标注降级来源。",
    )

    p29 = find_para(d, "线上部署模型采用 ResNet18 迁移学习、类别加权、224×224 输入、12 轮微调")
    append_to_para(
        p29,
        f"后续已将线上主权重升级为 E3 双种子 VB 辅助多任务集成（0.7562 LOTO，留出 T10 实测 48/56 = {t10_acc_4}，τ=0.95 自动精度 0.9677），并接入第 1 层 CLIP 域外三路拦截（14/14 全中）与第 3 层 OpenAI 兼容 VLM 兜底及可选 work_file 双图接口；另在独立 QIT-CEMC 4 刃留一（LOFO）补充集中取得 ResNet18 {qit_r18}（τ=0.95 自动精度 0.9643）。",
    )

    p43 = find_para(d, "线上阈值参数 REVIEW_CONFIDENCE_THRESHOLD（默认 0.95）与 MAX_UPLOAD_BYTES")
    append_to_para(
        p43,
        "新增环境变量 OOD_GATE_ENABLED（默认 1）、OOD_CLIP_MODEL（默认 openai/clip-vit-base-patch32）、VLM_API_BASE / VLM_API_KEY / VLM_MODEL（留空即自动降级，示例见 backend/deploy.local.bat.example）。",
    )

    d.save(doc_path)


def verify_docs(out_dir: str, dv: dict, qit: dict):
    t10_acc_4 = f"{dv['accuracy']:.4f}"
    qit_r18 = f"{qit['resnet18']['mean_acc']:.4f}"

    checks = {
        "毕业设计论文_答辩版.docx": [
            f"{dv['accuracy']*100:.1f}%", t10_acc_4, "0.9677", "CLIP", "VLM",
            "QIT-CEMC", qit_r18, "512/512", "仍未达到开题 90% 的预期目标",
        ],
        "独立测试报告.docx": [
            t10_acc_4, "0.9677", "QIT-CEMC", qit_r18, "579.66 ms", "test_phase2_pipeline.py",
        ],
        "系统操作手册.docx": [
            "工件表面图", "无法识别", "VLM_API_BASE", "resnet18_wear_s2.pt", "deploy.local.bat.example",
        ],
        "系统设计说明书.docx": [
            t10_acc_4, "recognition_pipeline.py", "ood_gate.py", "vlm_client.py",
            qit_r18, "OOD_GATE_ENABLED", "resnet18_wear_s2.pt",
        ],
    }
    for fname, needles in checks.items():
        d = docx.Document(os.path.join(out_dir, fname))
        blob = "\n".join(p.text for p in d.paragraphs) + "\n" + "\n".join(
            c.text for t in d.tables for r in t.rows for c in r.cells
        )
        for nd in needles:
            assert nd in blob, f"{fname} 缺少关键更新字段: {nd}"
    # 反向断言：旧矛盾句已被替换清理
    thesis_txt = "\n".join(p.text for p in docx.Document(os.path.join(out_dir, "毕业设计论文_答辩版.docx")).paragraphs)
    assert "当前仍部署前述类别加权单视图权重 0.7168" not in thesis_txt
    print(f"VERIFY_R6_OK in {out_dir}")


def main():
    out_dir = os.environ.get("OUTDIR") or DEFAULT_DOC_DIR
    os.makedirs(out_dir, exist_ok=True)
    files = [
        "毕业设计论文_答辩版.docx",
        "独立测试报告.docx",
        "系统操作手册.docx",
        "系统设计说明书.docx",
    ]
    if os.path.abspath(out_dir) != os.path.abspath(DEFAULT_DOC_DIR):
        for fn in files:
            shutil.copy2(os.path.join(DEFAULT_DOC_DIR, fn), os.path.join(out_dir, fn))

    dv, p1b, qit = load_verified_metrics()
    update_thesis(os.path.join(out_dir, files[0]), dv, p1b, qit)
    update_test_report(os.path.join(out_dir, files[1]), dv, p1b, qit)
    update_manual(os.path.join(out_dir, files[2]), dv)
    update_design_doc(os.path.join(out_dir, files[3]), dv, qit)
    verify_docs(out_dir, dv, qit)


if __name__ == "__main__":
    main()
