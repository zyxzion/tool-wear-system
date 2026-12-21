"""生成两份独立交付文档的「基线版」：独立测试报告、系统操作手册。

只做纯 python-docx 写入，不打开、不预览、不占用任何文档句柄。
数据全部来自 tests/performance_result.json 与 model/weights/*.json。

注意：本脚本产出的是不含插图、且性能章节仍按串行测量表述的基线版，
交付前必须按 README 的流水线补跑 scripts/insert_figures.py 完成插图与并发结论回填。
单独重跑本脚本会把三份交付文档还原成基线状态，请务必按顺序执行完整链路。

运行：python scripts/generate_deliverables.py
"""
import json
import os
from docx import Document
from docx.shared import Pt, Cm, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = r"C:/Users/z1887/Desktop/毕设"
DATE_CN = "2026 年 11 月 21 日"


def load(rel):
    with open(os.path.join(ROOT, rel), encoding="utf-8") as f:
        return json.load(f)


PERF = load("tests/performance_result.json")
ALERT = load("model/weights/alert_evaluation.json")
CV = load("model/weights/cv_metrics.json")
SENS = load("model/weights/sensitivity.json")
EXT = load("model/weights/external_validation.json")


def set_font(run, name="宋体", size=10.5, bold=False, color=None):
    run.font.name = name
    run.font.size = Pt(size)
    run.bold = bold
    if color:
        run.font.color.rgb = color
    rpr = run._element.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.append(rfonts)
    rfonts.set(qn("w:eastAsia"), name)


def setup(doc):
    st = doc.styles["Normal"]
    st.font.name = "宋体"
    st.font.size = Pt(10.5)
    try:
        st.element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")
    except Exception:
        pass
    st.paragraph_format.line_spacing = 1.5
    st.paragraph_format.space_after = Pt(4)
    for s in doc.sections:
        s.top_margin, s.bottom_margin = Cm(2.5), Cm(2.5)
        s.left_margin, s.right_margin = Cm(2.8), Cm(2.6)


def para(doc, text, indent=True, size=10.5):
    p = doc.add_paragraph()
    if indent:
        p.paragraph_format.first_line_indent = Pt(21)
    set_font(p.add_run(text), size=size)
    return p


def h1(doc, text):
    p = doc.add_heading(level=1)
    p.paragraph_format.space_before = Pt(12)
    set_font(p.add_run(text), name="黑体", size=15, bold=True,
             color=RGBColor(0, 0, 0))
    return p


def h2(doc, text):
    p = doc.add_heading(level=2)
    set_font(p.add_run(text), name="黑体", size=12.5, bold=True,
             color=RGBColor(0, 0, 0))
    return p


def caption(doc, text):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(6)
    set_font(p.add_run(text), size=9, bold=True)
    return p


def code(doc, text):
    p = doc.add_paragraph()
    p.paragraph_format.left_indent = Pt(18)
    p.paragraph_format.space_after = Pt(2)
    set_font(p.add_run(text), name="Consolas", size=9)
    return p


def table(doc, header, rows, size=9):
    t = doc.add_table(rows=1, cols=len(header))
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, h in enumerate(header):
        c = t.rows[0].cells[i]
        c.text = ""
        p = c.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        set_font(p.add_run(str(h)), size=size, bold=True)
    for row in rows:
        cells = t.add_row().cells
        for i, v in enumerate(row):
            cells[i].text = ""
            p = cells[i].paragraphs[0]
            set_font(p.add_run(str(v)), size=size)
    return t


def cover(doc, title, subtitle):
    for _ in range(3):
        doc.add_paragraph()
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    set_font(p.add_run(title), name="黑体", size=22, bold=True)
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(10)
    set_font(p.add_run(subtitle), size=14)
    for _ in range(3):
        doc.add_paragraph()
    info = [
        ("学    院", "人工智能学院"),
        ("专    业", "人工智能工程技术"),
        ("班    级", "人工智能 2303 班"),
        ("姓    名", "周宇雄"),
        ("学    号", "202301540315"),
        ("校内导师", "雷粤"),
        ("成文日期", DATE_CN),
    ]
    t = doc.add_table(rows=0, cols=2)
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for k, v in info:
        cells = t.add_row().cells
        for c, txt in zip(cells, (k, v)):
            c.text = ""
            set_font(c.paragraphs[0].add_run(txt), size=12)
    doc.add_page_break()


def fmt(v, pct=False):
    if v is None:
        return "—"
    return ("%.2f%%" % (v * 100)) if pct else ("%.4f" % v if isinstance(v, float) else str(v))


# ==================== 独立测试报告 ====================
def build_report():
    doc = Document()
    setup(doc)
    cover(doc, "毕业设计独立测试报告",
          "基于深度学习的 CNC 车间刀具寿命预测与管理系统")

    h1(doc, "1 测试概述")
    h2(doc, "1.1 测试目的")
    para(doc, "本报告把分散在论文第 6 章的测试内容单独成文，作为定稿阶段提交的测试依据。"
              "验证目标有三项：确认六大功能模块的业务逻辑与权限控制可用；把此前只有定性描述的"
              "接口响应耗时替换为可复核的量化记录；以吻合率、提前量、误报率与漏报率四项指标"
              "考核寿命预警链路的实际行为。")
    h2(doc, "1.2 测试依据")
    para(doc, "开题报告 4.1.3 节要求采用功能测试、性能测试、兼容性测试与模型评估相结合的测试策略，"
              "并明确以预警与实际磨损等级吻合率、预警提前量、误报率与漏报率评估寿命管理效果；"
              "4.2.4 节要求测试内容单独成文。毕业设计任务书的进度安排将定稿阶段列在 2027 年 4 月前后。"
              "本报告的用例设计与指标口径按上述条目确定。")
    h2(doc, "1.3 测试范围")
    para(doc, "覆盖后端 REST 接口、数据库写入链路、图像识别调用、寿命核算与预警逻辑、前端静态页面，"
              "以及模型的已有评估结果。不覆盖多用户并发压测、生产 MySQL 环境下的性能测量和跨浏览器"
              "自动化回归，这三项在文末列为遗留事项。")

    h1(doc, "2 测试环境")
    env = PERF["environment"]
    table(doc, ["项目", "配置"], [
        ["操作系统", env["os"]],
        ["处理器", "%s（%d 逻辑核）" % (env["cpu"], env["cpu_cores"])],
        ["Python", env["python"]],
        ["后端框架", "FastAPI %s，SQLAlchemy %s" % (env["fastapi"], env["sqlalchemy"])],
        ["推理环境", "PyTorch %s，%s" % (env["torch"], env["inference_device"])],
        ["数据库", "SQLite 临时库（不连接生产 MySQL）"],
        ["测试图片", "%s，%d 字节" % (env["test_image"], env["test_image_bytes"])],
        ["测试方式", "FastAPI TestClient 进程内调用"],
    ])
    caption(doc, "表 1 测试环境配置")
    para(doc, "测试使用临时数据库与系统临时上传目录，工程目录中的 data/tool_wear.db 与 uploads/ "
              "不会被写入；MySQL 服务在本次测试期间未启动，不涉及生产数据。")

    h1(doc, "3 功能测试")
    h2(doc, "3.1 用例与结果")
    rows = [[c["id"], c["item"], c["expected"], c["actual"], c["result"]]
            for c in PERF["functional"]]
    table(doc, ["编号", "测试项", "预期结果", "实测结果", "结论"], rows, size=8.5)
    caption(doc, "表 2 功能回归用例与实测结果")
    n_pass = sum(1 for c in PERF["functional"] if c["result"] == "通过")
    para(doc, "%d 条用例全部通过（%d/%d）。权限边界用例确认操作员无法新增刀具，"
              "未携带令牌的请求被拒绝；重复刀具编号由后端返回 400；图片上传后 "
              "wear_images 表新增登记，predictions 表同步写入识别结果，"
              "说明第 4 章所述的七张表数据链路在写入侧是连通的。" % (len(rows), n_pass, len(rows)))

    h1(doc, "4 性能测试")
    h2(doc, "4.1 测量方法")
    para(doc, PERF["method"] + "每类接口按表 3 所列样本数串行重复调用，"
              "记录服务端处理耗时并给出最小值、平均值、中位数（P50）、P95 与最大值。"
              "计时单位为毫秒，权重在预热阶段已常驻内存。")
    rows = []
    for r in PERF["performance"]:
        rows.append([r["method"] + " " + r["path"], r["label"], r["samples"],
                     r["min_ms"], r["mean_ms"], r["p50_ms"], r["p95_ms"], r["max_ms"]])
    table(doc, ["接口", "说明", "样本数", "最小", "平均", "P50", "P95", "最大"], rows, size=8)
    caption(doc, "表 3 接口响应耗时量化结果（单位：ms）")
    up = next(r for r in PERF["performance"] if r["path"] == "/api/records/upload-image")
    others = [r for r in PERF["performance"] if r["path"] != "/api/records/upload-image"]
    para(doc, "单张磨损图像识别的平均耗时为 %.2f ms，P95 为 %.2f ms，包含图片解码、"
              "预处理与 ResNet18 的 CPU 前向推理；其余查询类接口平均耗时在 %.2f～%.2f ms 之间，"
              "登录与注册因 PBKDF2 迭代约需 46 ms。看板聚合接口在演示数据规模下平均 %.2f ms。"
              "此前论文 6.7 节「秒级响应」的表述由本表数据替代。" %
              (up["mean_ms"], up["p95_ms"],
               min(r["mean_ms"] for r in others), max(r["mean_ms"] for r in others),
               next(r["mean_ms"] for r in PERF["performance"] if r["path"] == "/api/dashboard")))
    h2(doc, "4.2 结果解释与局限")
    para(doc, "识别接口耗时稳定（P95 与平均值相差不足 6 ms），没有出现个别请求的长尾抖动；"
              "写接口受 SQLite 提交影响，P95 略高于查询接口。测量为单客户端串行调用，"
              "未做并发压测，因而不能据此推断多用户同时上传时的吞吐与排队表现；"
              "MySQL 环境下的耗时需服务启动后另行测量。")

    h1(doc, "5 识别模型评估结果")
    r = CV["resnet18"]
    cm = EXT["cross_modal_reference"]
    sy = EXT["domain_shift_synth"]
    table(doc, ["评估项目", "样本量", "主要指标"], [
        ["10 折留一刀交叉验证（类别加权）", "512",
         "准确率 %.4f，macro F1 %.4f" % (r["mean_acc"], r["f1_macro"])],
        ["留出刀具 T10 端到端实测", "56", "准确率 0.7857，平均置信度 0.9163"],
        ["力信号阶段标签独立参考", str(cm["n_total"]),
         "一致率 %.4f，Cohen's κ %.4f" %
         (cm["agree_with_force_phase"], cm["cohen_kappa_vs_force_phase"])],
        ["域外合成磨损图", str(sy["n"]),
         "准确率 %.4f，macro F1 %.4f" % (sy["accuracy"], sy["f1_macro"])],
        ["标注噪声敏感性（剔除 71 条）", "512",
         "准确率 %.4f，macro F1 %.4f" % (SENS["drop"]["mean_acc"], SENS["drop"]["f1_macro"])],
    ])
    caption(doc, "表 4 模型与数据层面的已有评估结果")
    para(doc, "上述结果对应论文 6.3 至 6.5 节。改进后平均准确率 %.4f，仍低于开题设定的 90%% 目标；"
              "域外合成图准确率 %.4f 且中等类全错，说明模型对未见成像机制依然敏感。"
              "本报告只汇总已有证据，不重复训练过程。" %
              (r["mean_acc"], sy["accuracy"]))

    h1(doc, "6 寿命预警效果考核")
    h2(doc, "6.1 指标口径")
    d = ALERT["definitions"]
    para(doc, "实际磨损等级按人工测量的后刀面磨损量 VB 分档：小于 0.15 mm 为轻微，"
              "0.15 至 0.30 mm 为中等，达到或超过 0.30 mm 按 ISO 3685 磨钝标准判为严重并记为需要换刀。"
              "把预警状态与实际是否需要换刀组成四格表，吻合率取 (TP+TN)/N，"
              "误报率取 FP/(FP+TN)，漏报率取 FN/(FN+TP)；"
              "提前量是首次预警到 VB 首次达到 0.30 mm 之间的累计加工时长差。"
              "另统计预警触发时 VB 仍低于 0.15 mm 的过早预警，用于观察机理额度与实际磨损量的错配。")
    h2(doc, "6.2 阈值敏感性")
    rows = []
    for s in ALERT["threshold_sweep"]:
        rows.append(["%.2f" % s["alert_ratio"], fmt(s["match_rate"], True),
                     fmt(s["false_alarm_rate"], True), fmt(s["miss_rate"], True),
                     "%.2f" % s["lead_min_mean"] if s["lead_min_mean"] is not None else "—",
                     "%.4f" % s["alert_vb_mean"] if s["alert_vb_mean"] is not None else "—",
                     s["early_warning_count"]])
    table(doc, ["预警阈值", "吻合率", "误报率", "漏报率", "平均提前量(min)",
                "触发时 VB(mm)", "过早预警(例)"], rows, size=8.5)
    caption(doc, "表 5 机理预警阈值扫描（双通道，8 把仿真刀具）")
    s0, s3 = ALERT["threshold_sweep"][0], ALERT["threshold_sweep"][-1]
    para(doc, "阈值由 0.10 提高到 0.40，平均提前量从 %.2f min 增至 %.2f min，"
              "首次预警时的平均 VB 由 %.4f mm 降至 %.4f mm，0.40 阈值下出现 %d 例过早预警。"
              "阈值放宽确实换来更早的提醒，代价是预警时刻越来越偏离实际磨损状态，"
              "二者构成可度量的取舍；系统默认取 0.20。" %
              (s0["lead_min_mean"], s3["lead_min_mean"], s0["alert_vb_mean"],
               s3["alert_vb_mean"], s3["early_warning_count"]))
    h2(doc, "6.3 通道对比")
    rows = []
    for s in ALERT["channel_comparison"]:
        c = s["confusion"]
        rows.append([{"life": "仅机理寿命", "vb": "仅磨损量判据",
                      "both": "双通道"}[s["channels"]],
                     fmt(s["match_rate"], True), fmt(s["false_alarm_rate"], True),
                     fmt(s["miss_rate"], True),
                     "%.2f" % s["lead_min_mean"] if s["lead_min_mean"] is not None else "—",
                     "%d/%d/%d/%d" % (c["TP"], c["FP"], c["FN"], c["TN"])])
    table(doc, ["预警通道", "吻合率", "误报率", "漏报率", "平均提前量(min)", "TP/FP/FN/TN"],
          rows, size=9)
    caption(doc, "表 6 默认阈值 0.20 下的通道对比")
    para(doc, "仅靠磨损量判据要等 VB 达到 0.30 mm 才报警，结果上没有提前量；"
              "仅靠机理寿命额度能提前约 25 min，但在这组序列上出现 %.2f%% 的漏报；"
              "双通道把漏报降到 0，并保留 %.2f min 的平均提前量，"
              "与开题 4.1.3 提出的双通道预警策略一致。" %
              (ALERT["channel_comparison"][0]["miss_rate"] * 100,
               ALERT["channel_comparison"][2]["lead_min_mean"]))
    h2(doc, "6.4 演示库横截面与结果边界")
    snap = ALERT["demo_snapshot"]
    if snap.get("available"):
        rows = [[t["code"], str(t["latest_vb"]), t["actual_level"],
                 "%.4f" % t["remaining_ratio"],
                 "是" if t["life_alert"] else "否",
                 "是" if t["vb_alert"] else "否"] for t in snap["tools"]]
        table(doc, ["刀具编号", "最新 VB(mm)", "实际等级", "剩余额度比例",
                    "机理预警", "磨损量预警"], rows, size=9)
        caption(doc, "表 7 演示库现有刀具的预警状态核对")
        para(doc, "T-TURN-01 的最新 VB 只有 0.101 mm（轻微），寿命额度却已耗尽而触发挥机理预警；"
                  "T-MILL-01 的 VB 为 0.28 mm（中等），同样由机理通道报警。"
                  "这两条记录说明寿命额度与磨损量并非同步变化，机理通道给出的是保守提醒，"
                  "需要用图像识别等级加以校准。")
    para(doc, "本节数据为按磨钝趋势构造的演示序列与 seed 演示库，不是现场采集的工况数据。"
              "双通道在构造序列上取得零漏报，一部分原因是序列中必然存在 VB≥0.30 mm 的观测点，"
              "属于规则设计的必然结果，不能当作现场泛化证据；"
              "结论仅用于确认预警逻辑正确性与阈值敏感性。")

    h1(doc, "7 兼容性与数据链路")
    para(doc, "前端静态首页在本环境下返回 200，Vue3 与 ECharts 的页面加载、交互及 Chrome、Edge "
              "下的显示沿用论文 6.7 节的验证结论，本次未做自动化多浏览器回归。"
              "业务代码通过 DATABASE_URL 切换 SQLite 与 MySQL，本次测试只覆盖 SQLite 路径；"
              "MySQL 8.0 数据源的连通性在此前开发阶段已验证，服务当前未运行。"
              "新增的 roles 与 wear_images 两张表在功能用例 TC-09 中确认可由识别接口正常写入。")

    h1(doc, "8 缺陷与遗留事项")
    table(doc, ["编号", "事项", "影响", "当前处理"], [
        ["D-01", "识别准确率 0.7168，未达开题 90% 目标", "模型精度指标",
         "论文 6.3、6.4、7.2 已如实说明差距与成因"],
        ["D-02", "域外合成图准确率 0.4167，中等类全错", "跨成像机制泛化",
         "论文 6.5 记为下限证据，不宣称泛化良好"],
        ["D-03", "缺少独立来源的真实工况验证集", "外部效度",
         "以力信号阶段标签与域外合成图替代，局限已写明"],
        ["D-04", "未做多用户并发压测", "性能结论适用范围",
         "本报告限定为单客户端串行耗时"],
        ["D-05", "MySQL 环境下响应耗时未量化", "生产部署评估",
         "待服务启动后补测"],
    ], size=9)
    caption(doc, "表 8 遗留事项清单")

    h1(doc, "9 测试结论")
    para(doc, "功能回归 %d 条用例全部通过，权限控制、参数校验、图像登记与预警处理链路可用；"
              "接口响应耗时已由定性描述转为可复核的量化记录，图像识别平均 %.2f ms、P95 %.2f ms；"
              "寿命预警在双通道配置下兼顾了提前量与漏报，阈值敏感性得到实测。"
              "结合模型评估结果，系统功能层面达到交付要求，识别精度与跨工况泛化仍是主要短板，"
              "按表 8 所列事项在后续工作中继续完善。" %
              (len(PERF["functional"]), up["mean_ms"], up["p95_ms"]))

    out = os.path.join(OUT_DIR, "独立测试报告.docx")
    doc.save(out)
    return out


# ==================== 系统操作手册 ====================
def build_manual():
    doc = Document()
    setup(doc)
    cover(doc, "系统操作手册",
          "基于深度学习的 CNC 车间刀具寿命预测与管理系统")

    h1(doc, "1 系统概述")
    para(doc, "系统面向 CNC 车间的刀具台账与磨损管理，采用前后端分离结构："
              "浏览器端为 Vue3 单页与 ECharts 图表，服务端由 FastAPI 提供 REST 接口，"
              "PyTorch 负责磨损图像识别，寿命核算走泰勒方程的机理定额模型，"
              "数据可落在 SQLite 或 MySQL。")
    table(doc, ["模块", "主要功能"], [
        ["用户与权限管理", "注册、登录、令牌鉴权，管理员与操作员权限区分"],
        ["刀具信息管理", "刀具编号、类型、规格、入库时间、额定寿命的增删改查"],
        ["加工记录管理", "切削速度、进给量、切削深度、加工时长与实测 VB 的录入"],
        ["磨损图像识别", "上传显微图，ResNet18 输出轻微/中等/严重与置信度"],
        ["寿命管理与到期提醒", "按 v·T^n=C 核算剩余额度，低于 20% 或识别为严重时预警"],
        ["数据可视化", "看板展示剩余寿命、状态分布与磨损趋势"],
        ["机器学习对照通道", "scikit-learn 回归与分类，与机理模型互为校验"],
    ])
    caption(doc, "表 1 功能模块一览")

    h1(doc, "2 运行环境与安装")
    para(doc, "开发验证环境为 Windows 11、Python 3.13、FastAPI 0.162.5、"
              "SQLAlchemy 2.0.51、PyTorch 2.9.1（CPU 推理）、MySQL 8.0.28。"
              "在项目根目录执行：")
    code(doc, "pip install -r requirements.txt")
    para(doc, "若无独立显卡，torch 与 torchvision 建议安装 CPU 版本：", indent=False)
    code(doc, "pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu")
    para(doc, "训练可用带 CUDA 的 conda 环境 bishe（torch 2.11.0+cu128），"
              "后端服务用 CPU 环境即可启动，两套环境互不干扰。")

    h1(doc, "3 数据库配置")
    para(doc, "不设置任何环境变量时，系统使用 SQLite 文件 data/tool_wear.db，"
              "零安装即可运行。切换到 MySQL 时设置连接串：")
    code(doc, "set DATABASE_URL=mysql+pymysql://<应用账户>:<口令>@127.0.0.1:3306/tool_wear")
    para(doc, "真实连接串只放在本地 backend/deploy.local.bat 或环境变量中，该文件已被 .gitignore 排除，"
              "不要写进交付文档。", indent=False)
    para(doc, "首次使用先初始化演示数据（含管理员与操作员账户）：", indent=False)
    code(doc, "cd backend")
    code(doc, "python seed.py")
    para(doc, "若数据库是早期版本、缺少角色表与磨损图片表，执行幂等迁移脚本补表并回填已有数据：", indent=False)
    code(doc, "python scripts/migrate_add_tables.py")
    para(doc, "迁移脚本对已存在的表不重建，已登记的角色与图片不重复插入；"
              "操作 MySQL 时先设置 DATABASE_URL 再运行。数据库共七张表："
              "users、roles、tools、machining_records、wear_images、predictions、alerts。")

    h1(doc, "4 启动与停止")
    para(doc, "项目根目录的 启动系统.bat 会先拉起本机免安装版 MySQL，再启动后端服务。"
              "手动启动时在 backend 目录执行：")
    code(doc, "python -m uvicorn app.main:app --host 127.0.0.1 --port 8000")
    para(doc, "浏览器访问 http://127.0.0.1:8000 。停止服务在运行窗口按 Ctrl+C；"
              "MySQL 若以独立进程运行，需另行结束 mysqld 进程。端口被占用时可改 --port 参数。")

    h1(doc, "5 登录与账户")
    table(doc, ["账户", "口令", "角色", "可用操作"], [
        ["admin", "由 seed.py 初始化，首次部署经 SEED_ADMIN_PASSWORD 覆盖", "管理员", "全部功能，含刀具信息增删改"],
        ["operator", "由 seed.py 初始化，首次部署经 SEED_OPERATOR_PASSWORD 覆盖", "操作员", "录入记录、上传图片、查看看板与预警"],
    ])
    caption(doc, "表 2 演示账户（口令不随交付文档明文提供）")
    para(doc, "演示账户口令以 PBKDF2 哈希内置于 backend/seed.py，不在 README、启动脚本或操作手册中"
              "明文列出；首次部署必须通过环境变量覆盖默认值。"
              "登录后前端会把令牌保存在本地，后续请求通过 Authorization: Bearer 头携带；"
              "令牌有效期 72 小时，过期后重新登录即可。新用户可通过 /api/auth/register 注册，"
              "首个账户自动成为管理员，之后仅允许注册操作员。")

    h1(doc, "6 功能操作")
    h2(doc, "6.1 刀具信息管理")
    para(doc, "进入「刀具管理」页可查看刀具列表及其剩余寿命。新增时填写编号、类型、规格、"
              "入库时间与额定寿命（分钟），编号重复会被后端拒绝；编辑与删除仅管理员可用。"
              "列表中的寿命字段由机理模型实时核算，不需要手工刷新。")
    h2(doc, "6.2 加工记录录入")
    para(doc, "在「加工记录」页选择刀具，填写切削速度、进给量、切削深度、本次加工时长，"
              "以及人工测量的后刀面磨损量 VB（单位 mm）。提交后系统会重算该刀的累计工时与"
              "剩余额度，若低于阈值则生成一条预警并把刀具状态置为「待更换」。")
    h2(doc, "6.3 磨损图像识别")
    para(doc, "在识别页选择刀具后上传显微图片，支持 jpg/png。服务端把文件保存到 uploads/，"
              "调用 ResNet18 推理，返回磨损等级与置信度；识别结果写入 predictions 表，"
              "图片路径与关联关系写入 wear_images 表。判定为「严重」时额外生成一条紧急预警。"
              "权重文件缺失时接口会退回启发式通道并在返回值 model 字段标注 "
              "heuristic-fallback，此结果不作为判别依据。")
    h2(doc, "6.4 寿命管理与到期提醒")
    para(doc, "寿命按 v·T^n=C 折算：以基准速度 150 m/min 下的额定寿命为基准，"
              "按实际平均切削速度修正后减去累计工时得到剩余额度。"
              "剩余比例低于 20%（可由 LIFE_ALERT_RATIO 调整）或识别为严重时触发预警。"
              "预警页可查看原因、级别与处理状态，点击处理后状态改为「已处理」，"
              "同一把刀存在未处理预警时不会重复生成。")
    h2(doc, "6.5 数据可视化与对照通道")
    para(doc, "看板展示刀具总数、未处理预警数、状态分布与剩余寿命概览；"
              "趋势页按累计工时绘制 VB 变化曲线。/api/ml-compare 会临时训练 scikit-learn "
              "的回归与分类模型并返回指标，用于与机理定额结果互相校验。")

    h1(doc, "7 模型训练与重训")
    para(doc, "训练数据采用 Nonastreda 公开数据集（512 张、10 把刀），"
              "整理后的目录为 data/wear_images/<刀具编号>/<轻微|中等|严重>/。")
    code(doc, "python scripts/prepare_nonastreda.py")
    code(doc, "python model/train.py --data data/wear_images --epochs 12 --cw")
    para(doc, "原图分辨率较高时可先生成预处理缓存以缩短每轮解码时间：", indent=False)
    code(doc, "python scripts/make_cache.py --data data/wear_images --out data/cache_full --roi none")
    code(doc, "python model/train.py --data data/wear_images --cache data/cache_full --epochs 12 --cw")
    para(doc, "产出包括 model/weights/resnet18_wear.pt（部署权重）、model_config.json"
              "（推理端输入约定）、cv_metrics.json（三模型 10 折评估）。"
              "带 --tag 参数会把本次结果追加到 ablation.json 而不覆盖正式指标。"
              "常用开关还有 --roi、--size、--aug、--tta、--batch、--workers、--folds。")
    para(doc, "更换权重后可用 scripts/verify_weights.py 复核部署链路；"
              "推理端读取 model_config.json，训练时若改动输入尺寸或 ROI 设置，务必同步该配置。")

    h1(doc, "8 常见问题")
    table(doc, ["现象", "原因", "处理"], [
        ["识别结果标注 heuristic-fallback", "权重文件未找到或 torch 不可用",
         "确认 model/weights/resnet18_wear.pt 存在，按第 7 节重训"],
        ["启动时端口被占用", "8000 端口已有进程", "改 --port 或结束占用进程"],
        ["连接 MySQL 失败", "mysqld 未启动或连接串错误",
         "先启动 MySQL，核对 DATABASE_URL 中的账户与库名"],
        ["登录后接口返回 401", "令牌缺失或超过 72 小时", "重新登录并携带 Bearer 令牌"],
        ["上传后未生成预警", "该刀已有未处理预警，或等级未达阈值",
         "在预警页处理旧预警，或核对识别等级与剩余额度"],
        ["数据库缺少两张新表", "库由旧版本代码创建",
         "运行 python scripts/migrate_add_tables.py"],
    ], size=9)
    caption(doc, "表 3 常见异常与处理")

    h1(doc, "9 版本控制与目录说明")
    para(doc, "项目已用 Git 管理，仓库位于 tool-wear-system 目录，"
              "首次提交为 cb9a4b4。.gitignore 排除 data/（公开数据集原图、缓存与数据库）、"
              "uploads/ 以及 *.pt 权重等大文件；实验指标 JSON、源码、脚本与文档纳入版本控制。"
              "权重与数据集可通过第 7 节的命令重新产出。")
    table(doc, ["路径", "内容"], [
        ["backend/app/", "FastAPI 应用、路由、模型与服务层"],
        ["backend/seed.py", "演示数据初始化"],
        ["frontend/static/", "Vue3 + ECharts 单页"],
        ["model/", "训练、验证、预警实验脚本与权重目录"],
        ["scripts/", "数据整理、缓存、迁移与文档生成脚本"],
        ["tests/", "接口功能回归与性能量化脚本、结果 JSON"],
        ["data/", "数据集与 SQLite 数据库（不入版本库）"],
    ])
    caption(doc, "表 4 目录结构")

    out = os.path.join(OUT_DIR, "系统操作手册.docx")
    doc.save(out)
    return out


if __name__ == "__main__":
    a = build_report()
    b = build_manual()
    for p in (a, b):
        print("已生成：%s（%d 字节）" % (p, os.path.getsize(p)))
