# -*- coding: utf-8 -*-
"""生成《系统设计说明书》docx（独立补充交付物）。

只写盘，不打开、不预览任何 Office 文件；支持 --out 指定输出路径以便副本演练。
内容全部取自代码与已定稿实测结果，不编造数值。
"""
import argparse
import os

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Pt, Cm

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def set_run_font(run, size=10.5, bold=False, cn="宋体", en="Times New Roman"):
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.name = en
    rpr = run._element.get_or_add_rPr()
    rfonts = rpr.rFonts
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.insert(0, rfonts)
    rfonts.set(qn("w:eastAsia"), cn)


def para(doc, text, size=10.5, bold=False, align=None, cn="宋体", space_after=6):
    p = doc.add_paragraph()
    if align is not None:
        p.alignment = align
    p.paragraph_format.space_after = Pt(space_after)
    p.paragraph_format.line_spacing = 1.25
    set_run_font(p.add_run(text), size, bold, cn)
    return p


def heading(doc, text, level=1):
    sizes = {1: 15, 2: 13, 3: 11.5}
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(12)
    p.paragraph_format.space_after = Pt(6)
    set_run_font(p.add_run(text), sizes.get(level, 11), True, "黑体")
    return p


def set_borders(tb):
    tblPr = tb._tbl.tblPr
    borders = OxmlElement("w:tblBorders")
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        e = OxmlElement("w:" + edge)
        e.set(qn("w:val"), "single")
        e.set(qn("w:sz"), "6")
        e.set(qn("w:color"), "7F7F7F")
        borders.append(e)
    tblPr.append(borders)


def table(doc, headers, rows, widths=None, font_pt=9):
    tb = doc.add_table(rows=1 + len(rows), cols=len(headers))
    tb.alignment = WD_TABLE_ALIGNMENT.CENTER
    set_borders(tb)
    if widths:
        for i, w in enumerate(widths):
            for cell in tb.columns[i].cells:
                cell.width = Cm(w)
    data = [headers] + rows
    for i, row in enumerate(data):
        for j, val in enumerate(row):
            cell = tb.cell(i, j)
            cell.text = ""
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER if i == 0 else WD_ALIGN_PARAGRAPH.LEFT
            p.paragraph_format.space_after = Pt(2)
            set_run_font(p.add_run(str(val)), font_pt, i == 0)
    doc.add_paragraph().paragraph_format.space_after = Pt(2)
    return tb


def build():
    d = Document()
    normal = d.styles["Normal"]
    normal.font.size = Pt(10.5)
    normal.font.name = "Times New Roman"
    normal.element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")

    # 封面
    para(d, "刀具磨损状态识别与寿命管理系统", 20, True, WD_ALIGN_PARAGRAPH.CENTER, "黑体", 10)
    para(d, "系统设计说明书", 18, True, WD_ALIGN_PARAGRAPH.CENTER, "黑体", 16)
    para(d, "（独立补充交付物 · 与毕业设计论文、独立测试报告配套）", 10.5, False,
         WD_ALIGN_PARAGRAPH.CENTER, "宋体", 24)
    para(d, "机械/制造方向本科毕业设计 · 2026 年 11 月", 10.5, False,
         WD_ALIGN_PARAGRAPH.CENTER, "宋体", 24)

    para(d, "说明：本文档面向系统实现与部署，描述架构、数据、接口、关键算法与安全设计。"
            "文中引用的实验数值均来自 model/weights/ 与 tests/ 下已定稿的实测结果，"
            "不替换毕业设计论文中的三分类主指标，也不作为任何达标宣称。", 10)

    heading(d, "1 引言", 1)
    heading(d, "1.1 编写目的与范围", 2)
    para(d, "本文档说明「刀具磨损状态识别与寿命管理系统」的总体架构、功能模块、数据库、"
            "接口、关键算法、安全与部署设计，供系统维护、二次开发与答辩核查使用。"
            "范围覆盖后端服务、前端页面、离线模型训练与在线推理、以及换刀预警逻辑；"
            "不包含模型训练过程的完整实验分析（详见毕业设计论文第 6 章）。")
    heading(d, "1.2 术语与口径", 2)
    table(d, ["术语", "含义"], [
        ["LOTO", "Leave-One-Tool-Out，按刀具编号留一刀交叉验证；10 把刀轮流作测试集"],
        ["主指标 0.7168", "10 折折均准确率（cv_metrics.json），论文与答辩采用此值"],
        ["0.7188", "同一 10 折预测合并成 512 样本混淆矩阵后的命中率 368/512，与 0.7168 口径不同"],
        ["0.6953", "论文 6.5 节独立重跑组 loto_predictions.json 的命中率 356/512，与部署配置不是同一批预测"],
        ["三通道预警", "剩余寿命额度低于阈值、人工测量 VB≥0.30 mm、CNN 判定为「严重」"],
        ["VB", "后刀面磨损量，单位 mm；ISO 3685 磨钝标准取 0.30 mm"],
    ], [3.2, 12.8])

    heading(d, "2 系统总体设计", 1)
    heading(d, "2.1 设计目标与约束", 2)
    para(d, "目标是在单机车间环境下，以显微图像自动判定刀具磨损形貌阶段，结合泰勒寿命方程的"
            "机理定额核算，给出换刀提醒与可视化看板。约束包括：单机部署、CPU 可推理、"
            "数据库可在 SQLite 与 MySQL 8.0.28 之间切换、评估必须采用按刀具留一刀协议。")
    heading(d, "2.2 总体架构", 2)
    para(d, "系统采用 B/S 三层结构，并把离线训练与在线推理解耦：")
    table(d, ["层次", "组成", "职责"], [
        ["表现层", "frontend/static/index.html（Vue3 + ECharts CDN）", "登录、看板、刀具/记录/识别/预警/ML 对照六个模块"],
        ["服务层", "FastAPI（backend/app/routers/、services/）", "14 个 REST 接口、JWT 鉴权、寿命核算、CNN 推理、预警生成"],
        ["数据层", "SQLAlchemy ORM + SQLite / MySQL", "7 张业务表；图片本体存 uploads/，库内只登记路径"],
        ["离线层", "model/train.py、train_binary.py、scripts/", "模型训练、消融、外部验证、指标产出、文档与巡检脚本"],
    ], [2.4, 6.0, 7.6])
    para(d, "部署时 uvicorn 同时托管静态前端与 REST 接口（app.mount(\"/\", StaticFiles)），"
            "浏览器只与 127.0.0.1:8000 交互；模型权重 model/weights/resnet18_wear.pt 随仓库交付，"
            "缺失时 cnn_infer 会明确标注降级通道，不会静默给出未经验证的结果。")
    heading(d, "2.3 技术选型", 2)
    table(d, ["层面", "选型", "理由"], [
        ["后端框架", "FastAPI + Uvicorn", "接口自文档化、类型校验、与 pydantic/SQLAlchemy 衔接简洁"],
        ["ORM", "SQLAlchemy 2.x", "SQLite/MySQL 同一套模型，切换只改 DATABASE_URL"],
        ["前端", "Vue3 + ECharts（CDN）", "单页无构建步骤，车间单机可直接打开"],
        ["识别模型", "ResNet18 迁移学习", "512 张小样本下比更深网络更不易过拟合，CPU 可推理"],
        ["对照模型", "轻量 CNN、SVM+HOG", "任务书要求的准确率对比实验"],
        ["寿命模型", "泰勒方程 v·T^n=C（白箱）", "可解释、无需标注数据，与数据驱动模型互为补充"],
    ], [2.6, 4.6, 8.8])

    heading(d, "3 功能模块设计", 1)
    table(d, ["模块", "主要功能", "关键实现"], [
        ["用户与权限", "注册、登录、JWT 令牌、管理员/操作员分级", "routers/auth.py、security.py（PBKDF2）"],
        ["刀具信息管理", "编号/类型/规格/材料/入库时间/额定寿命的增删改查", "routers/tools.py，PUT 支持局部更新"],
        ["加工记录管理", "切削速度、进给量、切深、时长、人工 VB 录入", "routers/records.py"],
        ["图像识别", "上传显微图 → 预处理 → ResNet18 三分类 → 登记预测与图片", "services/cnn_infer.py、preprocess.py"],
        ["寿命与预警", "修正寿命、剩余额度、三通道换刀预警、定时巡检", "services/life_calc.py、scripts/patrol_alerts.py"],
        ["可视化与对照", "剩余寿命/状态分布/损耗趋势图表、ML 对照通道", "routers/stats.py、services/ml_baseline.py"],
    ], [2.8, 7.0, 6.2])

    heading(d, "4 数据库设计", 1)
    para(d, "共 7 张表。主键均为自增整数，时间列由数据库默认值生成；外键集中在 tools.id 与 "
            "machining_records.id 上，保证删除刀具时业务数据可追溯。")
    table(d, ["表名", "主要字段", "说明"], [
        ["users", "id, username, password_hash, role, created_at", "账户；role 取 admin/operator，与 roles.code 对应"],
        ["roles", "id, code, name, description, created_at", "角色字典表"],
        ["tools", "id, code, type, spec, material, entry_date, rated_life_min, status", "刀具台账；rated_life_min 默认取 config.DEFAULT_T0_MIN"],
        ["machining_records", "id, tool_id, cutting_speed, feed_rate, cutting_depth, duration_min, wear_vb, image_path", "加工记录；wear_vb 为人工测量 VB(mm)"],
        ["predictions", "id, tool_id, record_id, image_path, wear_level, confidence, model_name", "CNN 识别结果"],
        ["wear_images", "id, tool_id, record_id, prediction_id, file_path, source, wear_level", "图片登记表，本体存磁盘"],
        ["alerts", "id, tool_id, reason, level, status, created_at", "换刀预警；status 未处理/已处理"],
    ], [3.4, 8.4, 4.2])

    heading(d, "5 接口设计", 1)
    para(d, "共 14 个 REST 接口。除 /api/auth/login 与 /api/auth/register 外均需 Bearer 令牌；"
            "写操作中的刀具增删改要求管理员角色。")
    table(d, ["方法", "路径", "功能", "权限"], [
        ["POST", "/api/auth/register", "注册账户（首个账户自动为管理员）", "公开"],
        ["POST", "/api/auth/login", "登录并返回 JWT", "公开"],
        ["GET", "/api/tools", "刀具列表（含寿命核算）", "登录"],
        ["POST", "/api/tools", "新增刀具", "管理员"],
        ["PUT", "/api/tools/{id}", "局部更新刀具（仅改传入字段）", "管理员"],
        ["DELETE", "/api/tools/{id}", "删除刀具", "管理员"],
        ["GET", "/api/records", "加工记录列表", "登录"],
        ["POST", "/api/records", "录入加工记录并触发预警检查", "登录"],
        ["POST", "/api/records/upload-image", "上传磨损图片并识别", "登录"],
        ["GET", "/api/dashboard", "看板聚合数据", "登录"],
        ["GET", "/api/trend/{tool_id}", "单刀磨损趋势序列", "登录"],
        ["GET", "/api/alerts", "预警列表", "登录"],
        ["POST", "/api/alerts/{id}/resolve", "标记预警已处理", "登录"],
        ["GET", "/api/ml-compare", "机器学习对照通道", "登录"],
    ], [1.8, 5.2, 6.6, 2.4])

    heading(d, "6 关键流程与算法设计", 1)
    heading(d, "6.1 磨损状态识别", 2)
    para(d, "数据为 Nonastreda 公开数据集 512 张显微图、10 把刀，标注 sharp/used/dulled "
            "对应轻微/中等/严重。训练采用 ResNet18 迁移学习、类别加权、224×224 输入、12 轮微调；"
            "推理端按 model_config.json 保持与训练一致的输入约定。评估严格采用 LOTO 10 折，"
            "主指标折均准确率 0.7168、macro F1 0.7057；未见刀具 T10 留出 44/56 = 0.7857。"
            "开题报告 1.2 提出的 90% 为预期表述，任务书未设量化准确率验收指标，"
            "该差距已在论文 6.3/6.4 与独立测试报告 D-01 如实披露。")
    para(d, "补充实验另列「需换刀/不需换刀」二分类（论文补充表 6-1）：决策级粗化合并矩阵命中率 "
            "0.8184，重训二分类 10 折折均 0.7918。因轻微与中等被合并，数值升高属评估口径变化，"
            "不替换三分类主指标，也不作为达标依据。")
    heading(d, "6.2 寿命定额核算", 2)
    para(d, "按 v·T^n=C，以基准速度 v0=150 m/min 下的额定寿命 T0 折算实际切削速度："
            "T = T0·(v0/v)^(1/n)，n=0.25；累计工时 Σti 后剩余额度 R = max(T−Σti, 0)，"
            "剩余比例 R/T 低于 LIFE_ALERT_RATIO=0.2 时触发额度预警。"
            "T0 的基准值统一由 config.DEFAULT_T0_MIN 提供，可用环境变量重新标定。")
    heading(d, "6.3 三通道换刀预警与巡检", 2)
    para(d, "在线接口在录入加工记录或上传图片后调用 _check_alerts，按「额度不足」或"
            "「人工测量 VB≥0.30 mm」生成预警；上传图片时若 CNN 判定为「严重」则单独生成 "
            "critical 级预警。三路共用 alerts 表，同一把刀已有未处理预警时不重复发，"
            "并把刀具状态置为「待更换」。判据与 scripts/evaluate_alerts.py 的考核口径一致。")
    para(d, "由于在线检查依赖业务操作触发，另提供 scripts/patrol_alerts.py 供计划任务定时调用，"
            "遍历全部刀具按同一判据补发预警；支持 --dry-run 只读检查，结果不记录数据库连接串，"
            "避免口令写入交付物。")

    heading(d, "7 安全设计", 1)
    table(d, ["方面", "措施"], [
        ["口令存储", "PBKDF2 哈希，不存明文；演示账户口令可用 SEED_ADMIN_PASSWORD / SEED_OPERATOR_PASSWORD 覆盖"],
        ["鉴权", "JWT 令牌（SECRET_KEY 可配置），受保护接口校验 Bearer 令牌"],
        ["授权", "管理员/操作员两级；刀具增删改与部分写操作要求 require_admin"],
        ["凭据管理", "数据库口令、SECRET_KEY 只放本地 deploy.local.bat 或环境变量；该文件被 .gitignore 排除，仓库只提交 .example 模板"],
        ["上传安全", "上传文件名加毫秒时间戳前缀，图片本体与库内登记路径分离"],
    ], [3.0, 13.0])

    heading(d, "8 测试设计", 1)
    table(d, ["测试类型", "方式", "结果与产物"], [
        ["功能回归", "FastAPI TestClient + 临时 SQLite，14 条用例", "14/14 通过，tests/performance_result.json"],
        ["接口耗时", "进程内串行调用，12 类接口", "单张识别 mean 82.29 ms / p95 87.78 ms"],
        ["并发压测", "进程内 ASGI 协程，1/5/10/20 并发", "成功率 100%，tests/concurrency_result.json"],
        ["真实网络 + MySQL", "uvicorn + MySQL 8.0.28 + httpx 真实 HTTP", "tests/real_http_result.json（本次补测另列）"],
        ["浏览器兼容性", "Edge / Chrome headless，CDP 注入登录态截图", "tests/compatibility_result.json + assets/screenshots/"],
        ["修复回归", "临时 SQLite + 6 项断言", "tests/verify_fixes_result.json"],
        ["预警考核", "演示库横截面 + 8 把仿真刀具回放", "漏报 0、平均提前 20.97 min（仿真数据，非真实工况）"],
    ], [2.8, 5.6, 7.6])
    para(d, "口径提示：进程内 ASGI 测试不含网络传输与 MySQL 开销，与真实 HTTP + MySQL 的补测"
            "结果不可直接相减或互相替代；两组结果分别存放、分别引用。")

    heading(d, "9 部署与运行", 1)
    para(d, "默认 DATABASE_URL 为 SQLite（data/tool_wear.db），零安装可用。切换 MySQL 前，"
            "复制 backend/deploy.local.bat.example 为 backend/deploy.local.bat 并填写连接串；"
            "双击 启动系统.bat 会先启动免安装版 MySQL，再启动 uvicorn（127.0.0.1:8000）。"
            "旧库缺 roles/wear_images 时用 scripts/migrate_add_tables.py 幂等补表。")
    para(d, "训练与文档脚本使用 C:\\Users\\z1887\\miniconda3\\python.exe（含 python-docx、matplotlib）；"
            "模型训练使用 conda bishe 环境。文档流水线为两段式：基线生成 → 插图定稿，"
            "单独重跑基线脚本会把定稿覆盖回旧状态，因此补充内容一律用定点插入脚本完成。")

    heading(d, "10 设计约束与已知局限", 1)
    table(d, ["局限", "现状与处置"], [
        ["识别精度未达开题预期 90%", "主指标 0.7168；差距源于 512 张规模、LOTO 跨刀具泛化、类别边界重叠及标注不同步，已如实披露，不作达标宣称"],
        ["任务书 VB 判据与数据集标注体系不兼容", "任务书按 ISO 3685 的 VB 阈值分三级，数据集标签为形貌三阶段；按 0.15/0.3 mm 切分会退化成近乎单类，故识别采用形貌标签，VB 阈值仅用于预警判据"],
        ["预警考核数据为仿真序列", "8 把仿真刀具非真实工况采集，结论只用于检验逻辑与阈值敏感性"],
        ["MySQL 生产环境与真实网络补测", "本次补齐，结果单独记录，不改写既有进程内 ASGI 测量值"],
        ["users.role 与 roles 表无数据库外键", "以应用层取值约束保证一致性；未做 schema 级外键迁移，避免影响既有库数据"],
    ], [4.6, 11.4])

    heading(d, "附：文档定位", 1)
    para(d, "本说明书为补充交付物，用于说明系统设计与实现细节，不替代毕业设计论文、"
            "独立测试报告与系统操作手册；论文中的三分类主指标、结论与展望保持原样。")
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(
        os.path.dirname(ROOT), "系统设计说明书.docx"))
    args = ap.parse_args()
    out = args.out
    os.makedirs(os.path.dirname(out), exist_ok=True)
    d = build()
    d.save(out)
    print("已生成", out)
    print("段落", len(d.paragraphs), "表", len(d.tables), "图", len(d.inline_shapes))


if __name__ == "__main__":
    main()
