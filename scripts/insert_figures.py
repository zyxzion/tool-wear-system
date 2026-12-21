# -*- coding: utf-8 -*-
"""把插图插入论文、独立测试报告与操作手册，并回填并发测试结论。

只做 python-docx 读写，不预览、不打开、不占用文档句柄。
运行：python scripts/insert_figures.py
演练：OUTDIR=... python scripts/insert_figures.py
"""
import copy
import json
import os
import shutil

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
THESIS_DIR = r"C:\Users\z1887\Desktop\毕设"
OUTDIR = os.environ.get("OUTDIR", THESIS_DIR)

FIG = os.path.join(ROOT, "assets", "figures")            # 图内含「图 x-y」编号
FIG_NT = os.path.join(ROOT, "assets", "figures_notitle")  # 无编号，题注写在 docx

THESIS = "毕业设计论文_答辩版.docx"
REPORT = "独立测试报告.docx"
MANUAL = "系统操作手册.docx"


# ----------------------------------------------------------------- 基础工具
def para_index(doc, text, startswith=False):
    for i, p in enumerate(doc.paragraphs):
        t = p.text.strip()
        if (t.startswith(text) if startswith else t == text):
            return i
    raise KeyError("找不到段落：%r" % text)


def insert_picture_before(doc, anchor, path, width_in):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(6)
    p.paragraph_format.space_after = Pt(4)
    p.add_run().add_picture(path, width=Inches(width_in))
    anchor._p.addprevious(p._p)
    return p


def clone_para_before(anchor, ref_p, text):
    """克隆 ref_p 的段落格式，替换为 text，插到 anchor 之前。"""
    new_p = copy.deepcopy(ref_p._p)
    runs = new_p.findall(qn("w:r"))
    if not runs:
        anchor._p.addprevious(new_p)
        return new_p
    for r in runs[1:]:
        new_p.remove(r)
    first = runs[0]
    for t in first.findall(qn("w:t"))[1:]:
        first.remove(t)
    ts = first.findall(qn("w:t"))
    if ts:
        ts[0].text = text
        ts[0].set(qn("xml:space"), "preserve")
    else:
        el = OxmlElement("w:t")
        el.text = text
        el.set(qn("xml:space"), "preserve")
        first.append(el)
    anchor._p.addprevious(new_p)
    return new_p


def insert_table_before(doc, anchor, data, font_pt=9):
    rows, cols = len(data), len(data[0])
    tb = doc.add_table(rows=rows, cols=cols)
    tb.style = "Table Grid"
    tb.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, row in enumerate(data):
        for j, val in enumerate(row):
            cell = tb.cell(i, j)
            cell.text = ""
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            run = p.add_run(str(val))
            run.font.size = Pt(font_pt)
            run.font.name = "Times New Roman"
            run._element.get_or_add_rPr().rFonts.set(qn("w:eastAsia"), "宋体")
            if i == 0:
                run.font.bold = True
    anchor._p.addprevious(tb._tbl)
    return tb


def replace_para_text(p, text):
    """段落只有一个 run 时直接改文本，保留其字符格式。"""
    if len(p.runs) == 1:
        p.runs[0].text = text
        return True
    for r in p.runs[1:]:
        r._element.getparent().remove(r._element)
    if p.runs:
        p.runs[0].text = text
        return True
    return False


def replace_sentence(p, old, new, label):
    """幂等地替换段落中的一段文字。

    基线生成器仍在时（doc 含旧文案）执行替换；若上游生成脚本已直接产出
    新文案，则跳过而不报错——这样「旧基线」与「重跑生成脚本后的新基线」
    两条路径都能定稿，不会因文案演进导致脚本断裂。两者皆无则视为结构变更，
    明确报错而不是静默放过。
    """
    if old in p.text:
        replace_para_text(p, p.text.replace(old, new))
        return "replaced"
    if new in p.text:
        return "already"
    raise AssertionError("%s：既未找到旧文案，也未找到已定稿的新文案，请检查段落结构" % label)


def renumber_caption(doc, old, new, label):
    """幂等地把题注段落从 old 改为 new（用于插入新表后顺延表号）。"""
    for p in doc.paragraphs:
        if p.text.strip() == new:
            return "already"
    for p in doc.paragraphs:
        if p.text.strip() == old:
            replace_para_text(p, new)
            return "replaced"
    raise AssertionError("%s：找不到题注 %r，无法顺延表号" % (label, old))


def already_finalized(doc, name):
    """三份基线文档均为 0 图；已含插图即视为定稿，整段跳过以防重复插入。"""
    n = len(doc.inline_shapes)
    if n:
        print("  跳过（已定稿，含 %d 张图）：%s" % (n, name))
        return True
    return False


def backup(name):
    src = os.path.join(THESIS_DIR, name)
    dst = os.path.join(OUTDIR, name)
    if os.path.abspath(src) == os.path.abspath(dst):
        bak = src + ".bak_figures"
        if not os.path.exists(bak):
            shutil.copy2(src, bak)
        return src
    os.makedirs(OUTDIR, exist_ok=True)
    shutil.copy2(src, dst)
    return dst


# ----------------------------------------------------------------- 论文
def do_thesis():
    path = backup(THESIS)
    doc = Document(path)
    if already_finalized(doc, THESIS):
        return path

    # 4.1 架构图 → 4.2 前
    insert_picture_before(doc, doc.paragraphs[para_index(doc, "4.2 数据库设计")],
                          os.path.join(FIG, "fig_4-1_architecture.png"), 5.8)
    # 4.2 E-R 图 → 4.3 前
    insert_picture_before(doc, doc.paragraphs[para_index(doc, "4.3 磨损图像识别模型设计")],
                          os.path.join(FIG, "fig_4-2_er.png"), 5.9)
    # 5.1 数据链路图 → 5.2 前
    insert_picture_before(doc, doc.paragraphs[para_index(doc, "5.2 用户与权限管理模块")],
                          os.path.join(FIG, "fig_5-1_workflow.png"), 6.0)
    # 6.3 部署配置混淆矩阵 → 6.4 前
    insert_picture_before(doc, doc.paragraphs[para_index(doc, "6.4 识别模型改进实验")],
                          os.path.join(FIG, "fig_6-1_confusion_loto.png"), 4.3)
    # 6.5 留出刀具矩阵 → 6.6 前
    insert_picture_before(doc, doc.paragraphs[para_index(doc, "6.6 机器学习对照通道验证")],
                          os.path.join(FIG, "fig_6-2_confusion_t10.png"), 4.3)

    # 6.7 正文：把「未做并发压测」改成并发结论引导
    p67 = doc.paragraphs[para_index(doc, "6.7 性能与兼容性测试") + 1]
    old_sentence = "测量为单客户端串行调用，未做并发压测，MySQL 环境下的耗时需服务启动后另行测量。"
    new_sentence = ("串行测量之外，另以 1、5、10、20 四个并发级别复测了识别接口与混合负载，"
                    "单接口串行基线与并发结果分别见图 6-3 与图 6-4，容量边界见本节后续段落；"
                    "MySQL 环境与真实网络下的耗时需服务启动后另行测量。")
    replace_sentence(p67, old_sentence, new_sentence, "6.7 性能与兼容性测试正文")

    # 7 章展望段：同步去掉「缺少并发压测」，避免与 6.7 新增结论自相矛盾。
    # 保留 MySQL 生产环境待补测这一真实局限，不作过度承诺。
    old_outlook = ("工程测试方面，接口耗时为单客户端串行测量，"
                   "缺少并发压测与 MySQL 生产环境下的量化记录；")
    new_outlook = ("工程测试方面，接口耗时已完成进程内串行与 1 至 20 并发两档量化，"
                   "容量边界见 6.7 节，MySQL 生产环境下的量化记录仍待服务启动后补测；")
    outlook_done = False
    for p in doc.paragraphs:
        if old_outlook in p.text or new_outlook in p.text:
            replace_sentence(p, old_outlook, new_outlook, "7 章展望段并发表述")
            outlook_done = True
            break
    assert outlook_done, "7 章展望段的并发表述已变更，请检查"

    # 6.7 末尾：接口耗时图、并发段、并发图
    anchor68 = doc.paragraphs[para_index(doc, "6.8 寿命预警效果考核")]
    insert_picture_before(doc, anchor68, os.path.join(FIG, "fig_6-3_api_latency.png"), 5.2)

    conc_text = (
        "并发复测进一步给出容量边界。识别接口在 1、5、10、20 个并发下的请求成功率均为 100%，"
        "平均耗时由 69.66 ms 依次升至 130.23 ms、247.61 ms 与 626.46 ms，P95 在 20 并发达到 1043.1 ms；"
        "吞吐在 10 并发取得 38.79 req/s 的峰值后回落至 29.84 req/s，饱和点落在 10 个并发附近，"
        "与单进程 CPU 推理的算力上限相符。混合负载（识别 20%、查询 80%）在 20 并发下 P95 为 301.9 ms、"
        "吞吐 130.99 req/s，说明查询类接口的并发能力显著高于识别接口，瓶颈集中在图像前向推理环节。"
        "这组数据由进程内 ASGI 客户端以协程模拟并发得到，不含网络传输与反向代理开销，"
        "也不涉及多进程部署，因此只反映单实例的容量下限。")
    clone_para_before(anchor68, p67, conc_text)
    insert_picture_before(doc, anchor68, os.path.join(FIG, "fig_6-4_concurrency.png"), 5.6)

    # 6.8 末尾：阈值扫描曲线
    insert_picture_before(doc, doc.paragraphs[para_index(doc, "7 总结与展望")],
                          os.path.join(FIG, "fig_6-5_alert_threshold.png"), 5.2)

    doc.save(path)
    print("论文已更新：", path, "图数", len(Document(path).inline_shapes))
    return path


# ----------------------------------------------------------------- 测试报告
def do_report():
    path = backup(REPORT)
    doc = Document(path)
    if already_finalized(doc, REPORT):
        return path

    # 图 1 接口耗时 → 4.2 前
    anchor42 = doc.paragraphs[para_index(doc, "4.2 结果解释与局限")]
    cap_ref = doc.paragraphs[para_index(doc, "表 3 接口响应耗时量化结果（单位：ms）")]
    insert_picture_before(doc, anchor42, os.path.join(FIG_NT, "fig_6-3_api_latency.png"), 5.2)
    clone_para_before(anchor42, cap_ref, "图 1 各接口响应耗时（单位：ms）")

    # 4.2 局限句改写
    p42 = doc.paragraphs[para_index(doc, "4.2 结果解释与局限") + 1]
    old = "测量为单客户端串行调用，未做并发压测，因而不能据此推断多用户同时上传时的吞吐与排队表现；MySQL 环境下的耗时需服务启动后另行测量。"
    new = ("串行测量之外，4.3 节另以 1 至 20 的并发级别复测识别接口与混合负载：识别接口在 10 并发附近"
           "达到吞吐峰值 38.79 req/s，20 并发时 P95 升至 1043.1 ms，容量边界由此得到量化；"
           "MySQL 环境与真实网络下的耗时需服务启动后另行测量。")
    replace_sentence(p42, old, new, "4.2 结果解释与局限正文")

    # 新增 4.3 并发测试（插在第 5 章前）
    anchor5 = doc.paragraphs[para_index(doc, "5 识别模型评估结果")]
    head_ref = doc.paragraphs[para_index(doc, "4.2 结果解释与局限")]
    body_ref = p42
    # 标题：克隆 Heading 2 段落并改文字
    h = copy.deepcopy(head_ref._p)
    runs = h.findall(qn("w:r"))
    for r in runs[1:]:
        h.remove(r)
    ts = runs[0].findall(qn("w:t"))
    ts[0].text = "4.3 并发访问测试"
    for t in ts[1:]:
        runs[0].remove(t)
    anchor5._p.addprevious(h)

    d = json.load(open(os.path.join(ROOT, "tests", "concurrency_result.json"), encoding="utf-8"))
    rec = d["recognize_only"]
    mix = d["mixed_workload"]

    intro = ("并发测试在进程内 ASGI 客户端上以协程模拟并发，固定并发数信号量控制同时在途的请求数；"
             "临时 SQLite 库开启 WAL 与 10 s 忙等待超时，每组开始前预热权重。纯识别接口每级发 "
             "20、40、60、80 个请求，混合负载（识别 20%、查询 80%）每级发 50 至 200 个请求，"
             "统计成功率、平均耗时、P50、P95 与吞吐。结果见表 4 与图 2。")
    clone_para_before(anchor5, body_ref, intro)

    data = [["场景", "并发", "请求数", "成功率", "平均(ms)", "P95(ms)", "吞吐(req/s)"]]
    for name, rows in (("纯识别", rec), ("混合负载", mix)):
        for r in rows:
            data.append([name if r is rows[0] else "", str(r["concurrency"]),
                         str(r["total_requests"]), "%.0f%%" % (r["success_rate"] * 100),
                         "%.2f" % r["latency_mean_ms"], "%.1f" % r["latency_p95_ms"],
                         "%.2f" % r["throughput_rps"]])

    # 原有表 4~8 顺延为表 5~9（倒序替换，避免连锁覆盖）
    ren = [("表 8 遗留事项清单", "表 9 遗留事项清单"),
           ("表 7 演示库现有刀具的预警状态核对", "表 8 演示库现有刀具的预警状态核对"),
           ("表 6 默认阈值 0.20 下的通道对比", "表 7 默认阈值 0.20 下的通道对比"),
           ("表 5 机理预警阈值扫描（双通道，8 把仿真刀具）", "表 6 机理预警阈值扫描（双通道，8 把仿真刀具）"),
           ("表 4 模型与数据层面的已有评估结果", "表 5 模型与数据层面的已有评估结果")]
    for old, new in ren:
        renumber_caption(doc, old, new, "测试报告表号顺延")

    insert_table_before(doc, anchor5, data)
    clone_para_before(anchor5, cap_ref, "表 4 并发访问测试结果")  # 题注在表下方，与全文风格一致

    concl = ("八个并发档位的请求成功率均为 100%，未出现服务端错误与超时。识别接口平均耗时随并发近似线性上升，"
             "吞吐在 10 并发达到 38.79 req/s 的峰值后回落，说明单进程 CPU 推理的饱和点在 10 个并发附近；"
             "混合负载的 P95 在 20 并发下为 301.9 ms、吞吐 130.99 req/s，瓶颈集中在图像前向推理。"
             "上述结果以协程模拟并发，不含网络传输、反向代理与多进程部署，"
             "只能作为单实例容量下限，生产环境需在 MySQL 与真实网络下复测。")
    clone_para_before(anchor5, body_ref, concl)

    insert_picture_before(doc, anchor5, os.path.join(FIG_NT, "fig_6-4_concurrency.png"), 5.8)
    clone_para_before(anchor5, cap_ref, "图 2 并发访问下的响应耗时与吞吐")

    # 第 5 章末：部署配置混淆矩阵
    anchor6 = doc.paragraphs[para_index(doc, "6 寿命预警效果考核")]
    insert_picture_before(doc, anchor6, os.path.join(FIG_NT, "fig_6-1_confusion_loto.png"), 4.2)
    clone_para_before(anchor6, cap_ref,
                       "图 3 部署配置的 10 折合并混淆矩阵（n=512，合并矩阵命中率 0.7188；"
                       "正文与表 5 采用的 0.7168 为 10 折折均准确率，两者统计口径不同）")

    # 6.2 末：阈值曲线
    anchor63 = doc.paragraphs[para_index(doc, "6.3 通道对比")]
    insert_picture_before(doc, anchor63, os.path.join(FIG_NT, "fig_6-5_alert_threshold.png"), 5.0)
    clone_para_before(anchor63, cap_ref, "图 4 预警阈值对提前量与误判率的影响")

    # 1.3 测试范围：去掉「不覆盖并发压测」
    p13 = doc.paragraphs[para_index(doc, "1.3 测试范围") + 1]
    old_scope = "不覆盖多用户并发压测、生产 MySQL 环境下的性能测量和跨浏览器自动化回归，这三项在文末列为遗留事项。"
    new_scope = "不覆盖生产 MySQL 环境下的性能测量与跨浏览器自动化回归；多用户并发压测在 4.3 节以进程内协程方式补充，受限条件附于该节末尾。"
    replace_sentence(p13, old_scope, new_scope, "1.3 测试范围正文")

    # 遗留清单：D-04 行改为已完成（按内容定位，避免表索引漂移）
    # 事项名也要改写，否则「未做多用户并发压测」与「已补做」同列并置会读成矛盾
    for tb in doc.tables:
      for row in tb.rows:
        if row.cells[0].text.strip().upper().startswith("D-04"):
            row.cells[1].text = "原缺多用户并发压测数据（已补齐）"
            row.cells[2].text = "原为单客户端串行测量、无并发数据"
            row.cells[3].text = "已在 4.3 节补做 1/5/10/20 并发测试，成功率 100%，识别接口 20 并发 P95 1043 ms；生产 MySQL 与真实网络仍待复测"
            for c in row.cells:
                for pp in c.paragraphs:
                    for rr in pp.runs:
                        rr.font.size = Pt(8.5)

    # 结论段补并发
    p9 = doc.paragraphs[para_index(doc, "9 测试结论") + 1]
    old_concl = "寿命预警在双通道配置下兼顾了提前量与漏报，阈值敏感性得到实测。"
    new_concl = ("寿命预警在双通道配置下兼顾了提前量与漏报，阈值敏感性得到实测；"
                 "并发访问在 1 至 20 个用户下成功率均为 100%，识别接口 20 并发时 P95 为 1043.1 ms，"
                 "单实例容量边界已量化。")
    replace_sentence(p9, old_concl, new_concl, "9 测试结论正文")

    doc.save(path)
    v = Document(path)
    print("测试报告已更新：", path, "图数", len(v.inline_shapes), "表数", len(v.tables))
    return path


# ----------------------------------------------------------------- 操作手册
def do_manual():
    path = backup(MANUAL)
    doc = Document(path)
    if already_finalized(doc, MANUAL):
        return path
    cap_ref = doc.paragraphs[para_index(doc, "表 1 功能模块一览")]

    # 1 章末：业务数据链路图
    anchor2 = doc.paragraphs[para_index(doc, "2 运行环境与安装")]
    insert_picture_before(doc, anchor2, os.path.join(FIG_NT, "fig_5-1_workflow.png"), 5.9)
    clone_para_before(anchor2, cap_ref, "图 1 业务数据链路：录入 → 识别 → 核算 → 预警 → 可视化")

    # 6 章开头：界面布局示意
    anchor61 = doc.paragraphs[para_index(doc, "6.1 刀具信息管理")]
    insert_picture_before(doc, anchor61, os.path.join(FIG_NT, "fig_ui_layout.png"), 5.9)
    clone_para_before(anchor61, cap_ref, "图 2 系统主界面布局（示意图，非运行时截图）")

    doc.save(path)
    v = Document(path)
    print("操作手册已更新：", path, "图数", len(v.inline_shapes))
    return path


if __name__ == "__main__":
    print("输出目录：", OUTDIR)
    do_thesis()
    do_report()
    do_manual()
