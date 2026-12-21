# -*- coding: utf-8 -*-
"""把兼容性回归与真实 HTTP + MySQL 补测结果补入《独立测试报告》附录 A。

设计原则：
  1. 不改既有章节、表序、图序——新增内容集中在文末「附录 A」，
     新增表用 A-1/A-2/A-3、新增图用 A-1/A-2 编号；
  2. 同步修订第 7 节正文里「未做自动化多浏览器回归」「只覆盖 SQLite」的过期表述，
     并更新表 9 遗留清单的 D-04/D-05、追加 D-06；
  3. python-docx 只写盘，不打开、不预览 Office 文件；
  4. 幂等：检测到附录 A 即整段跳过；支持 OUTDIR 副本演练。

    OUTDIR=<副本目录> python scripts/insert_ops_supplement.py   # 演练
    python scripts/insert_ops_supplement.py                      # 正式（自动备份）
"""
import datetime
import hashlib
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
TD = os.path.dirname(ROOT)
NAME = "独立测试报告.docx"
SRC = os.path.join(TD, NAME)
SHOTS = os.path.join(ROOT, "assets", "screenshots")
MARK = "附录 A 补充测试记录"

NEW_SEC7 = (
    "前端静态首页在本环境下返回 200。Vue3 与 ECharts 的页面加载、菜单切换与图表渲染"
    "已由自动化多浏览器回归复核：Edge 146 与 Chrome 157 各在 1366×768、1920×1080 "
    "两种分辨率下覆盖数据看板与刀具管理两个页面，8 条用例全部通过，控制台无脚本异常，"
    "截图见附录 A 图 A-1、图 A-2。业务代码通过 DATABASE_URL 在 SQLite 与 MySQL 之间切换；"
    "本次除 SQLite 路径外，另以 MySQL 8.0.28 独立基准库加真实 HTTP 栈完成接口耗时与 "
    "1/5/10/20 并发补测，结果见附录 A 表 A-2、表 A-3，交付库 tool_wear 未被写入。"
    "新增的 roles 与 wear_images 两张表在功能用例 TC-09 中确认可由识别接口正常写入。"
)

D04_NEW = ("已在 4.3 节补做 1/5/10/20 并发测试；2026-11-22 另以 MySQL 8.0.28 独立基准库 + "
           "真实 HTTP 栈补测（附录 A 表 A-3），成功率 100%，识别接口 20 并发 P95 1006.6 ms")
D05_NEW = ("已于 2026-11-22 补测：真实 HTTP 栈下单张识别 mean 62.46 ms、P95 66.69 ms，"
           "其余接口 mean 3.0～36.65 ms（附录 A 表 A-2）")
D06_ROW = ["D-06", "兼容性测试此前仅有定性结论", "多浏览器适配证据",
           "已补 8 条自动化用例与 8 张真实截图，全部通过（附录 A 表 A-1、图 A-1/A-2）"]


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()[:16]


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


def set_paragraph_text(p, text):
    if not p.runs:
        set_run_font(p.add_run(text), 10.5)
        return
    p.runs[0].text = text
    for r in p.runs[1:]:
        r.text = ""


def set_cell_text(cell, text, font_pt=9, bold=False):
    p = cell.paragraphs[0]
    if p.runs:
        p.runs[0].text = text
        for r in p.runs[1:]:
            r.text = ""
        set_run_font(p.runs[0], font_pt, bold)
    else:
        set_run_font(p.add_run(text), font_pt, bold)


def set_borders(tb):
    tblPr = tb._tbl.tblPr
    if tblPr.find(qn("w:tblBorders")) is not None:
        return
    borders = OxmlElement("w:tblBorders")
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        e = OxmlElement("w:" + edge)
        e.set(qn("w:val"), "single")
        e.set(qn("w:sz"), "6")
        e.set(qn("w:color"), "7F7F7F")
        borders.append(e)
    tblPr.append(borders)


def add_table(doc, headers, rows, font_pt=8.5, widths=None):
    tb = doc.add_table(rows=1 + len(rows), cols=len(headers))
    tb.alignment = WD_TABLE_ALIGNMENT.CENTER
    try:
        tb.style = "Table Grid"
    except Exception:
        pass
    set_borders(tb)
    if widths:
        for i, w in enumerate(widths):
            for cell in tb.columns[i].cells:
                cell.width = Inches(w)
    for j, h in enumerate(headers):
        c = tb.cell(0, j)
        c.text = ""
        c.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
        set_run_font(c.paragraphs[0].add_run(str(h)), font_pt, True)
    for i, row in enumerate(rows, start=1):
        for j, v in enumerate(row):
            c = tb.cell(i, j)
            c.text = ""
            c.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
            set_run_font(c.paragraphs[0].add_run(str(v)), font_pt, False)
    return tb


def caption(doc, text):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(6)
    set_run_font(p.add_run(text), 9)
    return p


def body_para(doc, text, indent=True):
    p = doc.add_paragraph()
    p.paragraph_format.line_spacing = 1.25
    p.paragraph_format.space_after = Pt(6)
    if indent:
        p.paragraph_format.first_line_indent = Pt(21)
    set_run_font(p.add_run(text), 10.5)
    return p


def heading(doc, text, size=12):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(10)
    p.paragraph_format.space_after = Pt(4)
    set_run_font(p.add_run(text), size, True, "黑体")
    return p


def find_para(doc, prefix):
    for p in doc.paragraphs:
        if p.text.strip().startswith(prefix):
            return p
    return None


def find_table_by_first(doc, first_cell):
    for t in doc.tables:
        if t.rows and t.cell(0, 0).text.strip() == first_cell:
            return t
    return None


def build_appendix(doc, comp, real):
    heading(doc, MARK, 14)
    body_para(doc, "本附录记录 2026-11-22 补充完成的浏览器兼容性回归与真实网络 + MySQL 环境补测，"
                   "作为第 7 节与表 9 遗留事项的补充证据。新增结果单独存放，不改写第 4 节既有的"
                   "进程内耗时与并发数值，两类口径不可相减或互相替代。")

    heading(doc, "A.1 浏览器兼容性回归", 12)
    body_para(doc, "方法：以 Chrome DevTools Protocol 控制 headless 浏览器，先同源导航，"
                   "把登录令牌写入本地存储后重新加载建立登录态，点击左侧菜单切换页面，"
                   "按视口分辨率截图；用例判定依据菜单元素、页面关键字、图表画布或表格、"
                   "横向溢出、控制台异常与截图字节数。测试时前端依赖 unpkg CDN 在线加载。")
    rows = []
    for c in comp["cases"]:
        a = c.get("actual", {})
        rows.append([
            c["id"], c["browser"] + " " + str(c.get("browser_version", "")).split("/")[-1],
            c["viewport"], c["page"],
            "菜单 %s / 图 %s / 表 %s" % (a.get("menus"), a.get("canvas"), a.get("tables")),
            "%d" % len(a.get("console_errors", [])),
            c["result"],
        ])
    add_table(doc, ["用例", "浏览器", "分辨率", "页面", "DOM 实测", "脚本异常", "结果"],
              rows, 8.5, [0.95, 1.35, 0.85, 0.85, 1.55, 0.7, 0.55])
    caption(doc, "表 A-1 浏览器兼容性用例与结果（8 条，截图见 assets/screenshots/）")
    body_para(doc, "共 %d 条用例，通过 %d 条。两款浏览器在两种分辨率下均能正常建立登录态、"
                   "渲染看板图表与刀具表格，页面无横向溢出、控制台无脚本异常；"
                   "覆盖率为 Chromium 内核两款，Firefox 与移动端浏览器未纳入本次环境。"
                   % (comp["total"], comp["passed"]))

    for shot, cap in (("compat_edge_1366x768_dashboard.png",
                       "图 A-1 Edge 146 / 1366×768 数据看板（真实截图）"),
                      ("compat_chrome_1920x1080_tools.png",
                       "图 A-2 Chrome 157 / 1920×1080 刀具管理（真实截图）")):
        path = os.path.join(SHOTS, shot)
        if os.path.exists(path):
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.add_run().add_picture(path, width=Inches(5.6))
            caption(doc, cap)

    heading(doc, "A.2 真实网络栈与 MySQL 环境补测", 12)
    body_para(doc, "方法：httpx 经真实 HTTP/1.1 访问 uvicorn，服务端连接 MySQL 8.0.28 "
                   "独立基准库（seed 初始化，补测完成后删除），不采用进程内 TestClient；"
                   "每组测量前预热一次以排除权重加载与首次导入开销，并发用固定信号量"
                   "维持在途请求数。交付库 tool_wear 全程未被写入。")
    rows = []
    for x in real["serial"]:
        rows.append([x["path"], x["label"], x["samples"], x["mean_ms"],
                     x["p50_ms"], x["p95_ms"], x["max_ms"], x["server_errors"]])
    add_table(doc, ["接口", "说明", "样本", "平均", "P50", "P95", "最大", "错误"],
              rows, 8.5, [1.95, 1.95, 0.5, 0.65, 0.65, 0.65, 0.65, 0.5])
    caption(doc, "表 A-2 串行接口耗时（MySQL 8.0.28 + 真实 HTTP，单位：ms）")

    rows = []
    for group in (real["recognize_only"], real["mixed_workload"]):
        for x in group:
            rows.append([x["scenario"].split("（")[0], x["concurrency"], x["total_requests"],
                         "%.1f%%" % (x["success_rate"] * 100), x["throughput_rps"],
                         x["latency_p50_ms"], x["latency_p95_ms"], x["latency_max_ms"]])
    add_table(doc, ["场景", "并发", "请求数", "成功率", "吞吐(req/s)", "P50", "P95", "最大"],
              rows, 8.5, [1.5, 0.55, 0.65, 0.7, 1.0, 0.6, 0.6, 0.6])
    caption(doc, "表 A-3 并发访问结果（MySQL 8.0.28 + 真实 HTTP）")
    body_para(doc, "口径说明：表 A-2、表 A-3 与第 4 节表 3、表 4 的测量方式不同——前者经过真实"
                   "网络栈与 MySQL，后者为进程内 ASGI + 临时 SQLite。两组数值分别真实，"
                   "但不可相减或互相替代；交付材料引用时须同时给出环境，避免把网络与数据库"
                   "开销误算为业务逻辑开销。补测中所有档位成功率均为 100%，未出现服务端错误。")


def do_report():
    outdir = os.environ.get("OUTDIR")
    if outdir:
        os.makedirs(outdir, exist_ok=True)
        path = os.path.join(outdir, NAME)
        if os.path.exists(path) and find_para(Document(path), MARK):
            print("[演练] 副本已含附录 A，不再复制原件（检验幂等）")
        else:
            shutil.copy2(SRC, path)
            print("[演练] 从原件复制到", path, "sha", sha(SRC))
    else:
        path = SRC
        if find_para(Document(SRC), MARK):
            print("正式文件已含附录 A，整段跳过（幂等，不产生多余备份）")
            return
        ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        bak = SRC + ".bak_ops_" + ts
        shutil.copy2(SRC, bak)
        print("[正式] 执行前备份", os.path.basename(bak))
        print("  原件 sha", sha(SRC), "备份 sha", sha(bak), "一致:", sha(SRC) == sha(bak))

    comp = json.load(open(os.path.join(ROOT, "tests", "compatibility_result.json"), encoding="utf-8"))
    real = json.load(open(os.path.join(ROOT, "tests", "real_http_result.json"), encoding="utf-8"))

    doc = Document(path)
    if find_para(doc, MARK):
        print("已含附录 A，跳过")
        return

    # 1) 修订第 7 节正文
    p7 = find_para(doc, "前端静态首页在本环境下返回 200")
    if p7 is None:
        raise SystemExit("未找到第 7 节正文，终止")
    set_paragraph_text(p7, NEW_SEC7)

    # 2) 更新表 9 遗留清单
    t9 = None
    for t in doc.tables:
        if t.rows and t.cell(0, 0).text.strip() == "编号" and len(t.rows) >= 5 \
                and t.cell(1, 0).text.strip() == "D-01":
            t9 = t
            break
    if t9 is None:
        raise SystemExit("未找到遗留事项清单表，终止")
    for row in t9.rows:
        code = row.cells[0].text.strip()
        if code == "D-04":
            set_cell_text(row.cells[3], D04_NEW, 9)
        elif code == "D-05":
            set_cell_text(row.cells[3], D05_NEW, 9)
    if not any(r.cells[0].text.strip() == "D-06" for r in t9.rows):
        r = t9.add_row()
        for j, v in enumerate(D06_ROW):
            set_cell_text(r.cells[j], v, 9)

    # 3) 文末追加附录 A
    build_appendix(doc, comp, real)
    doc.save(path)
    print("已写入", path)

    chk = Document(path)
    print("结构：段落", len(chk.paragraphs), "表", len(chk.tables), "图", len(chk.inline_shapes))
    print("附录存在:", find_para(chk, MARK) is not None)
    print("D-06 存在:", any(r.cells[0].text.strip() == "D-06"
                          for t in chk.tables for r in t.rows))
    p7c = find_para(chk, "前端静态首页")
    stale = ("本次未做自动化多浏览器回归", "本次测试只覆盖 SQLite 路径")
    print("第7节已更新:", bool(p7c) and all(k not in p7c.text for k in stale))


if __name__ == "__main__":
    do_report()
