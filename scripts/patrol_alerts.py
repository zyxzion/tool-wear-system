# -*- coding: utf-8 -*-
"""离线换刀巡检：定时遍历全部刀具，按与在线接口一致的双通道判据补发预警。

用途
----
后端接口只在「录入加工记录」或「上传磨损图片」时顺带检查预警，若数据在两次
操作之间自然劣化（或由外部系统导入），没有触发点就不会产生预警。本脚本供
Windows 计划任务 / cron 定时调用，补齐「无定时巡检」这一环节，不需要常驻服务。

判据（与 backend/app/routers/records.py::_check_alerts 完全一致）
    1. 剩余寿命额度低于 LIFE_ALERT_RATIO；
    2. 人工测量后刀面磨损量 VB >= 0.30 mm（ISO 3685 磨钝标准）。
同一把刀已有未处理预警时不重复发。

运行
----
    python scripts/patrol_alerts.py --dry-run          # 只检查，不写库
    python scripts/patrol_alerts.py --out tests/patrol_result.json
    # MySQL 环境先设 DATABASE_URL；默认使用 config.DATABASE_URL（SQLite）
    # 计划任务示例（Windows，每天 08:00）：
    #   schtasks /Create /TN "刀具寿命巡检" /TR "python scripts/patrol_alerts.py" /SC DAILY /ST 08:00

注意：结果 JSON 不记录 DATABASE_URL 原文，避免把数据库口令写进交付物。
"""
import argparse
import json
import os
import sys
from datetime import datetime

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "backend"))

from app.database import engine, SessionLocal  # noqa: E402
from app.models import Tool, Alert  # noqa: E402
from app.services.life_calc import tool_life_summary  # noqa: E402
from app.routers.records import _check_alerts  # noqa: E402
from app.config import LIFE_ALERT_RATIO, DEFAULT_T0_MIN  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description="离线换刀巡检")
    ap.add_argument("--dry-run", action="store_true", help="只检查不写库")
    ap.add_argument("--out", default=None, help="可选：把巡检结果写成 JSON")
    args = ap.parse_args()

    db = SessionLocal()
    try:
        alerts_before = db.query(Alert).filter(Alert.status == "未处理").count()
        tools = db.query(Tool).order_by(Tool.id).all()
        rows = []
        for t in tools:
            life = tool_life_summary(db, t)
            need = bool(life["low_life"] or life["severe_wear"])
            channels = []
            if life["low_life"]:
                channels.append("剩余寿命额度低于阈值")
            if life["severe_wear"]:
                channels.append("人工测量 VB>=0.30 mm")
            if not args.dry_run:
                _check_alerts(db, t.id)
            rows.append({
                "tool_id": t.id, "code": t.code,
                "remaining_ratio": life["remaining_ratio"],
                "latest_vb": life["latest_vb"],
                "need_alert": need,
                "channels": channels,
                "status": t.status,
            })
        alerts_after = db.query(Alert).filter(Alert.status == "未处理").count()
    finally:
        db.close()

    result = {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "mode": "dry-run（只读，不写库）" if args.dry_run else "正式巡检（写入预警）",
        "dialect": engine.dialect.name,
        "database_url_recorded": False,
        "criteria": {
            "life_alert_ratio": LIFE_ALERT_RATIO,
            "vb_blunt_mm": 0.30,
            "default_t0_min": DEFAULT_T0_MIN,
        },
        "tool_count": len(rows),
        "need_alert_count": sum(1 for r in rows if r["need_alert"]),
        "unresolved_alerts_before": alerts_before,
        "unresolved_alerts_after": alerts_after,
        "new_alerts": max(0, alerts_after - alerts_before),
        "tools": rows,
    }
    text = json.dumps(result, ensure_ascii=False, indent=2)
    print(text)
    if args.out:
        out = args.out if os.path.isabs(args.out) else os.path.join(ROOT, args.out)
        os.makedirs(os.path.dirname(out), exist_ok=True)
        with open(out, "w", encoding="utf-8") as f:
            f.write(text)
        print("\n已写出", out)


if __name__ == "__main__":
    main()
