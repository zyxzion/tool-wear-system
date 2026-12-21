"""补齐开题 3.3 约定的两张表，并回填已有数据。

默认操作 SQLite 开发库；切换到 MySQL 只需设置 DATABASE_URL 环境变量：

    set DATABASE_URL=mysql+pymysql://<应用账户>:<口令>@127.0.0.1:3306/tool_wear
    python scripts/migrate_add_tables.py

真实连接串放在本地 backend/deploy.local.bat 或环境变量中，不要写入交付文档。

脚本可重复执行：已存在的表不会重建，已登记的角色与图片不会重复插入。
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "backend"))

from app.database import Base, engine, SessionLocal  # noqa: E402
from app.models import (User, Role, Tool, MachiningRecord,  # noqa: E402
                        Prediction, WearImage, Alert)

ROLE_DICT = {
    "admin": ("管理员", "可管理刀具信息与账户，拥有全部写操作权限"),
    "operator": ("操作员", "可录入加工记录、上传磨损图片并查看预警"),
}


def ensure_tables():
    """create_all 只补齐缺失的表，对既有表与数据无副作用。"""
    Base.metadata.create_all(engine)
    names = [t for t in Base.metadata.tables]
    print("已登记的表：", ", ".join(names))
    return names


def backfill_roles(db):
    codes = {row[0] for row in db.query(User.role).distinct() if row[0]}
    codes |= set(ROLE_DICT)
    added = 0
    for code in sorted(codes):
        if db.query(Role).filter(Role.code == code).first():
            continue
        name, desc = ROLE_DICT.get(code, (code, "由用户表既有取值迁移"))
        db.add(Role(code=code, name=name, description=desc))
        added += 1
    db.commit()
    return added


def backfill_images(db):
    """把 machining_records / predictions 中已有的图片路径登记进 wear_images。

    同一路径可能同时被加工记录与识别结果引用，按路径去重，优先保留
    识别结果自带的磨损等级与预测关联。
    """
    existing = {row[0] for row in db.query(WearImage.file_path).all()}
    candidates = []
    for p in db.query(Prediction).all():
        if p.image_path:
            candidates.append((p.tool_id, p.record_id, p.id,
                               p.image_path, "prediction", p.wear_level))
    for r in db.query(MachiningRecord).all():
        if r.image_path:
            candidates.append((r.tool_id, r.id, None,
                               r.image_path, "record", None))
    added, seen = 0, set()
    for tool_id, record_id, prediction_id, path, source, level in candidates:
        if path in existing or path in seen:
            continue
        seen.add(path)
        db.add(WearImage(tool_id=tool_id, record_id=record_id,
                         prediction_id=prediction_id, file_path=path,
                         source=source, wear_level=level))
        added += 1
    db.commit()
    return added


def main():
    ensure_tables()
    db = SessionLocal()
    try:
        n_role = backfill_roles(db)
        n_img = backfill_images(db)
        print(f"回填完成：新增角色 {n_role} 条、图片登记 {n_img} 条")
        for cls in (User, Role, Tool, MachiningRecord, WearImage, Prediction, Alert):
            print(f"  {cls.__tablename__:>20s}: {db.query(cls).count()} 条")
    finally:
        db.close()


if __name__ == "__main__":
    main()
