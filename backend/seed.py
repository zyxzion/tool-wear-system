"""写入演示用的账户、刀具和加工记录，让系统一启动就有数据可看。

演示账户口令**不以明文出现在源码与交付文档中**：默认口令以固定盐 PBKDF2
哈希内置（仅用于本地演示），登录校验走 security.verify_password。
首次部署必须用环境变量覆盖：
    SEED_ADMIN_PASSWORD / SEED_OPERATOR_PASSWORD
"""
import os
import random
from app.database import SessionLocal, Base, engine
from app.models import User, Tool, MachiningRecord, Role
from app.security import hash_password

# 默认演示口令的 PBKDF2 哈希（salt$digest），避免明文凭据进入仓库
DEMO_ADMIN_HASH = "64697368655f61646d696e$d5183a70bbe61659f13248a6c33dea68771d7604f7beb852619f18f8a621ccd3"
DEMO_OPERATOR_HASH = "64697368655f6f706572$71c53f8597f27a2978077adacfe10a443ce391550ba94b964dfb6c4eeb7f7e0b"


def _demo_hash(env_key, default_hash):
    pwd = os.environ.get(env_key)
    return hash_password(pwd) if pwd else default_hash

random.seed(42)

def run():
    Base.metadata.create_all(engine)
    db = SessionLocal()
    if db.query(User).count() == 0:
        db.add_all([
            User(username="admin",
                 password_hash=_demo_hash("SEED_ADMIN_PASSWORD", DEMO_ADMIN_HASH),
                 role="admin"),
            User(username="operator",
                 password_hash=_demo_hash("SEED_OPERATOR_PASSWORD", DEMO_OPERATOR_HASH),
                 role="operator"),
        ])
    if db.query(Role).count() == 0:
        db.add_all([
            Role(code="admin", name="管理员", description="可管理刀具信息与账户，拥有全部写操作权限"),
            Role(code="operator", name="操作员", description="可录入加工记录、上传磨损图片并查看预警"),
        ])
    if db.query(Tool).count() == 0:
        tools = [
            Tool(code="T-MILL-01", type="铣刀", spec="Φ10 四刃立铣刀", entry_date="2026-09-01", rated_life_min=90),
            Tool(code="T-MILL-02", type="铣刀", spec="Φ12 球头铣刀", entry_date="2026-09-05", rated_life_min=90),
            Tool(code="T-TURN-01", type="车刀", spec="CNMG120408", entry_date="2026-09-10", rated_life_min=60),
            Tool(code="T-DRILL-01", type="钻头", spec="Φ8 麻花钻", entry_date="2026-10-08", rated_life_min=45),
        ]
        db.add_all(tools); db.flush()
        for t in tools:
            n = random.randint(4, 9)
            for _ in range(n):
                db.add(MachiningRecord(
                    tool_id=t.id,
                    cutting_speed=round(random.uniform(120, 220), 1),
                    feed_rate=round(random.uniform(0.1, 0.3), 3),
                    cutting_depth=round(random.uniform(0.5, 2.0), 2),
                    duration_min=round(random.uniform(3, 12), 1),
                    wear_vb=round(random.uniform(0.05, 0.42), 3),
                ))
    db.commit(); db.close()
    print("seed done：演示账户已初始化（口令可用 SEED_ADMIN_PASSWORD / SEED_OPERATOR_PASSWORD 覆盖）")


if __name__ == "__main__":
    run()
