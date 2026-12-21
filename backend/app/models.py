from sqlalchemy import Column, Integer, String, Float, DateTime, ForeignKey, Text
from sqlalchemy.sql import func
from .database import Base
from .config import DEFAULT_T0_MIN


class User(Base):
    __tablename__ = "users"
    id = Column(Integer, primary_key=True)
    username = Column(String(64), unique=True, nullable=False, index=True)
    password_hash = Column(String(256), nullable=False)
    role = Column(String(16), default="operator")  # admin / operator
    created_at = Column(DateTime, server_default=func.now())


class Tool(Base):
    __tablename__ = "tools"
    id = Column(Integer, primary_key=True)
    code = Column(String(64), unique=True, nullable=False, index=True)  # 刀具编号
    type = Column(String(64))          # 铣刀/车刀/钻头等
    spec = Column(String(128))         # 规格
    material = Column(String(64), default="硬质合金")
    entry_date = Column(String(32))    # 入库时间
    rated_life_min = Column(Float, default=DEFAULT_T0_MIN)   # 额定寿命 T0，分钟；基准值统一取自 config.DEFAULT_T0_MIN
    status = Column(String(16), default="在用")    # 在用/待更换/已报废
    created_at = Column(DateTime, server_default=func.now())


class MachiningRecord(Base):
    __tablename__ = "machining_records"
    id = Column(Integer, primary_key=True)
    tool_id = Column(Integer, ForeignKey("tools.id"), index=True)
    cutting_speed = Column(Float)   # 切削速度 v (m/min)
    feed_rate = Column(Float)       # 进给量 f (mm/r)
    cutting_depth = Column(Float)   # 切削深度 ap (mm)
    duration_min = Column(Float)    # 加工时长 (min)
    wear_vb = Column(Float)         # 人工测量后刀面磨损量 VB (mm)
    image_path = Column(String(256))  # 磨损图片路径
    created_at = Column(DateTime, server_default=func.now())


class Prediction(Base):
    __tablename__ = "predictions"
    id = Column(Integer, primary_key=True)
    tool_id = Column(Integer, ForeignKey("tools.id"), index=True)
    record_id = Column(Integer, ForeignKey("machining_records.id"), nullable=True)
    image_path = Column(String(256))
    wear_level = Column(String(16))     # 轻微/中等/严重
    confidence = Column(Float)
    model_name = Column(String(32), default="resnet18")
    created_at = Column(DateTime, server_default=func.now())


class Alert(Base):
    __tablename__ = "alerts"
    id = Column(Integer, primary_key=True)
    tool_id = Column(Integer, ForeignKey("tools.id"), index=True)
    reason = Column(String(256))
    level = Column(String(16), default="warning")  # warning / critical
    status = Column(String(16), default="未处理")   # 未处理/已处理
    created_at = Column(DateTime, server_default=func.now())


class Role(Base):
    """角色字典表：集中维护角色名称与权限说明，与 users.role 的取值对应。"""
    __tablename__ = "roles"
    id = Column(Integer, primary_key=True)
    code = Column(String(32), unique=True, nullable=False, index=True)  # admin / operator
    name = Column(String(32), nullable=False)
    description = Column(String(256))
    created_at = Column(DateTime, server_default=func.now())


class WearImage(Base):
    """磨损图片登记表：图片本体留在上传目录，这里只登记路径与关联关系。"""
    __tablename__ = "wear_images"
    id = Column(Integer, primary_key=True)
    tool_id = Column(Integer, ForeignKey("tools.id"), index=True)
    record_id = Column(Integer, ForeignKey("machining_records.id"), nullable=True)
    prediction_id = Column(Integer, ForeignKey("predictions.id"), nullable=True)
    file_path = Column(String(256), nullable=False)
    source = Column(String(32), default="upload")  # upload / record / prediction
    wear_level = Column(String(16))
    created_at = Column(DateTime, server_default=func.now())
