"""泰勒寿命方程的机理定额核算（白箱模型）。

v·T^n = C。以基准速度 v0 下的额定寿命 T0 为基准，实际切削速度 v 对应
修正寿命 T = T0·(v0/v)^(1/n)；剩余额度 R = T - Σti，ti 为各次加工时长。
"""
from ..config import TAYLOR_N, BASE_SPEED_V0, LIFE_ALERT_RATIO


def corrected_life(rated_life_min: float, cutting_speed: float,
                   v0: float = BASE_SPEED_V0, n: float = TAYLOR_N) -> float:
    """把额定寿命从 v0 工况折算到实际切削速度下。"""
    if cutting_speed <= 0:
        return rated_life_min
    return rated_life_min * (v0 / cutting_speed) ** (1.0 / n)


def tool_life_summary(db, tool) -> dict:
    """汇总一把刀的寿命状态：累计工时、修正寿命、剩余额度与预警标志。"""
    from ..models import MachiningRecord
    records = (db.query(MachiningRecord)
               .filter(MachiningRecord.tool_id == tool.id)
               .order_by(MachiningRecord.created_at, MachiningRecord.id).all())
    used_min = sum(r.duration_min or 0 for r in records)
    speeds = [r.cutting_speed for r in records if r.cutting_speed]
    avg_speed = sum(speeds) / len(speeds) if speeds else BASE_SPEED_V0
    T = corrected_life(tool.rated_life_min, avg_speed)
    R = max(T - used_min, 0.0)
    ratio = R / T if T > 0 else 0.0
    latest_vb = next((r.wear_vb for r in reversed(records) if r.wear_vb is not None), None)
    return {
        "tool_id": tool.id, "code": tool.code,
        "used_min": round(used_min, 2),
        "corrected_life_min": round(T, 2),
        "remaining_min": round(R, 2),
        "remaining_ratio": round(ratio, 4),
        "avg_speed": round(avg_speed, 2),
        "record_count": len(records),
        "latest_vb": latest_vb,
        "low_life": ratio < LIFE_ALERT_RATIO,
        "severe_wear": latest_vb is not None and latest_vb >= 0.3,
    }
