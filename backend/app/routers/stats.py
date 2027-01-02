from typing import Optional
from fastapi import APIRouter, Body, Depends
from sqlalchemy.orm import Session
from ..database import get_db
from ..models import Tool, Alert, MachiningRecord, Prediction
from .auth import current_user
from ..services.life_calc import tool_life_summary
from ..services.ml_baseline import train_baselines
from ..services.recognition_pipeline import get_pipeline_telemetry
from ..config import TAYLOR_N, BASE_SPEED_V0, LIFE_ALERT_RATIO

router = APIRouter(prefix="/api", tags=["stats"])


@router.get("/dashboard")
def dashboard(db: Session = Depends(get_db), u=Depends(current_user)):
    tools = db.query(Tool).all()
    lives = [tool_life_summary(db, t) for t in tools]
    return {
        "tool_total": len(tools),
        "alert_unresolved": db.query(Alert).filter(Alert.status == "未处理").count(),
        "record_total": db.query(MachiningRecord).count(),
        "prediction_total": db.query(Prediction).count(),
        "status_dist": _count_by(tools, "status"),
        "type_dist": _count_by(tools, "type"),
        "life_overview": [{"code": l["code"], "remaining_ratio": l["remaining_ratio"],
                           "remaining_min": l["remaining_min"], "used_min": l["used_min"]}
                          for l in lives],
        "constants": {"taylor_n": TAYLOR_N, "base_speed_v0": BASE_SPEED_V0,
                      "alert_ratio": LIFE_ALERT_RATIO},
    }


def _count_by(items, attr):
    out = {}
    for it in items:
        k = getattr(it, attr) or "未分类"
        out[k] = out.get(k, 0) + 1
    return [{"name": k, "value": v} for k, v in out.items()]


@router.get("/trend/{tool_id}")
def wear_trend(tool_id: int, db: Session = Depends(get_db), u=Depends(current_user)):
    rows = (db.query(MachiningRecord).filter(MachiningRecord.tool_id == tool_id)
            .order_by(MachiningRecord.created_at, MachiningRecord.id).all())
    cum = 0.0
    points = []
    for r in rows:
        cum += r.duration_min or 0
        points.append({"cum_min": round(cum, 2), "wear_vb": r.wear_vb,
                       "speed": r.cutting_speed, "date": str(r.created_at)[:19]})
    return points


@router.get("/alerts")
def list_alerts(db: Session = Depends(get_db), u=Depends(current_user)):
    rows = db.query(Alert).order_by(Alert.id.desc()).all()
    tids = {a.tool_id for a in rows if a.tool_id is not None}
    code_map = ({t.id: t.code for t in db.query(Tool.id, Tool.code).filter(Tool.id.in_(tids)).all()}
                if tids else {})
    return [{"id": a.id, "tool_id": a.tool_id,
             "tool_code": code_map.get(a.tool_id, "?"),
             "reason": a.reason, "level": a.level, "status": a.status,
             "created_at": str(a.created_at)} for a in rows]


@router.post("/alerts/{alert_id}/resolve")
def resolve_alert(
    alert_id: int,
    payload: Optional[dict] = Body(default=None),
    db: Session = Depends(get_db),
    u=Depends(current_user),
):
    a = db.query(Alert).get(alert_id)
    tool_status = None
    if a:
        a.status = "已处理"
        action = (payload or {}).get("action")
        if action in ("retire", "restore") and a.tool_id is not None:
            t = db.query(Tool).get(a.tool_id)
            if t:
                if action == "retire":
                    t.status = "已报废"
                elif action == "restore" and t.status != "已报废":
                    other_open = (
                        db.query(Alert)
                        .filter(Alert.tool_id == a.tool_id, Alert.id != a.id, Alert.status == "未处理")
                        .first()
                    )
                    if not other_open:
                        t.status = "在用"
                tool_status = t.status
        db.commit()
    return {"ok": True, "tool_status": tool_status}


@router.get("/ml-compare")
def ml_compare(db: Session = Depends(get_db), u=Depends(current_user)):
    """跑一遍 sklearn 对照模型，返回回归与分类指标。"""
    return train_baselines(db)


@router.get("/pipeline-metrics")
def pipeline_metrics(u=Depends(current_user)):
    """返回最近滚动窗口（200 次）的三层识别管道路由分布、降级率与分阶段延迟指标。"""
    return get_pipeline_telemetry()
