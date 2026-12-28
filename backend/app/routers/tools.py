from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session
from ..database import get_db
from ..models import Tool, MachiningRecord, Prediction, Alert, WearImage
from ..schemas import ToolIn, ToolUpdate
from .auth import current_user, require_admin
from ..services.life_calc import tool_life_summary

router = APIRouter(prefix="/api/tools", tags=["tools"])


def _out(t: Tool, db):
    d = {c.name: getattr(t, c.name) for c in t.__table__.columns}
    d["created_at"] = str(d["created_at"])
    d["life"] = tool_life_summary(db, t)
    return d


@router.get("")
def list_tools(type: str = None, status: str = None,
               db: Session = Depends(get_db), u=Depends(current_user)):
    q = db.query(Tool)
    if type: q = q.filter(Tool.type == type)
    if status: q = q.filter(Tool.status == status)
    return [_out(t, db) for t in q.order_by(Tool.id).all()]


@router.post("")
def create_tool(body: ToolIn, db: Session = Depends(get_db), u=Depends(require_admin)):
    if db.query(Tool).filter(Tool.code == body.code).first():
        raise HTTPException(400, "刀具编号已存在")
    t = Tool(**body.model_dump())
    db.add(t); db.commit(); db.refresh(t)
    return _out(t, db)


@router.put("/{tool_id}")
def update_tool(tool_id: int, body: ToolUpdate, db: Session = Depends(get_db), u=Depends(require_admin)):
    t = db.query(Tool).get(tool_id)
    if not t: raise HTTPException(404, "刀具不存在")
    data = body.model_dump(exclude_unset=True)
    if "code" in data and (data["code"] is None or not str(data["code"]).strip()):
        raise HTTPException(400, "刀具编号不能为空")
    if "rated_life_min" in data and (data["rated_life_min"] is None or data["rated_life_min"] <= 0):
        raise HTTPException(400, "额定寿命必须大于 0")
    if "code" in data and data["code"] != t.code \
            and db.query(Tool).filter(Tool.code == data["code"]).first():
        raise HTTPException(400, "刀具编号已存在")
    for k, v in data.items(): setattr(t, k, v)
    db.commit()
    return _out(t, db)


@router.delete("/{tool_id}")
def delete_tool(tool_id: int, db: Session = Depends(get_db), u=Depends(require_admin)):
    t = db.query(Tool).get(tool_id)
    if not t: raise HTTPException(404, "刀具不存在")
    for mdl in (MachiningRecord, Prediction, Alert, WearImage):
        if db.query(mdl).filter(mdl.tool_id == tool_id).first():
            msg = (
                "仅无任何加工/识别/预警记录的新建或误录刀具允许删除；该刀具已有历史记录，为保证质量追溯已保留在「已报废归档」中"
                if t.status == "已报废"
                else "仅无任何加工/识别/预警记录的新建或误录刀具允许删除；该刀具已有历史记录，请改为「已报废」归档代替删除"
            )
            raise HTTPException(400, msg)
    db.delete(t); db.commit()
    return {"deleted": tool_id}
