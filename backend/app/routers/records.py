import os, re, time, uuid
from io import BytesIO
from fastapi import APIRouter, Depends, HTTPException, UploadFile, File, Form
from PIL import Image
from sqlalchemy.orm import Session
from ..database import get_db
from ..models import MachiningRecord, Tool, Prediction, Alert, WearImage
from ..schemas import RecordIn
from .auth import current_user
from ..config import MAX_UPLOAD_BYTES, UPLOAD_DIR
from ..services.recognition_pipeline import predict_image
from ..services.life_calc import tool_life_summary

ALLOWED_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

router = APIRouter(prefix="/api/records", tags=["records"])


def _validate_and_read_image(upload: UploadFile):
    raw_name = os.path.basename(upload.filename or "")
    ext = os.path.splitext(raw_name)[1].lower()
    if ext not in ALLOWED_IMAGE_EXTS:
        raise HTTPException(400, "仅支持 jpg/jpeg/png/bmp/webp 图像文件")
    safe_name = re.sub(r"[^A-Za-z0-9._\-\u4e00-\u9fff]", "_", raw_name)

    data = upload.file.read(MAX_UPLOAD_BYTES + 1)
    if not data:
        raise HTTPException(400, "上传文件为空")
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, "上传图片超过大小限制")
    try:
        with Image.open(BytesIO(data)) as im:
            im.verify()
    except Exception:
        raise HTTPException(400, "无效或已损坏的图像文件")
    return safe_name, data


def _out(r: MachiningRecord):
    d = {c.name: getattr(r, c.name) for c in r.__table__.columns}
    d["created_at"] = str(d["created_at"])
    return d


@router.get("")
def list_records(tool_id: int = None, db: Session = Depends(get_db), u=Depends(current_user)):
    q = db.query(MachiningRecord)
    if tool_id: q = q.filter(MachiningRecord.tool_id == tool_id)
    return [_out(r) for r in q.order_by(MachiningRecord.created_at.desc(), MachiningRecord.id.desc()).all()]


@router.post("")
def create_record(body: RecordIn, db: Session = Depends(get_db), u=Depends(current_user)):
    if not db.query(Tool).get(body.tool_id): raise HTTPException(404, "刀具不存在")
    r = MachiningRecord(**body.model_dump())
    db.add(r); db.commit(); db.refresh(r)
    _check_alerts(db, body.tool_id)
    return _out(r)


@router.post("/upload-image")
def upload_image(tool_id: int = Form(...), record_id: int = Form(None),
                 file: UploadFile = File(...),
                 work_file: UploadFile = File(None),
                 db: Session = Depends(get_db), u=Depends(current_user)):
    """上传磨损图片（可选附带工件表面图），先校验格式与大小，落盘后走三层自动降级管道；严重时同步预警。"""
    tool = db.query(Tool).get(tool_id)
    if not tool:
        raise HTTPException(404, "刀具不存在")
    rec = None
    if record_id is not None:
        rec = db.query(MachiningRecord).get(record_id)
        if not rec or rec.tool_id != tool_id:
            raise HTTPException(404, "关联加工记录不存在或不属于该刀具")

    safe_name, data = _validate_and_read_image(file)
    work_parsed = _validate_and_read_image(work_file) if work_file is not None else None

    os.makedirs(UPLOAD_DIR, exist_ok=True)
    ts_tag = f"{int(time.time()*1000)}_{uuid.uuid4().hex[:6]}"
    fpath = os.path.join(UPLOAD_DIR, f"{ts_tag}_{safe_name}")
    with open(fpath, "wb") as f:
        f.write(data)

    work_fpath = None
    if work_parsed is not None:
        work_safe, work_data = work_parsed
        work_fpath = os.path.join(UPLOAD_DIR, f"{ts_tag}_work_{work_safe}")
        with open(work_fpath, "wb") as f:
            f.write(work_data)

    pred = predict_image(fpath) if work_fpath is None else predict_image(fpath, work_path=work_fpath)
    p = Prediction(tool_id=tool_id, record_id=record_id, image_path=fpath,
                   wear_level=pred["wear_level"], confidence=pred["confidence"],
                   model_name=pred["model"])
    db.add(p)
    db.flush()  # 取到 prediction 主键，供图片登记表建立关联
    db.add(WearImage(tool_id=tool_id, record_id=record_id,
                     prediction_id=p.id, file_path=fpath,
                     source="upload", wear_level=pred["wear_level"]))
    if rec:
        rec.image_path = fpath
    if pred["wear_level"] == "严重":
        if tool.status != "已报废":
            tool.status = "待更换"
        dup = db.query(Alert).filter(Alert.tool_id == tool_id, Alert.status == "未处理").count()
        if not dup:
            reason = f"图像识别判定磨损等级为「严重」（置信度 {pred['confidence']}），建议立即更换刀具"
            if pred.get("need_review"):
                reason += "（置信度低于阈值，请人工复核确认）"
            db.add(Alert(tool_id=tool_id, level="critical", reason=reason))
    db.commit()
    _check_alerts(db, tool_id)
    return {"image_path": fpath, "work_image_path": work_fpath, "prediction": pred}


def _check_alerts(db, tool_id: int):
    """双通道换刀预警：剩余寿命额度低于阈值，或人工测量 VB≥0.30 mm。

    判据与 scripts/evaluate_alerts.py 的考核口径保持一致（额度 + 人工 VB）；
    CNN 判定为「严重」的预警在 upload_image 中单独生成，三路共用同一张 alerts 表。
    同一把刀已有未处理预警时不重复发。
    """
    tool = db.query(Tool).get(tool_id)
    if not tool: return
    life = tool_life_summary(db, tool)
    dup = db.query(Alert).filter(Alert.tool_id == tool_id, Alert.status == "未处理").count()
    triggers = []
    if life["low_life"]:
        triggers.append(f"剩余寿命额度 {life['remaining_min']} min（{life['remaining_ratio']*100:.1f}%），低于阈值")
    if life["severe_wear"]:
        triggers.append(f"人工测量后刀面磨损量 VB {life['latest_vb']:.3f} mm ≥ 0.30 mm（ISO 3685 磨钝标准）")
    if triggers and not dup:
        db.add(Alert(tool_id=tool_id, level="warning",
                     reason="；".join(triggers) + "，请安排换刀"))
        tool.status = "待更换"
        db.commit()
