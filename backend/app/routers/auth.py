from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session
from ..database import get_db
from ..models import User
from ..schemas import LoginIn, RegisterIn
from ..security import hash_password, verify_password, create_token, parse_token
from fastapi import Header

router = APIRouter(prefix="/api/auth", tags=["auth"])


@router.post("/register")
def register(body: RegisterIn, db: Session = Depends(get_db)):
    if db.query(User).filter(User.username == body.username).first():
        raise HTTPException(400, "用户名已存在")
    if body.role == "admin" and db.query(User).filter(User.role == "admin").count() > 0:
        raise HTTPException(403, "管理员账户已存在，仅首个账户可注册为管理员")
    if db.query(User).count() == 0:
        body.role = "admin"  # 首个用户自动成为管理员
    u = User(username=body.username, password_hash=hash_password(body.password), role=body.role)
    db.add(u); db.commit(); db.refresh(u)
    return {"id": u.id, "username": u.username, "role": u.role}


@router.post("/login")
def login(body: LoginIn, db: Session = Depends(get_db)):
    u = db.query(User).filter(User.username == body.username).first()
    if not u or not verify_password(body.password, u.password_hash):
        raise HTTPException(401, "用户名或密码错误")
    return {"token": create_token(u.id, u.username, u.role),
            "username": u.username, "role": u.role}


def current_user(authorization: str = Header(None), db: Session = Depends(get_db)):
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(401, "未登录")
    payload = parse_token(authorization[7:])
    if not payload:
        raise HTTPException(401, "登录已过期")
    u = db.query(User).get(payload["uid"])
    if not u:
        raise HTTPException(401, "用户不存在")
    return u


def require_admin(u: User = Depends(current_user)):
    if u.role != "admin":
        raise HTTPException(403, "需要管理员权限")
    return u
