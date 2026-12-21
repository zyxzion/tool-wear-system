from pydantic import BaseModel, Field, field_validator
from typing import Literal, Optional
from .config import DEFAULT_T0_MIN


class LoginIn(BaseModel):
    username: str = Field(..., min_length=1)
    password: str = Field(..., min_length=1)


class RegisterIn(BaseModel):
    username: str = Field(..., min_length=1)
    password: str = Field(..., min_length=1)
    role: Literal["admin", "operator"] = "operator"


class ToolIn(BaseModel):
    code: str = Field(..., min_length=1)
    type: Optional[str] = None
    spec: Optional[str] = None
    material: Optional[str] = "硬质合金"
    entry_date: Optional[str] = None
    rated_life_min: float = Field(default=DEFAULT_T0_MIN, gt=0)
    status: Optional[str] = "在用"

    @field_validator("rated_life_min", mode="before")
    @classmethod
    def _default_rated_life(cls, v):
        if v is None or v == "":
            return DEFAULT_T0_MIN
        return v


class ToolUpdate(BaseModel):
    """PUT 局部更新：只携带需要修改的字段，未传字段保持数据库原值。

    与 ToolIn 的区别是这里不设业务默认值，配合 model_dump(exclude_unset=True)
    可区分「显式传 None」与「根本没传」，避免把 type/spec/material 等重置掉。
    """
    code: Optional[str] = None
    type: Optional[str] = None
    spec: Optional[str] = None
    material: Optional[str] = None
    entry_date: Optional[str] = None
    rated_life_min: Optional[float] = None
    status: Optional[str] = None


class RecordIn(BaseModel):
    tool_id: int
    cutting_speed: float = Field(..., gt=0)
    feed_rate: float = Field(..., gt=0)
    cutting_depth: float = Field(..., gt=0)
    duration_min: float = Field(..., gt=0)
    wear_vb: Optional[float] = Field(default=None, ge=0)

    @field_validator("wear_vb", mode="before")
    @classmethod
    def _empty_vb_none(cls, v):
        if v == "":
            return None
        return v
