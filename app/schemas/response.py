from pydantic import BaseModel
from typing import Any


class UserResponse(BaseModel):
    id: int
    username: str
    display_name: str
    role: str


class TokenResponse(BaseModel):
    token: str
    user: UserResponse


class ConversationResponse(BaseModel):
    id: str
    title: str
    created_at: str
    updated_at: str


class OKResponse(BaseModel):
    ok: bool = True
