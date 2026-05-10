from pydantic import BaseModel, Field


MAX_MESSAGE_LENGTH = 10_000
MAX_TITLE_LENGTH = 200


class ChatRequest(BaseModel):
    conversation_id: str = Field(..., min_length=1, max_length=64)
    message: str = Field(..., min_length=1, max_length=MAX_MESSAGE_LENGTH)


class NewConversationRequest(BaseModel):
    title: str = Field(default="New conversation", max_length=MAX_TITLE_LENGTH)


class RAGRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000)
    k: int = Field(default=5, ge=1, le=50)
