from pydantic import BaseModel, Field
from typing import Literal


class Part(BaseModel):
    text: str


class ChatMessage(BaseModel):
    role: Literal["user", "model"]
    parts: list[Part]


class ChatSchema(BaseModel):
    history: list[ChatMessage] = Field(default_factory=list)
    message: str
