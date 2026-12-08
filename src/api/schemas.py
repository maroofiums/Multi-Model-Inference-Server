from pydantic import BaseModel, Field
from typing import Literal


class Message(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str

class ChatCompletionRequest(BaseModel):
    model: str
    message: list[Message] = Field(min_length=1)
    temperature: float = Field(default=0.7, ge=0, le=2)

    