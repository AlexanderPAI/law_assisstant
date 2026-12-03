from dataclasses import dataclass
from datetime import timedelta

from openrouter.components.chatmessages import ChatMessagesTypedDict


@dataclass
class TokenUsage:
    """DTO for token usage"""

    input_tokens: str
    output_tokens: str
    total_tokens: int
    reasoning_tokens: str


@dataclass
class LLMResponse:
    """DTO for LLM response"""

    message: ChatMessagesTypedDict | None = None
    duration: timedelta | None = None
    usage: TokenUsage | None = None
    cost: float | None = None
