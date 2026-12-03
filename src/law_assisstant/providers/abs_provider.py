from abc import ABC, abstractmethod


class LLMProvider(ABC):
    """Abstract base class for provider implementations."""

    @abstractmethod
    async def invoke(self, messages): ...
