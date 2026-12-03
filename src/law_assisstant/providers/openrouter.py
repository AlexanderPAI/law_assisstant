from datetime import datetime

from openrouter import OpenRouter

from src.law_assisstant.providers.abs_provider import LLMProvider
from src.law_assisstant.providers.contract import LLMResponse, TokenUsage


class OpenRouterProvider(LLMProvider):
    """OpenRouterProvider implementation."""

    def __init__(self, api_key: str, model: str, max_tokens: int = 4096) -> None:
        self.name = "OpenRouterProvider"
        self.api_key = api_key
        self.model = model
        self.max_tokens = max_tokens
        self.client = OpenRouter(api_key=api_key)

    async def invoke(self, messages):
        """Invoke the LLM by provider."""
        start_time = datetime.now()

        response = await self.client.chat.send_async(
            model=self.model,
            messages=messages,
            tools=[],
            tool_choice="auto",
            max_tokens=self.max_tokens,
        )

        duration = datetime.now() - start_time

        message = response.choices[0].message
        usage = (
            response.usage.model_dump(mode="json") if response.usage is not None else {}
        )

        completion_details = usage.get("completion_tokens_details") or {}

        return LLMResponse(
            message=message,
            duration=duration,
            usage=TokenUsage(
                input_tokens=usage.get("prompt_tokens"),
                output_tokens=usage.get("completion_tokens"),
                total_tokens=usage.get("total_tokens"),
                reasoning_tokens=completion_details.get("reasoning_tokens"),
            ),
            cost=usage.get("cost"),
        )
