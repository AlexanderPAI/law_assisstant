import asyncio
import logging
import os

from dotenv import load_dotenv

from src.law_assisstant.providers.openrouter import OpenRouterProvider

load_dotenv()

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


async def main():
    provider = OpenRouterProvider(
        api_key=os.getenv("API_KEY"),
        model=os.getenv("MODEL"),
        max_tokens=int(os.getenv("MAX_TOKENS")),
    )

    test_prompt = "Что ты умеешь?"

    messages = [
        {"role": "user", "content": test_prompt},
    ]

    result = await provider.invoke(messages)
    print(result)


if __name__ == "__main__":
    logger.info("Starting law assisstant")
    asyncio.run(main())
