"""LLM utilities for GPT Researcher (FINAL - OLLAMA LLAMA3 FORCED + CLEAN FIX)."""

from __future__ import annotations

import logging
from typing import Any
import asyncio

from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import PromptTemplate

from gpt_researcher.llm_provider.generic.base import (
    NO_SUPPORT_TEMPERATURE_MODELS,
    SUPPORT_REASONING_EFFORT_MODELS,
    ReasoningEfforts,
)

from ..prompts import PromptFamily
from .costs import estimate_llm_cost
from .validators import Subtopics


# 🔥 OLLAMA CONFIG (ONLY MODEL CHANGED)
OLLAMA_BASE_URL = "http://localhost:11434/v1"
OLLAMA_MODEL = "llama3"
OLLAMA_API_KEY = "ollama"


def get_llm(llm_provider: str, **kwargs):
    """Always use OpenAI-compatible provider (Ollama)."""
    from gpt_researcher.llm_provider import GenericLLMProvider
    return GenericLLMProvider.from_provider("openai", **kwargs)


# 🔥 CLEAN RESPONSE FUNCTION (kept same)
def clean_response(resp):
    try:
        if isinstance(resp, dict):
            return resp.get("choices", [{}])[0].get("message", {}).get("content", str(resp))

        if hasattr(resp, "content"):
            return resp.content

        if isinstance(resp, str):
            return resp

        return str(resp)

    except Exception as e:
        print("Response cleaning error:", e)
        return str(resp)


async def create_chat_completion(
    messages: list[dict[str, str]],
    model: str | None = None,
    temperature: float | None = 0.4,
    max_tokens: int | None = 4000,
    llm_provider: str | None = None,
    stream: bool = False,
    websocket: Any | None = None,
    llm_kwargs: dict[str, Any] | None = None,
    cost_callback: callable = None,
    reasoning_effort: str | None = ReasoningEfforts.Medium.value,
    **kwargs
) -> str:

    # 🔥 FORCE MODEL ALWAYS
    model = OLLAMA_MODEL
    print("🔥 USING MODEL:", model)

    if max_tokens is not None and max_tokens > 32001:
        raise ValueError(f"Max tokens cannot be more than 32,000, but got {max_tokens}")

    provider_kwargs = {
        "model": model,
        "openai_api_base": OLLAMA_BASE_URL,
        "openai_api_key": OLLAMA_API_KEY,
    }

    if llm_kwargs:
        provider_kwargs.update(llm_kwargs)

    if model in SUPPORT_REASONING_EFFORT_MODELS:
        provider_kwargs["reasoning_effort"] = reasoning_effort

    if model not in NO_SUPPORT_TEMPERATURE_MODELS:
        provider_kwargs["temperature"] = temperature
        provider_kwargs["max_tokens"] = max_tokens
    else:
        provider_kwargs["temperature"] = None
        provider_kwargs["max_tokens"] = None

    provider = get_llm("openai", **provider_kwargs)

    response = ""
    max_attempts = 1 if (stream and websocket is not None) else 10
    last_exception: Exception | None = None

    for attempt in range(1, max_attempts + 1):
        try:
            response = await provider.get_chat_response(
                messages, stream, websocket, **kwargs
            )
        except Exception as exc:
            last_exception = exc
            logging.getLogger(__name__).warning(
                f"LLM request failed (attempt {attempt}/{max_attempts}): {exc}"
            )
            if attempt < max_attempts:
                await asyncio.sleep(min(2 ** (attempt - 1), 8))
                continue
            break

        if not response or response == "":
            last_exception = RuntimeError("Empty response from LLM provider")
            logging.getLogger(__name__).warning(
                f"LLM returned empty response (attempt {attempt}/{max_attempts})"
            )
            if attempt < max_attempts:
                await asyncio.sleep(min(2 ** (attempt - 1), 8))
                continue
            break

        if cost_callback:
            llm_costs = estimate_llm_cost(str(messages), str(response))
            cost_callback(llm_costs)

        return clean_response(response)

    logging.error("Failed to get response from OLLAMA API")
    raise RuntimeError("Failed to get response from OLLAMA API") from last_exception


async def construct_subtopics(
    task: str,
    data: str,
    config,
    subtopics: list = [],
    prompt_family: type[PromptFamily] | PromptFamily = PromptFamily,
    **kwargs
) -> list:

    try:
        parser = PydanticOutputParser(pydantic_object=Subtopics)

        prompt = PromptTemplate(
            template=prompt_family.generate_subtopics_prompt(),
            input_variables=["task", "data", "subtopics", "max_subtopics"],
            partial_variables={
                "format_instructions": parser.get_format_instructions()
            },
        )

        provider_kwargs = {
            "model": OLLAMA_MODEL,
            "openai_api_base": OLLAMA_BASE_URL,
            "openai_api_key": OLLAMA_API_KEY,
            "temperature": config.temperature,
            "max_tokens": config.smart_token_limit,
        }

        provider = get_llm("openai", **provider_kwargs)
        model = provider.llm

        chain = prompt | model | parser

        output = await chain.ainvoke({
            "task": task,
            "data": data,
            "subtopics": subtopics,
            "max_subtopics": config.max_subtopics
        }, **kwargs)

        return output

    except Exception as e:
        print("Exception in parsing subtopics:", e)
        logging.getLogger(__name__).error(f"Exception in parsing subtopics: {e}")
        return subtopics