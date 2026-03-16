"""
LLM Provider Abstraction Layer.

Uses LiteLLM to provide a unified interface across OpenAI, Anthropic, 
and local models (Ollama/vLLM). Swapping the LLM backend is a config change.

This module provides two core functions:
- complete(): For text/JSON generation (analysis, extraction, writing)
- embed(): For generating vector embeddings (dedup, similarity search)

Design Decision: We use LiteLLM rather than calling provider SDKs directly
because it gives us a single interface that works with 100+ models. When
you later move to self-hosted Llama via vLLM, you just change the model
string to "openai/your-vllm-endpoint/meta-llama/Llama-3.3-70B".
"""

import json
import time
from typing import Any

import litellm
import structlog

from src.config.settings import settings

logger = structlog.get_logger()

# Suppress LiteLLM's verbose logging
litellm.set_verbose = False


async def complete(
    prompt: str,
    system_prompt: str = "",
    model: str | None = None,
    temperature: float = 0.1,
    max_tokens: int = 4096,
    response_format: dict | None = None,
) -> str:
    """
    Generate a completion from the LLM.
    
    Args:
        prompt: The user/task prompt
        system_prompt: System-level instructions for the model
        model: Override the default model (None = use primary_model from config)
        temperature: Sampling temperature (0.0 = deterministic, 1.0 = creative)
        max_tokens: Maximum tokens in the response
        response_format: Optional JSON schema for structured output
        
    Returns:
        The model's text response
        
    Example:
        result = await complete(
            prompt="Extract case studies from this text: ...",
            system_prompt="You are a research analyst...",
            model="gpt-4o-mini",  # Use fast model for simple tasks
            response_format={"type": "json_object"}
        )
    """
    model = model or settings.llm.primary_model

    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": prompt})

    kwargs: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if response_format:
        kwargs["response_format"] = response_format

    start_time = time.time()

    try:
        response = await litellm.acompletion(**kwargs)
        elapsed = time.time() - start_time

        result = response.choices[0].message.content
        usage = response.usage

        logger.info(
            "llm_completion",
            model=model,
            prompt_tokens=usage.prompt_tokens if usage else 0,
            completion_tokens=usage.completion_tokens if usage else 0,
            elapsed_seconds=round(elapsed, 2),
        )

        return result

    except Exception as e:
        logger.error("llm_completion_failed", model=model, error=str(e))
        raise


async def complete_json(
    prompt: str,
    system_prompt: str = "",
    model: str | None = None,
    temperature: float = 0.0,
) -> dict | list:
    """
    Generate a structured JSON response from the LLM.
    
    Automatically instructs the model to respond in JSON format
    and parses the response.
    
    Returns:
        Parsed JSON as a dict or list
    """
    json_instruction = "\n\nRespond with valid JSON only. No markdown, no explanation."
    full_prompt = prompt + json_instruction

    result = await complete(
        prompt=full_prompt,
        system_prompt=system_prompt,
        model=model or settings.llm.fast_model,  # Use fast model for structured extraction
        temperature=temperature,
        response_format={"type": "json_object"},
    )

    try:
        return json.loads(result)
    except json.JSONDecodeError:
        # Try to extract JSON from markdown code blocks
        if "```json" in result:
            json_str = result.split("```json")[1].split("```")[0].strip()
            return json.loads(json_str)
        elif "```" in result:
            json_str = result.split("```")[1].split("```")[0].strip()
            return json.loads(json_str)
        raise


async def embed(texts: list[str], model: str | None = None) -> list[list[float]]:
    """
    Generate vector embeddings for a list of texts.
    
    Args:
        texts: List of text strings to embed
        model: Override embedding model (None = use config default)
        
    Returns:
        List of embedding vectors (one per input text)
    """
    model = model or settings.llm.embedding_model

    try:
        response = await litellm.aembedding(model=model, input=texts)
        embeddings = [item["embedding"] for item in response.data]
        logger.info("embeddings_generated", count=len(texts), model=model)
        return embeddings
    except Exception as e:
        logger.error("embedding_failed", model=model, error=str(e))
        raise
