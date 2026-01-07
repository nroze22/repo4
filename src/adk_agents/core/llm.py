"""LLM Provider abstraction layer for ADK Agents."""

from __future__ import annotations

import asyncio
import json
import os
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, AsyncIterator, Callable, Literal
from uuid import UUID, uuid4

from pydantic import BaseModel, Field, ConfigDict

from adk_agents.core.types import Message, ToolCall, StreamChunk


class LLMProvider(str, Enum):
    """Supported LLM providers."""
    OPENAI = "openai"
    ANTHROPIC = "anthropic"
    GOOGLE = "google"
    CUSTOM = "custom"


class LLMConfig(BaseModel):
    """Configuration for LLM providers."""
    model_config = ConfigDict(frozen=True)

    provider: LLMProvider
    model: str
    api_key: str | None = None
    api_base: str | None = None
    temperature: float = 0.7
    max_tokens: int = 4096
    top_p: float = 1.0
    frequency_penalty: float = 0.0
    presence_penalty: float = 0.0
    timeout_seconds: float = 120.0
    max_retries: int = 3
    extra_params: dict[str, Any] = Field(default_factory=dict)

    @classmethod
    def openai(
        cls,
        model: str = "gpt-4-turbo-preview",
        api_key: str | None = None,
        **kwargs: Any,
    ) -> LLMConfig:
        """Create OpenAI configuration."""
        return cls(
            provider=LLMProvider.OPENAI,
            model=model,
            api_key=api_key or os.getenv("OPENAI_API_KEY"),
            **kwargs,
        )

    @classmethod
    def anthropic(
        cls,
        model: str = "claude-3-opus-20240229",
        api_key: str | None = None,
        **kwargs: Any,
    ) -> LLMConfig:
        """Create Anthropic configuration."""
        return cls(
            provider=LLMProvider.ANTHROPIC,
            model=model,
            api_key=api_key or os.getenv("ANTHROPIC_API_KEY"),
            **kwargs,
        )

    @classmethod
    def google(
        cls,
        model: str = "gemini-1.5-pro",
        api_key: str | None = None,
        **kwargs: Any,
    ) -> LLMConfig:
        """Create Google AI configuration."""
        return cls(
            provider=LLMProvider.GOOGLE,
            model=model,
            api_key=api_key or os.getenv("GOOGLE_API_KEY"),
            **kwargs,
        )


class LLMUsage(BaseModel):
    """Token usage statistics."""
    model_config = ConfigDict(frozen=True)

    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    cached_tokens: int = 0
    cost_usd: float = 0.0


class LLMResponse(BaseModel):
    """Response from an LLM call."""
    model_config = ConfigDict(frozen=True)

    id: str = Field(default_factory=lambda: str(uuid4()))
    content: str = ""
    tool_calls: list[ToolCall] = Field(default_factory=list)
    finish_reason: str | None = None
    usage: LLMUsage = Field(default_factory=LLMUsage)
    model: str = ""
    provider: LLMProvider = LLMProvider.OPENAI
    latency_ms: float = 0.0
    metadata: dict[str, Any] = Field(default_factory=dict)


class ToolDefinition(BaseModel):
    """Definition of a tool for LLM function calling."""
    model_config = ConfigDict(frozen=True)

    name: str
    description: str
    parameters: dict[str, Any]
    required: list[str] = Field(default_factory=list)

    def to_openai_format(self) -> dict[str, Any]:
        """Convert to OpenAI function format."""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": {
                    "type": "object",
                    "properties": self.parameters,
                    "required": self.required,
                },
            },
        }

    def to_anthropic_format(self) -> dict[str, Any]:
        """Convert to Anthropic tool format."""
        return {
            "name": self.name,
            "description": self.description,
            "input_schema": {
                "type": "object",
                "properties": self.parameters,
                "required": self.required,
            },
        }


class BaseLLMClient(ABC):
    """Abstract base class for LLM clients."""

    def __init__(self, config: LLMConfig):
        self.config = config
        self._client: Any = None

    @abstractmethod
    async def complete(
        self,
        messages: list[Message],
        tools: list[ToolDefinition] | None = None,
        **kwargs: Any,
    ) -> LLMResponse:
        """Generate a completion."""
        pass

    @abstractmethod
    async def stream(
        self,
        messages: list[Message],
        tools: list[ToolDefinition] | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[StreamChunk]:
        """Stream a completion."""
        pass


class OpenAIClient(BaseLLMClient):
    """OpenAI LLM client."""

    def __init__(self, config: LLMConfig):
        super().__init__(config)
        try:
            from openai import AsyncOpenAI
            self._client = AsyncOpenAI(
                api_key=config.api_key,
                base_url=config.api_base,
                timeout=config.timeout_seconds,
                max_retries=config.max_retries,
            )
        except ImportError:
            raise ImportError("openai package required: pip install openai")

    async def complete(
        self,
        messages: list[Message],
        tools: list[ToolDefinition] | None = None,
        **kwargs: Any,
    ) -> LLMResponse:
        """Generate a completion using OpenAI."""
        start_time = datetime.now()

        openai_messages = [
            {"role": m.role, "content": m.content, **({"name": m.name} if m.name else {})}
            for m in messages
        ]

        params: dict[str, Any] = {
            "model": self.config.model,
            "messages": openai_messages,
            "temperature": self.config.temperature,
            "max_tokens": self.config.max_tokens,
            "top_p": self.config.top_p,
            "frequency_penalty": self.config.frequency_penalty,
            "presence_penalty": self.config.presence_penalty,
            **self.config.extra_params,
            **kwargs,
        }

        if tools:
            params["tools"] = [t.to_openai_format() for t in tools]
            params["tool_choice"] = "auto"

        response = await self._client.chat.completions.create(**params)
        latency = (datetime.now() - start_time).total_seconds() * 1000

        tool_calls = []
        if response.choices[0].message.tool_calls:
            for tc in response.choices[0].message.tool_calls:
                tool_calls.append(ToolCall(
                    id=tc.id,
                    name=tc.function.name,
                    arguments=json.loads(tc.function.arguments),
                ))

        return LLMResponse(
            id=response.id,
            content=response.choices[0].message.content or "",
            tool_calls=tool_calls,
            finish_reason=response.choices[0].finish_reason,
            usage=LLMUsage(
                prompt_tokens=response.usage.prompt_tokens if response.usage else 0,
                completion_tokens=response.usage.completion_tokens if response.usage else 0,
                total_tokens=response.usage.total_tokens if response.usage else 0,
            ),
            model=response.model,
            provider=LLMProvider.OPENAI,
            latency_ms=latency,
        )

    async def stream(
        self,
        messages: list[Message],
        tools: list[ToolDefinition] | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[StreamChunk]:
        """Stream a completion from OpenAI."""
        openai_messages = [
            {"role": m.role, "content": m.content, **({"name": m.name} if m.name else {})}
            for m in messages
        ]

        params: dict[str, Any] = {
            "model": self.config.model,
            "messages": openai_messages,
            "temperature": self.config.temperature,
            "max_tokens": self.config.max_tokens,
            "stream": True,
            **self.config.extra_params,
            **kwargs,
        }

        if tools:
            params["tools"] = [t.to_openai_format() for t in tools]

        stream = await self._client.chat.completions.create(**params)

        async for chunk in stream:
            if chunk.choices and chunk.choices[0].delta.content:
                yield StreamChunk(
                    type="text",
                    content=chunk.choices[0].delta.content,
                )


class AnthropicClient(BaseLLMClient):
    """Anthropic LLM client."""

    def __init__(self, config: LLMConfig):
        super().__init__(config)
        try:
            from anthropic import AsyncAnthropic
            self._client = AsyncAnthropic(
                api_key=config.api_key,
                timeout=config.timeout_seconds,
                max_retries=config.max_retries,
            )
        except ImportError:
            raise ImportError("anthropic package required: pip install anthropic")

    async def complete(
        self,
        messages: list[Message],
        tools: list[ToolDefinition] | None = None,
        **kwargs: Any,
    ) -> LLMResponse:
        """Generate a completion using Anthropic."""
        start_time = datetime.now()

        system_message = ""
        anthropic_messages = []

        for m in messages:
            if m.role == "system":
                system_message = m.content
            else:
                anthropic_messages.append({
                    "role": m.role if m.role != "tool" else "user",
                    "content": m.content,
                })

        params: dict[str, Any] = {
            "model": self.config.model,
            "messages": anthropic_messages,
            "max_tokens": self.config.max_tokens,
            "temperature": self.config.temperature,
            **self.config.extra_params,
            **kwargs,
        }

        if system_message:
            params["system"] = system_message

        if tools:
            params["tools"] = [t.to_anthropic_format() for t in tools]

        response = await self._client.messages.create(**params)
        latency = (datetime.now() - start_time).total_seconds() * 1000

        content = ""
        tool_calls = []

        for block in response.content:
            if block.type == "text":
                content += block.text
            elif block.type == "tool_use":
                tool_calls.append(ToolCall(
                    id=block.id,
                    name=block.name,
                    arguments=block.input,
                ))

        return LLMResponse(
            id=response.id,
            content=content,
            tool_calls=tool_calls,
            finish_reason=response.stop_reason,
            usage=LLMUsage(
                prompt_tokens=response.usage.input_tokens,
                completion_tokens=response.usage.output_tokens,
                total_tokens=response.usage.input_tokens + response.usage.output_tokens,
            ),
            model=response.model,
            provider=LLMProvider.ANTHROPIC,
            latency_ms=latency,
        )

    async def stream(
        self,
        messages: list[Message],
        tools: list[ToolDefinition] | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[StreamChunk]:
        """Stream a completion from Anthropic."""
        system_message = ""
        anthropic_messages = []

        for m in messages:
            if m.role == "system":
                system_message = m.content
            else:
                anthropic_messages.append({
                    "role": m.role if m.role != "tool" else "user",
                    "content": m.content,
                })

        params: dict[str, Any] = {
            "model": self.config.model,
            "messages": anthropic_messages,
            "max_tokens": self.config.max_tokens,
            "stream": True,
            **self.config.extra_params,
            **kwargs,
        }

        if system_message:
            params["system"] = system_message

        async with self._client.messages.stream(**params) as stream:
            async for text in stream.text_stream:
                yield StreamChunk(type="text", content=text)


class GoogleClient(BaseLLMClient):
    """Google Generative AI client."""

    def __init__(self, config: LLMConfig):
        super().__init__(config)
        try:
            import google.generativeai as genai
            genai.configure(api_key=config.api_key)
            self._model = genai.GenerativeModel(config.model)
        except ImportError:
            raise ImportError("google-generativeai package required")

    async def complete(
        self,
        messages: list[Message],
        tools: list[ToolDefinition] | None = None,
        **kwargs: Any,
    ) -> LLMResponse:
        """Generate a completion using Google AI."""
        start_time = datetime.now()

        # Convert messages to Google format
        history = []
        for m in messages[:-1]:
            role = "user" if m.role in ("user", "system") else "model"
            history.append({"role": role, "parts": [m.content]})

        chat = self._model.start_chat(history=history)
        response = await asyncio.to_thread(
            chat.send_message,
            messages[-1].content if messages else "",
        )

        latency = (datetime.now() - start_time).total_seconds() * 1000

        return LLMResponse(
            content=response.text,
            finish_reason="stop",
            model=self.config.model,
            provider=LLMProvider.GOOGLE,
            latency_ms=latency,
        )

    async def stream(
        self,
        messages: list[Message],
        tools: list[ToolDefinition] | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[StreamChunk]:
        """Stream a completion from Google AI."""
        history = []
        for m in messages[:-1]:
            role = "user" if m.role in ("user", "system") else "model"
            history.append({"role": role, "parts": [m.content]})

        chat = self._model.start_chat(history=history)

        response = await asyncio.to_thread(
            chat.send_message,
            messages[-1].content if messages else "",
            stream=True,
        )

        for chunk in response:
            if chunk.text:
                yield StreamChunk(type="text", content=chunk.text)


def create_llm_client(config: LLMConfig) -> BaseLLMClient:
    """Factory function to create LLM client based on config."""
    clients = {
        LLMProvider.OPENAI: OpenAIClient,
        LLMProvider.ANTHROPIC: AnthropicClient,
        LLMProvider.GOOGLE: GoogleClient,
    }

    client_class = clients.get(config.provider)
    if not client_class:
        raise ValueError(f"Unsupported provider: {config.provider}")

    return client_class(config)
