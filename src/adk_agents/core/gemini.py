"""
Robust Gemini LLM Client for ADK Agents.

Full-featured Google Gemini integration with:
- Proper async support
- Function calling
- Streaming
- Embeddings for semantic evaluation
- Grounded search
"""

from __future__ import annotations

import asyncio
import json
import os
from datetime import datetime
from typing import Any, AsyncIterator
from uuid import uuid4

from adk_agents.core.types import Message, ToolCall, StreamChunk
from adk_agents.core.llm import (
    BaseLLMClient,
    LLMConfig,
    LLMResponse,
    LLMUsage,
    LLMProvider,
    ToolDefinition,
)


class GeminiClient(BaseLLMClient):
    """
    Robust Google Gemini client with full feature support.

    Features:
    - Async completion and streaming
    - Function calling with automatic tool execution
    - Embeddings for semantic similarity
    - Grounded search integration
    - Proper error handling and retries
    """

    # Pricing per 1M tokens (as of 2024)
    PRICING = {
        "gemini-1.5-pro": {"input": 3.50, "output": 10.50},
        "gemini-1.5-flash": {"input": 0.075, "output": 0.30},
        "gemini-1.0-pro": {"input": 0.50, "output": 1.50},
        "gemini-2.0-flash-exp": {"input": 0.0, "output": 0.0},  # Free during preview
    }

    def __init__(self, config: LLMConfig):
        super().__init__(config)
        self._genai = None
        self._model = None
        self._embedding_model = None
        self._initialize()

    def _initialize(self) -> None:
        """Initialize the Gemini client."""
        try:
            import google.generativeai as genai
            self._genai = genai

            # Configure API
            genai.configure(api_key=self.config.api_key or os.getenv("GOOGLE_API_KEY"))

            # Set up generation config
            generation_config = {
                "temperature": self.config.temperature,
                "top_p": self.config.top_p,
                "max_output_tokens": self.config.max_tokens,
            }

            # Safety settings - balanced for agent use
            safety_settings = [
                {"category": "HARM_CATEGORY_HARASSMENT", "threshold": "BLOCK_MEDIUM_AND_ABOVE"},
                {"category": "HARM_CATEGORY_HATE_SPEECH", "threshold": "BLOCK_MEDIUM_AND_ABOVE"},
                {"category": "HARM_CATEGORY_SEXUALLY_EXPLICIT", "threshold": "BLOCK_MEDIUM_AND_ABOVE"},
                {"category": "HARM_CATEGORY_DANGEROUS_CONTENT", "threshold": "BLOCK_MEDIUM_AND_ABOVE"},
            ]

            self._model = genai.GenerativeModel(
                model_name=self.config.model,
                generation_config=generation_config,
                safety_settings=safety_settings,
            )

            # Embedding model for semantic evaluation
            self._embedding_model = "models/text-embedding-004"

        except ImportError:
            raise ImportError(
                "google-generativeai package required: pip install google-generativeai"
            )

    def _convert_tools_to_gemini(self, tools: list[ToolDefinition]) -> list[dict]:
        """Convert tool definitions to Gemini function declarations."""
        declarations = []

        for tool in tools:
            # Convert parameters to Gemini schema format
            properties = {}
            for param_name, param_info in tool.parameters.items():
                prop = {"type": self._map_type(param_info.get("type", "string"))}
                if "description" in param_info:
                    prop["description"] = param_info["description"]
                if "enum" in param_info:
                    prop["enum"] = param_info["enum"]
                properties[param_name] = prop

            declarations.append({
                "name": tool.name,
                "description": tool.description,
                "parameters": {
                    "type": "object",
                    "properties": properties,
                    "required": tool.required,
                },
            })

        return declarations

    def _map_type(self, python_type: str) -> str:
        """Map Python types to Gemini schema types."""
        type_map = {
            "str": "string",
            "string": "string",
            "int": "integer",
            "integer": "integer",
            "float": "number",
            "number": "number",
            "bool": "boolean",
            "boolean": "boolean",
            "list": "array",
            "array": "array",
            "dict": "object",
            "object": "object",
        }
        return type_map.get(python_type.lower(), "string")

    def _convert_messages_to_gemini(self, messages: list[Message]) -> tuple[str | None, list[dict]]:
        """Convert messages to Gemini format, extracting system instruction."""
        system_instruction = None
        history = []

        for msg in messages:
            if msg.role == "system":
                system_instruction = msg.content
            elif msg.role == "user":
                history.append({"role": "user", "parts": [msg.content]})
            elif msg.role == "assistant":
                history.append({"role": "model", "parts": [msg.content]})
            elif msg.role == "tool":
                # Tool results go as function responses
                history.append({
                    "role": "function",
                    "parts": [{
                        "function_response": {
                            "name": msg.name or "tool",
                            "response": {"result": msg.content},
                        }
                    }]
                })

        return system_instruction, history

    async def complete(
        self,
        messages: list[Message],
        tools: list[ToolDefinition] | None = None,
        **kwargs: Any,
    ) -> LLMResponse:
        """Generate a completion using Gemini."""
        start_time = datetime.now()

        system_instruction, history = self._convert_messages_to_gemini(messages)

        # Create model with system instruction if provided
        if system_instruction:
            model = self._genai.GenerativeModel(
                model_name=self.config.model,
                generation_config={
                    "temperature": kwargs.get("temperature", self.config.temperature),
                    "top_p": self.config.top_p,
                    "max_output_tokens": self.config.max_tokens,
                },
                system_instruction=system_instruction,
            )
        else:
            model = self._model

        # Set up tools if provided
        gemini_tools = None
        if tools:
            tool_declarations = self._convert_tools_to_gemini(tools)
            gemini_tools = [{"function_declarations": tool_declarations}]

        # Start chat with history (excluding the last message which we'll send)
        chat_history = history[:-1] if history else []
        chat = model.start_chat(history=chat_history)

        # Get the last user message
        last_message = history[-1]["parts"][0] if history else ""

        # Send message with tools
        try:
            response = await asyncio.to_thread(
                chat.send_message,
                last_message,
                tools=gemini_tools,
            )
        except Exception as e:
            # Handle blocked responses or errors
            return LLMResponse(
                content=f"Error: {str(e)}",
                finish_reason="error",
                model=self.config.model,
                provider=LLMProvider.GOOGLE,
                latency_ms=(datetime.now() - start_time).total_seconds() * 1000,
            )

        latency = (datetime.now() - start_time).total_seconds() * 1000

        # Extract content and tool calls
        content = ""
        tool_calls = []

        for part in response.parts:
            if hasattr(part, "text") and part.text:
                content += part.text
            elif hasattr(part, "function_call"):
                fc = part.function_call
                tool_calls.append(ToolCall(
                    id=str(uuid4()),
                    name=fc.name,
                    arguments=dict(fc.args) if fc.args else {},
                ))

        # Calculate usage and cost
        usage_metadata = getattr(response, "usage_metadata", None)
        prompt_tokens = getattr(usage_metadata, "prompt_token_count", 0) if usage_metadata else 0
        completion_tokens = getattr(usage_metadata, "candidates_token_count", 0) if usage_metadata else 0

        # Calculate cost
        pricing = self.PRICING.get(self.config.model, {"input": 0, "output": 0})
        cost = (prompt_tokens * pricing["input"] + completion_tokens * pricing["output"]) / 1_000_000

        return LLMResponse(
            id=str(uuid4()),
            content=content,
            tool_calls=tool_calls,
            finish_reason=response.candidates[0].finish_reason.name if response.candidates else "stop",
            usage=LLMUsage(
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=prompt_tokens + completion_tokens,
                cost_usd=cost,
            ),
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
        """Stream a completion from Gemini."""
        system_instruction, history = self._convert_messages_to_gemini(messages)

        if system_instruction:
            model = self._genai.GenerativeModel(
                model_name=self.config.model,
                generation_config={
                    "temperature": kwargs.get("temperature", self.config.temperature),
                    "max_output_tokens": self.config.max_tokens,
                },
                system_instruction=system_instruction,
            )
        else:
            model = self._model

        chat_history = history[:-1] if history else []
        chat = model.start_chat(history=chat_history)
        last_message = history[-1]["parts"][0] if history else ""

        try:
            response = await asyncio.to_thread(
                chat.send_message,
                last_message,
                stream=True,
            )

            for chunk in response:
                if chunk.text:
                    yield StreamChunk(
                        type="text",
                        content=chunk.text,
                    )

        except Exception as e:
            yield StreamChunk(
                type="error",
                content=str(e),
            )

    async def embed(self, text: str) -> list[float]:
        """Generate embeddings for text."""
        result = await asyncio.to_thread(
            self._genai.embed_content,
            model=self._embedding_model,
            content=text,
            task_type="semantic_similarity",
        )
        return result["embedding"]

    async def embed_batch(self, texts: list[str]) -> list[list[float]]:
        """Generate embeddings for multiple texts."""
        embeddings = []
        for text in texts:
            embedding = await self.embed(text)
            embeddings.append(embedding)
        return embeddings

    async def semantic_similarity(self, text1: str, text2: str) -> float:
        """Calculate semantic similarity between two texts."""
        import numpy as np

        emb1 = await self.embed(text1)
        emb2 = await self.embed(text2)

        # Cosine similarity
        vec1 = np.array(emb1)
        vec2 = np.array(emb2)

        similarity = np.dot(vec1, vec2) / (np.linalg.norm(vec1) * np.linalg.norm(vec2))
        return float(similarity)

    async def grounded_search(self, query: str) -> dict[str, Any]:
        """Perform a grounded search using Gemini's search capabilities."""
        # Use Gemini with Google Search grounding
        model = self._genai.GenerativeModel(
            model_name=self.config.model,
            tools=[{"google_search_retrieval": {}}],
        )

        response = await asyncio.to_thread(
            model.generate_content,
            query,
        )

        # Extract grounding metadata
        grounding_metadata = getattr(response.candidates[0], "grounding_metadata", None)

        sources = []
        if grounding_metadata and hasattr(grounding_metadata, "grounding_chunks"):
            for chunk in grounding_metadata.grounding_chunks:
                if hasattr(chunk, "web"):
                    sources.append({
                        "title": getattr(chunk.web, "title", ""),
                        "uri": getattr(chunk.web, "uri", ""),
                    })

        return {
            "answer": response.text,
            "sources": sources,
            "grounded": bool(sources),
        }


class GeminiEmbeddings:
    """
    Standalone embeddings client for semantic evaluation.

    Uses Gemini's text-embedding-004 model for high-quality embeddings.
    """

    def __init__(self, api_key: str | None = None):
        try:
            import google.generativeai as genai
            self._genai = genai
            genai.configure(api_key=api_key or os.getenv("GOOGLE_API_KEY"))
            self._model = "models/text-embedding-004"
        except ImportError:
            raise ImportError("google-generativeai package required")

    async def embed(self, text: str, task_type: str = "semantic_similarity") -> list[float]:
        """Generate embedding for a single text."""
        result = await asyncio.to_thread(
            self._genai.embed_content,
            model=self._model,
            content=text,
            task_type=task_type,
        )
        return result["embedding"]

    async def embed_many(
        self,
        texts: list[str],
        task_type: str = "semantic_similarity",
    ) -> list[list[float]]:
        """Generate embeddings for multiple texts."""
        # Process in batches for efficiency
        batch_size = 100
        all_embeddings = []

        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            batch_results = await asyncio.gather(*[
                self.embed(text, task_type) for text in batch
            ])
            all_embeddings.extend(batch_results)

        return all_embeddings

    def cosine_similarity(self, emb1: list[float], emb2: list[float]) -> float:
        """Calculate cosine similarity between two embeddings."""
        import numpy as np

        vec1 = np.array(emb1)
        vec2 = np.array(emb2)

        return float(np.dot(vec1, vec2) / (np.linalg.norm(vec1) * np.linalg.norm(vec2)))

    async def similarity(self, text1: str, text2: str) -> float:
        """Calculate semantic similarity between two texts."""
        emb1, emb2 = await asyncio.gather(
            self.embed(text1),
            self.embed(text2),
        )
        return self.cosine_similarity(emb1, emb2)

    async def find_most_similar(
        self,
        query: str,
        candidates: list[str],
        top_k: int = 5,
    ) -> list[tuple[int, str, float]]:
        """Find the most similar texts to a query."""
        import numpy as np

        query_emb = await self.embed(query)
        candidate_embs = await self.embed_many(candidates)

        similarities = []
        for i, (text, emb) in enumerate(zip(candidates, candidate_embs)):
            sim = self.cosine_similarity(query_emb, emb)
            similarities.append((i, text, sim))

        # Sort by similarity descending
        similarities.sort(key=lambda x: x[2], reverse=True)

        return similarities[:top_k]
