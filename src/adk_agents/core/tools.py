"""
Tool System for ADK Agents.

A comprehensive tool framework supporting:
- Type-safe tool definitions with Pydantic
- Async tool execution
- Tool composition and chaining
- Built-in error handling and retries
- Tool result validation
"""

from __future__ import annotations

import asyncio
import functools
import inspect
import json
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime
from typing import (
    Any,
    Callable,
    Coroutine,
    Generic,
    ParamSpec,
    TypeVar,
    get_type_hints,
)
from uuid import UUID, uuid4

from pydantic import BaseModel, Field, ConfigDict, create_model
from tenacity import (
    retry,
    stop_after_attempt,
    wait_exponential,
    retry_if_exception_type,
)

from adk_agents.core.types import Status, Result


T = TypeVar("T")
P = ParamSpec("P")


class ToolError(Exception):
    """Base exception for tool errors."""

    def __init__(
        self,
        message: str,
        tool_name: str = "",
        recoverable: bool = True,
        details: dict[str, Any] | None = None,
    ):
        super().__init__(message)
        self.tool_name = tool_name
        self.recoverable = recoverable
        self.details = details or {}


class ToolValidationError(ToolError):
    """Error in tool input validation."""
    pass


class ToolExecutionError(ToolError):
    """Error during tool execution."""
    pass


class ToolTimeoutError(ToolError):
    """Tool execution timed out."""
    pass


class ToolResult(BaseModel, Generic[T]):
    """Result from a tool execution."""
    model_config = ConfigDict(arbitrary_types_allowed=True)

    id: str = Field(default_factory=lambda: str(uuid4()))
    tool_name: str
    success: bool
    result: T | None = None
    error: str | None = None
    error_type: str | None = None
    execution_time_ms: float = 0.0
    metadata: dict[str, Any] = Field(default_factory=dict)
    timestamp: datetime = Field(default_factory=datetime.now)

    @classmethod
    def ok(cls, tool_name: str, result: T, **metadata: Any) -> ToolResult[T]:
        """Create a successful result."""
        return cls(
            tool_name=tool_name,
            success=True,
            result=result,
            metadata=metadata,
        )

    @classmethod
    def fail(
        cls,
        tool_name: str,
        error: str,
        error_type: str = "ToolError",
        **metadata: Any,
    ) -> ToolResult[T]:
        """Create a failed result."""
        return cls(
            tool_name=tool_name,
            success=False,
            error=error,
            error_type=error_type,
            metadata=metadata,
        )


class ToolParameter(BaseModel):
    """Definition of a tool parameter."""
    model_config = ConfigDict(frozen=True)

    name: str
    type: str
    description: str
    required: bool = True
    default: Any = None
    enum: list[Any] | None = None
    examples: list[Any] = Field(default_factory=list)


class ToolDefinition(BaseModel):
    """Complete definition of a tool."""
    model_config = ConfigDict(frozen=True)

    name: str
    description: str
    parameters: list[ToolParameter] = Field(default_factory=list)
    returns: str = "Any"
    returns_description: str = ""
    examples: list[dict[str, Any]] = Field(default_factory=list)
    tags: list[str] = Field(default_factory=list)
    version: str = "1.0.0"
    deprecated: bool = False

    def to_json_schema(self) -> dict[str, Any]:
        """Convert to JSON Schema format for LLM function calling."""
        properties = {}
        required = []

        for param in self.parameters:
            prop: dict[str, Any] = {
                "description": param.description,
            }

            # Map Python types to JSON Schema types
            type_map = {
                "str": "string",
                "int": "integer",
                "float": "number",
                "bool": "boolean",
                "list": "array",
                "dict": "object",
            }
            prop["type"] = type_map.get(param.type, "string")

            if param.enum:
                prop["enum"] = param.enum

            if param.default is not None:
                prop["default"] = param.default

            properties[param.name] = prop

            if param.required:
                required.append(param.name)

        return {
            "type": "object",
            "properties": properties,
            "required": required,
        }


class Tool(ABC):
    """
    Abstract base class for tools.

    Tools are the primary way agents interact with external systems.
    Each tool has a definition, validation, and execution logic.
    """

    def __init__(
        self,
        name: str | None = None,
        description: str | None = None,
        timeout_seconds: float = 30.0,
        max_retries: int = 3,
        tags: list[str] | None = None,
    ):
        self._name = name or self.__class__.__name__
        self._description = description or self.__doc__ or ""
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries
        self.tags = tags or []
        self._definition: ToolDefinition | None = None

    @property
    def name(self) -> str:
        """Get the tool name."""
        return self._name

    @property
    def description(self) -> str:
        """Get the tool description."""
        return self._description

    @abstractmethod
    def get_definition(self) -> ToolDefinition:
        """Get the tool definition."""
        pass

    @abstractmethod
    async def execute(self, **kwargs: Any) -> Any:
        """Execute the tool with given arguments."""
        pass

    async def __call__(self, **kwargs: Any) -> ToolResult[Any]:
        """Execute the tool and return a ToolResult."""
        start_time = datetime.now()

        try:
            # Validate inputs
            await self.validate_inputs(**kwargs)

            # Execute with retry logic
            result = await self._execute_with_retry(**kwargs)

            execution_time = (datetime.now() - start_time).total_seconds() * 1000

            return ToolResult.ok(
                tool_name=self.name,
                result=result,
                execution_time_ms=execution_time,
            )

        except ToolValidationError as e:
            return ToolResult.fail(
                tool_name=self.name,
                error=str(e),
                error_type="ValidationError",
                details=e.details,
            )
        except ToolTimeoutError as e:
            return ToolResult.fail(
                tool_name=self.name,
                error=str(e),
                error_type="TimeoutError",
            )
        except Exception as e:
            return ToolResult.fail(
                tool_name=self.name,
                error=str(e),
                error_type=type(e).__name__,
            )

    async def validate_inputs(self, **kwargs: Any) -> None:
        """Validate tool inputs. Override for custom validation."""
        definition = self.get_definition()

        for param in definition.parameters:
            if param.required and param.name not in kwargs:
                raise ToolValidationError(
                    f"Missing required parameter: {param.name}",
                    tool_name=self.name,
                    details={"parameter": param.name},
                )

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=1, max=10),
        retry=retry_if_exception_type((TimeoutError, ConnectionError)),
    )
    async def _execute_with_retry(self, **kwargs: Any) -> Any:
        """Execute with retry logic for transient failures."""
        try:
            return await asyncio.wait_for(
                self.execute(**kwargs),
                timeout=self.timeout_seconds,
            )
        except asyncio.TimeoutError:
            raise ToolTimeoutError(
                f"Tool {self.name} timed out after {self.timeout_seconds}s",
                tool_name=self.name,
            )


def tool(
    name: str | None = None,
    description: str | None = None,
    timeout_seconds: float = 30.0,
    max_retries: int = 3,
    tags: list[str] | None = None,
) -> Callable[[Callable[P, Coroutine[Any, Any, T]]], Tool]:
    """
    Decorator to create a tool from an async function.

    Usage:
        @tool(name="search", description="Search the web")
        async def search(query: str, max_results: int = 10) -> list[dict]:
            ...
    """

    def decorator(func: Callable[P, Coroutine[Any, Any, T]]) -> Tool:
        # Get function signature and type hints
        sig = inspect.signature(func)
        hints = get_type_hints(func) if hasattr(func, "__annotations__") else {}

        # Build parameters from function signature
        parameters = []
        for param_name, param in sig.parameters.items():
            if param_name in ("self", "cls"):
                continue

            param_type = hints.get(param_name, Any)
            type_name = getattr(param_type, "__name__", str(param_type))

            parameters.append(ToolParameter(
                name=param_name,
                type=type_name,
                description=f"Parameter: {param_name}",
                required=param.default == inspect.Parameter.empty,
                default=None if param.default == inspect.Parameter.empty else param.default,
            ))

        # Create tool definition
        definition = ToolDefinition(
            name=name or func.__name__,
            description=description or func.__doc__ or "",
            parameters=parameters,
            returns=getattr(hints.get("return", Any), "__name__", "Any"),
            tags=tags or [],
        )

        # Create tool class dynamically
        class FunctionTool(Tool):
            def __init__(self):
                super().__init__(
                    name=definition.name,
                    description=definition.description,
                    timeout_seconds=timeout_seconds,
                    max_retries=max_retries,
                    tags=definition.tags,
                )
                self._definition = definition
                self._func = func

            def get_definition(self) -> ToolDefinition:
                return self._definition

            async def execute(self, **kwargs: Any) -> Any:
                return await self._func(**kwargs)

        return FunctionTool()

    return decorator


class ToolRegistry:
    """
    Registry for managing and discovering tools.

    Features:
    - Tool registration and lookup
    - Tag-based filtering
    - Tool composition
    - Automatic documentation generation
    """

    def __init__(self):
        self._tools: dict[str, Tool] = {}
        self._tags: dict[str, set[str]] = {}

    def register(self, tool: Tool) -> None:
        """Register a tool."""
        self._tools[tool.name] = tool

        for tag in tool.tags:
            if tag not in self._tags:
                self._tags[tag] = set()
            self._tags[tag].add(tool.name)

    def unregister(self, name: str) -> None:
        """Unregister a tool."""
        if name in self._tools:
            tool = self._tools[name]
            for tag in tool.tags:
                if tag in self._tags:
                    self._tags[tag].discard(name)
            del self._tools[name]

    def get(self, name: str) -> Tool | None:
        """Get a tool by name."""
        return self._tools.get(name)

    def get_by_tag(self, tag: str) -> list[Tool]:
        """Get all tools with a specific tag."""
        names = self._tags.get(tag, set())
        return [self._tools[n] for n in names if n in self._tools]

    def list_tools(self) -> list[Tool]:
        """List all registered tools."""
        return list(self._tools.values())

    def list_names(self) -> list[str]:
        """List all tool names."""
        return list(self._tools.keys())

    def get_definitions(self) -> list[ToolDefinition]:
        """Get definitions for all tools."""
        return [t.get_definition() for t in self._tools.values()]

    def get_json_schemas(self) -> list[dict[str, Any]]:
        """Get JSON schemas for all tools (for LLM function calling)."""
        schemas = []
        for tool in self._tools.values():
            definition = tool.get_definition()
            schemas.append({
                "type": "function",
                "function": {
                    "name": definition.name,
                    "description": definition.description,
                    "parameters": definition.to_json_schema(),
                },
            })
        return schemas

    async def execute(self, name: str, **kwargs: Any) -> ToolResult[Any]:
        """Execute a tool by name."""
        tool = self.get(name)
        if not tool:
            return ToolResult.fail(
                tool_name=name,
                error=f"Tool not found: {name}",
                error_type="ToolNotFoundError",
            )
        return await tool(**kwargs)

    async def execute_many(
        self,
        calls: list[tuple[str, dict[str, Any]]],
        parallel: bool = True,
    ) -> list[ToolResult[Any]]:
        """Execute multiple tools, optionally in parallel."""
        if parallel:
            tasks = [self.execute(name, **kwargs) for name, kwargs in calls]
            return await asyncio.gather(*tasks)
        else:
            results = []
            for name, kwargs in calls:
                results.append(await self.execute(name, **kwargs))
            return results


class ComposedTool(Tool):
    """
    A tool composed of multiple sub-tools executed in sequence.

    Useful for creating complex workflows from simple tools.
    """

    def __init__(
        self,
        name: str,
        description: str,
        tools: list[tuple[Tool, dict[str, str]]],
        timeout_seconds: float = 120.0,
    ):
        """
        Args:
            name: Composed tool name
            description: Tool description
            tools: List of (tool, input_mapping) tuples
                   input_mapping maps composed tool params to sub-tool params
        """
        super().__init__(
            name=name,
            description=description,
            timeout_seconds=timeout_seconds,
        )
        self._tools = tools
        self._build_definition()

    def _build_definition(self) -> None:
        """Build definition from sub-tools."""
        all_params = []
        seen_params: set[str] = set()

        for tool, mapping in self._tools:
            for param in tool.get_definition().parameters:
                # Check if this param is provided by a previous tool's output
                mapped_name = mapping.get(param.name, param.name)
                if mapped_name not in seen_params:
                    all_params.append(ToolParameter(
                        name=mapped_name,
                        type=param.type,
                        description=param.description,
                        required=param.required,
                        default=param.default,
                    ))
                    seen_params.add(mapped_name)

        self._definition = ToolDefinition(
            name=self.name,
            description=self.description,
            parameters=all_params,
            tags=["composed"],
        )

    def get_definition(self) -> ToolDefinition:
        return self._definition

    async def execute(self, **kwargs: Any) -> Any:
        """Execute all sub-tools in sequence."""
        context = dict(kwargs)
        results = []

        for tool, mapping in self._tools:
            # Map inputs from context
            tool_kwargs = {}
            for param in tool.get_definition().parameters:
                mapped_name = mapping.get(param.name, param.name)
                if mapped_name in context:
                    tool_kwargs[param.name] = context[mapped_name]

            # Execute tool
            result = await tool(**tool_kwargs)

            if not result.success:
                raise ToolExecutionError(
                    f"Sub-tool {tool.name} failed: {result.error}",
                    tool_name=self.name,
                    details={"sub_tool": tool.name, "error": result.error},
                )

            results.append(result.result)

            # Add result to context for next tool
            context[f"{tool.name}_result"] = result.result

        return results[-1] if results else None
