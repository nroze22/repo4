"""Core type definitions for ADK Agents."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum, auto
from typing import Any, Callable, TypeVar, Generic, Literal
from uuid import UUID, uuid4

from pydantic import BaseModel, Field, ConfigDict


# Type variables for generic types
T = TypeVar("T")
R = TypeVar("R")


class Status(str, Enum):
    """Status of an operation or component."""
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"
    PAUSED = "paused"


class Priority(int, Enum):
    """Priority levels for tasks and operations."""
    CRITICAL = 0
    HIGH = 1
    MEDIUM = 2
    LOW = 3
    BACKGROUND = 4


class ThoughtType(str, Enum):
    """Types of thoughts in the reasoning process."""
    OBSERVATION = "observation"
    ANALYSIS = "analysis"
    HYPOTHESIS = "hypothesis"
    PLAN = "plan"
    ACTION = "action"
    REFLECTION = "reflection"
    CONCLUSION = "conclusion"
    ERROR = "error"
    BRANCH_POINT = "branch_point"


class ExecutionMode(str, Enum):
    """Execution modes for agent operations."""
    SEQUENTIAL = "sequential"
    PARALLEL = "parallel"
    ADAPTIVE = "adaptive"
    SPECULATIVE = "speculative"


class Message(BaseModel):
    """A message in the conversation."""
    model_config = ConfigDict(frozen=True)

    id: UUID = Field(default_factory=uuid4)
    role: Literal["system", "user", "assistant", "tool"]
    content: str
    name: str | None = None
    tool_call_id: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    timestamp: datetime = Field(default_factory=datetime.now)


class ToolCall(BaseModel):
    """A tool call request."""
    model_config = ConfigDict(frozen=True)

    id: str = Field(default_factory=lambda: str(uuid4()))
    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    timestamp: datetime = Field(default_factory=datetime.now)


class ToolResponse(BaseModel):
    """Response from a tool execution."""
    model_config = ConfigDict(frozen=True)

    tool_call_id: str
    success: bool
    result: Any = None
    error: str | None = None
    execution_time_ms: float = 0.0
    metadata: dict[str, Any] = Field(default_factory=dict)


@dataclass
class ExecutionContext:
    """Context for agent execution."""
    session_id: UUID = field(default_factory=uuid4)
    trace_id: UUID = field(default_factory=uuid4)
    parent_span_id: UUID | None = None
    depth: int = 0
    max_depth: int = 10
    timeout_seconds: float = 300.0
    allow_parallel: bool = True
    metadata: dict[str, Any] = field(default_factory=dict)

    def child_context(self) -> ExecutionContext:
        """Create a child context for nested operations."""
        return ExecutionContext(
            session_id=self.session_id,
            trace_id=self.trace_id,
            parent_span_id=uuid4(),
            depth=self.depth + 1,
            max_depth=self.max_depth,
            timeout_seconds=self.timeout_seconds,
            allow_parallel=self.allow_parallel,
            metadata=self.metadata.copy(),
        )


@dataclass
class Span:
    """A span in the execution trace for observability."""
    id: UUID = field(default_factory=uuid4)
    name: str = ""
    parent_id: UUID | None = None
    start_time: datetime = field(default_factory=datetime.now)
    end_time: datetime | None = None
    status: Status = Status.RUNNING
    attributes: dict[str, Any] = field(default_factory=dict)
    events: list[dict[str, Any]] = field(default_factory=list)

    def end(self, status: Status = Status.COMPLETED) -> None:
        """End the span."""
        self.end_time = datetime.now()
        self.status = status

    def add_event(self, name: str, attributes: dict[str, Any] | None = None) -> None:
        """Add an event to the span."""
        self.events.append({
            "name": name,
            "timestamp": datetime.now().isoformat(),
            "attributes": attributes or {},
        })

    @property
    def duration_ms(self) -> float | None:
        """Get the duration in milliseconds."""
        if self.end_time is None:
            return None
        return (self.end_time - self.start_time).total_seconds() * 1000


class Result(Generic[T], BaseModel):
    """A generic result type with success/failure semantics."""
    model_config = ConfigDict(arbitrary_types_allowed=True)

    success: bool
    value: T | None = None
    error: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)

    @classmethod
    def ok(cls, value: T, **metadata: Any) -> Result[T]:
        """Create a successful result."""
        return cls(success=True, value=value, metadata=metadata)

    @classmethod
    def fail(cls, error: str, **metadata: Any) -> Result[T]:
        """Create a failed result."""
        return cls(success=False, error=error, metadata=metadata)

    def map(self, func: Callable[[T], R]) -> Result[R]:
        """Map the value if successful."""
        if self.success and self.value is not None:
            return Result.ok(func(self.value), **self.metadata)
        return Result.fail(self.error or "No value", **self.metadata)


class StreamChunk(BaseModel):
    """A chunk of streaming output."""
    model_config = ConfigDict(frozen=True)

    id: str = Field(default_factory=lambda: str(uuid4()))
    type: Literal["text", "tool_call", "thought", "status", "error"]
    content: str
    metadata: dict[str, Any] = Field(default_factory=dict)
    timestamp: datetime = Field(default_factory=datetime.now)
