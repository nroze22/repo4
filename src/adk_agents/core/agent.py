"""
Core Agent Implementation for ADK Agents.

A powerful, state-of-the-art AI agent featuring:
- Multi-provider LLM support (OpenAI, Anthropic, Google)
- Advanced reasoning with parallel branch exploration
- Comprehensive tool ecosystem
- Memory management
- Real-time visualization
"""

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, AsyncIterator, Callable, Coroutine
from uuid import UUID, uuid4

from pydantic import BaseModel, Field, ConfigDict

from adk_agents.core.types import (
    Status,
    Priority,
    ExecutionMode,
    ExecutionContext,
    Message,
    ToolCall,
    Result,
    StreamChunk,
)
from adk_agents.core.llm import (
    LLMConfig,
    LLMProvider,
    LLMResponse,
    BaseLLMClient,
    create_llm_client,
    ToolDefinition,
)
from adk_agents.core.reasoning import (
    ReasoningEngine,
    ReasoningStrategy,
    ThoughtTree,
    ReasoningStep,
)
from adk_agents.core.tools import Tool, ToolRegistry, ToolResult
from adk_agents.core.memory import Memory, MemoryStore, MemoryType, MemoryEntry
from adk_agents.core.orchestrator import Orchestrator, TaskGraph, TaskNode


class AgentState(str, Enum):
    """States of the agent lifecycle."""
    IDLE = "idle"
    THINKING = "thinking"
    EXECUTING = "executing"
    WAITING = "waiting"
    ERROR = "error"
    COMPLETED = "completed"


class AgentConfig(BaseModel):
    """Configuration for an agent."""
    model_config = ConfigDict(frozen=True)

    name: str = "Agent"
    description: str = ""

    # LLM Configuration
    llm_config: LLMConfig = Field(default_factory=lambda: LLMConfig.openai())

    # Reasoning Configuration
    reasoning_strategy: ReasoningStrategy = ReasoningStrategy.TREE_OF_THOUGHT
    max_reasoning_depth: int = 10
    max_reasoning_branches: int = 5
    confidence_threshold: float = 0.8
    enable_parallel_reasoning: bool = True

    # Execution Configuration
    execution_mode: ExecutionMode = ExecutionMode.ADAPTIVE
    max_iterations: int = 20
    max_tool_calls_per_turn: int = 10
    timeout_seconds: float = 300.0

    # Memory Configuration
    enable_memory: bool = True
    working_memory_size: int = 10

    # System Prompt
    system_prompt: str = """You are an advanced AI agent with powerful reasoning capabilities.

Your approach:
1. Carefully analyze the task at hand
2. Break down complex problems into manageable steps
3. Use available tools strategically
4. Reflect on your progress and adjust as needed
5. Provide clear, well-reasoned responses

Always explain your reasoning process and be transparent about your confidence level."""

    # Additional settings
    verbose: bool = False
    enable_streaming: bool = True
    metadata: dict[str, Any] = Field(default_factory=dict)


@dataclass
class AgentTurn:
    """A single turn in the agent's execution."""
    id: UUID = field(default_factory=uuid4)
    iteration: int = 0
    user_message: str = ""
    assistant_message: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    tool_results: list[ToolResult] = field(default_factory=list)
    reasoning_steps: list[ReasoningStep] = field(default_factory=list)
    llm_response: LLMResponse | None = None
    started_at: datetime = field(default_factory=datetime.now)
    completed_at: datetime | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def duration_ms(self) -> float | None:
        """Get turn duration in milliseconds."""
        if self.completed_at:
            return (self.completed_at - self.started_at).total_seconds() * 1000
        return None


@dataclass
class AgentSession:
    """A session containing multiple agent turns."""
    id: UUID = field(default_factory=uuid4)
    agent_name: str = ""
    turns: list[AgentTurn] = field(default_factory=list)
    messages: list[Message] = field(default_factory=list)
    state: AgentState = AgentState.IDLE
    created_at: datetime = field(default_factory=datetime.now)
    metadata: dict[str, Any] = field(default_factory=dict)

    def add_message(self, role: str, content: str, **kwargs: Any) -> Message:
        """Add a message to the session."""
        message = Message(role=role, content=content, **kwargs)
        self.messages.append(message)
        return message

    def get_conversation_history(self) -> list[dict[str, str]]:
        """Get conversation history for LLM context."""
        return [
            {"role": m.role, "content": m.content}
            for m in self.messages
        ]


class Agent:
    """
    Advanced AI Agent with multi-step reasoning and tool use.

    Features:
    - Multiple LLM provider support
    - Tree-of-thought and parallel reasoning
    - Comprehensive tool ecosystem
    - Working and long-term memory
    - Real-time progress streaming
    - Execution visualization
    """

    def __init__(
        self,
        config: AgentConfig | None = None,
        tools: list[Tool] | None = None,
        memory_store: MemoryStore | None = None,
    ):
        self.config = config or AgentConfig()
        self.state = AgentState.IDLE

        # Initialize LLM client
        self._llm_client = create_llm_client(self.config.llm_config)

        # Initialize tool registry
        self.tools = ToolRegistry()
        for tool in (tools or []):
            self.tools.register(tool)

        # Initialize reasoning engine
        self.reasoning_engine = ReasoningEngine(
            strategy=self.config.reasoning_strategy,
            max_depth=self.config.max_reasoning_depth,
            max_branches=self.config.max_reasoning_branches,
            confidence_threshold=self.config.confidence_threshold,
            enable_parallel=self.config.enable_parallel_reasoning,
        )

        # Initialize memory
        self.memory = Memory(
            store=memory_store,
            working_memory_size=self.config.working_memory_size,
        ) if self.config.enable_memory else None

        # Initialize orchestrator
        self.orchestrator = Orchestrator()

        # Session management
        self._current_session: AgentSession | None = None
        self._event_handlers: dict[str, list[Callable]] = {}

    @property
    def name(self) -> str:
        """Get agent name."""
        return self.config.name

    def register_tool(self, tool: Tool) -> None:
        """Register a tool with the agent."""
        self.tools.register(tool)

    def on(self, event: str, handler: Callable) -> None:
        """Register an event handler."""
        if event not in self._event_handlers:
            self._event_handlers[event] = []
        self._event_handlers[event].append(handler)

    def _emit(self, event: str, data: Any = None) -> None:
        """Emit an event to handlers."""
        for handler in self._event_handlers.get(event, []):
            try:
                handler(data)
            except Exception:
                pass

    async def run(
        self,
        task: str,
        context: ExecutionContext | None = None,
    ) -> Result[str]:
        """
        Run the agent on a task.

        Args:
            task: The task or query to process
            context: Optional execution context

        Returns:
            Result containing the agent's response
        """
        context = context or ExecutionContext()

        # Create or resume session
        if self._current_session is None:
            self._current_session = AgentSession(agent_name=self.name)
            # Add system message
            self._current_session.add_message("system", self.config.system_prompt)

        session = self._current_session
        session.state = AgentState.THINKING
        self._emit("state_change", AgentState.THINKING)

        # Add user message
        session.add_message("user", task)

        # Store in memory
        if self.memory:
            await self.memory.remember(
                content=f"User task: {task}",
                memory_type=MemoryType.EPISODIC,
                importance=0.8,
                tags=["task", "user_input"],
            )

        try:
            # Main agent loop
            turn = AgentTurn(
                iteration=len(session.turns) + 1,
                user_message=task,
            )

            response = await self._execute_turn(turn, session, context)

            turn.assistant_message = response
            turn.completed_at = datetime.now()
            session.turns.append(turn)

            # Add assistant message to history
            session.add_message("assistant", response)

            # Store response in memory
            if self.memory:
                await self.memory.remember(
                    content=f"Agent response: {response[:500]}",
                    memory_type=MemoryType.EPISODIC,
                    importance=0.6,
                    tags=["response", "agent_output"],
                )

            session.state = AgentState.COMPLETED
            self._emit("state_change", AgentState.COMPLETED)

            return Result.ok(response)

        except Exception as e:
            session.state = AgentState.ERROR
            self._emit("state_change", AgentState.ERROR)
            self._emit("error", str(e))
            return Result.fail(str(e))

    async def run_streaming(
        self,
        task: str,
        context: ExecutionContext | None = None,
    ) -> AsyncIterator[StreamChunk]:
        """
        Run the agent with streaming output.

        Yields StreamChunks for real-time progress updates.
        """
        context = context or ExecutionContext()

        # Create session
        if self._current_session is None:
            self._current_session = AgentSession(agent_name=self.name)
            self._current_session.add_message("system", self.config.system_prompt)

        session = self._current_session
        session.add_message("user", task)

        yield StreamChunk(type="status", content="Starting agent execution...")

        # Perform reasoning
        yield StreamChunk(type="thought", content="Analyzing the task...")

        async def think_fn(problem: str, steps: list[ReasoningStep]) -> ReasoningStep:
            # Use LLM to generate next thought
            context_messages = session.messages + [
                Message(
                    role="user",
                    content=f"Previous reasoning steps: {json.dumps([s.model_dump() for s in steps])}\n\nWhat is your next thought?"
                )
            ]

            response = await self._llm_client.complete(
                messages=context_messages,
                temperature=0.7,
            )

            return ReasoningStep(
                thought=response.content,
                confidence=0.7,
            )

        # Execute reasoning
        reasoning_result = await self.reasoning_engine.reason(
            problem=task,
            context=context,
            think_fn=think_fn,
        )

        if reasoning_result.success:
            for step in reasoning_result.value or []:
                yield StreamChunk(
                    type="thought",
                    content=step.thought,
                    metadata={"confidence": step.confidence},
                )

        # Generate final response
        yield StreamChunk(type="status", content="Generating response...")

        async for chunk in self._llm_client.stream(
            messages=session.messages,
            tools=[
                ToolDefinition(
                    name=t.name,
                    description=t.description,
                    parameters=t.get_definition().to_json_schema()["properties"],
                    required=t.get_definition().to_json_schema()["required"],
                )
                for t in self.tools.list_tools()
            ],
        ):
            yield chunk

        yield StreamChunk(type="status", content="Execution complete")

    async def _execute_turn(
        self,
        turn: AgentTurn,
        session: AgentSession,
        context: ExecutionContext,
    ) -> str:
        """Execute a single turn of the agent."""
        iteration = 0
        max_iterations = self.config.max_iterations

        while iteration < max_iterations:
            iteration += 1
            session.state = AgentState.THINKING
            self._emit("iteration", iteration)

            # Retrieve relevant memories
            memory_context = ""
            if self.memory:
                memories = await self.memory.recall(turn.user_message, limit=5)
                if memories:
                    memory_context = "\n\nRelevant context from memory:\n" + "\n".join(
                        f"- {m.content}" for m in memories
                    )

            # Prepare messages with memory context
            messages = list(session.messages)
            if memory_context:
                messages.append(Message(role="system", content=memory_context))

            # Get tool definitions
            tool_defs = [
                ToolDefinition(
                    name=t.name,
                    description=t.description,
                    parameters=t.get_definition().to_json_schema()["properties"],
                    required=t.get_definition().to_json_schema()["required"],
                )
                for t in self.tools.list_tools()
            ]

            # Call LLM
            response = await self._llm_client.complete(
                messages=messages,
                tools=tool_defs if tool_defs else None,
            )

            turn.llm_response = response

            # Check for tool calls
            if response.tool_calls:
                session.state = AgentState.EXECUTING
                self._emit("state_change", AgentState.EXECUTING)

                # Execute tools
                tool_results = await self._execute_tool_calls(response.tool_calls)
                turn.tool_calls.extend(response.tool_calls)
                turn.tool_results.extend(tool_results)

                # Add tool results to conversation
                for tc, tr in zip(response.tool_calls, tool_results):
                    session.add_message(
                        role="assistant",
                        content=f"Calling tool: {tc.name}",
                    )
                    session.add_message(
                        role="tool",
                        content=json.dumps({
                            "tool": tc.name,
                            "result": tr.result if tr.success else tr.error,
                            "success": tr.success,
                        }),
                        tool_call_id=tc.id,
                    )

                # Continue loop for next iteration
                continue

            # No tool calls - we have a final response
            return response.content

        # Max iterations reached
        return "I apologize, but I was unable to complete the task within the allowed number of iterations."

    async def _execute_tool_calls(
        self,
        tool_calls: list[ToolCall],
    ) -> list[ToolResult]:
        """Execute a list of tool calls."""
        results = []

        for tc in tool_calls:
            self._emit("tool_call", {"name": tc.name, "args": tc.arguments})

            result = await self.tools.execute(tc.name, **tc.arguments)
            results.append(result)

            self._emit("tool_result", {"name": tc.name, "result": result})

            # Store tool usage in memory
            if self.memory:
                await self.memory.remember(
                    content=f"Used tool {tc.name}: {json.dumps(tc.arguments)[:200]}",
                    memory_type=MemoryType.PROCEDURAL,
                    importance=0.5,
                    tags=["tool_usage", tc.name],
                )

        return results

    def get_thought_tree(self) -> ThoughtTree:
        """Get the current thought tree from reasoning."""
        return self.reasoning_engine.get_thought_tree()

    def get_visualization_data(self) -> dict[str, Any]:
        """Get data for visualizing agent state and reasoning."""
        reasoning_data = self.reasoning_engine.get_visualization_data()

        session_data = {}
        if self._current_session:
            session_data = {
                "session_id": str(self._current_session.id),
                "state": self._current_session.state.value,
                "turns_count": len(self._current_session.turns),
                "messages_count": len(self._current_session.messages),
            }

        memory_data = {}
        if self.memory:
            memory_data = self.memory.get_stats()

        return {
            "agent": {
                "name": self.name,
                "state": self.state.value,
                "config": {
                    "reasoning_strategy": self.config.reasoning_strategy.value,
                    "execution_mode": self.config.execution_mode.value,
                    "max_iterations": self.config.max_iterations,
                },
            },
            "session": session_data,
            "reasoning": reasoning_data,
            "memory": memory_data,
            "tools": {
                "registered": self.tools.list_names(),
                "count": len(self.tools.list_tools()),
            },
        }

    def reset(self) -> None:
        """Reset the agent state."""
        self._current_session = None
        self.state = AgentState.IDLE
        self.reasoning_engine = ReasoningEngine(
            strategy=self.config.reasoning_strategy,
            max_depth=self.config.max_reasoning_depth,
            max_branches=self.config.max_reasoning_branches,
            confidence_threshold=self.config.confidence_threshold,
            enable_parallel=self.config.enable_parallel_reasoning,
        )
        self._emit("reset", None)


class AgentTeam:
    """
    A team of agents working together.

    Supports:
    - Agent coordination
    - Task delegation
    - Result aggregation
    """

    def __init__(self, name: str, agents: list[Agent] | None = None):
        self.name = name
        self.agents: dict[str, Agent] = {}
        for agent in (agents or []):
            self.agents[agent.name] = agent

        self.orchestrator = Orchestrator()

    def add_agent(self, agent: Agent) -> None:
        """Add an agent to the team."""
        self.agents[agent.name] = agent

    def remove_agent(self, name: str) -> None:
        """Remove an agent from the team."""
        self.agents.pop(name, None)

    async def delegate(
        self,
        task: str,
        agent_name: str | None = None,
        context: ExecutionContext | None = None,
    ) -> Result[str]:
        """
        Delegate a task to an agent.

        If agent_name is not specified, selects the best agent for the task.
        """
        if agent_name:
            agent = self.agents.get(agent_name)
            if not agent:
                return Result.fail(f"Agent not found: {agent_name}")
        else:
            # Simple selection - use first agent
            # In practice, this could use more sophisticated routing
            agent = next(iter(self.agents.values()), None)
            if not agent:
                return Result.fail("No agents available")

        return await agent.run(task, context)

    async def collaborate(
        self,
        task: str,
        context: ExecutionContext | None = None,
    ) -> Result[dict[str, str]]:
        """
        Have all agents collaborate on a task.

        Each agent provides their perspective, and results are aggregated.
        """
        results: dict[str, str] = {}

        async def run_agent(name: str, agent: Agent) -> tuple[str, Result[str]]:
            return name, await agent.run(task, context)

        tasks = [run_agent(name, agent) for name, agent in self.agents.items()]
        completed = await asyncio.gather(*tasks, return_exceptions=True)

        for item in completed:
            if isinstance(item, Exception):
                continue
            name, result = item
            if result.success:
                results[name] = result.value

        return Result.ok(results)
