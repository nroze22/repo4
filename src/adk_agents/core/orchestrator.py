"""
Task Orchestrator for ADK Agents.

Manages complex multi-step task execution with:
- Task graph construction and execution
- Dependency management
- Parallel task execution
- Progress tracking and visualization
"""

from __future__ import annotations

import asyncio
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Callable, Coroutine, Generic, TypeVar
from uuid import UUID, uuid4

import networkx as nx
from pydantic import BaseModel, Field, ConfigDict

from adk_agents.core.types import Status, Priority, ExecutionContext, Result


T = TypeVar("T")


class TaskType(str, Enum):
    """Types of tasks in the execution graph."""
    REASONING = "reasoning"
    TOOL_CALL = "tool_call"
    DECISION = "decision"
    AGGREGATION = "aggregation"
    VALIDATION = "validation"
    CHECKPOINT = "checkpoint"


@dataclass
class TaskNode:
    """
    A node in the task execution graph.

    Represents a single unit of work with dependencies,
    execution logic, and result handling.
    """
    id: UUID = field(default_factory=uuid4)
    name: str = ""
    description: str = ""
    task_type: TaskType = TaskType.REASONING
    priority: Priority = Priority.MEDIUM
    status: Status = Status.PENDING

    # Execution configuration
    timeout_seconds: float = 60.0
    max_retries: int = 3
    retry_count: int = 0

    # Dependencies and relationships
    dependency_ids: list[UUID] = field(default_factory=list)
    dependent_ids: list[UUID] = field(default_factory=list)

    # Execution details
    executor: Callable[..., Coroutine[Any, Any, Any]] | None = None
    kwargs: dict[str, Any] = field(default_factory=dict)
    result: Any = None
    error: str | None = None

    # Timing
    created_at: datetime = field(default_factory=datetime.now)
    started_at: datetime | None = None
    completed_at: datetime | None = None

    # Metadata
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def execution_time_ms(self) -> float | None:
        """Get execution time in milliseconds."""
        if self.started_at and self.completed_at:
            return (self.completed_at - self.started_at).total_seconds() * 1000
        return None

    @property
    def is_ready(self) -> bool:
        """Check if all dependencies are satisfied."""
        return self.status == Status.PENDING

    def mark_running(self) -> None:
        """Mark task as running."""
        self.status = Status.RUNNING
        self.started_at = datetime.now()

    def mark_completed(self, result: Any = None) -> None:
        """Mark task as completed."""
        self.status = Status.COMPLETED
        self.result = result
        self.completed_at = datetime.now()

    def mark_failed(self, error: str) -> None:
        """Mark task as failed."""
        self.status = Status.FAILED
        self.error = error
        self.completed_at = datetime.now()

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary."""
        return {
            "id": str(self.id),
            "name": self.name,
            "description": self.description,
            "task_type": self.task_type.value,
            "priority": self.priority.value,
            "status": self.status.value,
            "dependency_ids": [str(d) for d in self.dependency_ids],
            "dependent_ids": [str(d) for d in self.dependent_ids],
            "execution_time_ms": self.execution_time_ms,
            "error": self.error,
            "metadata": self.metadata,
        }


class TaskGraph:
    """
    A directed acyclic graph (DAG) of tasks.

    Manages task dependencies, execution order,
    and parallel execution opportunities.
    """

    def __init__(self, name: str = "task_graph"):
        self.name = name
        self.nodes: dict[UUID, TaskNode] = {}
        self.graph = nx.DiGraph()
        self._execution_order: list[UUID] | None = None

    def add_task(
        self,
        name: str,
        executor: Callable[..., Coroutine[Any, Any, Any]],
        dependencies: list[UUID] | None = None,
        task_type: TaskType = TaskType.REASONING,
        priority: Priority = Priority.MEDIUM,
        timeout_seconds: float = 60.0,
        **kwargs: Any,
    ) -> TaskNode:
        """Add a task to the graph."""
        node = TaskNode(
            name=name,
            task_type=task_type,
            priority=priority,
            timeout_seconds=timeout_seconds,
            executor=executor,
            kwargs=kwargs,
            dependency_ids=dependencies or [],
        )

        self.nodes[node.id] = node
        self.graph.add_node(str(node.id))

        # Add dependency edges
        for dep_id in node.dependency_ids:
            if dep_id in self.nodes:
                self.graph.add_edge(str(dep_id), str(node.id))
                self.nodes[dep_id].dependent_ids.append(node.id)

        # Invalidate cached execution order
        self._execution_order = None

        return node

    def add_dependency(self, task_id: UUID, depends_on: UUID) -> None:
        """Add a dependency between tasks."""
        if task_id not in self.nodes or depends_on not in self.nodes:
            raise ValueError("Invalid task IDs")

        self.nodes[task_id].dependency_ids.append(depends_on)
        self.nodes[depends_on].dependent_ids.append(task_id)
        self.graph.add_edge(str(depends_on), str(task_id))
        self._execution_order = None

    def get_execution_order(self) -> list[UUID]:
        """Get topologically sorted execution order."""
        if self._execution_order is None:
            try:
                sorted_nodes = nx.topological_sort(self.graph)
                self._execution_order = [UUID(n) for n in sorted_nodes]
            except nx.NetworkXUnfeasible:
                raise ValueError("Task graph contains cycles")
        return self._execution_order

    def get_ready_tasks(self) -> list[TaskNode]:
        """Get all tasks that are ready to execute."""
        ready = []
        for node in self.nodes.values():
            if node.status != Status.PENDING:
                continue

            # Check all dependencies are completed
            all_deps_complete = all(
                self.nodes[dep_id].status == Status.COMPLETED
                for dep_id in node.dependency_ids
                if dep_id in self.nodes
            )

            if all_deps_complete:
                ready.append(node)

        # Sort by priority
        ready.sort(key=lambda n: n.priority.value)
        return ready

    def get_parallel_groups(self) -> list[list[TaskNode]]:
        """Get groups of tasks that can be executed in parallel."""
        groups: list[list[TaskNode]] = []
        remaining = set(self.nodes.keys())

        while remaining:
            # Find all tasks with no unexecuted dependencies
            current_group = []
            for task_id in remaining:
                node = self.nodes[task_id]
                deps_satisfied = all(
                    dep_id not in remaining
                    for dep_id in node.dependency_ids
                )
                if deps_satisfied:
                    current_group.append(node)

            if not current_group:
                raise ValueError("Task graph contains cycles")

            groups.append(current_group)
            for node in current_group:
                remaining.remove(node.id)

        return groups

    def get_critical_path(self) -> list[TaskNode]:
        """Get the critical path (longest execution path)."""
        if not self.nodes:
            return []

        # Find nodes with no dependents (end nodes)
        end_nodes = [
            n for n in self.nodes.values()
            if not n.dependent_ids
        ]

        if not end_nodes:
            return []

        # Calculate longest path to each end node
        longest_path: list[TaskNode] = []

        for end_node in end_nodes:
            path = self._get_longest_path_to(end_node.id)
            if len(path) > len(longest_path):
                longest_path = path

        return longest_path

    def _get_longest_path_to(self, target_id: UUID) -> list[TaskNode]:
        """Get the longest path to a target node."""
        node = self.nodes[target_id]

        if not node.dependency_ids:
            return [node]

        longest_prefix: list[TaskNode] = []
        for dep_id in node.dependency_ids:
            if dep_id in self.nodes:
                path = self._get_longest_path_to(dep_id)
                if len(path) > len(longest_prefix):
                    longest_prefix = path

        return longest_prefix + [node]

    def to_dict(self) -> dict[str, Any]:
        """Convert graph to dictionary."""
        return {
            "name": self.name,
            "nodes": {str(k): v.to_dict() for k, v in self.nodes.items()},
            "edges": list(self.graph.edges()),
        }

    def to_visualization_format(self) -> dict[str, Any]:
        """Convert to format suitable for visualization."""
        nodes = []
        edges = []

        for node in self.nodes.values():
            nodes.append({
                "id": str(node.id),
                "label": node.name,
                "type": node.task_type.value,
                "status": node.status.value,
                "priority": node.priority.value,
            })

            for dep_id in node.dependency_ids:
                edges.append({
                    "source": str(dep_id),
                    "target": str(node.id),
                })

        return {"nodes": nodes, "edges": edges}


class Orchestrator:
    """
    Task orchestrator for executing complex task graphs.

    Features:
    - Parallel task execution with dependency management
    - Progress tracking and status updates
    - Error handling and recovery
    - Real-time visualization support
    """

    def __init__(
        self,
        max_concurrent: int = 5,
        default_timeout: float = 60.0,
        retry_failed: bool = True,
        max_retries: int = 3,
    ):
        self.max_concurrent = max_concurrent
        self.default_timeout = default_timeout
        self.retry_failed = retry_failed
        self.max_retries = max_retries

        self._semaphore = asyncio.Semaphore(max_concurrent)
        self._progress_callbacks: list[Callable[[TaskNode], None]] = []
        self._current_graph: TaskGraph | None = None

    def on_progress(self, callback: Callable[[TaskNode], None]) -> None:
        """Register a progress callback."""
        self._progress_callbacks.append(callback)

    async def execute(
        self,
        graph: TaskGraph,
        context: ExecutionContext | None = None,
    ) -> dict[UUID, Result[Any]]:
        """
        Execute a task graph.

        Returns a dictionary mapping task IDs to their results.
        """
        context = context or ExecutionContext()
        self._current_graph = graph
        results: dict[UUID, Result[Any]] = {}

        # Get parallel execution groups
        groups = graph.get_parallel_groups()

        for group in groups:
            # Execute group in parallel
            group_results = await self._execute_group(group, context)

            for node, result in zip(group, group_results):
                results[node.id] = result

                # Stop if critical task failed
                if not result.success and node.priority == Priority.CRITICAL:
                    return results

        return results

    async def execute_streaming(
        self,
        graph: TaskGraph,
        context: ExecutionContext | None = None,
    ):
        """Execute task graph with streaming progress updates."""
        context = context or ExecutionContext()
        self._current_graph = graph

        # Get parallel execution groups
        groups = graph.get_parallel_groups()

        for group_idx, group in enumerate(groups):
            yield {
                "type": "group_start",
                "group_index": group_idx,
                "tasks": [n.to_dict() for n in group],
            }

            # Execute group
            tasks = [
                self._execute_task(node, context)
                for node in group
            ]

            for coro in asyncio.as_completed(tasks):
                node, result = await coro
                yield {
                    "type": "task_complete",
                    "task": node.to_dict(),
                    "result": {
                        "success": result.success,
                        "value": str(result.value)[:200] if result.value else None,
                        "error": result.error,
                    },
                }

            yield {
                "type": "group_complete",
                "group_index": group_idx,
            }

        yield {"type": "execution_complete"}

    async def _execute_group(
        self,
        group: list[TaskNode],
        context: ExecutionContext,
    ) -> list[Result[Any]]:
        """Execute a group of tasks in parallel."""
        tasks = [
            self._execute_task(node, context)
            for node in group
        ]

        completed = await asyncio.gather(*tasks, return_exceptions=True)

        results = []
        for item in completed:
            if isinstance(item, Exception):
                results.append(Result.fail(str(item)))
            else:
                _, result = item
                results.append(result)

        return results

    async def _execute_task(
        self,
        node: TaskNode,
        context: ExecutionContext,
    ) -> tuple[TaskNode, Result[Any]]:
        """Execute a single task with semaphore control."""
        async with self._semaphore:
            node.mark_running()
            self._notify_progress(node)

            try:
                if node.executor is None:
                    raise ValueError(f"No executor for task {node.name}")

                # Execute with timeout
                result = await asyncio.wait_for(
                    node.executor(**node.kwargs),
                    timeout=node.timeout_seconds,
                )

                node.mark_completed(result)
                self._notify_progress(node)

                return node, Result.ok(result)

            except asyncio.TimeoutError:
                error = f"Task {node.name} timed out after {node.timeout_seconds}s"
                node.mark_failed(error)
                self._notify_progress(node)

                # Retry if configured
                if self.retry_failed and node.retry_count < self.max_retries:
                    node.retry_count += 1
                    node.status = Status.PENDING
                    return await self._execute_task(node, context)

                return node, Result.fail(error)

            except Exception as e:
                error = str(e)
                node.mark_failed(error)
                self._notify_progress(node)

                # Retry if configured
                if self.retry_failed and node.retry_count < self.max_retries:
                    node.retry_count += 1
                    node.status = Status.PENDING
                    return await self._execute_task(node, context)

                return node, Result.fail(error)

    def _notify_progress(self, node: TaskNode) -> None:
        """Notify all progress callbacks."""
        for callback in self._progress_callbacks:
            try:
                callback(node)
            except Exception:
                pass  # Don't let callback errors affect execution

    def get_progress(self) -> dict[str, Any]:
        """Get current execution progress."""
        if not self._current_graph:
            return {"status": "idle"}

        nodes = list(self._current_graph.nodes.values())
        total = len(nodes)
        completed = sum(1 for n in nodes if n.status == Status.COMPLETED)
        failed = sum(1 for n in nodes if n.status == Status.FAILED)
        running = sum(1 for n in nodes if n.status == Status.RUNNING)
        pending = sum(1 for n in nodes if n.status == Status.PENDING)

        return {
            "status": "running" if running > 0 else "complete" if pending == 0 else "pending",
            "total": total,
            "completed": completed,
            "failed": failed,
            "running": running,
            "pending": pending,
            "progress_percent": (completed / total * 100) if total > 0 else 0,
        }


class PipelineStage(BaseModel):
    """A stage in an execution pipeline."""
    model_config = ConfigDict(frozen=True)

    name: str
    description: str = ""
    parallel: bool = False
    tasks: list[str] = Field(default_factory=list)


class Pipeline:
    """
    A sequential pipeline of execution stages.

    Simplifies common patterns of task execution
    where stages must be executed in order.
    """

    def __init__(self, name: str, stages: list[PipelineStage] | None = None):
        self.name = name
        self.stages = stages or []
        self._executors: dict[str, Callable] = {}

    def add_stage(
        self,
        name: str,
        description: str = "",
        parallel: bool = False,
    ) -> PipelineStage:
        """Add a new stage to the pipeline."""
        stage = PipelineStage(
            name=name,
            description=description,
            parallel=parallel,
        )
        self.stages.append(stage)
        return stage

    def register_executor(
        self,
        task_name: str,
        executor: Callable[..., Coroutine[Any, Any, Any]],
    ) -> None:
        """Register an executor for a task."""
        self._executors[task_name] = executor

    def to_task_graph(self) -> TaskGraph:
        """Convert pipeline to a task graph."""
        graph = TaskGraph(name=self.name)
        previous_stage_ids: list[UUID] = []

        for stage in self.stages:
            stage_ids: list[UUID] = []

            for task_name in stage.tasks:
                executor = self._executors.get(task_name)
                if not executor:
                    raise ValueError(f"No executor registered for task: {task_name}")

                node = graph.add_task(
                    name=task_name,
                    executor=executor,
                    dependencies=previous_stage_ids if not stage.parallel else [],
                )
                stage_ids.append(node.id)

            # If not parallel, each task in stage depends on previous tasks
            if not stage.parallel and len(stage_ids) > 1:
                for i in range(1, len(stage_ids)):
                    graph.add_dependency(stage_ids[i], stage_ids[i - 1])

            previous_stage_ids = stage_ids

        return graph
