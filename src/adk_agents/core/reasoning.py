"""
Advanced Reasoning Engine with Parallel Execution and Thought Tree Visualization.

This module implements a sophisticated multi-step reasoning system that supports:
- Parallel branch exploration (speculative execution)
- Thought tree visualization
- Adaptive reasoning strategies
- Branch pruning and merging
"""

from __future__ import annotations

import asyncio
import json
from abc import ABC, abstractmethod
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum, auto
from typing import Any, Callable, Coroutine, TypeVar, Generic
from uuid import UUID, uuid4

import networkx as nx
from pydantic import BaseModel, Field, ConfigDict

from adk_agents.core.types import (
    Status,
    Priority,
    ThoughtType,
    ExecutionMode,
    ExecutionContext,
    Span,
    Result,
)


T = TypeVar("T")


class ReasoningStrategy(str, Enum):
    """Strategies for reasoning and decision making."""
    CHAIN_OF_THOUGHT = "chain_of_thought"
    TREE_OF_THOUGHT = "tree_of_thought"
    GRAPH_OF_THOUGHT = "graph_of_thought"
    SELF_CONSISTENCY = "self_consistency"
    REFLEXION = "reflexion"
    REACT = "react"
    PLAN_AND_SOLVE = "plan_and_solve"
    DECOMPOSITION = "decomposition"


class BranchingStrategy(str, Enum):
    """Strategies for creating thought branches."""
    BREADTH_FIRST = "breadth_first"
    DEPTH_FIRST = "depth_first"
    BEST_FIRST = "best_first"
    MONTE_CARLO = "monte_carlo"
    BEAM_SEARCH = "beam_search"


@dataclass
class ThoughtNode:
    """
    A node in the thought tree representing a single step of reasoning.

    Each node contains the thought content, type, confidence score,
    and connections to parent/child nodes forming a tree structure.
    """
    id: UUID = field(default_factory=uuid4)
    type: ThoughtType = ThoughtType.OBSERVATION
    content: str = ""
    reasoning: str = ""
    confidence: float = 0.0
    score: float = 0.0  # Evaluation score for pruning
    parent_id: UUID | None = None
    children_ids: list[UUID] = field(default_factory=list)
    branch_id: UUID | None = None
    depth: int = 0
    status: Status = Status.PENDING
    metadata: dict[str, Any] = field(default_factory=dict)
    created_at: datetime = field(default_factory=datetime.now)
    completed_at: datetime | None = None
    execution_time_ms: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for serialization."""
        return {
            "id": str(self.id),
            "type": self.type.value,
            "content": self.content,
            "reasoning": self.reasoning,
            "confidence": self.confidence,
            "score": self.score,
            "parent_id": str(self.parent_id) if self.parent_id else None,
            "children_ids": [str(c) for c in self.children_ids],
            "branch_id": str(self.branch_id) if self.branch_id else None,
            "depth": self.depth,
            "status": self.status.value,
            "metadata": self.metadata,
            "created_at": self.created_at.isoformat(),
            "execution_time_ms": self.execution_time_ms,
        }

    def mark_complete(self) -> None:
        """Mark the node as completed."""
        self.completed_at = datetime.now()
        self.status = Status.COMPLETED
        if self.created_at:
            self.execution_time_ms = (
                self.completed_at - self.created_at
            ).total_seconds() * 1000


@dataclass
class ThoughtBranch:
    """
    A branch in the thought tree representing an exploration path.

    Branches allow parallel exploration of different reasoning paths,
    with scoring for pruning and selection.
    """
    id: UUID = field(default_factory=uuid4)
    name: str = ""
    description: str = ""
    root_node_id: UUID | None = None
    node_ids: list[UUID] = field(default_factory=list)
    score: float = 0.0
    confidence: float = 0.0
    priority: Priority = Priority.MEDIUM
    status: Status = Status.PENDING
    is_primary: bool = False
    parent_branch_id: UUID | None = None
    child_branch_ids: list[UUID] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    created_at: datetime = field(default_factory=datetime.now)

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for serialization."""
        return {
            "id": str(self.id),
            "name": self.name,
            "description": self.description,
            "root_node_id": str(self.root_node_id) if self.root_node_id else None,
            "node_ids": [str(n) for n in self.node_ids],
            "score": self.score,
            "confidence": self.confidence,
            "priority": self.priority.value,
            "status": self.status.value,
            "is_primary": self.is_primary,
            "parent_branch_id": str(self.parent_branch_id) if self.parent_branch_id else None,
            "child_branch_ids": [str(b) for b in self.child_branch_ids],
            "metadata": self.metadata,
            "created_at": self.created_at.isoformat(),
        }


class ThoughtTree:
    """
    A tree structure for organizing and visualizing reasoning.

    The thought tree supports:
    - Multi-branch parallel exploration
    - Node scoring and pruning
    - Path extraction and analysis
    - Graph-based operations using NetworkX
    """

    def __init__(self, max_depth: int = 10, max_branches: int = 5):
        self.max_depth = max_depth
        self.max_branches = max_branches
        self.nodes: dict[UUID, ThoughtNode] = {}
        self.branches: dict[UUID, ThoughtBranch] = {}
        self.root_id: UUID | None = None
        self.graph = nx.DiGraph()
        self._primary_branch_id: UUID | None = None

    def add_node(
        self,
        content: str,
        thought_type: ThoughtType = ThoughtType.OBSERVATION,
        parent_id: UUID | None = None,
        branch_id: UUID | None = None,
        confidence: float = 0.0,
        reasoning: str = "",
        metadata: dict[str, Any] | None = None,
    ) -> ThoughtNode:
        """Add a new node to the thought tree."""
        parent = self.nodes.get(parent_id) if parent_id else None
        depth = parent.depth + 1 if parent else 0

        if depth > self.max_depth:
            raise ValueError(f"Maximum depth {self.max_depth} exceeded")

        node = ThoughtNode(
            type=thought_type,
            content=content,
            reasoning=reasoning,
            confidence=confidence,
            parent_id=parent_id,
            branch_id=branch_id or self._primary_branch_id,
            depth=depth,
            metadata=metadata or {},
        )

        self.nodes[node.id] = node
        self.graph.add_node(str(node.id), **node.to_dict())

        if parent:
            parent.children_ids.append(node.id)
            self.graph.add_edge(str(parent_id), str(node.id))

        if self.root_id is None:
            self.root_id = node.id

        # Add to branch if specified
        if node.branch_id and node.branch_id in self.branches:
            self.branches[node.branch_id].node_ids.append(node.id)

        return node

    def create_branch(
        self,
        name: str,
        from_node_id: UUID | None = None,
        description: str = "",
        is_primary: bool = False,
        parent_branch_id: UUID | None = None,
    ) -> ThoughtBranch:
        """Create a new exploration branch."""
        if len(self.branches) >= self.max_branches and not is_primary:
            # Prune lowest scoring branch
            self._prune_lowest_branch()

        branch = ThoughtBranch(
            name=name,
            description=description,
            root_node_id=from_node_id,
            is_primary=is_primary,
            parent_branch_id=parent_branch_id,
        )

        self.branches[branch.id] = branch

        if is_primary:
            self._primary_branch_id = branch.id

        if parent_branch_id and parent_branch_id in self.branches:
            self.branches[parent_branch_id].child_branch_ids.append(branch.id)

        return branch

    def _prune_lowest_branch(self) -> None:
        """Remove the lowest scoring non-primary branch."""
        non_primary = [
            b for b in self.branches.values()
            if not b.is_primary and b.status != Status.COMPLETED
        ]
        if non_primary:
            lowest = min(non_primary, key=lambda b: b.score)
            self.branches[lowest.id].status = Status.CANCELLED

    def get_path_to_node(self, node_id: UUID) -> list[ThoughtNode]:
        """Get the path from root to a specific node."""
        path = []
        current_id = node_id

        while current_id is not None:
            node = self.nodes.get(current_id)
            if node:
                path.append(node)
                current_id = node.parent_id
            else:
                break

        return list(reversed(path))

    def get_branch_nodes(self, branch_id: UUID) -> list[ThoughtNode]:
        """Get all nodes in a branch."""
        branch = self.branches.get(branch_id)
        if not branch:
            return []
        return [self.nodes[nid] for nid in branch.node_ids if nid in self.nodes]

    def get_leaf_nodes(self) -> list[ThoughtNode]:
        """Get all leaf nodes (nodes with no children)."""
        return [
            node for node in self.nodes.values()
            if not node.children_ids
        ]

    def get_active_branches(self) -> list[ThoughtBranch]:
        """Get all active (non-completed, non-cancelled) branches."""
        return [
            b for b in self.branches.values()
            if b.status not in (Status.COMPLETED, Status.CANCELLED)
        ]

    def score_branch(self, branch_id: UUID) -> float:
        """Calculate aggregate score for a branch."""
        nodes = self.get_branch_nodes(branch_id)
        if not nodes:
            return 0.0

        # Weighted average of node scores and confidences
        total_score = sum(n.score * n.confidence for n in nodes)
        total_weight = sum(n.confidence for n in nodes) or 1.0
        return total_score / total_weight

    def get_best_path(self) -> list[ThoughtNode]:
        """Get the highest-scoring path through the tree."""
        leaves = self.get_leaf_nodes()
        if not leaves:
            return []

        best_leaf = max(leaves, key=lambda n: n.score * n.confidence)
        return self.get_path_to_node(best_leaf.id)

    def to_dict(self) -> dict[str, Any]:
        """Convert entire tree to dictionary for serialization."""
        return {
            "root_id": str(self.root_id) if self.root_id else None,
            "max_depth": self.max_depth,
            "max_branches": self.max_branches,
            "nodes": {str(k): v.to_dict() for k, v in self.nodes.items()},
            "branches": {str(k): v.to_dict() for k, v in self.branches.items()},
            "primary_branch_id": str(self._primary_branch_id) if self._primary_branch_id else None,
        }

    def to_visualization_format(self) -> dict[str, Any]:
        """Convert to format suitable for visualization."""
        nodes = []
        edges = []

        for node in self.nodes.values():
            nodes.append({
                "id": str(node.id),
                "label": node.content[:50] + "..." if len(node.content) > 50 else node.content,
                "type": node.type.value,
                "depth": node.depth,
                "score": node.score,
                "confidence": node.confidence,
                "status": node.status.value,
                "branch_id": str(node.branch_id) if node.branch_id else None,
            })

            if node.parent_id:
                edges.append({
                    "source": str(node.parent_id),
                    "target": str(node.id),
                })

        return {
            "nodes": nodes,
            "edges": edges,
            "branches": [b.to_dict() for b in self.branches.values()],
        }


class ParallelExecutor:
    """
    Executor for running parallel reasoning branches.

    Supports:
    - Concurrent branch exploration
    - Result aggregation and scoring
    - Early termination on success
    - Resource management
    """

    def __init__(
        self,
        max_concurrent: int = 3,
        timeout_seconds: float = 60.0,
        early_termination_threshold: float = 0.95,
    ):
        self.max_concurrent = max_concurrent
        self.timeout_seconds = timeout_seconds
        self.early_termination_threshold = early_termination_threshold
        self._semaphore = asyncio.Semaphore(max_concurrent)
        self._results: dict[str, Any] = {}
        self._cancel_event = asyncio.Event()

    async def execute_branches(
        self,
        branches: list[tuple[str, Coroutine[Any, Any, T]]],
        aggregation_strategy: str = "best",
    ) -> list[Result[T]]:
        """
        Execute multiple branches in parallel.

        Args:
            branches: List of (branch_name, coroutine) tuples
            aggregation_strategy: How to aggregate results ("best", "all", "majority")

        Returns:
            List of results from all branches
        """
        self._cancel_event.clear()
        tasks = []

        for name, coro in branches:
            task = asyncio.create_task(
                self._execute_with_semaphore(name, coro)
            )
            tasks.append((name, task))

        results: list[Result[T]] = []

        try:
            done, pending = await asyncio.wait(
                [t for _, t in tasks],
                timeout=self.timeout_seconds,
                return_when=asyncio.FIRST_COMPLETED if aggregation_strategy == "best" else asyncio.ALL_COMPLETED,
            )

            for name, task in tasks:
                if task in done:
                    try:
                        result = task.result()
                        results.append(Result.ok(result, branch=name))

                        # Check for early termination
                        if (
                            aggregation_strategy == "best"
                            and hasattr(result, "confidence")
                            and result.confidence >= self.early_termination_threshold
                        ):
                            self._cancel_event.set()
                            break
                    except Exception as e:
                        results.append(Result.fail(str(e), branch=name))
                else:
                    task.cancel()
                    results.append(Result.fail("Timeout", branch=name))

        except asyncio.CancelledError:
            for _, task in tasks:
                task.cancel()
            raise

        return results

    async def _execute_with_semaphore(
        self,
        name: str,
        coro: Coroutine[Any, Any, T],
    ) -> T:
        """Execute a coroutine with semaphore control."""
        async with self._semaphore:
            if self._cancel_event.is_set():
                raise asyncio.CancelledError("Early termination triggered")
            return await coro

    async def execute_with_fallback(
        self,
        primary: Coroutine[Any, Any, T],
        fallbacks: list[Coroutine[Any, Any, T]],
    ) -> Result[T]:
        """Execute primary with fallback options."""
        try:
            result = await asyncio.wait_for(primary, timeout=self.timeout_seconds)
            return Result.ok(result)
        except Exception as e:
            for i, fallback in enumerate(fallbacks):
                try:
                    result = await asyncio.wait_for(
                        fallback,
                        timeout=self.timeout_seconds / (i + 2),
                    )
                    return Result.ok(result, fallback_used=i + 1)
                except Exception:
                    continue
            return Result.fail(str(e))


class ReasoningStep(BaseModel):
    """A single step in the reasoning process."""
    model_config = ConfigDict(frozen=True)

    thought: str
    action: str | None = None
    observation: str | None = None
    reflection: str | None = None
    confidence: float = 0.0
    metadata: dict[str, Any] = Field(default_factory=dict)


class ReasoningEngine:
    """
    Advanced reasoning engine supporting multiple strategies.

    Features:
    - Multiple reasoning strategies (CoT, ToT, GoT, ReAct, etc.)
    - Parallel branch exploration
    - Self-reflection and error correction
    - Adaptive strategy selection
    """

    def __init__(
        self,
        strategy: ReasoningStrategy = ReasoningStrategy.TREE_OF_THOUGHT,
        branching_strategy: BranchingStrategy = BranchingStrategy.BEST_FIRST,
        max_depth: int = 10,
        max_branches: int = 5,
        max_iterations: int = 20,
        confidence_threshold: float = 0.8,
        enable_reflection: bool = True,
        enable_parallel: bool = True,
    ):
        self.strategy = strategy
        self.branching_strategy = branching_strategy
        self.max_depth = max_depth
        self.max_branches = max_branches
        self.max_iterations = max_iterations
        self.confidence_threshold = confidence_threshold
        self.enable_reflection = enable_reflection
        self.enable_parallel = enable_parallel

        self.thought_tree = ThoughtTree(max_depth=max_depth, max_branches=max_branches)
        self.executor = ParallelExecutor(max_concurrent=max_branches)
        self.steps: list[ReasoningStep] = []
        self._iteration = 0

    async def reason(
        self,
        problem: str,
        context: ExecutionContext | None = None,
        think_fn: Callable[[str, list[ReasoningStep]], Coroutine[Any, Any, ReasoningStep]] | None = None,
        evaluate_fn: Callable[[ReasoningStep], Coroutine[Any, Any, float]] | None = None,
    ) -> Result[list[ReasoningStep]]:
        """
        Execute the reasoning process for a given problem.

        Args:
            problem: The problem to reason about
            context: Execution context
            think_fn: Function to generate next reasoning step
            evaluate_fn: Function to evaluate a reasoning step

        Returns:
            Result containing the reasoning steps
        """
        context = context or ExecutionContext()
        self.steps = []
        self._iteration = 0

        # Create primary branch
        primary_branch = self.thought_tree.create_branch(
            name="primary",
            description="Main reasoning path",
            is_primary=True,
        )

        # Add initial observation
        initial_node = self.thought_tree.add_node(
            content=problem,
            thought_type=ThoughtType.OBSERVATION,
            branch_id=primary_branch.id,
        )
        initial_node.status = Status.COMPLETED

        try:
            if self.strategy == ReasoningStrategy.CHAIN_OF_THOUGHT:
                result = await self._chain_of_thought(problem, think_fn, evaluate_fn)
            elif self.strategy == ReasoningStrategy.TREE_OF_THOUGHT:
                result = await self._tree_of_thought(problem, think_fn, evaluate_fn)
            elif self.strategy == ReasoningStrategy.REACT:
                result = await self._react(problem, think_fn, evaluate_fn)
            elif self.strategy == ReasoningStrategy.REFLEXION:
                result = await self._reflexion(problem, think_fn, evaluate_fn)
            else:
                result = await self._chain_of_thought(problem, think_fn, evaluate_fn)

            return Result.ok(self.steps, strategy=self.strategy.value)

        except Exception as e:
            return Result.fail(str(e), strategy=self.strategy.value, steps=self.steps)

    async def _chain_of_thought(
        self,
        problem: str,
        think_fn: Callable | None,
        evaluate_fn: Callable | None,
    ) -> None:
        """Execute chain-of-thought reasoning."""
        while self._iteration < self.max_iterations:
            self._iteration += 1

            if think_fn:
                step = await think_fn(problem, self.steps)
            else:
                step = ReasoningStep(
                    thought=f"Step {self._iteration}: Analyzing...",
                    confidence=0.5,
                )

            if evaluate_fn:
                step = ReasoningStep(
                    **{**step.model_dump(), "confidence": await evaluate_fn(step)}
                )

            self.steps.append(step)

            # Add to thought tree
            parent_id = None
            if len(self.steps) > 1:
                nodes = list(self.thought_tree.nodes.values())
                if nodes:
                    parent_id = nodes[-1].id

            node = self.thought_tree.add_node(
                content=step.thought,
                thought_type=ThoughtType.ANALYSIS,
                parent_id=parent_id,
                confidence=step.confidence,
            )
            node.mark_complete()

            if step.confidence >= self.confidence_threshold:
                break

    async def _tree_of_thought(
        self,
        problem: str,
        think_fn: Callable | None,
        evaluate_fn: Callable | None,
    ) -> None:
        """Execute tree-of-thought reasoning with parallel branches."""
        frontier: deque[tuple[UUID, int]] = deque()

        # Start from root
        root_nodes = [n for n in self.thought_tree.nodes.values() if n.parent_id is None]
        if root_nodes:
            frontier.append((root_nodes[0].id, 0))

        best_score = 0.0
        best_path: list[ThoughtNode] = []

        while frontier and self._iteration < self.max_iterations:
            self._iteration += 1

            current_id, depth = frontier.popleft()

            if depth >= self.max_depth:
                continue

            # Generate multiple branches from current node
            num_branches = min(3, self.max_branches - len(self.thought_tree.get_active_branches()) + 1)

            if self.enable_parallel and num_branches > 1:
                # Parallel branch generation
                async def generate_branch(branch_idx: int) -> ThoughtNode:
                    if think_fn:
                        step = await think_fn(problem, self.steps)
                    else:
                        step = ReasoningStep(
                            thought=f"Branch {branch_idx}: Exploring option...",
                            confidence=0.5,
                        )

                    node = self.thought_tree.add_node(
                        content=step.thought,
                        thought_type=ThoughtType.HYPOTHESIS,
                        parent_id=current_id,
                        confidence=step.confidence,
                    )

                    if evaluate_fn:
                        node.score = await evaluate_fn(step)
                    else:
                        node.score = step.confidence

                    node.mark_complete()
                    return node

                results = await self.executor.execute_branches([
                    (f"branch_{i}", generate_branch(i))
                    for i in range(num_branches)
                ])

                for result in results:
                    if result.success and result.value:
                        node = result.value
                        if node.score > best_score:
                            best_score = node.score
                            best_path = self.thought_tree.get_path_to_node(node.id)

                        if node.score >= self.confidence_threshold:
                            # Found good enough solution
                            self.steps = [
                                ReasoningStep(
                                    thought=n.content,
                                    confidence=n.confidence,
                                )
                                for n in best_path
                            ]
                            return

                        frontier.append((node.id, depth + 1))
            else:
                # Sequential generation
                if think_fn:
                    step = await think_fn(problem, self.steps)
                else:
                    step = ReasoningStep(thought="Sequential step...", confidence=0.5)

                node = self.thought_tree.add_node(
                    content=step.thought,
                    thought_type=ThoughtType.ANALYSIS,
                    parent_id=current_id,
                    confidence=step.confidence,
                )
                node.mark_complete()

                if step.confidence >= self.confidence_threshold:
                    break

                frontier.append((node.id, depth + 1))

        # Extract best path
        self.steps = [
            ReasoningStep(thought=n.content, confidence=n.confidence)
            for n in best_path
        ] if best_path else self.steps

    async def _react(
        self,
        problem: str,
        think_fn: Callable | None,
        evaluate_fn: Callable | None,
    ) -> None:
        """Execute ReAct (Reasoning + Acting) pattern."""
        while self._iteration < self.max_iterations:
            self._iteration += 1

            # Think
            if think_fn:
                step = await think_fn(problem, self.steps)
            else:
                step = ReasoningStep(
                    thought=f"Step {self._iteration}: Thinking about action...",
                    action="observe",
                    confidence=0.5,
                )

            # Add thought node
            parent_id = None
            if self.thought_tree.nodes:
                parent_id = list(self.thought_tree.nodes.values())[-1].id

            thought_node = self.thought_tree.add_node(
                content=step.thought,
                thought_type=ThoughtType.ANALYSIS,
                parent_id=parent_id,
            )
            thought_node.mark_complete()

            # Act (if action specified)
            if step.action:
                action_node = self.thought_tree.add_node(
                    content=f"Action: {step.action}",
                    thought_type=ThoughtType.ACTION,
                    parent_id=thought_node.id,
                )
                action_node.mark_complete()

            # Observe
            if step.observation:
                obs_node = self.thought_tree.add_node(
                    content=step.observation,
                    thought_type=ThoughtType.OBSERVATION,
                    parent_id=action_node.id if step.action else thought_node.id,
                )
                obs_node.mark_complete()

            self.steps.append(step)

            if step.confidence >= self.confidence_threshold:
                break

    async def _reflexion(
        self,
        problem: str,
        think_fn: Callable | None,
        evaluate_fn: Callable | None,
    ) -> None:
        """Execute Reflexion pattern with self-reflection."""
        attempts = 0
        max_attempts = 3

        while attempts < max_attempts and self._iteration < self.max_iterations:
            attempts += 1

            # Initial reasoning
            await self._chain_of_thought(problem, think_fn, evaluate_fn)

            if not self.steps:
                continue

            last_step = self.steps[-1]

            # Check if solution is good enough
            if last_step.confidence >= self.confidence_threshold:
                break

            # Reflect on failure
            if self.enable_reflection:
                reflection_node = self.thought_tree.add_node(
                    content=f"Reflection on attempt {attempts}: Confidence too low ({last_step.confidence:.2f}). Reconsidering approach...",
                    thought_type=ThoughtType.REFLECTION,
                )
                reflection_node.mark_complete()

                # Clear steps for retry with reflection context
                self.steps.append(
                    ReasoningStep(
                        thought=f"Reflection: Previous approach yielded confidence {last_step.confidence:.2f}. Trying alternative.",
                        reflection=f"Attempt {attempts} was insufficient. Adjusting strategy.",
                        confidence=0.0,
                    )
                )

    def get_thought_tree(self) -> ThoughtTree:
        """Get the current thought tree."""
        return self.thought_tree

    def get_visualization_data(self) -> dict[str, Any]:
        """Get data for visualizing the reasoning process."""
        return {
            "strategy": self.strategy.value,
            "iterations": self._iteration,
            "steps": [s.model_dump() for s in self.steps],
            "thought_tree": self.thought_tree.to_visualization_format(),
            "summary": {
                "total_nodes": len(self.thought_tree.nodes),
                "total_branches": len(self.thought_tree.branches),
                "max_depth_reached": max(
                    (n.depth for n in self.thought_tree.nodes.values()),
                    default=0
                ),
                "avg_confidence": sum(s.confidence for s in self.steps) / len(self.steps) if self.steps else 0,
            },
        }
