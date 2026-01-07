"""
Advanced Reasoning Engine with Sophisticated Branching Strategies.

Implements state-of-the-art reasoning techniques:
- Diverse Tree-of-Thought with multiple exploration strategies
- Monte Carlo Tree Search (MCTS) for optimal path finding
- Beam Search with diversity penalty
- Self-consistency voting
- Adaptive strategy selection
"""

from __future__ import annotations

import asyncio
import math
import random
from abc import ABC, abstractmethod
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum, auto
from typing import Any, Callable, Coroutine, TypeVar, Generic
from uuid import UUID, uuid4

from pydantic import BaseModel, Field, ConfigDict

from adk_agents.core.types import (
    Status,
    Priority,
    ThoughtType,
    ExecutionContext,
    Result,
)
from adk_agents.core.reasoning import (
    ThoughtNode,
    ThoughtBranch,
    ThoughtTree,
    ReasoningStep,
    ReasoningStrategy,
    BranchingStrategy,
    ParallelExecutor,
)


T = TypeVar("T")


class DiversityStrategy(str, Enum):
    """Strategies for ensuring diverse branch exploration."""
    TEMPERATURE_VARIED = "temperature_varied"  # Different temps per branch
    PROMPT_VARIED = "prompt_varied"  # Different prompts per branch
    PERSPECTIVE_VARIED = "perspective_varied"  # Different viewpoints
    CONSTRAINT_VARIED = "constraint_varied"  # Different constraints
    RANDOM_SAMPLING = "random_sampling"  # Random exploration


@dataclass
class BranchConfig:
    """Configuration for a reasoning branch."""
    name: str
    temperature: float = 0.7
    prompt_modifier: str = ""
    perspective: str = ""
    constraints: list[str] = field(default_factory=list)
    exploration_weight: float = 1.0


class MCTSNode:
    """
    Node for Monte Carlo Tree Search.

    Tracks visit counts and value estimates for UCB1 selection.
    """

    def __init__(
        self,
        thought_node: ThoughtNode,
        parent: MCTSNode | None = None,
    ):
        self.thought_node = thought_node
        self.parent = parent
        self.children: list[MCTSNode] = []
        self.visits: int = 0
        self.total_value: float = 0.0
        self.prior: float = 1.0

    @property
    def value(self) -> float:
        """Average value of this node."""
        return self.total_value / self.visits if self.visits > 0 else 0.0

    def ucb1(self, c: float = 1.414) -> float:
        """
        Upper Confidence Bound for Trees.

        Balances exploitation (high value) with exploration (low visits).
        """
        if self.visits == 0:
            return float('inf')

        parent_visits = self.parent.visits if self.parent else self.visits
        exploitation = self.value
        exploration = c * math.sqrt(math.log(parent_visits) / self.visits)

        return exploitation + exploration * self.prior

    def select_child(self, c: float = 1.414) -> MCTSNode:
        """Select child with highest UCB1 score."""
        return max(self.children, key=lambda n: n.ucb1(c))

    def backpropagate(self, value: float) -> None:
        """Backpropagate value up the tree."""
        node: MCTSNode | None = self
        while node is not None:
            node.visits += 1
            node.total_value += value
            node = node.parent


class BeamSearchState:
    """State for beam search with diversity."""

    def __init__(
        self,
        node: ThoughtNode,
        score: float,
        path: list[ThoughtNode],
        diversity_signature: str = "",
    ):
        self.node = node
        self.score = score
        self.path = path
        self.diversity_signature = diversity_signature

    def __lt__(self, other: BeamSearchState) -> bool:
        return self.score < other.score


class DiverseBranchGenerator:
    """
    Generates diverse reasoning branches using various strategies.

    Each branch explores the problem from a different angle to maximize
    the chance of finding the optimal solution.
    """

    # Perspective prompts for varied viewpoints
    PERSPECTIVES = [
        ("analytical", "Approach this step-by-step with careful logical analysis."),
        ("creative", "Think creatively and consider unconventional solutions."),
        ("skeptical", "Be skeptical and challenge assumptions in the problem."),
        ("practical", "Focus on practical, implementable solutions."),
        ("theoretical", "Consider the theoretical foundations and principles."),
        ("simplified", "Simplify the problem to its core components."),
        ("comprehensive", "Consider all edge cases and comprehensive coverage."),
        ("analogical", "Think of analogies and similar problems you've seen."),
    ]

    # Constraint variations
    CONSTRAINT_SETS = [
        ["prioritize accuracy over speed"],
        ["prioritize simplicity"],
        ["consider edge cases first"],
        ["work backwards from the solution"],
        ["decompose into sub-problems"],
        ["use concrete examples"],
    ]

    def __init__(
        self,
        strategy: DiversityStrategy = DiversityStrategy.PERSPECTIVE_VARIED,
        num_branches: int = 3,
    ):
        self.strategy = strategy
        self.num_branches = num_branches

    def generate_configs(self, problem: str) -> list[BranchConfig]:
        """Generate diverse branch configurations."""
        configs = []

        if self.strategy == DiversityStrategy.TEMPERATURE_VARIED:
            temperatures = [0.3, 0.7, 1.0, 1.3]
            for i, temp in enumerate(temperatures[:self.num_branches]):
                configs.append(BranchConfig(
                    name=f"temp_{temp}",
                    temperature=temp,
                    exploration_weight=1.0 if temp < 0.8 else 1.5,
                ))

        elif self.strategy == DiversityStrategy.PERSPECTIVE_VARIED:
            perspectives = random.sample(
                self.PERSPECTIVES,
                min(self.num_branches, len(self.PERSPECTIVES))
            )
            for name, prompt in perspectives:
                configs.append(BranchConfig(
                    name=f"perspective_{name}",
                    perspective=name,
                    prompt_modifier=prompt,
                ))

        elif self.strategy == DiversityStrategy.CONSTRAINT_VARIED:
            constraints = random.sample(
                self.CONSTRAINT_SETS,
                min(self.num_branches, len(self.CONSTRAINT_SETS))
            )
            for i, constraint_set in enumerate(constraints):
                configs.append(BranchConfig(
                    name=f"constraints_{i}",
                    constraints=constraint_set,
                ))

        elif self.strategy == DiversityStrategy.PROMPT_VARIED:
            prompt_styles = [
                "Let me think about this carefully...",
                "Breaking this down systematically...",
                "Considering the key aspects...",
                "Looking at this from first principles...",
                "Analyzing the core challenge...",
            ]
            for i, prompt in enumerate(prompt_styles[:self.num_branches]):
                configs.append(BranchConfig(
                    name=f"style_{i}",
                    prompt_modifier=prompt,
                ))

        else:  # RANDOM_SAMPLING
            for i in range(self.num_branches):
                configs.append(BranchConfig(
                    name=f"random_{i}",
                    temperature=random.uniform(0.5, 1.2),
                    exploration_weight=random.uniform(0.8, 1.2),
                ))

        return configs


class MCTSReasoner:
    """
    Monte Carlo Tree Search reasoner.

    Uses MCTS to efficiently explore the reasoning space,
    balancing exploitation of promising paths with exploration
    of uncertain areas.
    """

    def __init__(
        self,
        thought_tree: ThoughtTree,
        exploration_constant: float = 1.414,
        num_simulations: int = 100,
        max_depth: int = 10,
    ):
        self.thought_tree = thought_tree
        self.c = exploration_constant
        self.num_simulations = num_simulations
        self.max_depth = max_depth
        self.mcts_nodes: dict[UUID, MCTSNode] = {}

    def _get_or_create_mcts_node(
        self,
        thought_node: ThoughtNode,
        parent: MCTSNode | None = None,
    ) -> MCTSNode:
        """Get existing MCTS node or create new one."""
        if thought_node.id not in self.mcts_nodes:
            self.mcts_nodes[thought_node.id] = MCTSNode(thought_node, parent)
        return self.mcts_nodes[thought_node.id]

    async def search(
        self,
        root: ThoughtNode,
        expand_fn: Callable[[ThoughtNode], Coroutine[Any, Any, list[ThoughtNode]]],
        evaluate_fn: Callable[[ThoughtNode], Coroutine[Any, Any, float]],
    ) -> list[ThoughtNode]:
        """
        Run MCTS from the root node.

        Args:
            root: Starting node
            expand_fn: Function to generate child nodes
            evaluate_fn: Function to evaluate node quality (0-1)

        Returns:
            Best path found
        """
        root_mcts = self._get_or_create_mcts_node(root)

        for _ in range(self.num_simulations):
            # Selection: Navigate to a leaf using UCB1
            current = root_mcts
            path = [current]

            while current.children and current.thought_node.depth < self.max_depth:
                current = current.select_child(self.c)
                path.append(current)

            # Expansion: Generate new children if not terminal
            if current.thought_node.depth < self.max_depth and not current.children:
                new_thought_nodes = await expand_fn(current.thought_node)

                for thought_node in new_thought_nodes:
                    child_mcts = self._get_or_create_mcts_node(thought_node, current)
                    current.children.append(child_mcts)

                if current.children:
                    # Select one of the new children for simulation
                    current = random.choice(current.children)
                    path.append(current)

            # Simulation/Evaluation: Get value estimate
            value = await evaluate_fn(current.thought_node)

            # Backpropagation: Update statistics
            current.backpropagate(value)

        # Return best path
        return self._extract_best_path(root_mcts)

    def _extract_best_path(self, root: MCTSNode) -> list[ThoughtNode]:
        """Extract the most visited path from root."""
        path = [root.thought_node]
        current = root

        while current.children:
            # Select child with most visits (most confident)
            current = max(current.children, key=lambda n: n.visits)
            path.append(current.thought_node)

        return path


class DiverseBeamSearch:
    """
    Beam search with diversity penalty.

    Maintains a beam of candidates while penalizing similarity
    to encourage diverse solutions.
    """

    def __init__(
        self,
        beam_width: int = 5,
        diversity_weight: float = 0.5,
        similarity_threshold: float = 0.8,
    ):
        self.beam_width = beam_width
        self.diversity_weight = diversity_weight
        self.similarity_threshold = similarity_threshold

    def _compute_diversity_signature(self, node: ThoughtNode) -> str:
        """Create a signature for diversity comparison."""
        # Use key words from content
        words = set(node.content.lower().split())
        # Keep only significant words (length > 3)
        significant = sorted(w for w in words if len(w) > 3)[:10]
        return "|".join(significant)

    def _diversity_penalty(
        self,
        candidate: BeamSearchState,
        beam: list[BeamSearchState],
    ) -> float:
        """Calculate diversity penalty based on beam contents."""
        if not beam:
            return 0.0

        max_similarity = 0.0
        for existing in beam:
            # Simple Jaccard similarity on signatures
            sig1 = set(candidate.diversity_signature.split("|"))
            sig2 = set(existing.diversity_signature.split("|"))

            if sig1 or sig2:
                similarity = len(sig1 & sig2) / len(sig1 | sig2) if (sig1 | sig2) else 0
                max_similarity = max(max_similarity, similarity)

        return max_similarity * self.diversity_weight

    async def search(
        self,
        root: ThoughtNode,
        expand_fn: Callable[[ThoughtNode], Coroutine[Any, Any, list[tuple[ThoughtNode, float]]]],
        is_terminal: Callable[[ThoughtNode], bool],
        max_steps: int = 50,
    ) -> list[BeamSearchState]:
        """
        Run diverse beam search.

        Args:
            root: Starting node
            expand_fn: Function to generate (child, score) pairs
            is_terminal: Function to check if node is terminal
            max_steps: Maximum expansion steps

        Returns:
            Final beam of best diverse solutions
        """
        initial_state = BeamSearchState(
            node=root,
            score=0.0,
            path=[root],
            diversity_signature=self._compute_diversity_signature(root),
        )
        beam = [initial_state]
        completed = []

        for _ in range(max_steps):
            if not beam:
                break

            candidates = []

            for state in beam:
                if is_terminal(state.node):
                    completed.append(state)
                    continue

                # Expand
                children = await expand_fn(state.node)

                for child, child_score in children:
                    new_state = BeamSearchState(
                        node=child,
                        score=state.score + child_score,
                        path=state.path + [child],
                        diversity_signature=self._compute_diversity_signature(child),
                    )

                    # Apply diversity penalty
                    penalty = self._diversity_penalty(new_state, candidates)
                    new_state.score -= penalty

                    candidates.append(new_state)

            # Select top-k diverse candidates
            candidates.sort(key=lambda s: s.score, reverse=True)
            beam = candidates[:self.beam_width]

        # Combine completed solutions with remaining beam
        all_solutions = completed + beam
        all_solutions.sort(key=lambda s: s.score, reverse=True)

        return all_solutions[:self.beam_width]


class SelfConsistencyVoter:
    """
    Implements self-consistency voting for answer selection.

    Generates multiple reasoning paths and selects the most
    consistent answer across paths.
    """

    def __init__(
        self,
        num_samples: int = 5,
        temperature: float = 0.7,
    ):
        self.num_samples = num_samples
        self.temperature = temperature

    async def vote(
        self,
        problem: str,
        generate_fn: Callable[[str, float], Coroutine[Any, Any, tuple[str, float]]],
        extract_answer_fn: Callable[[str], str] | None = None,
    ) -> tuple[str, float, dict[str, Any]]:
        """
        Generate multiple solutions and vote on the answer.

        Args:
            problem: The problem to solve
            generate_fn: (problem, temperature) -> (solution, confidence)
            extract_answer_fn: Function to extract answer from solution

        Returns:
            (best_answer, confidence, vote_details)
        """
        # Generate diverse solutions with varied temperatures
        temperatures = [
            self.temperature * (0.8 + 0.1 * i)
            for i in range(self.num_samples)
        ]

        solutions = await asyncio.gather(*[
            generate_fn(problem, temp)
            for temp in temperatures
        ])

        # Extract answers
        answers: dict[str, list[tuple[str, float]]] = defaultdict(list)

        for solution, confidence in solutions:
            if extract_answer_fn:
                answer = extract_answer_fn(solution)
            else:
                # Default: use last line as answer
                answer = solution.strip().split('\n')[-1]

            answers[answer].append((solution, confidence))

        # Vote: select answer with most votes, weighted by confidence
        best_answer = ""
        best_score = 0.0
        vote_details = {}

        for answer, occurrences in answers.items():
            # Score = count * average confidence
            count = len(occurrences)
            avg_confidence = sum(c for _, c in occurrences) / count
            score = count * avg_confidence

            vote_details[answer] = {
                "count": count,
                "avg_confidence": avg_confidence,
                "score": score,
            }

            if score > best_score:
                best_score = score
                best_answer = answer

        # Normalize confidence
        final_confidence = best_score / (self.num_samples * 1.0)

        return best_answer, final_confidence, vote_details


class AdvancedReasoningEngine:
    """
    Advanced reasoning engine combining multiple sophisticated strategies.

    Features:
    - MCTS for optimal path finding
    - Diverse beam search
    - Self-consistency voting
    - Adaptive strategy selection
    - LLM-guided evaluation
    """

    def __init__(
        self,
        strategy: ReasoningStrategy = ReasoningStrategy.TREE_OF_THOUGHT,
        diversity_strategy: DiversityStrategy = DiversityStrategy.PERSPECTIVE_VARIED,
        max_depth: int = 10,
        max_branches: int = 5,
        beam_width: int = 3,
        num_simulations: int = 50,
        use_mcts: bool = True,
        use_self_consistency: bool = True,
        confidence_threshold: float = 0.85,
    ):
        self.strategy = strategy
        self.diversity_strategy = diversity_strategy
        self.max_depth = max_depth
        self.max_branches = max_branches
        self.beam_width = beam_width
        self.num_simulations = num_simulations
        self.use_mcts = use_mcts
        self.use_self_consistency = use_self_consistency
        self.confidence_threshold = confidence_threshold

        self.thought_tree = ThoughtTree(max_depth=max_depth, max_branches=max_branches)
        self.branch_generator = DiverseBranchGenerator(
            strategy=diversity_strategy,
            num_branches=max_branches,
        )
        self.executor = ParallelExecutor(max_concurrent=max_branches)
        self.steps: list[ReasoningStep] = []

    async def reason(
        self,
        problem: str,
        think_fn: Callable[[str, list[ReasoningStep], BranchConfig], Coroutine[Any, Any, ReasoningStep]],
        evaluate_fn: Callable[[ReasoningStep], Coroutine[Any, Any, float]] | None = None,
        context: ExecutionContext | None = None,
    ) -> Result[list[ReasoningStep]]:
        """
        Execute advanced reasoning with diverse exploration.

        Args:
            problem: The problem to reason about
            think_fn: (problem, steps, config) -> ReasoningStep
            evaluate_fn: Function to evaluate steps
            context: Execution context

        Returns:
            Result containing reasoning steps
        """
        context = context or ExecutionContext()
        self.steps = []

        # Generate diverse branch configurations
        branch_configs = self.branch_generator.generate_configs(problem)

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
            if self.use_mcts and self.strategy == ReasoningStrategy.TREE_OF_THOUGHT:
                result = await self._mcts_reasoning(
                    problem, think_fn, evaluate_fn, branch_configs
                )
            elif self.use_self_consistency:
                result = await self._self_consistent_reasoning(
                    problem, think_fn, evaluate_fn, branch_configs
                )
            else:
                result = await self._diverse_beam_reasoning(
                    problem, think_fn, evaluate_fn, branch_configs
                )

            return Result.ok(
                self.steps,
                strategy=self.strategy.value,
                diversity_strategy=self.diversity_strategy.value,
            )

        except Exception as e:
            return Result.fail(
                str(e),
                strategy=self.strategy.value,
                steps=self.steps,
            )

    async def _mcts_reasoning(
        self,
        problem: str,
        think_fn: Callable,
        evaluate_fn: Callable | None,
        branch_configs: list[BranchConfig],
    ) -> None:
        """MCTS-based reasoning with diverse expansion."""
        mcts = MCTSReasoner(
            self.thought_tree,
            num_simulations=self.num_simulations,
            max_depth=self.max_depth,
        )

        root = list(self.thought_tree.nodes.values())[0]

        async def expand(node: ThoughtNode) -> list[ThoughtNode]:
            """Expand node with diverse children."""
            children = []

            # Use different configs for diversity
            for config in branch_configs[:3]:
                step = await think_fn(problem, self.steps, config)

                child = self.thought_tree.add_node(
                    content=step.thought,
                    thought_type=ThoughtType.HYPOTHESIS,
                    parent_id=node.id,
                    confidence=step.confidence,
                    metadata={"config": config.name},
                )
                child.mark_complete()
                children.append(child)

            return children

        async def evaluate(node: ThoughtNode) -> float:
            """Evaluate node quality."""
            if evaluate_fn:
                step = ReasoningStep(
                    thought=node.content,
                    confidence=node.confidence,
                )
                return await evaluate_fn(step)
            return node.confidence

        best_path = await mcts.search(root, expand, evaluate)

        # Convert path to steps
        self.steps = [
            ReasoningStep(
                thought=node.content,
                confidence=node.confidence,
                metadata=node.metadata,
            )
            for node in best_path
        ]

    async def _diverse_beam_reasoning(
        self,
        problem: str,
        think_fn: Callable,
        evaluate_fn: Callable | None,
        branch_configs: list[BranchConfig],
    ) -> None:
        """Diverse beam search reasoning."""
        beam_search = DiverseBeamSearch(
            beam_width=self.beam_width,
            diversity_weight=0.3,
        )

        root = list(self.thought_tree.nodes.values())[0]

        async def expand(node: ThoughtNode) -> list[tuple[ThoughtNode, float]]:
            """Expand with scores."""
            children = []

            for config in branch_configs[:2]:
                step = await think_fn(problem, self.steps, config)

                child = self.thought_tree.add_node(
                    content=step.thought,
                    thought_type=ThoughtType.ANALYSIS,
                    parent_id=node.id,
                    confidence=step.confidence,
                )
                child.mark_complete()

                # Score
                if evaluate_fn:
                    score = await evaluate_fn(step)
                else:
                    score = step.confidence

                children.append((child, score))

            return children

        def is_terminal(node: ThoughtNode) -> bool:
            """Check if reasoning is complete."""
            return node.depth >= self.max_depth or node.confidence >= self.confidence_threshold

        solutions = await beam_search.search(root, expand, is_terminal, max_steps=20)

        if solutions:
            best = solutions[0]
            self.steps = [
                ReasoningStep(
                    thought=node.content,
                    confidence=node.confidence,
                )
                for node in best.path
            ]

    async def _self_consistent_reasoning(
        self,
        problem: str,
        think_fn: Callable,
        evaluate_fn: Callable | None,
        branch_configs: list[BranchConfig],
    ) -> None:
        """Self-consistency reasoning with voting."""
        voter = SelfConsistencyVoter(num_samples=len(branch_configs))

        async def generate(prob: str, temp: float) -> tuple[str, float]:
            """Generate a solution with given temperature."""
            # Find matching config or create one
            config = BranchConfig(name=f"temp_{temp}", temperature=temp)

            reasoning_steps = []
            current_node = list(self.thought_tree.nodes.values())[0]

            for _ in range(self.max_depth):
                step = await think_fn(prob, reasoning_steps, config)
                reasoning_steps.append(step)

                node = self.thought_tree.add_node(
                    content=step.thought,
                    thought_type=ThoughtType.ANALYSIS,
                    parent_id=current_node.id,
                    confidence=step.confidence,
                )
                node.mark_complete()
                current_node = node

                if step.confidence >= self.confidence_threshold:
                    break

            # Combine all thoughts
            full_solution = "\n".join(s.thought for s in reasoning_steps)
            avg_confidence = sum(s.confidence for s in reasoning_steps) / len(reasoning_steps) if reasoning_steps else 0

            return full_solution, avg_confidence

        answer, confidence, details = await voter.vote(problem, generate)

        # Store the winning path
        self.steps = [
            ReasoningStep(
                thought=answer,
                confidence=confidence,
                metadata={"voting_details": details},
            )
        ]

    def get_visualization_data(self) -> dict[str, Any]:
        """Get data for visualizing the reasoning process."""
        return {
            "strategy": self.strategy.value,
            "diversity_strategy": self.diversity_strategy.value,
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
                "use_mcts": self.use_mcts,
                "use_self_consistency": self.use_self_consistency,
            },
        }


# Factory functions for creating reasoners
def create_mcts_reasoner(
    max_depth: int = 10,
    num_simulations: int = 100,
) -> AdvancedReasoningEngine:
    """Create an MCTS-based reasoning engine."""
    return AdvancedReasoningEngine(
        strategy=ReasoningStrategy.TREE_OF_THOUGHT,
        diversity_strategy=DiversityStrategy.PERSPECTIVE_VARIED,
        max_depth=max_depth,
        num_simulations=num_simulations,
        use_mcts=True,
        use_self_consistency=False,
    )


def create_self_consistent_reasoner(
    num_samples: int = 5,
) -> AdvancedReasoningEngine:
    """Create a self-consistency based reasoning engine."""
    return AdvancedReasoningEngine(
        strategy=ReasoningStrategy.SELF_CONSISTENCY,
        diversity_strategy=DiversityStrategy.TEMPERATURE_VARIED,
        max_branches=num_samples,
        use_mcts=False,
        use_self_consistency=True,
    )


def create_diverse_beam_reasoner(
    beam_width: int = 5,
) -> AdvancedReasoningEngine:
    """Create a diverse beam search reasoning engine."""
    return AdvancedReasoningEngine(
        strategy=ReasoningStrategy.TREE_OF_THOUGHT,
        diversity_strategy=DiversityStrategy.PROMPT_VARIED,
        beam_width=beam_width,
        use_mcts=False,
        use_self_consistency=False,
    )
