"""Tests for the reasoning engine."""

import pytest
from uuid import uuid4

from adk_agents.core.reasoning import (
    ReasoningEngine,
    ReasoningStrategy,
    ThoughtTree,
    ThoughtNode,
    ThoughtBranch,
    ParallelExecutor,
    ReasoningStep,
)
from adk_agents.core.types import Status, ThoughtType


class TestThoughtTree:
    """Tests for ThoughtTree."""

    def test_create_empty_tree(self):
        """Test creating an empty thought tree."""
        tree = ThoughtTree()
        assert tree.root_id is None
        assert len(tree.nodes) == 0
        assert len(tree.branches) == 0

    def test_add_node(self):
        """Test adding nodes to the tree."""
        tree = ThoughtTree()

        node = tree.add_node(
            content="Initial observation",
            thought_type=ThoughtType.OBSERVATION,
        )

        assert node.id in tree.nodes
        assert tree.root_id == node.id
        assert node.content == "Initial observation"
        assert node.type == ThoughtType.OBSERVATION
        assert node.depth == 0

    def test_add_child_node(self):
        """Test adding child nodes."""
        tree = ThoughtTree()

        parent = tree.add_node(content="Parent")
        child = tree.add_node(content="Child", parent_id=parent.id)

        assert child.parent_id == parent.id
        assert child.id in parent.children_ids
        assert child.depth == 1

    def test_create_branch(self):
        """Test creating branches."""
        tree = ThoughtTree()

        node = tree.add_node(content="Branch point")
        branch = tree.create_branch(
            name="exploration_1",
            from_node_id=node.id,
            is_primary=True,
        )

        assert branch.id in tree.branches
        assert branch.root_node_id == node.id
        assert branch.is_primary

    def test_get_path_to_node(self):
        """Test getting path to a node."""
        tree = ThoughtTree()

        node1 = tree.add_node(content="Node 1")
        node2 = tree.add_node(content="Node 2", parent_id=node1.id)
        node3 = tree.add_node(content="Node 3", parent_id=node2.id)

        path = tree.get_path_to_node(node3.id)

        assert len(path) == 3
        assert path[0].id == node1.id
        assert path[1].id == node2.id
        assert path[2].id == node3.id

    def test_get_leaf_nodes(self):
        """Test getting leaf nodes."""
        tree = ThoughtTree()

        root = tree.add_node(content="Root")
        child1 = tree.add_node(content="Child 1", parent_id=root.id)
        child2 = tree.add_node(content="Child 2", parent_id=root.id)
        grandchild = tree.add_node(content="Grandchild", parent_id=child1.id)

        leaves = tree.get_leaf_nodes()

        assert len(leaves) == 2
        leaf_ids = {leaf.id for leaf in leaves}
        assert child2.id in leaf_ids
        assert grandchild.id in leaf_ids

    def test_max_depth_enforcement(self):
        """Test that max depth is enforced."""
        tree = ThoughtTree(max_depth=2)

        node1 = tree.add_node(content="Depth 0")
        node2 = tree.add_node(content="Depth 1", parent_id=node1.id)
        node3 = tree.add_node(content="Depth 2", parent_id=node2.id)

        with pytest.raises(ValueError, match="Maximum depth"):
            tree.add_node(content="Depth 3", parent_id=node3.id)

    def test_to_visualization_format(self):
        """Test visualization format export."""
        tree = ThoughtTree()

        root = tree.add_node(content="Root")
        child = tree.add_node(content="Child", parent_id=root.id)

        viz = tree.to_visualization_format()

        assert "nodes" in viz
        assert "edges" in viz
        assert len(viz["nodes"]) == 2
        assert len(viz["edges"]) == 1


class TestThoughtNode:
    """Tests for ThoughtNode."""

    def test_create_node(self):
        """Test creating a thought node."""
        node = ThoughtNode(
            content="Test thought",
            type=ThoughtType.ANALYSIS,
            confidence=0.8,
        )

        assert node.content == "Test thought"
        assert node.type == ThoughtType.ANALYSIS
        assert node.confidence == 0.8
        assert node.status == Status.PENDING

    def test_mark_complete(self):
        """Test marking node as complete."""
        node = ThoughtNode(content="Test")
        node.mark_complete()

        assert node.status == Status.COMPLETED
        assert node.completed_at is not None

    def test_to_dict(self):
        """Test dictionary conversion."""
        node = ThoughtNode(content="Test", confidence=0.5)
        data = node.to_dict()

        assert data["content"] == "Test"
        assert data["confidence"] == 0.5
        assert "id" in data


class TestParallelExecutor:
    """Tests for ParallelExecutor."""

    @pytest.mark.asyncio
    async def test_execute_branches(self):
        """Test parallel branch execution."""
        executor = ParallelExecutor(max_concurrent=3)

        async def task1():
            return "result1"

        async def task2():
            return "result2"

        results = await executor.execute_branches([
            ("branch1", task1()),
            ("branch2", task2()),
        ])

        assert len(results) == 2
        assert all(r.success for r in results)

    @pytest.mark.asyncio
    async def test_execute_with_fallback(self):
        """Test fallback execution."""
        executor = ParallelExecutor()

        async def failing_task():
            raise ValueError("Primary failed")

        async def fallback_task():
            return "fallback result"

        result = await executor.execute_with_fallback(
            failing_task(),
            [fallback_task()],
        )

        assert result.success
        assert result.value == "fallback result"


class TestReasoningEngine:
    """Tests for ReasoningEngine."""

    def test_create_engine(self):
        """Test creating a reasoning engine."""
        engine = ReasoningEngine(
            strategy=ReasoningStrategy.TREE_OF_THOUGHT,
            max_depth=5,
        )

        assert engine.strategy == ReasoningStrategy.TREE_OF_THOUGHT
        assert engine.max_depth == 5

    def test_different_strategies(self):
        """Test creating engines with different strategies."""
        strategies = [
            ReasoningStrategy.CHAIN_OF_THOUGHT,
            ReasoningStrategy.TREE_OF_THOUGHT,
            ReasoningStrategy.REACT,
            ReasoningStrategy.REFLEXION,
        ]

        for strategy in strategies:
            engine = ReasoningEngine(strategy=strategy)
            assert engine.strategy == strategy

    @pytest.mark.asyncio
    async def test_reason_chain_of_thought(self):
        """Test chain-of-thought reasoning."""
        engine = ReasoningEngine(
            strategy=ReasoningStrategy.CHAIN_OF_THOUGHT,
            max_iterations=3,
        )

        async def simple_think(problem, steps):
            return ReasoningStep(
                thought=f"Step {len(steps) + 1}",
                confidence=0.9,
            )

        result = await engine.reason(
            problem="Test problem",
            think_fn=simple_think,
        )

        assert result.success
        assert len(result.value) > 0

    def test_get_visualization_data(self):
        """Test getting visualization data."""
        engine = ReasoningEngine()
        viz = engine.get_visualization_data()

        assert "strategy" in viz
        assert "thought_tree" in viz
        assert "summary" in viz
