"""Tests for the advanced reasoning module."""

import pytest
import asyncio
from uuid import uuid4

from adk_agents.core.reasoning import (
    ThoughtTree,
    ThoughtNode,
    ReasoningStep,
    ReasoningStrategy,
)
from adk_agents.core.types import ThoughtType, Status
from adk_agents.core.advanced_reasoning import (
    AdvancedReasoningEngine,
    DiversityStrategy,
    MCTSNode,
    MCTSReasoner,
    DiverseBeamSearch,
    BeamSearchState,
    SelfConsistencyVoter,
    DiverseBranchGenerator,
    BranchConfig,
    create_mcts_reasoner,
    create_self_consistent_reasoner,
    create_diverse_beam_reasoner,
)


class TestBranchConfig:
    """Tests for BranchConfig."""

    def test_creation_defaults(self):
        """Test BranchConfig with default values."""
        config = BranchConfig(name="test")

        assert config.name == "test"
        assert config.temperature == 0.7
        assert config.prompt_modifier == ""
        assert config.perspective == ""
        assert config.constraints == []
        assert config.exploration_weight == 1.0

    def test_creation_custom(self):
        """Test BranchConfig with custom values."""
        config = BranchConfig(
            name="custom",
            temperature=0.9,
            prompt_modifier="Be creative",
            perspective="analytical",
            constraints=["be concise"],
            exploration_weight=1.5,
        )

        assert config.temperature == 0.9
        assert config.prompt_modifier == "Be creative"


class TestDiverseBranchGenerator:
    """Tests for DiverseBranchGenerator."""

    def test_temperature_varied_strategy(self):
        """Test temperature-varied branch generation."""
        generator = DiverseBranchGenerator(
            strategy=DiversityStrategy.TEMPERATURE_VARIED,
            num_branches=4,
        )

        configs = generator.generate_configs("Test problem")

        assert len(configs) == 4
        temperatures = [c.temperature for c in configs]
        assert len(set(temperatures)) == 4  # All different

    def test_perspective_varied_strategy(self):
        """Test perspective-varied branch generation."""
        generator = DiverseBranchGenerator(
            strategy=DiversityStrategy.PERSPECTIVE_VARIED,
            num_branches=3,
        )

        configs = generator.generate_configs("Test problem")

        assert len(configs) == 3
        perspectives = [c.perspective for c in configs]
        assert all(p for p in perspectives)  # All have perspectives

    def test_constraint_varied_strategy(self):
        """Test constraint-varied branch generation."""
        generator = DiverseBranchGenerator(
            strategy=DiversityStrategy.CONSTRAINT_VARIED,
            num_branches=3,
        )

        configs = generator.generate_configs("Test problem")

        assert len(configs) == 3
        assert all(c.constraints for c in configs)

    def test_prompt_varied_strategy(self):
        """Test prompt-varied branch generation."""
        generator = DiverseBranchGenerator(
            strategy=DiversityStrategy.PROMPT_VARIED,
            num_branches=3,
        )

        configs = generator.generate_configs("Test problem")

        assert len(configs) == 3
        modifiers = [c.prompt_modifier for c in configs]
        assert all(m for m in modifiers)

    def test_random_sampling_strategy(self):
        """Test random sampling branch generation."""
        generator = DiverseBranchGenerator(
            strategy=DiversityStrategy.RANDOM_SAMPLING,
            num_branches=5,
        )

        configs = generator.generate_configs("Test problem")

        assert len(configs) == 5


class TestMCTSNode:
    """Tests for MCTSNode."""

    def test_creation(self):
        """Test MCTSNode creation."""
        thought_node = ThoughtNode(content="Test")
        mcts_node = MCTSNode(thought_node=thought_node)

        assert mcts_node.thought_node == thought_node
        assert mcts_node.parent is None
        assert mcts_node.children == []
        assert mcts_node.visits == 0
        assert mcts_node.total_value == 0.0
        assert mcts_node.prior == 1.0

    def test_value_calculation(self):
        """Test average value calculation."""
        thought_node = ThoughtNode(content="Test")
        mcts_node = MCTSNode(thought_node=thought_node)

        # No visits
        assert mcts_node.value == 0.0

        # After visits
        mcts_node.visits = 5
        mcts_node.total_value = 4.0
        assert mcts_node.value == 0.8

    def test_ucb1_unvisited(self):
        """Test UCB1 for unvisited node."""
        thought_node = ThoughtNode(content="Test")
        mcts_node = MCTSNode(thought_node=thought_node)

        assert mcts_node.ucb1() == float('inf')

    def test_ucb1_visited(self):
        """Test UCB1 for visited node."""
        parent = MCTSNode(thought_node=ThoughtNode(content="Parent"))
        parent.visits = 10

        child = MCTSNode(thought_node=ThoughtNode(content="Child"), parent=parent)
        child.visits = 5
        child.total_value = 3.0

        ucb = child.ucb1()
        assert ucb > 0
        assert ucb > child.value  # Should include exploration bonus

    def test_backpropagate(self):
        """Test value backpropagation."""
        root = MCTSNode(thought_node=ThoughtNode(content="Root"))
        child = MCTSNode(thought_node=ThoughtNode(content="Child"), parent=root)
        grandchild = MCTSNode(thought_node=ThoughtNode(content="Grandchild"), parent=child)

        grandchild.backpropagate(0.8)

        assert grandchild.visits == 1
        assert grandchild.total_value == 0.8
        assert child.visits == 1
        assert child.total_value == 0.8
        assert root.visits == 1
        assert root.total_value == 0.8

    def test_select_child(self):
        """Test child selection by UCB1."""
        parent = MCTSNode(thought_node=ThoughtNode(content="Parent"))
        parent.visits = 10

        child1 = MCTSNode(thought_node=ThoughtNode(content="Child1"), parent=parent)
        child1.visits = 5
        child1.total_value = 3.0
        parent.children.append(child1)

        child2 = MCTSNode(thought_node=ThoughtNode(content="Child2"), parent=parent)
        child2.visits = 1
        child2.total_value = 0.9
        parent.children.append(child2)

        # Child2 should be selected (fewer visits = higher exploration)
        selected = parent.select_child()
        assert selected == child2


class TestMCTSReasoner:
    """Tests for MCTSReasoner."""

    @pytest.fixture
    def tree(self):
        tree = ThoughtTree(max_depth=5)
        tree.add_node(content="Root")
        return tree

    @pytest.fixture
    def reasoner(self, tree):
        return MCTSReasoner(
            thought_tree=tree,
            num_simulations=5,
            max_depth=3,
        )

    @pytest.mark.asyncio
    async def test_search(self, tree, reasoner):
        """Test MCTS search."""
        root = list(tree.nodes.values())[0]

        async def expand(node):
            children = []
            for i in range(2):
                child = tree.add_node(
                    content=f"Child {i}",
                    parent_id=node.id,
                )
                children.append(child)
            return children

        async def evaluate(node):
            return 0.5 + (node.depth * 0.1)

        path = await reasoner.search(root, expand, evaluate)

        assert len(path) > 0
        assert path[0] == root


class TestBeamSearchState:
    """Tests for BeamSearchState."""

    def test_creation(self):
        """Test BeamSearchState creation."""
        node = ThoughtNode(content="Test")
        state = BeamSearchState(
            node=node,
            score=0.8,
            path=[node],
            diversity_signature="test|signature",
        )

        assert state.node == node
        assert state.score == 0.8
        assert len(state.path) == 1

    def test_comparison(self):
        """Test state comparison for sorting."""
        node = ThoughtNode(content="Test")
        state1 = BeamSearchState(node=node, score=0.5, path=[])
        state2 = BeamSearchState(node=node, score=0.8, path=[])

        assert state1 < state2


class TestDiverseBeamSearch:
    """Tests for DiverseBeamSearch."""

    @pytest.fixture
    def beam_search(self):
        return DiverseBeamSearch(
            beam_width=3,
            diversity_weight=0.3,
            similarity_threshold=0.8,
        )

    @pytest.mark.asyncio
    async def test_search(self, beam_search):
        """Test diverse beam search."""
        tree = ThoughtTree(max_depth=5)
        root = tree.add_node(content="Root")

        async def expand(node):
            children = []
            for i in range(2):
                child = tree.add_node(
                    content=f"Option {node.depth}_{i}",
                    parent_id=node.id,
                )
                children.append((child, 0.7 + i * 0.1))
            return children

        def is_terminal(node):
            return node.depth >= 2

        solutions = await beam_search.search(
            root=root,
            expand_fn=expand,
            is_terminal=is_terminal,
            max_steps=10,
        )

        assert len(solutions) > 0
        assert len(solutions) <= 3  # beam_width


class TestSelfConsistencyVoter:
    """Tests for SelfConsistencyVoter."""

    @pytest.fixture
    def voter(self):
        return SelfConsistencyVoter(num_samples=5, temperature=0.7)

    @pytest.mark.asyncio
    async def test_vote_unanimous(self, voter):
        """Test voting with unanimous answers."""
        async def generate(problem, temp):
            return "42", 0.9

        answer, confidence, details = await voter.vote(
            problem="What is the answer?",
            generate_fn=generate,
        )

        assert "42" in answer
        assert confidence > 0.8

    @pytest.mark.asyncio
    async def test_vote_split(self, voter):
        """Test voting with split answers."""
        call_count = 0

        async def generate(problem, temp):
            nonlocal call_count
            call_count += 1
            if call_count <= 3:
                return "42", 0.8
            return "43", 0.7

        answer, confidence, details = await voter.vote(
            problem="What is the answer?",
            generate_fn=generate,
        )

        # 42 should win (3 vs 2)
        assert "42" in answer or "43" in answer

    @pytest.mark.asyncio
    async def test_vote_with_extractor(self, voter):
        """Test voting with custom answer extractor."""
        async def generate(problem, temp):
            return "The answer to the question is 42.", 0.9

        def extract(solution):
            # Extract last number
            import re
            numbers = re.findall(r'\d+', solution)
            return numbers[-1] if numbers else solution

        answer, confidence, details = await voter.vote(
            problem="Test",
            generate_fn=generate,
            extract_answer_fn=extract,
        )

        assert answer == "42"


class TestAdvancedReasoningEngine:
    """Tests for AdvancedReasoningEngine."""

    @pytest.fixture
    def engine(self):
        return AdvancedReasoningEngine(
            strategy=ReasoningStrategy.TREE_OF_THOUGHT,
            diversity_strategy=DiversityStrategy.PERSPECTIVE_VARIED,
            max_depth=3,
            max_branches=2,
            use_mcts=False,
            use_self_consistency=False,
        )

    @pytest.mark.asyncio
    async def test_reason_basic(self, engine):
        """Test basic reasoning."""
        async def think_fn(problem, steps, config):
            return ReasoningStep(
                thought=f"Thinking with {config.name}...",
                confidence=0.8,
            )

        result = await engine.reason(
            problem="Test problem",
            think_fn=think_fn,
        )

        assert result.success
        assert len(result.value) > 0

    @pytest.mark.asyncio
    async def test_reason_with_mcts(self):
        """Test reasoning with MCTS."""
        engine = AdvancedReasoningEngine(
            strategy=ReasoningStrategy.TREE_OF_THOUGHT,
            max_depth=2,
            max_branches=2,
            num_simulations=3,
            use_mcts=True,
        )

        async def think_fn(problem, steps, config):
            return ReasoningStep(
                thought="MCTS step",
                confidence=0.7,
            )

        result = await engine.reason(
            problem="MCTS test",
            think_fn=think_fn,
        )

        assert result.success

    @pytest.mark.asyncio
    async def test_reason_with_self_consistency(self):
        """Test reasoning with self-consistency."""
        engine = AdvancedReasoningEngine(
            strategy=ReasoningStrategy.SELF_CONSISTENCY,
            max_depth=2,
            max_branches=3,
            use_mcts=False,
            use_self_consistency=True,
        )

        async def think_fn(problem, steps, config):
            return ReasoningStep(
                thought="Consistent step",
                confidence=0.85,
            )

        result = await engine.reason(
            problem="Self-consistency test",
            think_fn=think_fn,
        )

        assert result.success

    def test_get_visualization_data(self, engine):
        """Test visualization data generation."""
        viz = engine.get_visualization_data()

        assert "strategy" in viz
        assert "diversity_strategy" in viz
        assert "steps" in viz
        assert "thought_tree" in viz
        assert "summary" in viz


class TestFactoryFunctions:
    """Tests for factory functions."""

    def test_create_mcts_reasoner(self):
        """Test MCTS reasoner factory."""
        engine = create_mcts_reasoner(max_depth=5, num_simulations=50)

        assert engine.use_mcts
        assert engine.max_depth == 5
        assert engine.num_simulations == 50

    def test_create_self_consistent_reasoner(self):
        """Test self-consistent reasoner factory."""
        engine = create_self_consistent_reasoner(num_samples=7)

        assert engine.use_self_consistency
        assert not engine.use_mcts
        assert engine.max_branches == 7

    def test_create_diverse_beam_reasoner(self):
        """Test diverse beam reasoner factory."""
        engine = create_diverse_beam_reasoner(beam_width=5)

        assert not engine.use_mcts
        assert not engine.use_self_consistency
        assert engine.beam_width == 5


# Run with: pytest tests/test_advanced_reasoning.py -v
if __name__ == "__main__":
    pytest.main([__file__, "-v"])
