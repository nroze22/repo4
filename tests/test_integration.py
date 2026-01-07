"""
End-to-end integration tests for ADK Agents.

These tests verify the complete evaluation pipeline works correctly,
including benchmarks, metrics, semantic evaluation, and reasoning.
"""

import pytest
import asyncio
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import uuid4

from adk_agents.core.types import Message, ToolCall, ThoughtType, Status
from adk_agents.core.llm import LLMConfig, LLMProvider, LLMResponse, LLMUsage
from adk_agents.core.reasoning import (
    ReasoningEngine,
    ReasoningStrategy,
    ThoughtTree,
    ThoughtNode,
    ReasoningStep,
    ParallelExecutor,
)
from adk_agents.core.advanced_reasoning import (
    AdvancedReasoningEngine,
    DiversityStrategy,
    MCTSReasoner,
    DiverseBeamSearch,
    SelfConsistencyVoter,
    BranchConfig,
    create_mcts_reasoner,
    create_self_consistent_reasoner,
)
from adk_agents.evaluation.metrics import (
    AccuracyMetric,
    LatencyMetric,
    ReasoningQualityMetric,
    CompositeMetric,
    create_default_metrics,
    create_semantic_metrics,
)
from adk_agents.evaluation.semantic import (
    SemanticEvaluator,
    MathAnswerEvaluator,
    CodeEvaluator,
    SimilarityResult,
)
from adk_agents.evaluation.datasets import (
    get_all_benchmarks,
    get_benchmark_by_name,
    create_gsm8k_style_benchmark,
    create_coding_benchmark,
)
from adk_agents.evaluation.benchmarks import TestCase, Benchmark


class TestEvaluationPipeline:
    """Integration tests for the complete evaluation pipeline."""

    def test_benchmark_loading(self):
        """Test that all benchmarks can be loaded."""
        benchmarks = get_all_benchmarks()

        assert len(benchmarks) >= 6, "Should have at least 6 benchmark categories"

        # Verify each benchmark has test cases
        for benchmark in benchmarks:
            assert len(benchmark.test_cases) > 0
            assert benchmark.name is not None

    def test_gsm8k_benchmark_structure(self):
        """Test GSM8K benchmark has proper structure."""
        benchmark = create_gsm8k_style_benchmark()

        assert benchmark.name == "gsm8k_style"
        assert len(benchmark.test_cases) >= 10

        # Check test case structure
        for tc in benchmark.test_cases:
            assert tc.input is not None
            assert tc.expected_output is not None
            assert "evaluation_type" in tc.metadata
            assert tc.metadata["evaluation_type"] == "math"

    def test_coding_benchmark_structure(self):
        """Test coding benchmark has proper structure."""
        benchmark = create_coding_benchmark()

        assert benchmark.name == "coding"
        assert len(benchmark.test_cases) >= 10

        for tc in benchmark.test_cases:
            assert tc.input is not None
            assert "difficulty" in tc.metadata

    @pytest.mark.asyncio
    async def test_accuracy_metric_basic(self):
        """Test basic accuracy metric evaluation."""
        metric = AccuracyMetric(match_type="exact")

        result = metric.evaluate("hello", "hello")
        assert result.score == 1.0

        result = metric.evaluate("hello", "world")
        assert result.score == 0.0

    @pytest.mark.asyncio
    async def test_accuracy_metric_fuzzy(self):
        """Test fuzzy matching accuracy metric."""
        metric = AccuracyMetric(match_type="fuzzy")

        result = metric.evaluate(
            "The answer is 42 dollars",
            "42 dollars"
        )
        assert result.score > 0.5  # Should have some overlap

    @pytest.mark.asyncio
    async def test_math_evaluation(self):
        """Test math answer evaluation."""
        evaluator = MathAnswerEvaluator()

        # Test exact numeric match
        result = await evaluator.evaluate("42", "42")
        assert result["passed"]

        # Test equivalent representations
        result = await evaluator.evaluate("The answer is 42", "42")
        assert result["passed"]

        # Test decimal equivalence
        result = await evaluator.evaluate("3.14159", "3.14159")
        assert result["passed"]

        # Test wrong answer
        result = await evaluator.evaluate("41", "42")
        assert not result["passed"]

    @pytest.mark.asyncio
    async def test_code_evaluation_basic(self):
        """Test code evaluation with simple test cases."""
        evaluator = CodeEvaluator(timeout_seconds=5.0)

        code = """
def add(a, b):
    return a + b

print(add(2, 3))
"""
        test_cases = [{"input": "", "expected_output": "5"}]

        result = await evaluator.evaluate(code, test_cases)
        assert result["score"] == 1.0

    @pytest.mark.asyncio
    async def test_code_evaluation_failure(self):
        """Test code evaluation with failing code."""
        evaluator = CodeEvaluator(timeout_seconds=5.0)

        code = """
print("wrong answer")
"""
        test_cases = [{"input": "", "expected_output": "correct answer"}]

        result = await evaluator.evaluate(code, test_cases)
        assert result["score"] == 0.0

    def test_composite_metric(self):
        """Test composite metric combining multiple metrics."""
        metrics = [
            AccuracyMetric(name="accuracy"),
            LatencyMetric(name="latency"),
        ]
        composite = CompositeMetric(
            name="combined",
            metrics=metrics,
            weights=[0.7, 0.3],
        )

        result = composite.evaluate(
            actual="test response",
            expected="test response",
            context={"execution_time_ms": 1000}
        )

        assert "component_scores" in result.details
        assert "accuracy" in result.details["component_scores"]
        assert "latency" in result.details["component_scores"]


class TestReasoningEngine:
    """Integration tests for the reasoning engine."""

    def test_thought_tree_creation(self):
        """Test thought tree creation and manipulation."""
        tree = ThoughtTree(max_depth=5)

        # Add root node
        root = tree.add_node(
            content="Initial observation",
            thought_type=ThoughtType.OBSERVATION,
        )

        assert tree.root_id == root.id
        assert len(tree.nodes) == 1

        # Add child nodes
        child1 = tree.add_node(
            content="First hypothesis",
            thought_type=ThoughtType.HYPOTHESIS,
            parent_id=root.id,
        )

        child2 = tree.add_node(
            content="Second hypothesis",
            thought_type=ThoughtType.HYPOTHESIS,
            parent_id=root.id,
        )

        assert len(tree.nodes) == 3
        assert child1.depth == 1
        assert child2.depth == 1

        # Get leaf nodes
        leaves = tree.get_leaf_nodes()
        assert len(leaves) == 2

    def test_thought_tree_branching(self):
        """Test branch creation in thought tree."""
        tree = ThoughtTree(max_depth=5, max_branches=3)

        # Create branches
        branch1 = tree.create_branch(
            name="exploration_1",
            description="First exploration path",
            is_primary=True,
        )

        branch2 = tree.create_branch(
            name="exploration_2",
            description="Alternative path",
        )

        assert len(tree.branches) == 2
        assert branch1.is_primary
        assert not branch2.is_primary

    def test_thought_tree_visualization(self):
        """Test visualization format generation."""
        tree = ThoughtTree()

        root = tree.add_node(content="Root")
        child = tree.add_node(content="Child", parent_id=root.id)

        viz = tree.to_visualization_format()

        assert "nodes" in viz
        assert "edges" in viz
        assert len(viz["nodes"]) == 2
        assert len(viz["edges"]) == 1

    @pytest.mark.asyncio
    async def test_parallel_executor(self):
        """Test parallel branch execution."""
        executor = ParallelExecutor(max_concurrent=3)

        async def task1():
            await asyncio.sleep(0.01)
            return "result1"

        async def task2():
            await asyncio.sleep(0.01)
            return "result2"

        results = await executor.execute_branches([
            ("branch1", task1()),
            ("branch2", task2()),
        ])

        assert len(results) == 2
        assert all(r.success for r in results)

    @pytest.mark.asyncio
    async def test_reasoning_engine_chain_of_thought(self):
        """Test chain-of-thought reasoning."""
        engine = ReasoningEngine(
            strategy=ReasoningStrategy.CHAIN_OF_THOUGHT,
            max_iterations=5,
            confidence_threshold=0.8,
        )

        step_count = 0

        async def think_fn(problem, steps):
            nonlocal step_count
            step_count += 1
            return ReasoningStep(
                thought=f"Step {step_count}: Analyzing the problem...",
                confidence=0.5 + (step_count * 0.1),
            )

        result = await engine.reason(
            problem="What is 2 + 2?",
            think_fn=think_fn,
        )

        assert result.success
        assert len(result.value) > 0

    @pytest.mark.asyncio
    async def test_reasoning_engine_tree_of_thought(self):
        """Test tree-of-thought reasoning."""
        engine = ReasoningEngine(
            strategy=ReasoningStrategy.TREE_OF_THOUGHT,
            max_iterations=10,
            max_depth=3,
            max_branches=2,
        )

        async def think_fn(problem, steps):
            return ReasoningStep(
                thought="Exploring a branch...",
                confidence=0.7,
            )

        result = await engine.reason(
            problem="Complex problem",
            think_fn=think_fn,
        )

        assert result.success

        # Check thought tree was built
        viz = engine.get_visualization_data()
        assert viz["total_nodes"] > 1


class TestAdvancedReasoning:
    """Integration tests for advanced reasoning features."""

    @pytest.mark.asyncio
    async def test_mcts_reasoner(self):
        """Test MCTS-based reasoning."""
        tree = ThoughtTree(max_depth=5)
        root = tree.add_node(content="Start")

        mcts = MCTSReasoner(
            thought_tree=tree,
            num_simulations=10,
            max_depth=3,
        )

        expand_count = 0

        async def expand(node):
            nonlocal expand_count
            expand_count += 1
            children = []
            for i in range(2):
                child = tree.add_node(
                    content=f"Option {expand_count}_{i}",
                    parent_id=node.id,
                )
                children.append(child)
            return children

        async def evaluate(node):
            return 0.5 + (node.depth * 0.1)

        best_path = await mcts.search(root, expand, evaluate)

        assert len(best_path) > 0
        assert expand_count > 0

    @pytest.mark.asyncio
    async def test_diverse_beam_search(self):
        """Test diverse beam search."""
        tree = ThoughtTree(max_depth=5)
        root = tree.add_node(content="Start")

        beam_search = DiverseBeamSearch(
            beam_width=3,
            diversity_weight=0.3,
        )

        async def expand(node):
            children = []
            for i in range(2):
                child = tree.add_node(
                    content=f"Option at depth {node.depth + 1}",
                    parent_id=node.id,
                    confidence=0.7,
                )
                children.append((child, 0.8))
            return children

        def is_terminal(node):
            return node.depth >= 3

        solutions = await beam_search.search(
            root=root,
            expand_fn=expand,
            is_terminal=is_terminal,
            max_steps=10,
        )

        assert len(solutions) > 0
        assert all(len(s.path) > 0 for s in solutions)

    @pytest.mark.asyncio
    async def test_self_consistency_voting(self):
        """Test self-consistency voting."""
        voter = SelfConsistencyVoter(num_samples=3)

        call_count = 0

        async def generate(problem, temp):
            nonlocal call_count
            call_count += 1
            # Simulate diverse but consistent answers
            if call_count <= 2:
                return "The answer is 42", 0.9
            return "The answer is 42", 0.8

        answer, confidence, details = await voter.vote(
            problem="What is the meaning of life?",
            generate_fn=generate,
        )

        assert "42" in answer
        assert confidence > 0.5
        assert call_count == 3

    @pytest.mark.asyncio
    async def test_advanced_reasoning_engine(self):
        """Test the advanced reasoning engine with diverse strategies."""
        engine = AdvancedReasoningEngine(
            strategy=ReasoningStrategy.TREE_OF_THOUGHT,
            diversity_strategy=DiversityStrategy.PERSPECTIVE_VARIED,
            max_depth=3,
            max_branches=2,
            use_mcts=False,
            use_self_consistency=False,
        )

        async def think_fn(problem, steps, config):
            return ReasoningStep(
                thought=f"Thinking with {config.name} perspective...",
                confidence=0.75,
            )

        result = await engine.reason(
            problem="Test problem",
            think_fn=think_fn,
        )

        assert result.success

        viz = engine.get_visualization_data()
        assert "diversity_strategy" in viz

    def test_branch_config_generation(self):
        """Test diverse branch configuration generation."""
        from adk_agents.core.advanced_reasoning import DiverseBranchGenerator

        generator = DiverseBranchGenerator(
            strategy=DiversityStrategy.PERSPECTIVE_VARIED,
            num_branches=4,
        )

        configs = generator.generate_configs("Test problem")

        assert len(configs) == 4
        assert all(c.name for c in configs)
        assert len(set(c.name for c in configs)) == 4  # All unique


class TestSemanticEvaluation:
    """Integration tests for semantic evaluation (with mocked embeddings)."""

    @pytest.mark.asyncio
    async def test_semantic_evaluator_with_mock(self):
        """Test semantic evaluator with mocked embeddings."""
        # Create mock embedding provider
        mock_provider = MagicMock()

        async def mock_embed_batch(texts):
            # Return simple embeddings based on text content
            embeddings = []
            for text in texts:
                # Simple hash-based pseudo-embedding
                embedding = [float(ord(c) % 10) / 10 for c in text[:768]]
                embedding.extend([0.0] * (768 - len(embedding)))
                embeddings.append(embedding)
            return embeddings

        mock_provider.embed_batch = mock_embed_batch

        evaluator = SemanticEvaluator(provider=mock_provider)

        result = await evaluator.similarity(
            "The capital of France is Paris",
            "Paris is the capital of France",
        )

        assert isinstance(result.score, float)
        assert 0 <= result.score <= 1

    @pytest.mark.asyncio
    async def test_multi_reference_evaluation(self):
        """Test evaluation against multiple references."""
        mock_provider = MagicMock()

        async def mock_embed_batch(texts):
            # Return deterministic embeddings
            embeddings = []
            for i, text in enumerate(texts):
                embedding = [0.1 * i] * 768
                embeddings.append(embedding)
            return embeddings

        mock_provider.embed_batch = mock_embed_batch

        evaluator = SemanticEvaluator(provider=mock_provider)

        result = await evaluator.evaluate_multi_reference(
            actual="Some answer",
            references=["Reference 1", "Reference 2", "Reference 3"],
            aggregation="max",
        )

        assert isinstance(result.score, float)
        assert "individual_scores" in result.details


class TestLLMIntegration:
    """Integration tests for LLM clients (with mocks)."""

    def test_llm_config_creation(self):
        """Test LLM configuration creation."""
        config = LLMConfig.openai(model="gpt-4-turbo")
        assert config.provider == LLMProvider.OPENAI
        assert config.model == "gpt-4-turbo"

        config = LLMConfig.anthropic(model="claude-3-opus")
        assert config.provider == LLMProvider.ANTHROPIC

        config = LLMConfig.google(model="gemini-1.5-pro")
        assert config.provider == LLMProvider.GOOGLE

    def test_llm_response_structure(self):
        """Test LLM response structure."""
        response = LLMResponse(
            content="Test response",
            tool_calls=[],
            finish_reason="stop",
            usage=LLMUsage(
                prompt_tokens=100,
                completion_tokens=50,
                total_tokens=150,
            ),
            model="gpt-4",
            provider=LLMProvider.OPENAI,
            latency_ms=500.0,
        )

        assert response.content == "Test response"
        assert response.usage.total_tokens == 150


class TestBenchmarkExecution:
    """Integration tests for running benchmarks."""

    @pytest.mark.asyncio
    async def test_benchmark_test_case_execution(self):
        """Test executing a single test case."""
        benchmark = create_gsm8k_style_benchmark()
        test_case = benchmark.test_cases[0]

        # Simulate agent response
        mock_response = test_case.expected_output

        # Evaluate using math metric
        evaluator = MathAnswerEvaluator()
        result = await evaluator.evaluate(
            mock_response,
            test_case.expected_output,
        )

        assert result["passed"]

    def test_benchmark_categorization(self):
        """Test that benchmarks are properly categorized."""
        benchmarks = get_all_benchmarks()

        categories = set()
        for b in benchmarks:
            categories.add(b.category)

        expected_categories = {"math", "reasoning", "coding", "multi_step", "tool_use", "safety"}
        assert categories == expected_categories

    def test_benchmark_difficulty_levels(self):
        """Test that benchmarks have varied difficulty levels."""
        benchmark = create_gsm8k_style_benchmark()

        difficulties = set()
        for tc in benchmark.test_cases:
            if "difficulty" in tc.metadata:
                difficulties.add(tc.metadata["difficulty"])

        assert len(difficulties) >= 3, "Should have multiple difficulty levels"

    @pytest.mark.asyncio
    async def test_full_evaluation_pipeline(self):
        """Test the complete evaluation pipeline with mocked LLM."""
        # Get a benchmark
        benchmark = create_gsm8k_style_benchmark()
        test_case = benchmark.test_cases[0]

        # Create metrics
        metrics = create_default_metrics()

        # Simulate evaluation
        mock_agent_output = test_case.expected_output

        # Run all metrics
        results = []
        for metric in metrics:
            result = metric.evaluate(
                actual=mock_agent_output,
                expected=test_case.expected_output,
                context={
                    "execution_time_ms": 1000,
                    "tokens_used": 500,
                    "reasoning_steps": 5,
                    **test_case.metadata,
                }
            )
            results.append(result)

        # Verify we got results from all metrics
        assert len(results) == len(metrics)
        assert all(hasattr(r, 'score') for r in results)


class TestVisualization:
    """Tests for visualization data generation."""

    def test_thought_tree_viz_format(self):
        """Test thought tree visualization format."""
        tree = ThoughtTree()

        root = tree.add_node(content="Root observation")
        child1 = tree.add_node(content="Analysis 1", parent_id=root.id)
        child2 = tree.add_node(content="Analysis 2", parent_id=root.id)
        grandchild = tree.add_node(content="Conclusion", parent_id=child1.id)

        viz = tree.to_visualization_format()

        assert len(viz["nodes"]) == 4
        assert len(viz["edges"]) == 3

        # Check node structure
        for node in viz["nodes"]:
            assert "id" in node
            assert "label" in node
            assert "depth" in node

        # Check edge structure
        for edge in viz["edges"]:
            assert "source" in edge
            assert "target" in edge

    def test_reasoning_engine_viz_data(self):
        """Test reasoning engine visualization data."""
        engine = ReasoningEngine(strategy=ReasoningStrategy.CHAIN_OF_THOUGHT)

        viz = engine.get_visualization_data()

        assert "strategy" in viz
        assert "thought_tree" in viz
        assert "summary" in viz


# Run with: pytest tests/test_integration.py -v
if __name__ == "__main__":
    pytest.main([__file__, "-v"])
