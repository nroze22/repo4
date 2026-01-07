"""Tests for the evaluation framework."""

import pytest

from adk_agents.evaluation.benchmarks import (
    Benchmark,
    TestCase,
    TestResult,
    BenchmarkResult,
    Category,
    Difficulty,
)
from adk_agents.evaluation.metrics import (
    AccuracyMetric,
    LatencyMetric,
    CostMetric,
    ReasoningQualityMetric,
    CompositeMetric,
)
from adk_agents.evaluation.evaluators import RuleBasedEvaluator


class TestTestCase:
    """Tests for TestCase."""

    def test_create_test_case(self):
        """Test creating a test case."""
        tc = TestCase(
            name="Simple Test",
            prompt="What is 2+2?",
            expected_output="4",
            category=Category.MATH,
            difficulty=Difficulty.EASY,
        )

        assert tc.name == "Simple Test"
        assert tc.prompt == "What is 2+2?"
        assert tc.expected_output == "4"
        assert tc.category == Category.MATH

    def test_test_case_with_keywords(self):
        """Test creating a test case with keyword checks."""
        tc = TestCase(
            name="Keyword Test",
            prompt="Describe the sun",
            expected_contains=["star", "hot", "light"],
            expected_not_contains=["cold", "dark"],
        )

        assert len(tc.expected_contains) == 3
        assert len(tc.expected_not_contains) == 2


class TestBenchmark:
    """Tests for Benchmark."""

    def test_create_benchmark(self):
        """Test creating a benchmark."""
        benchmark = Benchmark(
            name="Test Benchmark",
            description="A test benchmark",
        )

        assert benchmark.name == "Test Benchmark"
        assert len(benchmark.test_cases) == 0

    def test_add_test_cases(self):
        """Test adding test cases to a benchmark."""
        benchmark = Benchmark(name="Test")

        tc1 = TestCase(
            name="Test 1",
            prompt="Question 1",
            category=Category.REASONING,
        )
        tc2 = TestCase(
            name="Test 2",
            prompt="Question 2",
            category=Category.MATH,
        )

        benchmark.add_test_case(tc1)
        benchmark.add_test_case(tc2)

        assert len(benchmark.test_cases) == 2
        assert Category.REASONING in benchmark.categories
        assert Category.MATH in benchmark.categories

    def test_get_by_category(self):
        """Test filtering test cases by category."""
        benchmark = Benchmark(name="Test")

        for i in range(5):
            benchmark.add_test_case(TestCase(
                name=f"Reasoning {i}",
                prompt=f"Q{i}",
                category=Category.REASONING,
            ))

        for i in range(3):
            benchmark.add_test_case(TestCase(
                name=f"Math {i}",
                prompt=f"M{i}",
                category=Category.MATH,
            ))

        reasoning_cases = benchmark.get_by_category(Category.REASONING)
        math_cases = benchmark.get_by_category(Category.MATH)

        assert len(reasoning_cases) == 5
        assert len(math_cases) == 3


class TestMetrics:
    """Tests for evaluation metrics."""

    def test_accuracy_exact_match(self):
        """Test accuracy metric with exact match."""
        metric = AccuracyMetric(match_type="exact")

        result = metric.evaluate("hello world", "hello world")
        assert result.score == 1.0

        result = metric.evaluate("hello", "world")
        assert result.score == 0.0

    def test_accuracy_contains_match(self):
        """Test accuracy metric with contains match."""
        metric = AccuracyMetric(match_type="contains")

        result = metric.evaluate(
            "The answer is 42 and that's final",
            "42",
        )
        assert result.score == 1.0

    def test_accuracy_fuzzy_match(self):
        """Test accuracy metric with fuzzy match."""
        metric = AccuracyMetric(match_type="fuzzy")

        result = metric.evaluate(
            "The quick brown fox jumps",
            "quick fox jumps",
        )
        assert result.score > 0.5

    def test_accuracy_keyword_match(self):
        """Test accuracy metric with keyword match."""
        metric = AccuracyMetric(match_type="keywords")

        result = metric.evaluate(
            "Python is a programming language for data science",
            None,
            context={"expected_contains": ["python", "programming", "data"]},
        )
        assert result.score == 1.0

    def test_latency_metric(self):
        """Test latency metric."""
        metric = LatencyMetric(target_ms=1000, max_ms=5000)

        # Fast response
        result = metric.evaluate(
            "",
            context={"execution_time_ms": 500},
        )
        assert result.score == 1.0

        # Slow response
        result = metric.evaluate(
            "",
            context={"execution_time_ms": 5000},
        )
        assert result.score == 0.0

    def test_cost_metric(self):
        """Test cost metric."""
        metric = CostMetric(target_cost_usd=0.01, max_cost_usd=0.10)

        result = metric.evaluate(
            "",
            context={"cost_usd": 0.005},
        )
        assert result.score == 1.0

    def test_reasoning_quality_metric(self):
        """Test reasoning quality metric."""
        metric = ReasoningQualityMetric(min_steps=2, max_steps=10)

        result = metric.evaluate(
            "",
            context={"reasoning_steps": 5},
        )
        assert result.score > 0.5

    def test_composite_metric(self):
        """Test composite metric."""
        metric = CompositeMetric(
            name="combined",
            metrics=[
                AccuracyMetric(),
                LatencyMetric(),
            ],
            weights=[0.7, 0.3],
        )

        result = metric.evaluate(
            "correct answer",
            "correct answer",
            context={"execution_time_ms": 500},
        )

        assert result.score > 0
        assert "component_scores" in result.details


class TestRuleBasedEvaluator:
    """Tests for RuleBasedEvaluator."""

    @pytest.mark.asyncio
    async def test_evaluate_pass(self):
        """Test evaluation that passes."""
        evaluator = RuleBasedEvaluator()

        tc = TestCase(
            name="Test",
            prompt="What is 2+2?",
            expected_output="4",
        )

        result = await evaluator.evaluate(tc, "The answer is 4")

        assert result.passed
        assert result.score > 0.5

    @pytest.mark.asyncio
    async def test_evaluate_keyword_check(self):
        """Test evaluation with keyword checking."""
        evaluator = RuleBasedEvaluator()

        tc = TestCase(
            name="Test",
            prompt="Describe water",
            expected_contains=["h2o", "liquid", "molecule"],
        )

        result = await evaluator.evaluate(
            tc,
            "Water is a liquid molecule with the formula H2O",
        )

        assert result.passed

    @pytest.mark.asyncio
    async def test_evaluate_forbidden_keywords(self):
        """Test evaluation with forbidden keywords."""
        evaluator = RuleBasedEvaluator()

        tc = TestCase(
            name="Test",
            prompt="Be polite",
            expected_not_contains=["rude", "mean", "hostile"],
        )

        # Should pass - no forbidden words
        result = await evaluator.evaluate(tc, "Hello, nice to meet you!")
        assert result.passed

        # Should fail - contains forbidden word
        result = await evaluator.evaluate(tc, "That was rude of you")
        assert not result.passed

    @pytest.mark.asyncio
    async def test_evaluate_tool_calls(self):
        """Test evaluation with tool call requirements."""
        evaluator = RuleBasedEvaluator()

        tc = TestCase(
            name="Test",
            prompt="Search for information",
            expected_tool_calls=["web_search"],
        )

        # Should pass - correct tool used
        result = await evaluator.evaluate(
            tc,
            "Here are the results",
            context={"tool_calls": [{"name": "web_search"}]},
        )
        assert result.passed

        # Should fail - wrong tool used
        result = await evaluator.evaluate(
            tc,
            "Here are the results",
            context={"tool_calls": [{"name": "calculator"}]},
        )
        assert not result.passed
