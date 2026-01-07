"""Tests for the semantic evaluation module."""

import pytest
import numpy as np
from unittest.mock import MagicMock, AsyncMock, patch

from adk_agents.evaluation.semantic import (
    SemanticEvaluator,
    SemanticAccuracyMetric,
    MathAnswerEvaluator,
    CodeEvaluator,
    SimilarityResult,
    GeminiEmbeddingProvider,
    LocalEmbeddingProvider,
)


class TestMathAnswerEvaluator:
    """Tests for MathAnswerEvaluator."""

    @pytest.fixture
    def evaluator(self):
        return MathAnswerEvaluator()

    def test_extract_integer(self, evaluator):
        """Test extracting integers from text."""
        assert evaluator.extract_number("42") == 42
        assert evaluator.extract_number("The answer is 42") == 42
        assert evaluator.extract_number("$42") == 42
        assert evaluator.extract_number("-17") == -17

    def test_extract_decimal(self, evaluator):
        """Test extracting decimal numbers."""
        assert evaluator.extract_number("3.14") == 3.14
        assert evaluator.extract_number("The result is 2.5") == 2.5

    def test_extract_fraction(self, evaluator):
        """Test extracting fractions."""
        assert evaluator.extract_number("1/2") == 0.5
        assert evaluator.extract_number("3/4") == 0.75

    def test_numbers_equal(self, evaluator):
        """Test number equality with tolerance."""
        assert evaluator.numbers_equal(1.0, 1.0)
        assert evaluator.numbers_equal(1.0, 1.0000001)
        assert not evaluator.numbers_equal(1.0, 1.1)

    @pytest.mark.asyncio
    async def test_evaluate_correct(self, evaluator):
        """Test evaluation of correct answers."""
        result = await evaluator.evaluate("42", "42")
        assert result["passed"]
        assert result["score"] == 1.0

        result = await evaluator.evaluate("The answer is 42", "42")
        assert result["passed"]

    @pytest.mark.asyncio
    async def test_evaluate_incorrect(self, evaluator):
        """Test evaluation of incorrect answers."""
        result = await evaluator.evaluate("41", "42")
        assert not result["passed"]
        assert result["score"] == 0.0

    @pytest.mark.asyncio
    async def test_evaluate_decimal_tolerance(self, evaluator):
        """Test decimal tolerance in evaluation."""
        result = await evaluator.evaluate("3.14159", "3.14159")
        assert result["passed"]

        result = await evaluator.evaluate("3.14", "3.14159", tolerance=0.01)
        assert result["passed"]


class TestCodeEvaluator:
    """Tests for CodeEvaluator."""

    @pytest.fixture
    def evaluator(self):
        return CodeEvaluator(timeout_seconds=5.0)

    @pytest.mark.asyncio
    async def test_execute_simple_code(self, evaluator):
        """Test executing simple Python code."""
        success, stdout, stderr = await evaluator.execute_python(
            "print('hello')",
        )
        assert success
        assert stdout.strip() == "hello"

    @pytest.mark.asyncio
    async def test_execute_with_input(self, evaluator):
        """Test executing code with input."""
        code = "import sys; print(sys.stdin.read().strip().upper())"
        success, stdout, stderr = await evaluator.execute_python(code, "hello")
        assert success
        assert stdout.strip() == "HELLO"

    @pytest.mark.asyncio
    async def test_execute_syntax_error(self, evaluator):
        """Test handling syntax errors."""
        success, stdout, stderr = await evaluator.execute_python(
            "print('unclosed",
        )
        assert not success
        assert stderr  # Should have error message

    @pytest.mark.asyncio
    async def test_evaluate_all_pass(self, evaluator):
        """Test evaluation with all passing tests."""
        code = "print(5)"
        test_cases = [{"input": "", "expected_output": "5"}]

        result = await evaluator.evaluate(code, test_cases)
        assert result["score"] == 1.0
        assert result["passed"]

    @pytest.mark.asyncio
    async def test_evaluate_partial_pass(self, evaluator):
        """Test evaluation with partial passing tests."""
        code = "print(5)"
        test_cases = [
            {"input": "", "expected_output": "5"},
            {"input": "", "expected_output": "10"},
        ]

        result = await evaluator.evaluate(code, test_cases)
        assert result["score"] == 0.5

    @pytest.mark.asyncio
    async def test_evaluate_no_tests(self, evaluator):
        """Test evaluation with no test cases."""
        result = await evaluator.evaluate("print('hi')", [])
        assert result["score"] == 0.0
        assert "error" in result["details"]


class TestSemanticEvaluator:
    """Tests for SemanticEvaluator with mocked embeddings."""

    @pytest.fixture
    def mock_provider(self):
        """Create a mock embedding provider."""
        provider = MagicMock()

        async def mock_embed_batch(texts):
            # Create deterministic embeddings based on text
            embeddings = []
            for text in texts:
                # Simple deterministic embedding
                base = hash(text) % 1000 / 1000
                embedding = [base + (i * 0.001) for i in range(768)]
                embeddings.append(embedding)
            return embeddings

        provider.embed_batch = mock_embed_batch
        return provider

    @pytest.mark.asyncio
    async def test_cosine_similarity(self):
        """Test cosine similarity calculation."""
        vec1 = [1.0, 0.0, 0.0]
        vec2 = [1.0, 0.0, 0.0]
        vec3 = [0.0, 1.0, 0.0]

        assert SemanticEvaluator.cosine_similarity(vec1, vec2) == pytest.approx(1.0)
        assert SemanticEvaluator.cosine_similarity(vec1, vec3) == pytest.approx(0.0)

    @pytest.mark.asyncio
    async def test_similarity_identical(self, mock_provider):
        """Test similarity of identical texts."""
        evaluator = SemanticEvaluator(provider=mock_provider)

        result = await evaluator.similarity("hello world", "hello world")

        assert result.score == pytest.approx(1.0, abs=0.01)

    @pytest.mark.asyncio
    async def test_similarity_empty_texts(self, mock_provider):
        """Test similarity with empty texts."""
        evaluator = SemanticEvaluator(provider=mock_provider)

        result = await evaluator.similarity("", "")
        assert result.score == 1.0

        result = await evaluator.similarity("text", "")
        assert result.score == 0.0

    @pytest.mark.asyncio
    async def test_evaluate_answer(self, mock_provider):
        """Test answer evaluation."""
        evaluator = SemanticEvaluator(provider=mock_provider)

        result = await evaluator.evaluate_answer(
            actual="Paris is the capital of France",
            expected="The capital of France is Paris",
        )

        assert isinstance(result.score, float)
        assert 0 <= result.score <= 1

    @pytest.mark.asyncio
    async def test_evaluate_multi_reference_max(self, mock_provider):
        """Test multi-reference evaluation with max aggregation."""
        evaluator = SemanticEvaluator(provider=mock_provider)

        result = await evaluator.evaluate_multi_reference(
            actual="answer",
            references=["ref1", "ref2", "ref3"],
            aggregation="max",
        )

        assert "individual_scores" in result.details
        assert len(result.details["individual_scores"]) == 3

    @pytest.mark.asyncio
    async def test_evaluate_aspects(self, mock_provider):
        """Test aspect-based evaluation."""
        evaluator = SemanticEvaluator(provider=mock_provider)

        result = await evaluator.evaluate_aspects(
            actual="Paris is the capital of France, located in Western Europe",
            expected_aspects={
                "factual": "Paris is the capital of France",
                "location": "Western Europe",
            },
        )

        assert "aspect_scores" in result.details
        assert "factual" in result.details["aspect_scores"]
        assert "location" in result.details["aspect_scores"]

    @pytest.mark.asyncio
    async def test_find_most_similar(self, mock_provider):
        """Test finding most similar candidates."""
        evaluator = SemanticEvaluator(provider=mock_provider)

        results = await evaluator.find_most_similar(
            query="search query",
            candidates=["option 1", "option 2", "option 3"],
            top_k=2,
        )

        assert len(results) == 2
        assert all(len(r) == 3 for r in results)  # (index, text, score)


class TestSemanticAccuracyMetric:
    """Tests for SemanticAccuracyMetric."""

    @pytest.fixture
    def mock_evaluator(self):
        evaluator = MagicMock(spec=SemanticEvaluator)

        async def mock_similarity(text1, text2):
            # Simple mock that returns high score for similar texts
            if text1 == text2:
                return SimilarityResult(score=1.0, method="mock")
            return SimilarityResult(score=0.5, method="mock")

        evaluator.similarity = mock_similarity
        evaluator.evaluate_multi_reference = AsyncMock(
            return_value=SimilarityResult(score=0.8, method="multi_ref")
        )

        return evaluator

    @pytest.mark.asyncio
    async def test_evaluate_matching(self, mock_evaluator):
        """Test evaluation of matching texts."""
        metric = SemanticAccuracyMetric(evaluator=mock_evaluator)

        result = await metric.evaluate(
            actual="test response",
            expected="test response",
        )

        assert result["score"] == 1.0
        assert result["passed"]

    @pytest.mark.asyncio
    async def test_evaluate_with_alternatives(self, mock_evaluator):
        """Test evaluation with alternative answers."""
        metric = SemanticAccuracyMetric(evaluator=mock_evaluator)

        result = await metric.evaluate(
            actual="answer",
            expected="correct answer",
            context={"alternative_answers": ["alt1", "alt2"]},
        )

        assert "score" in result


class TestSimilarityResult:
    """Tests for SimilarityResult dataclass."""

    def test_creation(self):
        """Test SimilarityResult creation."""
        result = SimilarityResult(
            score=0.85,
            method="cosine",
            details={"extra": "info"},
        )

        assert result.score == 0.85
        assert result.method == "cosine"
        assert result.details["extra"] == "info"

    def test_defaults(self):
        """Test SimilarityResult default values."""
        result = SimilarityResult(score=0.5, method="test")

        assert result.details == {}


# Run with: pytest tests/test_semantic.py -v
if __name__ == "__main__":
    pytest.main([__file__, "-v"])
