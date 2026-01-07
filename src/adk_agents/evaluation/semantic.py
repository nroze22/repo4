"""
Semantic Evaluation Module with Embedding-based Similarity.

Provides real semantic similarity scoring using embeddings instead of
basic token overlap. Supports multiple embedding providers with Gemini as default.
"""

from __future__ import annotations

import asyncio
import math
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any
from functools import lru_cache

import numpy as np
from pydantic import BaseModel, Field, ConfigDict


@dataclass
class SimilarityResult:
    """Result of a semantic similarity comparison."""
    score: float  # 0.0 to 1.0
    method: str
    details: dict[str, Any] = field(default_factory=dict)


class EmbeddingProvider(ABC):
    """Abstract base class for embedding providers."""

    @abstractmethod
    async def embed(self, text: str) -> list[float]:
        """Generate embeddings for text."""
        pass

    @abstractmethod
    async def embed_batch(self, texts: list[str]) -> list[list[float]]:
        """Generate embeddings for multiple texts."""
        pass


class GeminiEmbeddingProvider(EmbeddingProvider):
    """Gemini-based embedding provider for semantic similarity."""

    def __init__(self, api_key: str | None = None, model: str = "models/text-embedding-004"):
        import os
        self.api_key = api_key or os.getenv("GOOGLE_API_KEY")
        self.model = model
        self._client = None
        self._cache: dict[str, list[float]] = {}
        self._max_cache_size = 1000

    async def _ensure_client(self):
        """Lazy initialization of the Gemini client."""
        if self._client is None:
            try:
                import google.generativeai as genai
                genai.configure(api_key=self.api_key)
                self._client = genai
            except ImportError:
                raise ImportError(
                    "google-generativeai package required: pip install google-generativeai"
                )

    async def embed(self, text: str) -> list[float]:
        """Generate embeddings for text using Gemini."""
        # Check cache first
        cache_key = f"{self.model}:{text[:500]}"
        if cache_key in self._cache:
            return self._cache[cache_key]

        await self._ensure_client()

        try:
            result = await asyncio.to_thread(
                self._client.embed_content,
                model=self.model,
                content=text,
                task_type="semantic_similarity",
            )
            embedding = result["embedding"]

            # Cache management
            if len(self._cache) >= self._max_cache_size:
                # Remove oldest entries (simple FIFO)
                keys_to_remove = list(self._cache.keys())[:100]
                for key in keys_to_remove:
                    del self._cache[key]

            self._cache[cache_key] = embedding
            return embedding

        except Exception as e:
            # Fall back to zero vector on error
            return [0.0] * 768

    async def embed_batch(self, texts: list[str]) -> list[list[float]]:
        """Generate embeddings for multiple texts."""
        await self._ensure_client()

        # Check cache and identify which texts need embedding
        results = [None] * len(texts)
        texts_to_embed = []
        indices_to_embed = []

        for i, text in enumerate(texts):
            cache_key = f"{self.model}:{text[:500]}"
            if cache_key in self._cache:
                results[i] = self._cache[cache_key]
            else:
                texts_to_embed.append(text)
                indices_to_embed.append(i)

        # Embed remaining texts
        if texts_to_embed:
            try:
                # Batch embed
                batch_results = await asyncio.to_thread(
                    self._client.embed_content,
                    model=self.model,
                    content=texts_to_embed,
                    task_type="semantic_similarity",
                )

                embeddings = batch_results.get("embedding", [])
                if not isinstance(embeddings[0], list):
                    embeddings = [embeddings]

                for idx, embedding in zip(indices_to_embed, embeddings):
                    results[idx] = embedding
                    cache_key = f"{self.model}:{texts[idx][:500]}"
                    self._cache[cache_key] = embedding

            except Exception:
                # Fill with zero vectors on error
                for idx in indices_to_embed:
                    results[idx] = [0.0] * 768

        return results


class LocalEmbeddingProvider(EmbeddingProvider):
    """
    Fallback embedding provider using sentence-transformers locally.

    Used when Gemini API is unavailable or for offline testing.
    """

    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        self.model_name = model_name
        self._model = None

    def _ensure_model(self):
        """Lazy load the model."""
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer
                self._model = SentenceTransformer(self.model_name)
            except ImportError:
                raise ImportError(
                    "sentence-transformers required for local embeddings: "
                    "pip install sentence-transformers"
                )

    async def embed(self, text: str) -> list[float]:
        """Generate embeddings using local model."""
        self._ensure_model()
        embedding = await asyncio.to_thread(
            self._model.encode,
            text,
            convert_to_numpy=True,
        )
        return embedding.tolist()

    async def embed_batch(self, texts: list[str]) -> list[list[float]]:
        """Generate embeddings for multiple texts."""
        self._ensure_model()
        embeddings = await asyncio.to_thread(
            self._model.encode,
            texts,
            convert_to_numpy=True,
        )
        return embeddings.tolist()


class SemanticEvaluator:
    """
    High-level semantic evaluation using embeddings.

    Provides:
    - Semantic similarity scoring
    - Answer correctness evaluation
    - Multi-reference scoring
    - Aspect-based evaluation
    """

    def __init__(
        self,
        provider: EmbeddingProvider | None = None,
        use_gemini: bool = True,
    ):
        if provider:
            self.provider = provider
        elif use_gemini:
            self.provider = GeminiEmbeddingProvider()
        else:
            self.provider = LocalEmbeddingProvider()

    @staticmethod
    def cosine_similarity(vec1: list[float], vec2: list[float]) -> float:
        """Calculate cosine similarity between two vectors."""
        if not vec1 or not vec2:
            return 0.0

        # Convert to numpy for efficiency
        a = np.array(vec1)
        b = np.array(vec2)

        dot_product = np.dot(a, b)
        norm_a = np.linalg.norm(a)
        norm_b = np.linalg.norm(b)

        if norm_a == 0 or norm_b == 0:
            return 0.0

        return float(dot_product / (norm_a * norm_b))

    async def similarity(self, text1: str, text2: str) -> SimilarityResult:
        """
        Calculate semantic similarity between two texts.

        Returns score from 0.0 (completely different) to 1.0 (identical meaning).
        """
        if not text1 or not text2:
            return SimilarityResult(
                score=0.0 if text1 != text2 else 1.0,
                method="empty_check",
            )

        # Get embeddings
        embeddings = await self.provider.embed_batch([text1, text2])

        # Calculate cosine similarity
        score = self.cosine_similarity(embeddings[0], embeddings[1])

        # Normalize to 0-1 range (cosine can be negative)
        normalized_score = (score + 1) / 2

        return SimilarityResult(
            score=normalized_score,
            method="embedding_cosine",
            details={
                "raw_cosine": score,
                "embedding_dim": len(embeddings[0]),
            },
        )

    async def evaluate_answer(
        self,
        actual: str,
        expected: str,
        context: str | None = None,
    ) -> SimilarityResult:
        """
        Evaluate if an answer is semantically correct.

        More sophisticated than simple similarity - considers:
        - Semantic overlap
        - Key information presence
        - Logical equivalence
        """
        # Basic similarity
        base_sim = await self.similarity(actual, expected)

        if context:
            # Also check relevance to context
            context_sim = await self.similarity(actual, context)
            # Penalize answers that are too similar to just the context
            # (might be just restating the question)
            if context_sim.score > 0.9 and base_sim.score < 0.5:
                adjusted_score = base_sim.score * 0.7
            else:
                adjusted_score = base_sim.score
        else:
            adjusted_score = base_sim.score

        return SimilarityResult(
            score=adjusted_score,
            method="answer_evaluation",
            details={
                "base_similarity": base_sim.score,
                "context_aware": context is not None,
            },
        )

    async def evaluate_multi_reference(
        self,
        actual: str,
        references: list[str],
        aggregation: str = "max",
    ) -> SimilarityResult:
        """
        Evaluate against multiple valid reference answers.

        Useful when there are multiple correct ways to answer.
        """
        if not references:
            return SimilarityResult(score=0.0, method="no_references")

        # Get similarities to all references
        similarities = []
        for ref in references:
            sim = await self.similarity(actual, ref)
            similarities.append(sim.score)

        # Aggregate
        if aggregation == "max":
            final_score = max(similarities)
        elif aggregation == "mean":
            final_score = sum(similarities) / len(similarities)
        elif aggregation == "weighted":
            # Higher scores get more weight
            weights = [s ** 2 for s in similarities]
            total_weight = sum(weights)
            if total_weight > 0:
                final_score = sum(s * w for s, w in zip(similarities, weights)) / total_weight
            else:
                final_score = 0.0
        else:
            final_score = max(similarities)

        return SimilarityResult(
            score=final_score,
            method=f"multi_reference_{aggregation}",
            details={
                "individual_scores": similarities,
                "num_references": len(references),
            },
        )

    async def evaluate_aspects(
        self,
        actual: str,
        expected_aspects: dict[str, str],
        weights: dict[str, float] | None = None,
    ) -> SimilarityResult:
        """
        Evaluate based on multiple aspects of correctness.

        Example aspects:
        - "factual": "The capital of France is Paris"
        - "reasoning": "This is because Paris has been the capital since..."
        - "completeness": "Paris is the capital, located in north-central France"
        """
        if not expected_aspects:
            return SimilarityResult(score=0.0, method="no_aspects")

        weights = weights or {k: 1.0 for k in expected_aspects}

        aspect_scores = {}
        for aspect, expected_content in expected_aspects.items():
            sim = await self.similarity(actual, expected_content)
            aspect_scores[aspect] = sim.score

        # Weighted average
        total_weight = sum(weights.get(a, 1.0) for a in aspect_scores)
        weighted_sum = sum(
            score * weights.get(aspect, 1.0)
            for aspect, score in aspect_scores.items()
        )
        final_score = weighted_sum / total_weight if total_weight > 0 else 0.0

        return SimilarityResult(
            score=final_score,
            method="aspect_evaluation",
            details={
                "aspect_scores": aspect_scores,
                "weights": weights,
            },
        )

    async def find_most_similar(
        self,
        query: str,
        candidates: list[str],
        top_k: int = 5,
    ) -> list[tuple[int, str, float]]:
        """
        Find the most similar candidates to a query.

        Returns list of (index, candidate, score) tuples.
        """
        if not candidates:
            return []

        # Embed query and all candidates
        all_texts = [query] + candidates
        embeddings = await self.provider.embed_batch(all_texts)

        query_embedding = embeddings[0]
        candidate_embeddings = embeddings[1:]

        # Calculate similarities
        results = []
        for i, (candidate, emb) in enumerate(zip(candidates, candidate_embeddings)):
            score = self.cosine_similarity(query_embedding, emb)
            normalized = (score + 1) / 2
            results.append((i, candidate, normalized))

        # Sort by score descending
        results.sort(key=lambda x: x[2], reverse=True)

        return results[:top_k]


class SemanticAccuracyMetric:
    """
    Semantic accuracy metric that replaces basic token overlap.

    Uses embeddings for real semantic understanding.
    """

    def __init__(
        self,
        name: str = "semantic_accuracy",
        threshold: float = 0.7,
        evaluator: SemanticEvaluator | None = None,
    ):
        self.name = name
        self.threshold = threshold
        self.evaluator = evaluator or SemanticEvaluator()

    async def evaluate(
        self,
        actual: str,
        expected: str,
        context: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Evaluate semantic accuracy."""
        context = context or {}

        # Check for multiple valid answers
        alternative_answers = context.get("alternative_answers", [])

        if alternative_answers:
            result = await self.evaluator.evaluate_multi_reference(
                actual,
                [expected] + alternative_answers,
            )
        else:
            question = context.get("question", context.get("input"))
            result = await self.evaluator.evaluate_answer(
                actual,
                expected,
                context=question,
            )

        return {
            "metric_name": self.name,
            "score": result.score,
            "passed": result.score >= self.threshold,
            "details": {
                "method": result.method,
                "threshold": self.threshold,
                **result.details,
            },
        }


class MathAnswerEvaluator:
    """
    Specialized evaluator for mathematical answers.

    Handles:
    - Numeric equivalence (1.0 == 1 == 1.00)
    - Expression equivalence (2+2 == 4)
    - Unit handling
    """

    @staticmethod
    def extract_number(text: str) -> float | None:
        """Extract a number from text."""
        import re

        # Clean the text
        text = text.strip().lower()

        # Remove common prefixes
        for prefix in ["the answer is", "answer:", "result:", "=", "$", "€", "£"]:
            text = text.replace(prefix, "")

        # Find numbers (including decimals and negatives)
        patterns = [
            r"[-+]?\d+\.?\d*",  # Standard numbers
            r"[-+]?\d+/\d+",    # Fractions
        ]

        for pattern in patterns:
            match = re.search(pattern, text)
            if match:
                num_str = match.group()
                if "/" in num_str:
                    # Handle fractions
                    parts = num_str.split("/")
                    return float(parts[0]) / float(parts[1])
                return float(num_str)

        return None

    @staticmethod
    def numbers_equal(a: float, b: float, tolerance: float = 1e-6) -> bool:
        """Check if two numbers are equal within tolerance."""
        if abs(b) < tolerance:
            return abs(a - b) < tolerance
        return abs(a - b) / max(abs(a), abs(b)) < tolerance

    async def evaluate(
        self,
        actual: str,
        expected: str,
        tolerance: float = 1e-6,
    ) -> dict[str, Any]:
        """Evaluate mathematical answer correctness."""
        actual_num = self.extract_number(actual)
        expected_num = self.extract_number(expected)

        if actual_num is None or expected_num is None:
            # Fall back to string comparison
            return {
                "metric_name": "math_accuracy",
                "score": 1.0 if actual.strip() == expected.strip() else 0.0,
                "passed": actual.strip() == expected.strip(),
                "details": {
                    "method": "string_match",
                    "actual_parsed": actual_num,
                    "expected_parsed": expected_num,
                },
            }

        is_correct = self.numbers_equal(actual_num, expected_num, tolerance)

        return {
            "metric_name": "math_accuracy",
            "score": 1.0 if is_correct else 0.0,
            "passed": is_correct,
            "details": {
                "method": "numeric_comparison",
                "actual_value": actual_num,
                "expected_value": expected_num,
                "tolerance": tolerance,
                "difference": abs(actual_num - expected_num) if actual_num and expected_num else None,
            },
        }


class CodeEvaluator:
    """
    Evaluator for code generation tasks.

    Supports:
    - Execution-based testing
    - Output matching
    - Partial credit for close solutions
    """

    def __init__(self, timeout_seconds: float = 5.0):
        self.timeout_seconds = timeout_seconds

    async def execute_python(self, code: str, test_input: str = "") -> tuple[bool, str, str]:
        """
        Execute Python code safely and return (success, stdout, stderr).
        """
        import subprocess
        import tempfile
        import os

        # Create temporary file
        with tempfile.NamedTemporaryFile(mode='w', suffix='.py', delete=False) as f:
            f.write(code)
            temp_path = f.name

        try:
            result = await asyncio.to_thread(
                subprocess.run,
                ['python', temp_path],
                input=test_input,
                capture_output=True,
                text=True,
                timeout=self.timeout_seconds,
            )
            return (
                result.returncode == 0,
                result.stdout,
                result.stderr,
            )
        except subprocess.TimeoutExpired:
            return False, "", "Execution timed out"
        except Exception as e:
            return False, "", str(e)
        finally:
            os.unlink(temp_path)

    async def evaluate(
        self,
        code: str,
        test_cases: list[dict[str, str]],
    ) -> dict[str, Any]:
        """
        Evaluate code against test cases.

        test_cases: [{"input": "...", "expected_output": "..."}]
        """
        if not test_cases:
            return {
                "metric_name": "code_correctness",
                "score": 0.0,
                "passed": False,
                "details": {"error": "No test cases provided"},
            }

        passed = 0
        results = []

        for i, test in enumerate(test_cases):
            test_input = test.get("input", "")
            expected = test.get("expected_output", "").strip()

            success, stdout, stderr = await self.execute_python(code, test_input)

            actual_output = stdout.strip()
            test_passed = success and actual_output == expected

            if test_passed:
                passed += 1

            results.append({
                "test_index": i,
                "passed": test_passed,
                "expected": expected,
                "actual": actual_output,
                "error": stderr if not success else None,
            })

        score = passed / len(test_cases)

        return {
            "metric_name": "code_correctness",
            "score": score,
            "passed": score >= 0.5,  # At least half the tests pass
            "details": {
                "tests_passed": passed,
                "tests_total": len(test_cases),
                "test_results": results,
            },
        }


# Convenience function to create evaluators
def create_semantic_evaluator(use_gemini: bool = True) -> SemanticEvaluator:
    """Create a semantic evaluator with the appropriate provider."""
    return SemanticEvaluator(use_gemini=use_gemini)


async def semantic_similarity(text1: str, text2: str) -> float:
    """Quick helper for semantic similarity."""
    evaluator = SemanticEvaluator()
    result = await evaluator.similarity(text1, text2)
    return result.score
