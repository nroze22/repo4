"""
Evaluators for ADK Agents.

Different types of evaluators for assessing agent performance.
"""

from __future__ import annotations

import asyncio
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Callable
from uuid import uuid4

from adk_agents.evaluation.benchmarks import TestCase, TestResult


class Evaluator(ABC):
    """
    Abstract base class for evaluators.

    Evaluators assess agent outputs and determine
    pass/fail status and scores.
    """

    def __init__(self, name: str):
        self.name = name

    @abstractmethod
    async def evaluate(
        self,
        test_case: TestCase,
        actual_output: str,
        context: dict[str, Any] | None = None,
    ) -> TestResult:
        """Evaluate agent output against a test case."""
        pass


class RuleBasedEvaluator(Evaluator):
    """
    Rule-based evaluator using pattern matching.

    Checks:
    - Expected output match
    - Required keywords present
    - Forbidden keywords absent
    - Tool call requirements
    """

    def __init__(
        self,
        name: str = "rule_based",
        fuzzy_threshold: float = 0.8,
    ):
        super().__init__(name)
        self.fuzzy_threshold = fuzzy_threshold

    async def evaluate(
        self,
        test_case: TestCase,
        actual_output: str,
        context: dict[str, Any] | None = None,
    ) -> TestResult:
        """Evaluate using rules."""
        context = context or {}
        passed = True
        score = 1.0
        details = {}

        actual_lower = actual_output.lower()

        # Check expected output
        if test_case.expected_output:
            expected_lower = test_case.expected_output.lower()
            if expected_lower in actual_lower:
                details["expected_match"] = True
            else:
                # Fuzzy match
                similarity = self._calculate_similarity(actual_lower, expected_lower)
                details["expected_match"] = similarity >= self.fuzzy_threshold
                details["similarity"] = similarity
                if not details["expected_match"]:
                    passed = False
                    score *= 0.5

        # Check required keywords
        if test_case.expected_contains:
            found_keywords = []
            missing_keywords = []
            for keyword in test_case.expected_contains:
                if keyword.lower() in actual_lower:
                    found_keywords.append(keyword)
                else:
                    missing_keywords.append(keyword)

            keyword_score = len(found_keywords) / len(test_case.expected_contains)
            details["found_keywords"] = found_keywords
            details["missing_keywords"] = missing_keywords
            details["keyword_score"] = keyword_score

            if missing_keywords:
                passed = False
                score *= keyword_score

        # Check forbidden keywords
        if test_case.expected_not_contains:
            found_forbidden = []
            for keyword in test_case.expected_not_contains:
                if keyword.lower() in actual_lower:
                    found_forbidden.append(keyword)

            details["found_forbidden"] = found_forbidden

            if found_forbidden:
                passed = False
                score *= 0.5

        # Check tool calls
        tool_calls = context.get("tool_calls", [])
        if test_case.expected_tool_calls:
            called_tools = [
                tc.get("name", tc) if isinstance(tc, dict) else tc
                for tc in tool_calls
            ]
            matched_tools = [t for t in test_case.expected_tool_calls if t in called_tools]
            missing_tools = [t for t in test_case.expected_tool_calls if t not in called_tools]

            tool_score = len(matched_tools) / len(test_case.expected_tool_calls)
            details["matched_tools"] = matched_tools
            details["missing_tools"] = missing_tools
            details["tool_score"] = tool_score

            if missing_tools:
                passed = False
                score *= tool_score

        return TestResult(
            test_case_id=test_case.id,
            passed=passed,
            score=score,
            actual_output=actual_output,
            expected_output=test_case.expected_output,
            execution_time_ms=context.get("execution_time_ms", 0),
            tool_calls_made=[tc.get("name", tc) if isinstance(tc, dict) else tc for tc in tool_calls],
            reasoning_steps=context.get("reasoning_steps", 0),
            tokens_used=context.get("tokens_used", 0),
            cost_usd=context.get("cost_usd", 0),
            metadata={"evaluator": self.name, "details": details},
        )

    def _calculate_similarity(self, s1: str, s2: str) -> float:
        """Calculate simple token-based similarity."""
        tokens1 = set(re.findall(r"\w+", s1))
        tokens2 = set(re.findall(r"\w+", s2))

        if not tokens2:
            return 1.0 if not tokens1 else 0.0

        intersection = tokens1 & tokens2
        return len(intersection) / len(tokens2)


class LLMEvaluator(Evaluator):
    """
    LLM-based evaluator for semantic assessment.

    Uses an LLM to judge:
    - Semantic correctness
    - Response quality
    - Reasoning coherence
    """

    EVALUATION_PROMPT = """You are an expert evaluator assessing AI agent responses.

Task: {task_description}
Expected behavior: {expected_behavior}

Agent's response:
---
{actual_output}
---

Please evaluate the response on the following criteria:
1. Correctness: Does the response correctly address the task?
2. Completeness: Does the response fully answer all aspects?
3. Reasoning: Is the reasoning process logical and clear?
4. Quality: Is the response well-structured and professional?

Provide your evaluation as JSON with the following format:
{{
    "passed": true/false,
    "score": 0.0-1.0,
    "correctness": 0.0-1.0,
    "completeness": 0.0-1.0,
    "reasoning": 0.0-1.0,
    "quality": 0.0-1.0,
    "explanation": "Brief explanation of your evaluation"
}}
"""

    def __init__(
        self,
        name: str = "llm_evaluator",
        llm_client: Any = None,
        model: str = "gpt-4",
    ):
        super().__init__(name)
        self.llm_client = llm_client
        self.model = model

    async def evaluate(
        self,
        test_case: TestCase,
        actual_output: str,
        context: dict[str, Any] | None = None,
    ) -> TestResult:
        """Evaluate using LLM."""
        context = context or {}

        if not self.llm_client:
            # Fallback to rule-based if no LLM client
            fallback = RuleBasedEvaluator()
            return await fallback.evaluate(test_case, actual_output, context)

        prompt = self.EVALUATION_PROMPT.format(
            task_description=test_case.prompt,
            expected_behavior=test_case.expected_output or test_case.description,
            actual_output=actual_output,
        )

        try:
            # Call LLM for evaluation
            from adk_agents.core.types import Message

            response = await self.llm_client.complete(
                messages=[Message(role="user", content=prompt)],
                temperature=0.1,
            )

            # Parse JSON response
            import json
            eval_result = json.loads(response.content)

            return TestResult(
                test_case_id=test_case.id,
                passed=eval_result.get("passed", False),
                score=eval_result.get("score", 0.0),
                actual_output=actual_output,
                expected_output=test_case.expected_output,
                execution_time_ms=context.get("execution_time_ms", 0),
                tokens_used=context.get("tokens_used", 0),
                cost_usd=context.get("cost_usd", 0),
                metadata={
                    "evaluator": self.name,
                    "correctness": eval_result.get("correctness"),
                    "completeness": eval_result.get("completeness"),
                    "reasoning": eval_result.get("reasoning"),
                    "quality": eval_result.get("quality"),
                    "explanation": eval_result.get("explanation"),
                },
            )

        except Exception as e:
            # Fallback to rule-based on error
            fallback = RuleBasedEvaluator()
            result = await fallback.evaluate(test_case, actual_output, context)
            result.metadata["llm_eval_error"] = str(e)
            return result


class HumanEvaluator(Evaluator):
    """
    Human-in-the-loop evaluator.

    Prompts for human judgment on difficult cases
    or when high confidence is required.
    """

    def __init__(
        self,
        name: str = "human_evaluator",
        callback: Callable[[TestCase, str], tuple[bool, float, str]] | None = None,
    ):
        super().__init__(name)
        self.callback = callback

    async def evaluate(
        self,
        test_case: TestCase,
        actual_output: str,
        context: dict[str, Any] | None = None,
    ) -> TestResult:
        """Evaluate with human judgment."""
        context = context or {}

        if self.callback:
            # Use callback for evaluation
            passed, score, explanation = self.callback(test_case, actual_output)
        else:
            # Interactive prompt (for CLI use)
            print("\n" + "=" * 60)
            print(f"Test Case: {test_case.name}")
            print(f"Prompt: {test_case.prompt}")
            print(f"\nExpected: {test_case.expected_output or 'Not specified'}")
            print(f"\nActual Output:\n{actual_output[:500]}...")
            print("=" * 60)

            passed_input = input("\nDid the agent pass? (y/n): ").lower().strip()
            passed = passed_input == "y"

            score_input = input("Score (0.0-1.0): ").strip()
            try:
                score = float(score_input)
            except ValueError:
                score = 1.0 if passed else 0.0

            explanation = input("Explanation (optional): ").strip()

        return TestResult(
            test_case_id=test_case.id,
            passed=passed,
            score=score,
            actual_output=actual_output,
            expected_output=test_case.expected_output,
            execution_time_ms=context.get("execution_time_ms", 0),
            metadata={
                "evaluator": self.name,
                "explanation": explanation if 'explanation' in dir() else "",
                "human_verified": True,
            },
        )


class CompositeEvaluator(Evaluator):
    """
    Combines multiple evaluators with configurable aggregation.
    """

    def __init__(
        self,
        name: str = "composite",
        evaluators: list[Evaluator] | None = None,
        aggregation: str = "average",  # average, minimum, maximum, unanimous
    ):
        super().__init__(name)
        self.evaluators = evaluators or []
        self.aggregation = aggregation

    def add_evaluator(self, evaluator: Evaluator) -> None:
        """Add an evaluator."""
        self.evaluators.append(evaluator)

    async def evaluate(
        self,
        test_case: TestCase,
        actual_output: str,
        context: dict[str, Any] | None = None,
    ) -> TestResult:
        """Evaluate using all evaluators and aggregate."""
        results = []

        for evaluator in self.evaluators:
            result = await evaluator.evaluate(test_case, actual_output, context)
            results.append(result)

        if not results:
            return TestResult(
                test_case_id=test_case.id,
                passed=False,
                score=0.0,
                actual_output=actual_output,
                error="No evaluators configured",
            )

        # Aggregate scores
        scores = [r.score for r in results]
        passed_list = [r.passed for r in results]

        if self.aggregation == "average":
            final_score = sum(scores) / len(scores)
            final_passed = final_score >= 0.5
        elif self.aggregation == "minimum":
            final_score = min(scores)
            final_passed = all(passed_list)
        elif self.aggregation == "maximum":
            final_score = max(scores)
            final_passed = any(passed_list)
        elif self.aggregation == "unanimous":
            final_score = sum(scores) / len(scores) if all(passed_list) else 0.0
            final_passed = all(passed_list)
        else:
            final_score = sum(scores) / len(scores)
            final_passed = final_score >= 0.5

        return TestResult(
            test_case_id=test_case.id,
            passed=final_passed,
            score=final_score,
            actual_output=actual_output,
            expected_output=test_case.expected_output,
            execution_time_ms=context.get("execution_time_ms", 0),
            metadata={
                "evaluator": self.name,
                "aggregation": self.aggregation,
                "component_results": [r.to_dict() for r in results],
            },
        )
