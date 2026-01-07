"""
Evaluation Runner for the Testing Harness.

Handles running benchmarks, tracking progress, and streaming results.
"""

from __future__ import annotations

import asyncio
import json
import time
import traceback
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, AsyncIterator, Callable, Coroutine
from uuid import UUID, uuid4

from pydantic import BaseModel, Field

from adk_agents.evaluation.benchmarks import Benchmark, TestCase, BenchmarkResult
from adk_agents.evaluation.metrics import (
    Metric,
    MetricResult,
    AccuracyMetric,
    LatencyMetric,
    create_default_metrics,
)
from adk_agents.evaluation.datasets import get_all_benchmarks, get_benchmark_by_name
from adk_agents.evaluation.semantic import MathAnswerEvaluator, CodeEvaluator


class RunStatus(str, Enum):
    """Status of an evaluation run."""
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class TestCaseStatus(str, Enum):
    """Status of a test case execution."""
    PENDING = "pending"
    RUNNING = "running"
    PASSED = "passed"
    FAILED = "failed"
    ERROR = "error"
    SKIPPED = "skipped"


@dataclass
class TestCaseResult:
    """Result of a single test case execution."""
    test_case_id: str
    input: str
    expected_output: str
    actual_output: str
    status: TestCaseStatus
    score: float
    latency_ms: float
    metrics: dict[str, float] = field(default_factory=dict)
    error: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class RunConfig:
    """Configuration for an evaluation run."""
    run_id: str = field(default_factory=lambda: str(uuid4()))
    name: str = "Evaluation Run"
    benchmarks: list[str] = field(default_factory=list)
    model_id: str = "mock"
    model_config: dict[str, Any] = field(default_factory=dict)
    metrics: list[str] = field(default_factory=lambda: ["accuracy", "latency"])
    max_concurrent: int = 1
    timeout_seconds: float = 60.0
    use_semantic_eval: bool = False
    tags: list[str] = field(default_factory=list)
    created_at: datetime = field(default_factory=datetime.now)


@dataclass
class RunResult:
    """Complete result of an evaluation run."""
    run_id: str
    config: RunConfig
    status: RunStatus
    benchmarks_results: dict[str, list[TestCaseResult]] = field(default_factory=dict)
    aggregate_metrics: dict[str, float] = field(default_factory=dict)
    start_time: datetime | None = None
    end_time: datetime | None = None
    total_tests: int = 0
    passed_tests: int = 0
    failed_tests: int = 0
    error_message: str | None = None

    @property
    def duration_seconds(self) -> float:
        if self.start_time and self.end_time:
            return (self.end_time - self.start_time).total_seconds()
        return 0.0

    @property
    def pass_rate(self) -> float:
        if self.total_tests == 0:
            return 0.0
        return self.passed_tests / self.total_tests

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        return {
            "run_id": self.run_id,
            "config": {
                "run_id": self.config.run_id,
                "name": self.config.name,
                "benchmarks": self.config.benchmarks,
                "model_id": self.config.model_id,
                "model_config": self.config.model_config,
                "metrics": self.config.metrics,
                "use_semantic_eval": self.config.use_semantic_eval,
                "tags": self.config.tags,
                "created_at": self.config.created_at.isoformat(),
            },
            "status": self.status.value,
            "benchmarks_results": {
                k: [
                    {
                        "test_case_id": r.test_case_id,
                        "input": r.input[:200],
                        "expected_output": r.expected_output[:100],
                        "actual_output": r.actual_output[:100],
                        "status": r.status.value,
                        "score": r.score,
                        "latency_ms": r.latency_ms,
                        "metrics": r.metrics,
                        "error": r.error,
                    }
                    for r in v
                ]
                for k, v in self.benchmarks_results.items()
            },
            "aggregate_metrics": self.aggregate_metrics,
            "start_time": self.start_time.isoformat() if self.start_time else None,
            "end_time": self.end_time.isoformat() if self.end_time else None,
            "duration_seconds": self.duration_seconds,
            "total_tests": self.total_tests,
            "passed_tests": self.passed_tests,
            "failed_tests": self.failed_tests,
            "pass_rate": self.pass_rate,
            "error_message": self.error_message,
        }


class ProgressEvent(BaseModel):
    """Event for streaming progress updates."""
    event_type: str  # "start", "test_start", "test_complete", "benchmark_complete", "complete", "error"
    run_id: str
    timestamp: str = Field(default_factory=lambda: datetime.now().isoformat())
    data: dict[str, Any] = Field(default_factory=dict)


class EvaluationRunner:
    """
    Runner for executing evaluations with progress streaming.

    Features:
    - Async execution with progress callbacks
    - Support for custom agent functions
    - Real-time metrics calculation
    - Cancellation support
    """

    def __init__(self):
        self.runs: dict[str, RunResult] = {}
        self._cancel_flags: dict[str, bool] = {}
        self._math_evaluator = MathAnswerEvaluator()
        self._code_evaluator = CodeEvaluator()

    def get_available_benchmarks(self) -> list[dict[str, Any]]:
        """Get list of available benchmarks."""
        benchmarks = get_all_benchmarks()
        return [
            {
                "name": b.name,
                "description": b.description,
                "category": b.category,
                "num_tests": len(b.test_cases),
                "difficulties": list(set(
                    tc.metadata.get("difficulty", "medium")
                    for tc in b.test_cases
                )),
            }
            for b in benchmarks
        ]

    def get_run(self, run_id: str) -> RunResult | None:
        """Get a run result by ID."""
        return self.runs.get(run_id)

    def get_all_runs(self) -> list[RunResult]:
        """Get all run results."""
        return list(self.runs.values())

    def cancel_run(self, run_id: str) -> bool:
        """Cancel a running evaluation."""
        if run_id in self._cancel_flags:
            self._cancel_flags[run_id] = True
            return True
        return False

    async def run_evaluation(
        self,
        config: RunConfig,
        agent_fn: Callable[[str], Coroutine[Any, Any, str]] | None = None,
        progress_callback: Callable[[ProgressEvent], Coroutine[Any, Any, None]] | None = None,
    ) -> RunResult:
        """
        Run an evaluation with the given configuration.

        Args:
            config: Run configuration
            agent_fn: Async function that takes input and returns output
            progress_callback: Async callback for progress events
        """
        # Initialize run result
        result = RunResult(
            run_id=config.run_id,
            config=config,
            status=RunStatus.PENDING,
        )
        self.runs[config.run_id] = result
        self._cancel_flags[config.run_id] = False

        async def emit(event_type: str, data: dict[str, Any] = None):
            if progress_callback:
                event = ProgressEvent(
                    event_type=event_type,
                    run_id=config.run_id,
                    data=data or {},
                )
                await progress_callback(event)

        try:
            result.status = RunStatus.RUNNING
            result.start_time = datetime.now()

            await emit("start", {
                "config": config.__dict__,
                "benchmarks": config.benchmarks,
            })

            # Get benchmarks
            benchmarks = []
            for name in config.benchmarks:
                benchmark = get_benchmark_by_name(name)
                if benchmark:
                    benchmarks.append(benchmark)
                    result.total_tests += len(benchmark.test_cases)

            # Run each benchmark
            for benchmark in benchmarks:
                if self._cancel_flags.get(config.run_id):
                    result.status = RunStatus.CANCELLED
                    break

                await emit("benchmark_start", {
                    "benchmark": benchmark.name,
                    "num_tests": len(benchmark.test_cases),
                })

                benchmark_results = []

                for i, test_case in enumerate(benchmark.test_cases):
                    if self._cancel_flags.get(config.run_id):
                        break

                    await emit("test_start", {
                        "benchmark": benchmark.name,
                        "test_index": i,
                        "test_id": test_case.id,
                        "input_preview": test_case.input[:100],
                    })

                    # Execute test case
                    tc_result = await self._execute_test_case(
                        test_case,
                        agent_fn,
                        config,
                    )
                    benchmark_results.append(tc_result)

                    if tc_result.status == TestCaseStatus.PASSED:
                        result.passed_tests += 1
                    else:
                        result.failed_tests += 1

                    await emit("test_complete", {
                        "benchmark": benchmark.name,
                        "test_index": i,
                        "test_id": test_case.id,
                        "status": tc_result.status.value,
                        "score": tc_result.score,
                        "latency_ms": tc_result.latency_ms,
                        "progress": (i + 1) / len(benchmark.test_cases),
                    })

                result.benchmarks_results[benchmark.name] = benchmark_results

                # Calculate benchmark metrics
                avg_score = sum(r.score for r in benchmark_results) / len(benchmark_results) if benchmark_results else 0
                avg_latency = sum(r.latency_ms for r in benchmark_results) / len(benchmark_results) if benchmark_results else 0
                pass_rate = sum(1 for r in benchmark_results if r.status == TestCaseStatus.PASSED) / len(benchmark_results) if benchmark_results else 0

                await emit("benchmark_complete", {
                    "benchmark": benchmark.name,
                    "avg_score": avg_score,
                    "avg_latency_ms": avg_latency,
                    "pass_rate": pass_rate,
                    "passed": sum(1 for r in benchmark_results if r.status == TestCaseStatus.PASSED),
                    "failed": sum(1 for r in benchmark_results if r.status != TestCaseStatus.PASSED),
                })

            # Calculate aggregate metrics
            result.aggregate_metrics = self._calculate_aggregate_metrics(result)
            result.end_time = datetime.now()

            if result.status != RunStatus.CANCELLED:
                result.status = RunStatus.COMPLETED

            await emit("complete", {
                "status": result.status.value,
                "duration_seconds": result.duration_seconds,
                "total_tests": result.total_tests,
                "passed_tests": result.passed_tests,
                "failed_tests": result.failed_tests,
                "pass_rate": result.pass_rate,
                "aggregate_metrics": result.aggregate_metrics,
            })

        except Exception as e:
            result.status = RunStatus.FAILED
            result.error_message = str(e)
            result.end_time = datetime.now()

            await emit("error", {
                "error": str(e),
                "traceback": traceback.format_exc(),
            })

        finally:
            self._cancel_flags.pop(config.run_id, None)

        return result

    async def _execute_test_case(
        self,
        test_case: TestCase,
        agent_fn: Callable[[str], Coroutine[Any, Any, str]] | None,
        config: RunConfig,
    ) -> TestCaseResult:
        """Execute a single test case."""
        start_time = time.time()

        try:
            # Get agent response
            if agent_fn:
                actual_output = await asyncio.wait_for(
                    agent_fn(test_case.input),
                    timeout=config.timeout_seconds,
                )
            else:
                # Mock response for testing
                actual_output = await self._mock_agent(test_case)

            latency_ms = (time.time() - start_time) * 1000

            # Evaluate response
            score, passed = await self._evaluate_response(
                actual_output,
                test_case.expected_output,
                test_case.metadata,
                config.use_semantic_eval,
            )

            return TestCaseResult(
                test_case_id=test_case.id,
                input=test_case.input,
                expected_output=test_case.expected_output,
                actual_output=actual_output,
                status=TestCaseStatus.PASSED if passed else TestCaseStatus.FAILED,
                score=score,
                latency_ms=latency_ms,
                metrics={
                    "accuracy": score,
                    "latency_ms": latency_ms,
                },
                metadata=test_case.metadata,
            )

        except asyncio.TimeoutError:
            return TestCaseResult(
                test_case_id=test_case.id,
                input=test_case.input,
                expected_output=test_case.expected_output,
                actual_output="",
                status=TestCaseStatus.ERROR,
                score=0.0,
                latency_ms=config.timeout_seconds * 1000,
                error="Timeout",
            )
        except Exception as e:
            return TestCaseResult(
                test_case_id=test_case.id,
                input=test_case.input,
                expected_output=test_case.expected_output,
                actual_output="",
                status=TestCaseStatus.ERROR,
                score=0.0,
                latency_ms=(time.time() - start_time) * 1000,
                error=str(e),
            )

    async def _mock_agent(self, test_case: TestCase) -> str:
        """Mock agent for testing - returns expected output with some variation."""
        await asyncio.sleep(0.05)  # Simulate latency

        # Return correct answer 80% of the time for demo
        import random
        if random.random() < 0.8:
            return test_case.expected_output
        else:
            return f"Incorrect: {test_case.expected_output[:20]}..."

    async def _evaluate_response(
        self,
        actual: str,
        expected: str,
        metadata: dict[str, Any],
        use_semantic: bool,
    ) -> tuple[float, bool]:
        """Evaluate response and return (score, passed)."""
        eval_type = metadata.get("evaluation_type", "fuzzy")

        if eval_type == "math":
            result = await self._math_evaluator.evaluate(actual, expected)
            return result["score"], result["passed"]

        elif eval_type == "code":
            test_cases = metadata.get("test_cases", [])
            if test_cases:
                result = await self._code_evaluator.evaluate(actual, test_cases)
                return result["score"], result["passed"]

        # Default: fuzzy match
        actual_lower = actual.lower().strip()
        expected_lower = expected.lower().strip()

        if actual_lower == expected_lower:
            return 1.0, True

        # Check if expected is contained in actual
        if expected_lower in actual_lower:
            return 0.9, True

        # Token overlap
        actual_tokens = set(actual_lower.split())
        expected_tokens = set(expected_lower.split())

        if expected_tokens:
            overlap = len(actual_tokens & expected_tokens) / len(expected_tokens)
            return overlap, overlap >= 0.7

        return 0.0, False

    def _calculate_aggregate_metrics(self, result: RunResult) -> dict[str, float]:
        """Calculate aggregate metrics across all benchmarks."""
        all_results = []
        for results in result.benchmarks_results.values():
            all_results.extend(results)

        if not all_results:
            return {}

        return {
            "overall_accuracy": sum(r.score for r in all_results) / len(all_results),
            "overall_pass_rate": sum(1 for r in all_results if r.status == TestCaseStatus.PASSED) / len(all_results),
            "avg_latency_ms": sum(r.latency_ms for r in all_results) / len(all_results),
            "min_latency_ms": min(r.latency_ms for r in all_results),
            "max_latency_ms": max(r.latency_ms for r in all_results),
            "error_rate": sum(1 for r in all_results if r.status == TestCaseStatus.ERROR) / len(all_results),
        }


# Singleton runner instance
_runner: EvaluationRunner | None = None


def get_runner() -> EvaluationRunner:
    """Get the global evaluation runner instance."""
    global _runner
    if _runner is None:
        _runner = EvaluationRunner()
    return _runner
