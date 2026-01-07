"""
Evaluation Suite for ADK Agents.

Comprehensive evaluation system for running benchmarks
and analyzing agent performance.
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Callable
from uuid import uuid4

from pydantic import BaseModel, Field, ConfigDict

from adk_agents.evaluation.benchmarks import (
    Benchmark,
    BenchmarkResult,
    BenchmarkSuite,
    TestCase,
    TestResult,
)
from adk_agents.evaluation.evaluators import Evaluator, RuleBasedEvaluator
from adk_agents.evaluation.metrics import Metric, MetricResult, create_default_metrics


class EvaluationConfig(BaseModel):
    """Configuration for evaluation runs."""
    model_config = ConfigDict(frozen=True)

    name: str = "evaluation"
    parallel_tests: int = 1
    timeout_seconds: float = 300.0
    retry_failed: bool = False
    max_retries: int = 2
    save_results: bool = True
    results_directory: str = "./evaluation_results"
    verbose: bool = True
    include_metrics: list[str] = Field(default_factory=list)
    exclude_metrics: list[str] = Field(default_factory=list)


@dataclass
class EvaluationResult:
    """Complete result of an evaluation run."""
    id: str = field(default_factory=lambda: str(uuid4()))
    config_name: str = ""
    agent_name: str = ""
    benchmark_results: list[BenchmarkResult] = field(default_factory=list)
    metric_results: list[MetricResult] = field(default_factory=list)
    started_at: datetime = field(default_factory=datetime.now)
    completed_at: datetime | None = None
    total_tests: int = 0
    passed_tests: int = 0
    failed_tests: int = 0
    overall_score: float = 0.0
    overall_pass_rate: float = 0.0
    total_time_ms: float = 0.0
    total_cost_usd: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)

    def compute_statistics(self) -> None:
        """Compute aggregate statistics."""
        self.completed_at = datetime.now()

        self.total_tests = sum(len(br.test_results) for br in self.benchmark_results)
        self.passed_tests = sum(
            sum(1 for tr in br.test_results if tr.passed)
            for br in self.benchmark_results
        )
        self.failed_tests = self.total_tests - self.passed_tests

        if self.total_tests > 0:
            self.overall_pass_rate = self.passed_tests / self.total_tests
            self.overall_score = sum(
                sum(tr.score for tr in br.test_results)
                for br in self.benchmark_results
            ) / self.total_tests

        self.total_time_ms = sum(br.total_time_ms for br in self.benchmark_results)
        self.total_cost_usd = sum(br.total_cost_usd for br in self.benchmark_results)

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary."""
        return {
            "id": self.id,
            "config_name": self.config_name,
            "agent_name": self.agent_name,
            "benchmark_results": [br.to_dict() for br in self.benchmark_results],
            "metric_results": [mr.to_dict() for mr in self.metric_results],
            "started_at": self.started_at.isoformat(),
            "completed_at": self.completed_at.isoformat() if self.completed_at else None,
            "total_tests": self.total_tests,
            "passed_tests": self.passed_tests,
            "failed_tests": self.failed_tests,
            "overall_score": self.overall_score,
            "overall_pass_rate": self.overall_pass_rate,
            "total_time_ms": self.total_time_ms,
            "total_cost_usd": self.total_cost_usd,
            "metadata": self.metadata,
        }


class EvaluationSuite:
    """
    Main evaluation suite for running comprehensive agent evaluations.

    Features:
    - Benchmark execution
    - Metric computation
    - Result aggregation
    - Progress tracking
    - Report generation
    """

    def __init__(
        self,
        config: EvaluationConfig | None = None,
        evaluator: Evaluator | None = None,
        metrics: list[Metric] | None = None,
    ):
        self.config = config or EvaluationConfig()
        self.evaluator = evaluator or RuleBasedEvaluator()
        self.metrics = metrics or create_default_metrics()
        self._progress_callbacks: list[Callable[[str, float], None]] = []
        self._results: list[EvaluationResult] = []

    def on_progress(self, callback: Callable[[str, float], None]) -> None:
        """Register a progress callback."""
        self._progress_callbacks.append(callback)

    def _notify_progress(self, message: str, progress: float) -> None:
        """Notify all progress callbacks."""
        for callback in self._progress_callbacks:
            try:
                callback(message, progress)
            except Exception:
                pass

    async def evaluate_agent(
        self,
        agent: Any,
        benchmarks: list[Benchmark],
        agent_name: str | None = None,
    ) -> EvaluationResult:
        """
        Run comprehensive evaluation of an agent.

        Args:
            agent: The agent to evaluate
            benchmarks: List of benchmarks to run
            agent_name: Optional name for the agent

        Returns:
            EvaluationResult with all test and metric results
        """
        result = EvaluationResult(
            config_name=self.config.name,
            agent_name=agent_name or getattr(agent, "name", "Agent"),
        )

        total_tests = sum(len(b.test_cases) for b in benchmarks)
        completed_tests = 0

        for benchmark in benchmarks:
            self._notify_progress(f"Running benchmark: {benchmark.name}", 0)

            benchmark_result = await self._run_benchmark(agent, benchmark)
            result.benchmark_results.append(benchmark_result)

            completed_tests += len(benchmark_result.test_results)
            progress = completed_tests / total_tests if total_tests > 0 else 1.0
            self._notify_progress(
                f"Completed {benchmark.name}",
                progress,
            )

        # Compute metrics
        self._notify_progress("Computing metrics", 0.9)
        for metric in self.metrics:
            metric_result = self._compute_metric(metric, result)
            result.metric_results.append(metric_result)

        result.compute_statistics()
        self._results.append(result)

        self._notify_progress("Evaluation complete", 1.0)

        # Save results if configured
        if self.config.save_results:
            await self._save_results(result)

        return result

    async def _run_benchmark(
        self,
        agent: Any,
        benchmark: Benchmark,
    ) -> BenchmarkResult:
        """Run a single benchmark."""
        result = BenchmarkResult(
            benchmark_id=benchmark.id,
            benchmark_name=benchmark.name,
            agent_name=getattr(agent, "name", "Agent"),
        )
        result.metadata["test_cases"] = benchmark.test_cases

        if self.config.parallel_tests > 1:
            # Run tests in parallel
            semaphore = asyncio.Semaphore(self.config.parallel_tests)

            async def run_with_semaphore(test_case: TestCase) -> TestResult:
                async with semaphore:
                    return await self._run_test_case(agent, test_case)

            test_results = await asyncio.gather(*[
                run_with_semaphore(tc)
                for tc in benchmark.test_cases
            ])
            for tr in test_results:
                result.add_result(tr)
        else:
            # Run tests sequentially
            for test_case in benchmark.test_cases:
                test_result = await self._run_test_case(agent, test_case)
                result.add_result(test_result)

        result.compute_statistics()
        return result

    async def _run_test_case(
        self,
        agent: Any,
        test_case: TestCase,
    ) -> TestResult:
        """Run a single test case."""
        start_time = time.time()
        retries = 0

        while retries <= self.config.max_retries:
            try:
                # Run agent
                agent_result = await asyncio.wait_for(
                    agent.run(test_case.prompt),
                    timeout=test_case.timeout_seconds,
                )

                execution_time = (time.time() - start_time) * 1000

                # Extract output
                if hasattr(agent_result, "value"):
                    actual_output = str(agent_result.value)
                else:
                    actual_output = str(agent_result)

                # Build context for evaluator
                context = {
                    "execution_time_ms": execution_time,
                    "tool_calls": getattr(agent, "_current_session", None)
                        and getattr(agent._current_session.turns[-1], "tool_calls", [])
                        if hasattr(agent, "_current_session") and agent._current_session and agent._current_session.turns
                        else [],
                    "reasoning_steps": len(agent.reasoning_engine.steps)
                        if hasattr(agent, "reasoning_engine")
                        else 0,
                }

                # Evaluate
                test_result = await self.evaluator.evaluate(
                    test_case,
                    actual_output,
                    context,
                )

                return test_result

            except asyncio.TimeoutError:
                if self.config.retry_failed and retries < self.config.max_retries:
                    retries += 1
                    continue

                return TestResult(
                    test_case_id=test_case.id,
                    passed=False,
                    score=0.0,
                    error=f"Timeout after {test_case.timeout_seconds}s",
                    execution_time_ms=(time.time() - start_time) * 1000,
                )

            except Exception as e:
                if self.config.retry_failed and retries < self.config.max_retries:
                    retries += 1
                    continue

                return TestResult(
                    test_case_id=test_case.id,
                    passed=False,
                    score=0.0,
                    error=str(e),
                    execution_time_ms=(time.time() - start_time) * 1000,
                )

        return TestResult(
            test_case_id=test_case.id,
            passed=False,
            score=0.0,
            error="Max retries exceeded",
        )

    def _compute_metric(
        self,
        metric: Metric,
        result: EvaluationResult,
    ) -> MetricResult:
        """Compute a metric across all results."""
        # Aggregate context from all test results
        all_test_results = []
        for br in result.benchmark_results:
            all_test_results.extend(br.test_results)

        context = {
            "execution_time_ms": sum(tr.execution_time_ms for tr in all_test_results),
            "tokens_used": sum(tr.tokens_used for tr in all_test_results),
            "cost_usd": sum(tr.cost_usd for tr in all_test_results),
            "reasoning_steps": sum(tr.reasoning_steps for tr in all_test_results),
            "tool_calls": [tc for tr in all_test_results for tc in tr.tool_calls_made],
        }

        # Get aggregate actual/expected
        actual = "\n".join(tr.actual_output for tr in all_test_results if tr.actual_output)
        expected = "\n".join(
            tr.expected_output for tr in all_test_results
            if tr.expected_output
        )

        return metric.evaluate(actual, expected, context)

    async def _save_results(self, result: EvaluationResult) -> None:
        """Save evaluation results to disk."""
        import json
        from pathlib import Path

        results_dir = Path(self.config.results_directory)
        results_dir.mkdir(parents=True, exist_ok=True)

        filename = f"{result.agent_name}_{result.id}.json"
        filepath = results_dir / filename

        with open(filepath, "w") as f:
            json.dump(result.to_dict(), f, indent=2)

    async def compare_agents(
        self,
        agents: list[tuple[str, Any]],
        benchmarks: list[Benchmark],
    ) -> dict[str, EvaluationResult]:
        """
        Compare multiple agents on the same benchmarks.

        Args:
            agents: List of (name, agent) tuples
            benchmarks: Benchmarks to run

        Returns:
            Dictionary mapping agent names to results
        """
        results = {}

        for name, agent in agents:
            self._notify_progress(f"Evaluating agent: {name}", 0)
            result = await self.evaluate_agent(agent, benchmarks, name)
            results[name] = result

        return results

    def get_comparison_summary(
        self,
        results: dict[str, EvaluationResult],
    ) -> dict[str, Any]:
        """Generate a comparison summary of multiple agents."""
        summary = {
            "agents": {},
            "rankings": {},
        }

        for name, result in results.items():
            summary["agents"][name] = {
                "overall_score": result.overall_score,
                "pass_rate": result.overall_pass_rate,
                "total_time_ms": result.total_time_ms,
                "total_cost_usd": result.total_cost_usd,
            }

        # Generate rankings
        agents_by_score = sorted(
            results.items(),
            key=lambda x: x[1].overall_score,
            reverse=True,
        )
        summary["rankings"]["by_score"] = [name for name, _ in agents_by_score]

        agents_by_speed = sorted(
            results.items(),
            key=lambda x: x[1].total_time_ms,
        )
        summary["rankings"]["by_speed"] = [name for name, _ in agents_by_speed]

        agents_by_cost = sorted(
            results.items(),
            key=lambda x: x[1].total_cost_usd,
        )
        summary["rankings"]["by_cost"] = [name for name, _ in agents_by_cost]

        return summary
