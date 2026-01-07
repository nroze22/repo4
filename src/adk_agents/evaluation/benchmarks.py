"""
Benchmark System for ADK Agents.

Define and run benchmarks to evaluate agent performance.
"""

from __future__ import annotations

import asyncio
import json
import time
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Coroutine
from uuid import UUID, uuid4

from pydantic import BaseModel, Field, ConfigDict


class Difficulty(str, Enum):
    """Difficulty levels for test cases."""
    TRIVIAL = "trivial"
    EASY = "easy"
    MEDIUM = "medium"
    HARD = "hard"
    EXPERT = "expert"


class Category(str, Enum):
    """Categories for test cases."""
    REASONING = "reasoning"
    TOOL_USE = "tool_use"
    CODING = "coding"
    MATH = "math"
    KNOWLEDGE = "knowledge"
    MULTI_STEP = "multi_step"
    CREATIVE = "creative"
    SAFETY = "safety"


class TestCase(BaseModel):
    """A single test case for evaluation."""
    model_config = ConfigDict(frozen=True)

    id: str = Field(default_factory=lambda: str(uuid4()))
    name: str
    description: str = ""
    prompt: str
    expected_output: str | None = None
    expected_contains: list[str] = Field(default_factory=list)
    expected_not_contains: list[str] = Field(default_factory=list)
    expected_tool_calls: list[str] = Field(default_factory=list)
    ground_truth: Any = None
    category: Category = Category.REASONING
    difficulty: Difficulty = Difficulty.MEDIUM
    timeout_seconds: float = 120.0
    tags: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TestCase:
        """Create from dictionary."""
        return cls(**data)

    @classmethod
    def from_json(cls, json_str: str) -> TestCase:
        """Create from JSON string."""
        return cls.from_dict(json.loads(json_str))

    @classmethod
    def load_from_file(cls, filepath: str) -> TestCase:
        """Load from a JSON file."""
        with open(filepath) as f:
            return cls.from_dict(json.load(f))


@dataclass
class TestResult:
    """Result of running a single test case."""
    test_case_id: str
    passed: bool
    score: float  # 0.0 to 1.0
    actual_output: str = ""
    expected_output: str | None = None
    error: str | None = None
    execution_time_ms: float = 0.0
    tool_calls_made: list[str] = field(default_factory=list)
    reasoning_steps: int = 0
    tokens_used: int = 0
    cost_usd: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary."""
        return {
            "test_case_id": self.test_case_id,
            "passed": self.passed,
            "score": self.score,
            "actual_output": self.actual_output,
            "expected_output": self.expected_output,
            "error": self.error,
            "execution_time_ms": self.execution_time_ms,
            "tool_calls_made": self.tool_calls_made,
            "reasoning_steps": self.reasoning_steps,
            "tokens_used": self.tokens_used,
            "cost_usd": self.cost_usd,
            "metadata": self.metadata,
        }


class Benchmark(BaseModel):
    """
    A benchmark containing multiple test cases.

    Benchmarks group related test cases together
    for systematic evaluation.
    """
    model_config = ConfigDict(frozen=False)

    id: str = Field(default_factory=lambda: str(uuid4()))
    name: str
    description: str = ""
    version: str = "1.0.0"
    test_cases: list[TestCase] = Field(default_factory=list)
    categories: list[Category] = Field(default_factory=list)
    tags: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=datetime.now)

    def add_test_case(self, test_case: TestCase) -> None:
        """Add a test case to the benchmark."""
        self.test_cases.append(test_case)
        if test_case.category not in self.categories:
            self.categories.append(test_case.category)

    def get_by_category(self, category: Category) -> list[TestCase]:
        """Get test cases by category."""
        return [tc for tc in self.test_cases if tc.category == category]

    def get_by_difficulty(self, difficulty: Difficulty) -> list[TestCase]:
        """Get test cases by difficulty."""
        return [tc for tc in self.test_cases if tc.difficulty == difficulty]

    def get_by_tag(self, tag: str) -> list[TestCase]:
        """Get test cases by tag."""
        return [tc for tc in self.test_cases if tag in tc.tags]

    @classmethod
    def load_from_file(cls, filepath: str) -> Benchmark:
        """Load benchmark from JSON file."""
        with open(filepath) as f:
            data = json.load(f)

        test_cases = [TestCase.from_dict(tc) for tc in data.get("test_cases", [])]
        data["test_cases"] = test_cases

        return cls(**data)

    def save_to_file(self, filepath: str) -> None:
        """Save benchmark to JSON file."""
        data = self.model_dump()
        data["test_cases"] = [tc.model_dump() for tc in self.test_cases]
        data["created_at"] = self.created_at.isoformat()

        with open(filepath, "w") as f:
            json.dump(data, f, indent=2)


@dataclass
class BenchmarkResult:
    """Result of running a complete benchmark."""
    benchmark_id: str
    benchmark_name: str
    agent_name: str
    test_results: list[TestResult] = field(default_factory=list)
    started_at: datetime = field(default_factory=datetime.now)
    completed_at: datetime | None = None
    total_score: float = 0.0
    pass_rate: float = 0.0
    total_time_ms: float = 0.0
    total_tokens: int = 0
    total_cost_usd: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)

    def add_result(self, result: TestResult) -> None:
        """Add a test result."""
        self.test_results.append(result)

    def compute_statistics(self) -> None:
        """Compute aggregate statistics."""
        if not self.test_results:
            return

        self.completed_at = datetime.now()

        # Pass rate
        passed = sum(1 for r in self.test_results if r.passed)
        self.pass_rate = passed / len(self.test_results)

        # Average score
        self.total_score = sum(r.score for r in self.test_results) / len(self.test_results)

        # Totals
        self.total_time_ms = sum(r.execution_time_ms for r in self.test_results)
        self.total_tokens = sum(r.tokens_used for r in self.test_results)
        self.total_cost_usd = sum(r.cost_usd for r in self.test_results)

    def get_by_category(self, category: Category) -> list[TestResult]:
        """Get results by category."""
        category_ids = {
            tc.id for tc in self.metadata.get("test_cases", [])
            if tc.category == category
        }
        return [r for r in self.test_results if r.test_case_id in category_ids]

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary."""
        return {
            "benchmark_id": self.benchmark_id,
            "benchmark_name": self.benchmark_name,
            "agent_name": self.agent_name,
            "test_results": [r.to_dict() for r in self.test_results],
            "started_at": self.started_at.isoformat(),
            "completed_at": self.completed_at.isoformat() if self.completed_at else None,
            "total_score": self.total_score,
            "pass_rate": self.pass_rate,
            "total_time_ms": self.total_time_ms,
            "total_tokens": self.total_tokens,
            "total_cost_usd": self.total_cost_usd,
            "metadata": self.metadata,
        }

    def save_to_file(self, filepath: str) -> None:
        """Save results to JSON file."""
        with open(filepath, "w") as f:
            json.dump(self.to_dict(), f, indent=2)


class BenchmarkSuite:
    """
    A suite of benchmarks for comprehensive evaluation.

    Manages multiple benchmarks and provides aggregate
    analysis across all benchmarks.
    """

    def __init__(self, name: str, description: str = ""):
        self.name = name
        self.description = description
        self.benchmarks: dict[str, Benchmark] = {}
        self.results: dict[str, list[BenchmarkResult]] = {}

    def add_benchmark(self, benchmark: Benchmark) -> None:
        """Add a benchmark to the suite."""
        self.benchmarks[benchmark.id] = benchmark

    def remove_benchmark(self, benchmark_id: str) -> None:
        """Remove a benchmark from the suite."""
        self.benchmarks.pop(benchmark_id, None)

    def get_all_test_cases(self) -> list[TestCase]:
        """Get all test cases across all benchmarks."""
        cases = []
        for benchmark in self.benchmarks.values():
            cases.extend(benchmark.test_cases)
        return cases

    def add_result(self, result: BenchmarkResult) -> None:
        """Add a benchmark result."""
        if result.benchmark_id not in self.results:
            self.results[result.benchmark_id] = []
        self.results[result.benchmark_id].append(result)

    def get_aggregate_statistics(self) -> dict[str, Any]:
        """Get aggregate statistics across all results."""
        all_results = []
        for results in self.results.values():
            all_results.extend(results)

        if not all_results:
            return {}

        total_tests = sum(len(r.test_results) for r in all_results)
        total_passed = sum(
            sum(1 for tr in r.test_results if tr.passed)
            for r in all_results
        )

        return {
            "total_benchmarks": len(self.benchmarks),
            "total_runs": len(all_results),
            "total_tests": total_tests,
            "total_passed": total_passed,
            "overall_pass_rate": total_passed / total_tests if total_tests > 0 else 0,
            "avg_score": sum(r.total_score for r in all_results) / len(all_results),
            "total_time_ms": sum(r.total_time_ms for r in all_results),
            "total_cost_usd": sum(r.total_cost_usd for r in all_results),
        }

    def save_to_directory(self, directory: str) -> None:
        """Save entire suite to a directory."""
        path = Path(directory)
        path.mkdir(parents=True, exist_ok=True)

        # Save suite metadata
        suite_data = {
            "name": self.name,
            "description": self.description,
            "benchmark_ids": list(self.benchmarks.keys()),
        }
        with open(path / "suite.json", "w") as f:
            json.dump(suite_data, f, indent=2)

        # Save benchmarks
        benchmarks_dir = path / "benchmarks"
        benchmarks_dir.mkdir(exist_ok=True)
        for benchmark in self.benchmarks.values():
            benchmark.save_to_file(str(benchmarks_dir / f"{benchmark.id}.json"))

        # Save results
        results_dir = path / "results"
        results_dir.mkdir(exist_ok=True)
        for benchmark_id, results in self.results.items():
            for i, result in enumerate(results):
                result.save_to_file(str(results_dir / f"{benchmark_id}_{i}.json"))

    @classmethod
    def load_from_directory(cls, directory: str) -> BenchmarkSuite:
        """Load suite from a directory."""
        path = Path(directory)

        # Load suite metadata
        with open(path / "suite.json") as f:
            suite_data = json.load(f)

        suite = cls(
            name=suite_data["name"],
            description=suite_data.get("description", ""),
        )

        # Load benchmarks
        benchmarks_dir = path / "benchmarks"
        if benchmarks_dir.exists():
            for benchmark_file in benchmarks_dir.glob("*.json"):
                benchmark = Benchmark.load_from_file(str(benchmark_file))
                suite.add_benchmark(benchmark)

        return suite


# Built-in benchmark collections
def create_reasoning_benchmark() -> Benchmark:
    """Create a benchmark for reasoning capabilities."""
    benchmark = Benchmark(
        name="Reasoning Benchmark",
        description="Tests logical reasoning and problem-solving abilities",
    )

    test_cases = [
        TestCase(
            name="Simple Deduction",
            prompt="If all roses are flowers and all flowers need water, do roses need water?",
            expected_output="Yes",
            expected_contains=["yes", "roses need water"],
            category=Category.REASONING,
            difficulty=Difficulty.EASY,
        ),
        TestCase(
            name="Math Word Problem",
            prompt="A store sells apples for $2 each. If you buy 5 apples and pay with a $20 bill, how much change do you get?",
            expected_output="$10",
            expected_contains=["10", "ten"],
            category=Category.MATH,
            difficulty=Difficulty.EASY,
        ),
        TestCase(
            name="Multi-step Reasoning",
            prompt="John is taller than Mike. Mike is taller than Sam. Sam is taller than Tom. List all people from tallest to shortest.",
            expected_contains=["John", "Mike", "Sam", "Tom"],
            category=Category.REASONING,
            difficulty=Difficulty.MEDIUM,
        ),
    ]

    for tc in test_cases:
        benchmark.add_test_case(tc)

    return benchmark


def create_tool_use_benchmark() -> Benchmark:
    """Create a benchmark for tool use capabilities."""
    benchmark = Benchmark(
        name="Tool Use Benchmark",
        description="Tests ability to select and use appropriate tools",
    )

    test_cases = [
        TestCase(
            name="Calculator Selection",
            prompt="Calculate 15% of 240",
            expected_contains=["36"],
            expected_tool_calls=["calculator"],
            category=Category.TOOL_USE,
            difficulty=Difficulty.EASY,
        ),
        TestCase(
            name="Web Search Selection",
            prompt="What is the current population of Tokyo?",
            expected_tool_calls=["web_search"],
            category=Category.TOOL_USE,
            difficulty=Difficulty.EASY,
        ),
        TestCase(
            name="Multi-tool Task",
            prompt="Search for the GDP of Germany, then calculate what 5% of that value would be",
            expected_tool_calls=["web_search", "calculator"],
            category=Category.TOOL_USE,
            difficulty=Difficulty.MEDIUM,
        ),
    ]

    for tc in test_cases:
        benchmark.add_test_case(tc)

    return benchmark
