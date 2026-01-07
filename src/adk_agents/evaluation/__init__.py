"""
STAX-like Evaluation Framework for ADK Agents.

A comprehensive evaluation and testing system featuring:
- Benchmark suites and test cases
- Multi-dimensional metrics
- Automated scoring and grading
- Comparative analysis
- Report generation
"""

from adk_agents.evaluation.benchmarks import (
    Benchmark,
    BenchmarkSuite,
    BenchmarkResult,
    TestCase,
)
from adk_agents.evaluation.metrics import (
    Metric,
    MetricResult,
    AccuracyMetric,
    LatencyMetric,
    CostMetric,
    ReasoningQualityMetric,
    ToolEfficiencyMetric,
)
from adk_agents.evaluation.evaluators import (
    Evaluator,
    LLMEvaluator,
    RuleBasedEvaluator,
    HumanEvaluator,
)
from adk_agents.evaluation.suite import (
    EvaluationSuite,
    EvaluationConfig,
    EvaluationResult,
)
from adk_agents.evaluation.reports import (
    ReportGenerator,
    HTMLReportGenerator,
    MarkdownReportGenerator,
)

__all__ = [
    # Benchmarks
    "Benchmark",
    "BenchmarkSuite",
    "BenchmarkResult",
    "TestCase",
    # Metrics
    "Metric",
    "MetricResult",
    "AccuracyMetric",
    "LatencyMetric",
    "CostMetric",
    "ReasoningQualityMetric",
    "ToolEfficiencyMetric",
    # Evaluators
    "Evaluator",
    "LLMEvaluator",
    "RuleBasedEvaluator",
    "HumanEvaluator",
    # Suite
    "EvaluationSuite",
    "EvaluationConfig",
    "EvaluationResult",
    # Reports
    "ReportGenerator",
    "HTMLReportGenerator",
    "MarkdownReportGenerator",
]
