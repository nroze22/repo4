"""
STAX-like Evaluation Framework for ADK Agents.

A comprehensive evaluation and testing system featuring:
- Benchmark suites and test cases
- Multi-dimensional metrics with semantic evaluation
- Automated scoring and grading
- Comparative analysis
- Report generation
- Real benchmarks (GSM8K-style, coding, reasoning)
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
    create_default_metrics,
    create_semantic_metrics,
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
from adk_agents.evaluation.semantic import (
    SemanticEvaluator,
    SemanticAccuracyMetric,
    MathAnswerEvaluator,
    CodeEvaluator,
    SimilarityResult,
)
from adk_agents.evaluation.datasets import (
    get_all_benchmarks,
    get_benchmark_by_name,
    create_gsm8k_style_benchmark,
    create_logical_reasoning_benchmark,
    create_coding_benchmark,
    create_multi_step_reasoning_benchmark,
    create_tool_use_benchmark,
    create_safety_benchmark,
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
    "create_default_metrics",
    "create_semantic_metrics",
    # Semantic Evaluation
    "SemanticEvaluator",
    "SemanticAccuracyMetric",
    "MathAnswerEvaluator",
    "CodeEvaluator",
    "SimilarityResult",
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
    # Datasets
    "get_all_benchmarks",
    "get_benchmark_by_name",
    "create_gsm8k_style_benchmark",
    "create_logical_reasoning_benchmark",
    "create_coding_benchmark",
    "create_multi_step_reasoning_benchmark",
    "create_tool_use_benchmark",
    "create_safety_benchmark",
]
