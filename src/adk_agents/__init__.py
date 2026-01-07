"""
ADK Agents - Advanced AI Agent Framework

A powerful, state-of-the-art AI agent implementation featuring:
- Google ADK-style architecture with modular components
- Multi-step and parallel reasoning with branch visualization
- Comprehensive tool ecosystem (web search, code execution, etc.)
- STAX-like evaluation and testing framework
- Real-time thought tree visualization
"""

from adk_agents.core.agent import Agent, AgentConfig
from adk_agents.core.reasoning import (
    ReasoningEngine,
    ThoughtNode,
    ThoughtBranch,
    ParallelExecutor,
)
from adk_agents.core.tools import Tool, ToolRegistry, ToolResult
from adk_agents.core.memory import Memory, MemoryStore
from adk_agents.core.orchestrator import Orchestrator, TaskGraph
from adk_agents.evaluation import EvaluationSuite, Benchmark, Metric

__version__ = "1.0.0"
__all__ = [
    # Core
    "Agent",
    "AgentConfig",
    # Reasoning
    "ReasoningEngine",
    "ThoughtNode",
    "ThoughtBranch",
    "ParallelExecutor",
    # Tools
    "Tool",
    "ToolRegistry",
    "ToolResult",
    # Memory
    "Memory",
    "MemoryStore",
    # Orchestration
    "Orchestrator",
    "TaskGraph",
    # Evaluation
    "EvaluationSuite",
    "Benchmark",
    "Metric",
]
