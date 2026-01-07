"""
Built-in Tools for ADK Agents.

A comprehensive collection of tools including:
- Web search and browsing
- Code execution
- File operations
- Data processing
- API integrations
"""

from adk_agents.tools.web import (
    WebSearchTool,
    WebFetchTool,
    WebScrapeTool,
)
from adk_agents.tools.code import (
    CodeExecutorTool,
    PythonREPLTool,
    ShellTool,
)
from adk_agents.tools.file import (
    ReadFileTool,
    WriteFileTool,
    ListDirectoryTool,
    SearchFilesTool,
)
from adk_agents.tools.data import (
    JSONProcessorTool,
    CSVProcessorTool,
    TextAnalyzerTool,
)
from adk_agents.tools.math import (
    CalculatorTool,
    StatisticsTool,
)
from adk_agents.tools.knowledge import (
    WikipediaTool,
    FactCheckerTool,
)

__all__ = [
    # Web
    "WebSearchTool",
    "WebFetchTool",
    "WebScrapeTool",
    # Code
    "CodeExecutorTool",
    "PythonREPLTool",
    "ShellTool",
    # File
    "ReadFileTool",
    "WriteFileTool",
    "ListDirectoryTool",
    "SearchFilesTool",
    # Data
    "JSONProcessorTool",
    "CSVProcessorTool",
    "TextAnalyzerTool",
    # Math
    "CalculatorTool",
    "StatisticsTool",
    # Knowledge
    "WikipediaTool",
    "FactCheckerTool",
]


def get_default_tools():
    """Get a list of commonly used default tools."""
    return [
        WebSearchTool(),
        WebFetchTool(),
        CodeExecutorTool(),
        PythonREPLTool(),
        ReadFileTool(),
        WriteFileTool(),
        ListDirectoryTool(),
        CalculatorTool(),
        JSONProcessorTool(),
    ]
