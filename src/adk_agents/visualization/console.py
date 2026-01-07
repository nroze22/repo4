"""
Console Visualization for ADK Agents.

Beautiful terminal-based visualization using Rich library.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Callable
from uuid import UUID

from rich.console import Console, Group
from rich.live import Live
from rich.panel import Panel
from rich.progress import (
    Progress,
    SpinnerColumn,
    TextColumn,
    BarColumn,
    TaskProgressColumn,
    TimeElapsedColumn,
)
from rich.table import Table
from rich.tree import Tree
from rich.text import Text
from rich.style import Style
from rich.layout import Layout
from rich.markdown import Markdown
from rich.syntax import Syntax

from adk_agents.core.types import Status, ThoughtType


# Color schemes for different elements
COLORS = {
    # Thought types
    ThoughtType.OBSERVATION: "cyan",
    ThoughtType.ANALYSIS: "blue",
    ThoughtType.HYPOTHESIS: "magenta",
    ThoughtType.PLAN: "yellow",
    ThoughtType.ACTION: "green",
    ThoughtType.REFLECTION: "bright_blue",
    ThoughtType.CONCLUSION: "bright_green",
    ThoughtType.ERROR: "red",
    ThoughtType.BRANCH_POINT: "bright_magenta",
    # Status
    Status.PENDING: "dim",
    Status.RUNNING: "yellow",
    Status.COMPLETED: "green",
    Status.FAILED: "red",
    Status.CANCELLED: "dim red",
    Status.PAUSED: "yellow",
}

ICONS = {
    # Thought types
    ThoughtType.OBSERVATION: "👁",
    ThoughtType.ANALYSIS: "🔍",
    ThoughtType.HYPOTHESIS: "💡",
    ThoughtType.PLAN: "📋",
    ThoughtType.ACTION: "⚡",
    ThoughtType.REFLECTION: "🪞",
    ThoughtType.CONCLUSION: "✅",
    ThoughtType.ERROR: "❌",
    ThoughtType.BRANCH_POINT: "🔀",
    # Status
    Status.PENDING: "⏳",
    Status.RUNNING: "🔄",
    Status.COMPLETED: "✓",
    Status.FAILED: "✗",
    Status.CANCELLED: "⊘",
    Status.PAUSED: "⏸",
}


class ThoughtTreePrinter:
    """
    Beautiful console printer for thought trees.

    Features:
    - Colored tree visualization
    - Branch indicators
    - Confidence scores
    - Expandable nodes
    """

    def __init__(self, console: Console | None = None):
        self.console = console or Console()

    def print_tree(
        self,
        thought_tree: Any,
        show_confidence: bool = True,
        show_timing: bool = True,
        max_depth: int | None = None,
    ) -> None:
        """Print a thought tree to console."""
        if not thought_tree.nodes:
            self.console.print("[dim]Empty thought tree[/dim]")
            return

        # Find root nodes
        root_nodes = [
            n for n in thought_tree.nodes.values()
            if n.parent_id is None
        ]

        if not root_nodes:
            root_nodes = list(thought_tree.nodes.values())[:1]

        tree = Tree(
            "🧠 [bold]Thought Tree[/bold]",
            guide_style="dim",
        )

        for root in root_nodes:
            self._add_node_to_tree(
                tree,
                root,
                thought_tree,
                show_confidence,
                show_timing,
                max_depth,
                current_depth=0,
            )

        self.console.print(tree)

        # Print summary
        self._print_summary(thought_tree)

    def _add_node_to_tree(
        self,
        parent_tree: Tree,
        node: Any,
        thought_tree: Any,
        show_confidence: bool,
        show_timing: bool,
        max_depth: int | None,
        current_depth: int,
    ) -> None:
        """Recursively add nodes to the tree."""
        if max_depth is not None and current_depth > max_depth:
            return

        # Build node label
        icon = ICONS.get(node.type, "•")
        color = COLORS.get(node.type, "white")
        status_icon = ICONS.get(node.status, "")

        content = node.content[:80] + "..." if len(node.content) > 80 else node.content
        label = f"{icon} [{color}]{content}[/{color}]"

        # Add confidence if requested
        if show_confidence and node.confidence > 0:
            conf_color = "green" if node.confidence > 0.7 else "yellow" if node.confidence > 0.4 else "red"
            label += f" [{conf_color}]({node.confidence:.0%})[/{conf_color}]"

        # Add timing if requested
        if show_timing and node.execution_time_ms > 0:
            label += f" [dim]({node.execution_time_ms:.0f}ms)[/dim]"

        # Add status indicator
        if node.status != Status.COMPLETED:
            label += f" {status_icon}"

        # Add branch indicator
        if node.branch_id:
            branch = thought_tree.branches.get(node.branch_id)
            if branch and not branch.is_primary:
                label += f" [dim italic]({branch.name})[/dim italic]"

        # Create subtree
        subtree = parent_tree.add(label)

        # Add children
        for child_id in node.children_ids:
            child = thought_tree.nodes.get(child_id)
            if child:
                self._add_node_to_tree(
                    subtree,
                    child,
                    thought_tree,
                    show_confidence,
                    show_timing,
                    max_depth,
                    current_depth + 1,
                )

    def _print_summary(self, thought_tree: Any) -> None:
        """Print tree summary statistics."""
        nodes = list(thought_tree.nodes.values())

        if not nodes:
            return

        summary = Table.grid(padding=(0, 2))
        summary.add_column(style="dim")
        summary.add_column()

        summary.add_row("Nodes:", str(len(nodes)))
        summary.add_row("Branches:", str(len(thought_tree.branches)))
        summary.add_row("Max Depth:", str(max(n.depth for n in nodes)))

        if nodes:
            avg_confidence = sum(n.confidence for n in nodes) / len(nodes)
            summary.add_row("Avg Confidence:", f"{avg_confidence:.1%}")

        self.console.print(Panel(summary, title="Summary", border_style="dim"))


class ProgressDisplay:
    """
    Real-time progress display for agent execution.

    Features:
    - Live updating progress bars
    - Task status tracking
    - Time elapsed
    - Streaming output
    """

    def __init__(self, console: Console | None = None):
        self.console = console or Console()
        self._progress: Progress | None = None
        self._live: Live | None = None
        self._task_ids: dict[str, Any] = {}

    def start(self) -> None:
        """Start the progress display."""
        self._progress = Progress(
            SpinnerColumn(),
            TextColumn("[bold blue]{task.description}"),
            BarColumn(),
            TaskProgressColumn(),
            TimeElapsedColumn(),
            console=self.console,
        )
        self._live = Live(self._progress, console=self.console, refresh_per_second=4)
        self._live.start()

    def stop(self) -> None:
        """Stop the progress display."""
        if self._live:
            self._live.stop()
        self._progress = None
        self._live = None
        self._task_ids.clear()

    def add_task(
        self,
        name: str,
        total: int = 100,
        description: str | None = None,
    ) -> str:
        """Add a new task to track."""
        if not self._progress:
            return name

        task_id = self._progress.add_task(
            description or name,
            total=total,
        )
        self._task_ids[name] = task_id
        return name

    def update_task(
        self,
        name: str,
        advance: int = 1,
        description: str | None = None,
        completed: int | None = None,
    ) -> None:
        """Update task progress."""
        if not self._progress or name not in self._task_ids:
            return

        task_id = self._task_ids[name]

        if completed is not None:
            self._progress.update(task_id, completed=completed)
        else:
            self._progress.advance(task_id, advance)

        if description:
            self._progress.update(task_id, description=description)

    def complete_task(self, name: str) -> None:
        """Mark a task as complete."""
        if not self._progress or name not in self._task_ids:
            return

        task_id = self._task_ids[name]
        task = self._progress.tasks[task_id]
        self._progress.update(task_id, completed=task.total)


class ConsoleVisualizer:
    """
    Complete console visualization system for agents.

    Provides real-time visualization of:
    - Agent state and progress
    - Thought tree evolution
    - Tool executions
    - Memory operations
    """

    def __init__(self, console: Console | None = None):
        self.console = console or Console()
        self.tree_printer = ThoughtTreePrinter(self.console)
        self.progress = ProgressDisplay(self.console)
        self._event_log: list[dict[str, Any]] = []

    def print_header(self, agent_name: str, task: str) -> None:
        """Print agent execution header."""
        header = Panel(
            f"[bold]{task}[/bold]",
            title=f"🤖 {agent_name}",
            border_style="blue",
            padding=(1, 2),
        )
        self.console.print(header)
        self.console.print()

    def print_thought(
        self,
        thought: str,
        thought_type: ThoughtType = ThoughtType.ANALYSIS,
        confidence: float | None = None,
    ) -> None:
        """Print a single thought."""
        icon = ICONS.get(thought_type, "•")
        color = COLORS.get(thought_type, "white")

        text = Text()
        text.append(f"{icon} ", style="bold")
        text.append(thought, style=color)

        if confidence is not None:
            conf_color = "green" if confidence > 0.7 else "yellow" if confidence > 0.4 else "red"
            text.append(f" ({confidence:.0%})", style=conf_color)

        self.console.print(text)

    def print_tool_call(
        self,
        tool_name: str,
        arguments: dict[str, Any],
        result: Any | None = None,
        success: bool = True,
        execution_time_ms: float = 0,
    ) -> None:
        """Print a tool call and its result."""
        # Tool call header
        icon = "⚡" if success else "❌"
        color = "green" if success else "red"

        self.console.print(f"\n{icon} [bold {color}]Tool: {tool_name}[/bold {color}]")

        # Arguments
        if arguments:
            args_table = Table(show_header=False, box=None, padding=(0, 1))
            args_table.add_column(style="dim")
            args_table.add_column()

            for key, value in arguments.items():
                value_str = str(value)[:100] + "..." if len(str(value)) > 100 else str(value)
                args_table.add_row(f"  {key}:", value_str)

            self.console.print(args_table)

        # Result
        if result is not None:
            result_str = str(result)
            if len(result_str) > 200:
                result_str = result_str[:200] + "..."

            self.console.print(f"  [dim]Result:[/dim] {result_str}")

        # Timing
        if execution_time_ms > 0:
            self.console.print(f"  [dim]Time: {execution_time_ms:.0f}ms[/dim]")

    def print_branch_point(
        self,
        branches: list[str],
        selected: str | None = None,
    ) -> None:
        """Print a branching decision point."""
        self.console.print("\n🔀 [bold magenta]Branch Point[/bold magenta]")

        for i, branch in enumerate(branches, 1):
            if branch == selected:
                self.console.print(f"  [green]→ {i}. {branch}[/green]")
            else:
                self.console.print(f"  [dim]  {i}. {branch}[/dim]")

    def print_reflection(self, reflection: str) -> None:
        """Print a reflection/self-evaluation."""
        panel = Panel(
            Markdown(reflection),
            title="🪞 Reflection",
            border_style="bright_blue",
        )
        self.console.print(panel)

    def print_conclusion(self, conclusion: str, confidence: float = 1.0) -> None:
        """Print the final conclusion."""
        conf_color = "green" if confidence > 0.7 else "yellow" if confidence > 0.4 else "red"

        panel = Panel(
            conclusion,
            title=f"✅ Conclusion ({confidence:.0%})",
            border_style=conf_color,
        )
        self.console.print(panel)

    def print_error(self, error: str, recoverable: bool = True) -> None:
        """Print an error message."""
        icon = "⚠️" if recoverable else "❌"
        color = "yellow" if recoverable else "red"

        panel = Panel(
            error,
            title=f"{icon} Error",
            border_style=color,
        )
        self.console.print(panel)

    def print_memory_operation(
        self,
        operation: str,
        content: str,
        memory_type: str = "episodic",
    ) -> None:
        """Print a memory operation."""
        icons = {
            "store": "💾",
            "recall": "🔍",
            "forget": "🗑️",
        }
        icon = icons.get(operation, "📝")

        content_preview = content[:100] + "..." if len(content) > 100 else content
        self.console.print(
            f"  {icon} [dim]{operation}[/dim] [{memory_type}] {content_preview}"
        )

    def print_execution_summary(
        self,
        total_time_ms: float,
        iterations: int,
        tool_calls: int,
        thoughts: int,
        success: bool = True,
    ) -> None:
        """Print execution summary."""
        self.console.print()

        summary = Table.grid(padding=(0, 3))
        summary.add_column(style="dim")
        summary.add_column()

        summary.add_row("Total Time:", f"{total_time_ms:.0f}ms")
        summary.add_row("Iterations:", str(iterations))
        summary.add_row("Tool Calls:", str(tool_calls))
        summary.add_row("Thoughts:", str(thoughts))
        summary.add_row(
            "Status:",
            "[green]Success[/green]" if success else "[red]Failed[/red]"
        )

        panel = Panel(
            summary,
            title="📊 Execution Summary",
            border_style="green" if success else "red",
        )
        self.console.print(panel)

    def create_live_layout(self) -> Layout:
        """Create a live layout for real-time updates."""
        layout = Layout()

        layout.split(
            Layout(name="header", size=3),
            Layout(name="body"),
            Layout(name="footer", size=3),
        )

        layout["body"].split_row(
            Layout(name="thoughts", ratio=2),
            Layout(name="sidebar", ratio=1),
        )

        layout["sidebar"].split(
            Layout(name="tools"),
            Layout(name="memory"),
        )

        return layout

    async def run_live(
        self,
        agent: Any,
        task: str,
        update_callback: Callable[[], dict[str, Any]] | None = None,
    ) -> None:
        """Run with live updating display."""
        layout = self.create_live_layout()

        with Live(layout, console=self.console, refresh_per_second=4) as live:
            # Update header
            layout["header"].update(
                Panel(f"[bold]{task}[/bold]", title=f"🤖 {agent.name}")
            )

            # Run agent with periodic updates
            result = await agent.run(task)

            # Final update
            if update_callback:
                data = update_callback()
                self._update_layout(layout, data)

        return result

    def _update_layout(self, layout: Layout, data: dict[str, Any]) -> None:
        """Update layout with new data."""
        # Update thoughts panel
        if "thoughts" in data:
            thoughts_tree = Tree("🧠 Thoughts")
            for thought in data["thoughts"]:
                thoughts_tree.add(thought)
            layout["thoughts"].update(Panel(thoughts_tree))

        # Update tools panel
        if "tools" in data:
            tools_table = Table(show_header=False)
            tools_table.add_column()
            for tool in data["tools"]:
                tools_table.add_row(tool)
            layout["tools"].update(Panel(tools_table, title="🔧 Tools"))

        # Update memory panel
        if "memory" in data:
            memory_text = "\n".join(data["memory"])
            layout["memory"].update(Panel(memory_text, title="💾 Memory"))
