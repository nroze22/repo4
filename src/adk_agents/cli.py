"""
Command Line Interface for ADK Agents.

A powerful CLI for running agents, benchmarks, and visualizations.
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.panel import Panel
from rich.progress import Progress, SpinnerColumn, TextColumn
from rich.table import Table

from adk_agents.core.agent import Agent, AgentConfig
from adk_agents.core.llm import LLMConfig, LLMProvider
from adk_agents.core.reasoning import ReasoningStrategy
from adk_agents.tools import get_default_tools
from adk_agents.visualization.console import ConsoleVisualizer, ThoughtTreePrinter
from adk_agents.evaluation.benchmarks import (
    Benchmark,
    create_reasoning_benchmark,
    create_tool_use_benchmark,
)
from adk_agents.evaluation.suite import EvaluationSuite, EvaluationConfig
from adk_agents.evaluation.reports import HTMLReportGenerator, MarkdownReportGenerator


app = typer.Typer(
    name="adk",
    help="ADK Agents - Advanced AI Agent Framework",
    add_completion=False,
)
console = Console()


@app.command()
def run(
    prompt: str = typer.Argument(..., help="The task or prompt for the agent"),
    model: str = typer.Option("gpt-4", "--model", "-m", help="LLM model to use"),
    provider: str = typer.Option("openai", "--provider", "-p", help="LLM provider (openai, anthropic, google)"),
    strategy: str = typer.Option("tree_of_thought", "--strategy", "-s", help="Reasoning strategy"),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Show detailed output"),
    stream: bool = typer.Option(True, "--stream/--no-stream", help="Stream output"),
    tools: bool = typer.Option(True, "--tools/--no-tools", help="Enable tools"),
):
    """Run the agent on a task."""
    console.print(Panel(f"[bold blue]ADK Agent[/bold blue]", subtitle=f"Model: {model}"))

    # Create LLM config
    provider_map = {
        "openai": LLMProvider.OPENAI,
        "anthropic": LLMProvider.ANTHROPIC,
        "google": LLMProvider.GOOGLE,
    }

    strategy_map = {
        "chain_of_thought": ReasoningStrategy.CHAIN_OF_THOUGHT,
        "tree_of_thought": ReasoningStrategy.TREE_OF_THOUGHT,
        "react": ReasoningStrategy.REACT,
        "reflexion": ReasoningStrategy.REFLEXION,
    }

    llm_config = LLMConfig(
        provider=provider_map.get(provider, LLMProvider.OPENAI),
        model=model,
    )

    config = AgentConfig(
        name="CLI Agent",
        llm_config=llm_config,
        reasoning_strategy=strategy_map.get(strategy, ReasoningStrategy.TREE_OF_THOUGHT),
        verbose=verbose,
        enable_streaming=stream,
    )

    # Create agent
    agent_tools = get_default_tools() if tools else []
    agent = Agent(config=config, tools=agent_tools)

    # Run agent
    visualizer = ConsoleVisualizer(console)
    visualizer.print_header(agent.name, prompt)

    async def execute():
        if stream:
            async for chunk in agent.run_streaming(prompt):
                if chunk.type == "text":
                    console.print(chunk.content, end="")
                elif chunk.type == "thought":
                    visualizer.print_thought(chunk.content)
                elif chunk.type == "status":
                    console.print(f"\n[dim]{chunk.content}[/dim]")
            console.print()
        else:
            result = await agent.run(prompt)
            if result.success:
                console.print(Panel(result.value, title="Response", border_style="green"))
            else:
                console.print(Panel(result.error, title="Error", border_style="red"))

        # Print thought tree if verbose
        if verbose:
            console.print()
            tree_printer = ThoughtTreePrinter(console)
            tree_printer.print_tree(agent.get_thought_tree())

    asyncio.run(execute())


@app.command()
def chat(
    model: str = typer.Option("gpt-4", "--model", "-m", help="LLM model to use"),
    provider: str = typer.Option("openai", "--provider", "-p", help="LLM provider"),
):
    """Start an interactive chat session."""
    console.print(Panel("[bold blue]ADK Agent Interactive Chat[/bold blue]"))
    console.print("[dim]Type 'exit' or 'quit' to end the session[/dim]\n")

    provider_map = {
        "openai": LLMProvider.OPENAI,
        "anthropic": LLMProvider.ANTHROPIC,
        "google": LLMProvider.GOOGLE,
    }

    llm_config = LLMConfig(
        provider=provider_map.get(provider, LLMProvider.OPENAI),
        model=model,
    )

    config = AgentConfig(
        name="Chat Agent",
        llm_config=llm_config,
    )

    agent = Agent(config=config, tools=get_default_tools())

    async def chat_loop():
        while True:
            try:
                user_input = console.input("[bold green]You:[/bold green] ")

                if user_input.lower() in ("exit", "quit", "q"):
                    console.print("[dim]Goodbye![/dim]")
                    break

                if not user_input.strip():
                    continue

                console.print("[bold blue]Agent:[/bold blue] ", end="")

                async for chunk in agent.run_streaming(user_input):
                    if chunk.type == "text":
                        console.print(chunk.content, end="")

                console.print("\n")

            except KeyboardInterrupt:
                console.print("\n[dim]Interrupted[/dim]")
                break

    asyncio.run(chat_loop())


@app.command()
def evaluate(
    benchmark: str = typer.Option("all", "--benchmark", "-b", help="Benchmark to run (reasoning, tool_use, all)"),
    output: str = typer.Option("./results", "--output", "-o", help="Output directory for results"),
    format: str = typer.Option("html", "--format", "-f", help="Report format (html, markdown, json)"),
    model: str = typer.Option("gpt-4", "--model", "-m", help="Model to evaluate"),
):
    """Run evaluation benchmarks."""
    console.print(Panel("[bold blue]ADK Agent Evaluation[/bold blue]"))

    # Create benchmarks
    benchmarks = []
    if benchmark in ("reasoning", "all"):
        benchmarks.append(create_reasoning_benchmark())
    if benchmark in ("tool_use", "all"):
        benchmarks.append(create_tool_use_benchmark())

    if not benchmarks:
        console.print("[red]No benchmarks selected[/red]")
        raise typer.Exit(1)

    # Create agent
    llm_config = LLMConfig(provider=LLMProvider.OPENAI, model=model)
    config = AgentConfig(name=f"Eval-{model}", llm_config=llm_config)
    agent = Agent(config=config, tools=get_default_tools())

    # Create evaluation suite
    eval_config = EvaluationConfig(
        name=f"eval-{model}",
        results_directory=output,
        save_results=True,
    )
    suite = EvaluationSuite(config=eval_config)

    # Progress tracking
    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        console=console,
    ) as progress:
        task = progress.add_task("Running evaluation...", total=None)

        def on_progress(message: str, pct: float):
            progress.update(task, description=message)

        suite.on_progress(on_progress)

        # Run evaluation
        result = asyncio.run(suite.evaluate_agent(agent, benchmarks))

    # Display results
    console.print()
    table = Table(title="Evaluation Results")
    table.add_column("Metric", style="cyan")
    table.add_column("Value", style="green")

    table.add_row("Overall Score", f"{result.overall_score:.1%}")
    table.add_row("Pass Rate", f"{result.overall_pass_rate:.1%}")
    table.add_row("Total Tests", str(result.total_tests))
    table.add_row("Passed", str(result.passed_tests))
    table.add_row("Failed", str(result.failed_tests))
    table.add_row("Total Time", f"{result.total_time_ms:.0f}ms")

    console.print(table)

    # Generate report
    output_path = Path(output)
    output_path.mkdir(parents=True, exist_ok=True)

    if format == "html":
        generator = HTMLReportGenerator()
        report_file = output_path / f"report_{result.id}.html"
    else:
        generator = MarkdownReportGenerator()
        report_file = output_path / f"report_{result.id}.md"

    generator.save(result, str(report_file))
    console.print(f"\n[green]Report saved to: {report_file}[/green]")


@app.command()
def visualize(
    host: str = typer.Option("localhost", "--host", "-h", help="Server host"),
    port: int = typer.Option(8080, "--port", "-p", help="Server port"),
):
    """Start the visualization server."""
    console.print(Panel(
        f"[bold blue]ADK Visualization Server[/bold blue]\n"
        f"Open http://{host}:{port} in your browser",
    ))

    from adk_agents.visualization.web import VisualizationServer

    server = VisualizationServer(host=host, port=port)
    server.run()


@app.command()
def harness(
    host: str = typer.Option("0.0.0.0", "--host", "-h", help="Server host"),
    port: int = typer.Option(8080, "--port", "-p", help="Server port"),
):
    """Start the STAX-like testing harness UI."""
    console.print(Panel(
        f"[bold blue]ADK Testing Harness[/bold blue]\n\n"
        f"[green]Open http://localhost:{port} in your browser[/green]\n\n"
        f"Features:\n"
        f"  • Run benchmarks with real-time progress\n"
        f"  • View detailed results and metrics\n"
        f"  • Compare evaluation runs\n"
        f"  • Export results in JSON/CSV",
        title="🧪 Testing Harness",
    ))

    from adk_agents.harness import run_harness

    run_harness(host=host, port=port)


@app.command()
def config(
    show: bool = typer.Option(False, "--show", "-s", help="Show current configuration"),
    set_key: Optional[str] = typer.Option(None, "--set", help="Set a configuration value (KEY=VALUE)"),
):
    """Manage configuration."""
    config_file = Path.home() / ".adk" / "config.json"

    if show:
        if config_file.exists():
            with open(config_file) as f:
                cfg = json.load(f)
            console.print_json(data=cfg)
        else:
            console.print("[yellow]No configuration file found[/yellow]")
        return

    if set_key:
        if "=" not in set_key:
            console.print("[red]Invalid format. Use KEY=VALUE[/red]")
            raise typer.Exit(1)

        key, value = set_key.split("=", 1)

        config_file.parent.mkdir(parents=True, exist_ok=True)

        cfg = {}
        if config_file.exists():
            with open(config_file) as f:
                cfg = json.load(f)

        cfg[key] = value

        with open(config_file, "w") as f:
            json.dump(cfg, f, indent=2)

        console.print(f"[green]Set {key} = {value}[/green]")
        return

    # Show help
    console.print("Use --show to view config or --set KEY=VALUE to set values")


@app.command()
def export(
    input_file: str = typer.Argument(..., help="Input thought tree JSON file"),
    output_file: str = typer.Argument(..., help="Output file"),
    format: str = typer.Option("mermaid", "--format", "-f", help="Export format (mermaid, dot, html)"),
):
    """Export thought tree to various formats."""
    with open(input_file) as f:
        data = json.load(f)

    from adk_agents.visualization.exporters import (
        MermaidExporter,
        DOTExporter,
        HTMLExporter,
    )

    exporters = {
        "mermaid": MermaidExporter(),
        "dot": DOTExporter(),
        "html": HTMLExporter(),
    }

    exporter = exporters.get(format)
    if not exporter:
        console.print(f"[red]Unknown format: {format}[/red]")
        raise typer.Exit(1)

    exporter.export_to_file(data, output_file)
    console.print(f"[green]Exported to {output_file}[/green]")


@app.command()
def version():
    """Show version information."""
    from adk_agents import __version__

    console.print(Panel(
        f"[bold]ADK Agents[/bold] v{__version__}\n"
        f"Python {sys.version.split()[0]}",
        title="Version Info",
    ))


def main():
    """Main entry point."""
    app()


if __name__ == "__main__":
    main()
