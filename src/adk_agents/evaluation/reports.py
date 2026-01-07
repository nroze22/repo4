"""
Report Generation for ADK Agents Evaluation.

Generate comprehensive evaluation reports in various formats.
"""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from datetime import datetime
from pathlib import Path
from typing import Any

from adk_agents.evaluation.suite import EvaluationResult


class ReportGenerator(ABC):
    """Abstract base class for report generators."""

    @abstractmethod
    def generate(self, result: EvaluationResult) -> str:
        """Generate a report from evaluation results."""
        pass

    def save(self, result: EvaluationResult, filepath: str) -> None:
        """Generate and save report to file."""
        content = self.generate(result)
        with open(filepath, "w") as f:
            f.write(content)


class MarkdownReportGenerator(ReportGenerator):
    """Generate Markdown evaluation reports."""

    def generate(self, result: EvaluationResult) -> str:
        """Generate Markdown report."""
        lines = [
            f"# Evaluation Report: {result.agent_name}",
            "",
            f"**Evaluation ID:** {result.id}",
            f"**Started:** {result.started_at.strftime('%Y-%m-%d %H:%M:%S')}",
            f"**Completed:** {result.completed_at.strftime('%Y-%m-%d %H:%M:%S') if result.completed_at else 'In Progress'}",
            "",
            "## Summary",
            "",
            "| Metric | Value |",
            "|--------|-------|",
            f"| Overall Score | {result.overall_score:.2%} |",
            f"| Pass Rate | {result.overall_pass_rate:.2%} |",
            f"| Total Tests | {result.total_tests} |",
            f"| Passed | {result.passed_tests} |",
            f"| Failed | {result.failed_tests} |",
            f"| Total Time | {result.total_time_ms:.0f}ms |",
            f"| Total Cost | ${result.total_cost_usd:.4f} |",
            "",
        ]

        # Benchmark results
        lines.extend([
            "## Benchmark Results",
            "",
        ])

        for br in result.benchmark_results:
            lines.extend([
                f"### {br.benchmark_name}",
                "",
                f"- **Tests:** {len(br.test_results)}",
                f"- **Pass Rate:** {br.pass_rate:.2%}",
                f"- **Score:** {br.total_score:.2%}",
                f"- **Time:** {br.total_time_ms:.0f}ms",
                "",
                "| Test Case | Status | Score | Time (ms) |",
                "|-----------|--------|-------|-----------|",
            ])

            for tr in br.test_results:
                status = "✅ Pass" if tr.passed else "❌ Fail"
                lines.append(
                    f"| {tr.test_case_id[:20]}... | {status} | {tr.score:.2%} | {tr.execution_time_ms:.0f} |"
                )

            lines.append("")

        # Metric results
        if result.metric_results:
            lines.extend([
                "## Metric Analysis",
                "",
                "| Metric | Score | Details |",
                "|--------|-------|---------|",
            ])

            for mr in result.metric_results:
                details = json.dumps(mr.details)[:50] + "..." if mr.details else "-"
                lines.append(f"| {mr.metric_name} | {mr.score:.2%} | {details} |")

            lines.append("")

        # Failed tests details
        failed_tests = [
            tr for br in result.benchmark_results
            for tr in br.test_results
            if not tr.passed
        ]

        if failed_tests:
            lines.extend([
                "## Failed Tests Details",
                "",
            ])

            for tr in failed_tests[:10]:  # Limit to first 10
                lines.extend([
                    f"### {tr.test_case_id}",
                    "",
                    f"**Error:** {tr.error or 'No error message'}",
                    "",
                    "**Expected:**",
                    f"```",
                    f"{tr.expected_output or 'Not specified'}",
                    f"```",
                    "",
                    "**Actual:**",
                    f"```",
                    f"{tr.actual_output[:500] if tr.actual_output else 'No output'}",
                    f"```",
                    "",
                ])

        # Footer
        lines.extend([
            "---",
            f"*Report generated at {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}*",
        ])

        return "\n".join(lines)


class HTMLReportGenerator(ReportGenerator):
    """Generate HTML evaluation reports."""

    def generate(self, result: EvaluationResult) -> str:
        """Generate HTML report."""
        # Calculate colors based on scores
        score_color = self._get_color(result.overall_score)
        pass_color = self._get_color(result.overall_pass_rate)

        benchmark_rows = ""
        for br in result.benchmark_results:
            br_color = self._get_color(br.pass_rate)
            benchmark_rows += f"""
            <tr>
                <td>{br.benchmark_name}</td>
                <td>{len(br.test_results)}</td>
                <td style="color: {br_color}">{br.pass_rate:.1%}</td>
                <td>{br.total_score:.2%}</td>
                <td>{br.total_time_ms:.0f}ms</td>
            </tr>
            """

        test_rows = ""
        for br in result.benchmark_results:
            for tr in br.test_results:
                status_class = "pass" if tr.passed else "fail"
                status_icon = "✅" if tr.passed else "❌"
                test_rows += f"""
                <tr class="{status_class}">
                    <td>{tr.test_case_id[:30]}...</td>
                    <td>{status_icon}</td>
                    <td>{tr.score:.2%}</td>
                    <td>{tr.execution_time_ms:.0f}ms</td>
                    <td>{tr.error or '-'}</td>
                </tr>
                """

        metric_rows = ""
        for mr in result.metric_results:
            m_color = self._get_color(mr.score)
            metric_rows += f"""
            <tr>
                <td>{mr.metric_name}</td>
                <td style="color: {m_color}">{mr.score:.2%}</td>
                <td>{mr.raw_value}</td>
            </tr>
            """

        return f'''<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Evaluation Report: {result.agent_name}</title>
    <style>
        * {{ margin: 0; padding: 0; box-sizing: border-box; }}
        body {{
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
            background: #f5f5f5;
            color: #333;
            line-height: 1.6;
        }}
        .container {{ max-width: 1200px; margin: 0 auto; padding: 20px; }}
        header {{
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            padding: 40px 20px;
            border-radius: 10px;
            margin-bottom: 30px;
        }}
        header h1 {{ font-size: 2rem; margin-bottom: 10px; }}
        header p {{ opacity: 0.9; }}
        .summary {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
            gap: 20px;
            margin-bottom: 30px;
        }}
        .card {{
            background: white;
            padding: 20px;
            border-radius: 10px;
            box-shadow: 0 2px 10px rgba(0,0,0,0.1);
        }}
        .card h3 {{ color: #666; font-size: 0.9rem; margin-bottom: 10px; }}
        .card .value {{ font-size: 2rem; font-weight: bold; }}
        .section {{ margin-bottom: 30px; }}
        .section h2 {{
            color: #333;
            margin-bottom: 20px;
            padding-bottom: 10px;
            border-bottom: 2px solid #667eea;
        }}
        table {{
            width: 100%;
            border-collapse: collapse;
            background: white;
            border-radius: 10px;
            overflow: hidden;
            box-shadow: 0 2px 10px rgba(0,0,0,0.1);
        }}
        th, td {{
            padding: 12px 15px;
            text-align: left;
            border-bottom: 1px solid #eee;
        }}
        th {{
            background: #667eea;
            color: white;
            font-weight: 600;
        }}
        tr:hover {{ background: #f9f9f9; }}
        tr.pass {{ background: #f0fff0; }}
        tr.fail {{ background: #fff0f0; }}
        .chart {{
            height: 300px;
            background: white;
            border-radius: 10px;
            padding: 20px;
            box-shadow: 0 2px 10px rgba(0,0,0,0.1);
        }}
        footer {{
            text-align: center;
            color: #666;
            padding: 20px;
            margin-top: 30px;
        }}
    </style>
</head>
<body>
    <div class="container">
        <header>
            <h1>🤖 {result.agent_name}</h1>
            <p>Evaluation Report • {result.started_at.strftime('%Y-%m-%d %H:%M')}</p>
        </header>

        <div class="summary">
            <div class="card">
                <h3>Overall Score</h3>
                <div class="value" style="color: {score_color}">{result.overall_score:.1%}</div>
            </div>
            <div class="card">
                <h3>Pass Rate</h3>
                <div class="value" style="color: {pass_color}">{result.overall_pass_rate:.1%}</div>
            </div>
            <div class="card">
                <h3>Tests Run</h3>
                <div class="value">{result.total_tests}</div>
            </div>
            <div class="card">
                <h3>Total Time</h3>
                <div class="value">{result.total_time_ms/1000:.1f}s</div>
            </div>
            <div class="card">
                <h3>Total Cost</h3>
                <div class="value">${result.total_cost_usd:.4f}</div>
            </div>
        </div>

        <div class="section">
            <h2>📊 Benchmark Results</h2>
            <table>
                <thead>
                    <tr>
                        <th>Benchmark</th>
                        <th>Tests</th>
                        <th>Pass Rate</th>
                        <th>Score</th>
                        <th>Time</th>
                    </tr>
                </thead>
                <tbody>
                    {benchmark_rows}
                </tbody>
            </table>
        </div>

        <div class="section">
            <h2>📈 Metrics</h2>
            <table>
                <thead>
                    <tr>
                        <th>Metric</th>
                        <th>Score</th>
                        <th>Raw Value</th>
                    </tr>
                </thead>
                <tbody>
                    {metric_rows}
                </tbody>
            </table>
        </div>

        <div class="section">
            <h2>📋 Test Details</h2>
            <table>
                <thead>
                    <tr>
                        <th>Test Case</th>
                        <th>Status</th>
                        <th>Score</th>
                        <th>Time</th>
                        <th>Error</th>
                    </tr>
                </thead>
                <tbody>
                    {test_rows}
                </tbody>
            </table>
        </div>

        <footer>
            <p>Generated by ADK Agents Evaluation Framework</p>
            <p>{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</p>
        </footer>
    </div>
</body>
</html>'''

    def _get_color(self, score: float) -> str:
        """Get color based on score."""
        if score >= 0.8:
            return "#22c55e"  # Green
        elif score >= 0.6:
            return "#eab308"  # Yellow
        else:
            return "#ef4444"  # Red


class JSONReportGenerator(ReportGenerator):
    """Generate JSON evaluation reports."""

    def __init__(self, pretty: bool = True):
        self.pretty = pretty

    def generate(self, result: EvaluationResult) -> str:
        """Generate JSON report."""
        data = result.to_dict()

        if self.pretty:
            return json.dumps(data, indent=2, default=str)
        return json.dumps(data, default=str)


class ComparisonReportGenerator(ReportGenerator):
    """Generate comparison reports for multiple agents."""

    def __init__(self, results: dict[str, EvaluationResult]):
        self.results = results

    def generate(self, result: EvaluationResult | None = None) -> str:
        """Generate comparison report in Markdown."""
        lines = [
            "# Agent Comparison Report",
            "",
            f"**Generated:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            "",
            "## Overall Comparison",
            "",
            "| Agent | Score | Pass Rate | Time | Cost |",
            "|-------|-------|-----------|------|------|",
        ]

        # Sort by score
        sorted_results = sorted(
            self.results.items(),
            key=lambda x: x[1].overall_score,
            reverse=True,
        )

        for name, res in sorted_results:
            lines.append(
                f"| {name} | {res.overall_score:.1%} | {res.overall_pass_rate:.1%} | "
                f"{res.total_time_ms:.0f}ms | ${res.total_cost_usd:.4f} |"
            )

        lines.extend([
            "",
            "## Rankings",
            "",
            "### By Score",
            "",
        ])

        for i, (name, res) in enumerate(sorted_results, 1):
            medal = "🥇" if i == 1 else "🥈" if i == 2 else "🥉" if i == 3 else f"{i}."
            lines.append(f"{medal} **{name}** - {res.overall_score:.1%}")

        lines.extend([
            "",
            "### By Speed",
            "",
        ])

        speed_sorted = sorted(
            self.results.items(),
            key=lambda x: x[1].total_time_ms,
        )

        for i, (name, res) in enumerate(speed_sorted, 1):
            medal = "🥇" if i == 1 else "🥈" if i == 2 else "🥉" if i == 3 else f"{i}."
            lines.append(f"{medal} **{name}** - {res.total_time_ms:.0f}ms")

        lines.extend([
            "",
            "### By Cost Efficiency",
            "",
        ])

        cost_sorted = sorted(
            self.results.items(),
            key=lambda x: x[1].total_cost_usd,
        )

        for i, (name, res) in enumerate(cost_sorted, 1):
            medal = "🥇" if i == 1 else "🥈" if i == 2 else "🥉" if i == 3 else f"{i}."
            lines.append(f"{medal} **{name}** - ${res.total_cost_usd:.4f}")

        return "\n".join(lines)
