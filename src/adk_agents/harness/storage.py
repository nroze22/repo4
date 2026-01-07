"""
Persistent Storage for the Testing Harness.

Stores evaluation runs and results for history tracking.
"""

from __future__ import annotations

import json
import os
from datetime import datetime
from pathlib import Path
from typing import Any

from adk_agents.harness.runner import RunResult, RunConfig, TestCaseResult, RunStatus, TestCaseStatus


class HarnessStorage:
    """
    Persistent storage for harness data.

    Stores runs in JSON files for persistence across restarts.
    """

    def __init__(self, data_dir: str | Path | None = None):
        if data_dir is None:
            data_dir = Path.home() / ".adk_harness"
        self.data_dir = Path(data_dir)
        self.runs_dir = self.data_dir / "runs"
        self.runs_dir.mkdir(parents=True, exist_ok=True)

    def save_run(self, run: RunResult) -> None:
        """Save a run result to disk."""
        run_file = self.runs_dir / f"{run.run_id}.json"
        with open(run_file, "w") as f:
            json.dump(run.to_dict(), f, indent=2)

    def load_run(self, run_id: str) -> RunResult | None:
        """Load a run result from disk."""
        run_file = self.runs_dir / f"{run_id}.json"
        if not run_file.exists():
            return None

        with open(run_file) as f:
            data = json.load(f)

        return self._dict_to_run_result(data)

    def load_all_runs(self) -> list[RunResult]:
        """Load all run results from disk."""
        runs = []
        for run_file in self.runs_dir.glob("*.json"):
            try:
                with open(run_file) as f:
                    data = json.load(f)
                runs.append(self._dict_to_run_result(data))
            except Exception:
                continue
        return sorted(runs, key=lambda r: r.config.created_at, reverse=True)

    def delete_run(self, run_id: str) -> bool:
        """Delete a run from disk."""
        run_file = self.runs_dir / f"{run_id}.json"
        if run_file.exists():
            run_file.unlink()
            return True
        return False

    def get_stats(self) -> dict[str, Any]:
        """Get aggregate statistics across all runs."""
        runs = self.load_all_runs()

        if not runs:
            return {
                "total_runs": 0,
                "total_tests": 0,
                "avg_pass_rate": 0,
                "runs_by_status": {},
                "runs_by_date": {},
            }

        total_tests = sum(r.total_tests for r in runs)
        avg_pass_rate = sum(r.pass_rate for r in runs) / len(runs) if runs else 0

        status_counts = {}
        for r in runs:
            status = r.status.value
            status_counts[status] = status_counts.get(status, 0) + 1

        date_counts = {}
        for r in runs:
            date = r.config.created_at.date().isoformat()
            date_counts[date] = date_counts.get(date, 0) + 1

        return {
            "total_runs": len(runs),
            "total_tests": total_tests,
            "avg_pass_rate": avg_pass_rate,
            "runs_by_status": status_counts,
            "runs_by_date": date_counts,
        }

    def _dict_to_run_result(self, data: dict[str, Any]) -> RunResult:
        """Convert dictionary back to RunResult."""
        config_data = data["config"]
        config = RunConfig(
            run_id=config_data["run_id"],
            name=config_data["name"],
            benchmarks=config_data["benchmarks"],
            model_id=config_data["model_id"],
            model_config=config_data.get("model_config", {}),
            use_semantic_eval=config_data.get("use_semantic_eval", False),
            tags=config_data.get("tags", []),
            created_at=datetime.fromisoformat(config_data["created_at"]),
        )

        # Parse benchmark results
        benchmarks_results = {}
        for benchmark, results in data.get("benchmarks_results", {}).items():
            benchmarks_results[benchmark] = [
                TestCaseResult(
                    test_case_id=r["test_case_id"],
                    input=r["input"],
                    expected_output=r["expected_output"],
                    actual_output=r["actual_output"],
                    status=TestCaseStatus(r["status"]),
                    score=r["score"],
                    latency_ms=r["latency_ms"],
                    metrics=r.get("metrics", {}),
                    error=r.get("error"),
                )
                for r in results
            ]

        return RunResult(
            run_id=data["run_id"],
            config=config,
            status=RunStatus(data["status"]),
            benchmarks_results=benchmarks_results,
            aggregate_metrics=data.get("aggregate_metrics", {}),
            start_time=datetime.fromisoformat(data["start_time"]) if data.get("start_time") else None,
            end_time=datetime.fromisoformat(data["end_time"]) if data.get("end_time") else None,
            total_tests=data.get("total_tests", 0),
            passed_tests=data.get("passed_tests", 0),
            failed_tests=data.get("failed_tests", 0),
            error_message=data.get("error_message"),
        )


# Singleton storage instance
_storage: HarnessStorage | None = None


def get_storage() -> HarnessStorage:
    """Get the global storage instance."""
    global _storage
    if _storage is None:
        _storage = HarnessStorage()
    return _storage
