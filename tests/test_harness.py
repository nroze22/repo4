"""Tests for the testing harness."""

import pytest
import asyncio
from datetime import datetime
from uuid import uuid4

from adk_agents.harness.runner import (
    EvaluationRunner,
    RunConfig,
    RunResult,
    RunStatus,
    TestCaseStatus,
    ProgressEvent,
    get_runner,
)
from adk_agents.harness.storage import HarnessStorage, get_storage


class TestRunConfig:
    """Tests for RunConfig."""

    def test_default_values(self):
        """Test RunConfig default values."""
        config = RunConfig()

        assert config.run_id is not None
        assert config.name == "Evaluation Run"
        assert config.benchmarks == []
        assert config.model_id == "mock"
        assert config.max_concurrent == 1
        assert config.timeout_seconds == 60.0

    def test_custom_values(self):
        """Test RunConfig with custom values."""
        config = RunConfig(
            name="Custom Run",
            benchmarks=["gsm8k_style", "coding"],
            model_id="gemini-1.5-pro",
            use_semantic_eval=True,
        )

        assert config.name == "Custom Run"
        assert len(config.benchmarks) == 2
        assert config.use_semantic_eval


class TestEvaluationRunner:
    """Tests for EvaluationRunner."""

    @pytest.fixture
    def runner(self):
        return EvaluationRunner()

    def test_get_available_benchmarks(self, runner):
        """Test getting available benchmarks."""
        benchmarks = runner.get_available_benchmarks()

        assert len(benchmarks) >= 6
        assert all("name" in b for b in benchmarks)
        assert all("num_tests" in b for b in benchmarks)
        assert all("category" in b for b in benchmarks)

    @pytest.mark.asyncio
    async def test_run_evaluation_basic(self, runner):
        """Test basic evaluation run."""
        config = RunConfig(
            name="Test Run",
            benchmarks=["gsm8k_style"],
        )

        events = []

        async def callback(event: ProgressEvent):
            events.append(event)

        result = await runner.run_evaluation(config, progress_callback=callback)

        assert result.run_id == config.run_id
        assert result.status in (RunStatus.COMPLETED, RunStatus.CANCELLED)
        assert result.total_tests > 0
        assert len(events) > 0

    @pytest.mark.asyncio
    async def test_run_evaluation_multiple_benchmarks(self, runner):
        """Test evaluation with multiple benchmarks."""
        config = RunConfig(
            name="Multi-Benchmark Run",
            benchmarks=["gsm8k_style", "logical_reasoning"],
        )

        result = await runner.run_evaluation(config)

        assert len(result.benchmarks_results) == 2
        assert "gsm8k_style" in result.benchmarks_results
        assert "logical_reasoning" in result.benchmarks_results

    @pytest.mark.asyncio
    async def test_run_with_custom_agent(self, runner):
        """Test evaluation with custom agent function."""
        config = RunConfig(
            name="Custom Agent Run",
            benchmarks=["gsm8k_style"],
        )

        async def custom_agent(input: str) -> str:
            # Always return "42" for testing
            return "42"

        result = await runner.run_evaluation(config, agent_fn=custom_agent)

        assert result.status == RunStatus.COMPLETED

    @pytest.mark.asyncio
    async def test_cancel_run(self, runner):
        """Test cancelling a running evaluation."""
        config = RunConfig(
            name="Cancel Test",
            benchmarks=["gsm8k_style", "logical_reasoning", "coding"],
        )

        # Start run in background
        run_task = asyncio.create_task(runner.run_evaluation(config))

        # Wait a bit then cancel
        await asyncio.sleep(0.1)
        runner.cancel_run(config.run_id)

        result = await run_task

        assert result.status == RunStatus.CANCELLED

    def test_get_run(self, runner):
        """Test retrieving a run by ID."""
        # Run doesn't exist yet
        assert runner.get_run("nonexistent") is None

    @pytest.mark.asyncio
    async def test_aggregate_metrics(self, runner):
        """Test aggregate metrics calculation."""
        config = RunConfig(
            name="Metrics Test",
            benchmarks=["gsm8k_style"],
        )

        result = await runner.run_evaluation(config)

        assert "overall_accuracy" in result.aggregate_metrics
        assert "overall_pass_rate" in result.aggregate_metrics
        assert "avg_latency_ms" in result.aggregate_metrics


class TestProgressEvents:
    """Tests for progress events."""

    @pytest.mark.asyncio
    async def test_event_sequence(self):
        """Test that events are emitted in correct sequence."""
        runner = EvaluationRunner()
        config = RunConfig(
            name="Event Sequence Test",
            benchmarks=["gsm8k_style"],
        )

        event_types = []

        async def callback(event: ProgressEvent):
            event_types.append(event.event_type)

        await runner.run_evaluation(config, progress_callback=callback)

        # Should start with 'start' and end with 'complete'
        assert event_types[0] == "start"
        assert event_types[-1] == "complete"

        # Should have benchmark_start events
        assert "benchmark_start" in event_types
        assert "test_start" in event_types
        assert "test_complete" in event_types
        assert "benchmark_complete" in event_types


class TestHarnessStorage:
    """Tests for HarnessStorage."""

    @pytest.fixture
    def storage(self, tmp_path):
        return HarnessStorage(data_dir=tmp_path)

    @pytest.fixture
    def sample_run(self):
        config = RunConfig(
            run_id="test-run-123",
            name="Sample Run",
            benchmarks=["gsm8k_style"],
        )
        return RunResult(
            run_id=config.run_id,
            config=config,
            status=RunStatus.COMPLETED,
            total_tests=10,
            passed_tests=8,
            failed_tests=2,
            aggregate_metrics={"overall_accuracy": 0.8},
            start_time=datetime.now(),
            end_time=datetime.now(),
        )

    def test_save_and_load_run(self, storage, sample_run):
        """Test saving and loading a run."""
        storage.save_run(sample_run)

        loaded = storage.load_run(sample_run.run_id)

        assert loaded is not None
        assert loaded.run_id == sample_run.run_id
        assert loaded.config.name == sample_run.config.name
        assert loaded.status == sample_run.status
        assert loaded.total_tests == sample_run.total_tests

    def test_load_nonexistent_run(self, storage):
        """Test loading a run that doesn't exist."""
        loaded = storage.load_run("nonexistent")
        assert loaded is None

    def test_load_all_runs(self, storage, sample_run):
        """Test loading all runs."""
        # Save multiple runs
        storage.save_run(sample_run)

        config2 = RunConfig(
            run_id="test-run-456",
            name="Sample Run 2",
            benchmarks=["coding"],
        )
        run2 = RunResult(
            run_id=config2.run_id,
            config=config2,
            status=RunStatus.COMPLETED,
        )
        storage.save_run(run2)

        runs = storage.load_all_runs()

        assert len(runs) == 2

    def test_delete_run(self, storage, sample_run):
        """Test deleting a run."""
        storage.save_run(sample_run)

        assert storage.delete_run(sample_run.run_id)
        assert storage.load_run(sample_run.run_id) is None

    def test_delete_nonexistent_run(self, storage):
        """Test deleting a run that doesn't exist."""
        assert not storage.delete_run("nonexistent")

    def test_get_stats(self, storage, sample_run):
        """Test getting aggregate stats."""
        storage.save_run(sample_run)

        stats = storage.get_stats()

        assert stats["total_runs"] == 1
        assert stats["total_tests"] == 10
        assert stats["avg_pass_rate"] == 0.8


class TestRunResult:
    """Tests for RunResult."""

    def test_duration_calculation(self):
        """Test duration calculation."""
        config = RunConfig()
        result = RunResult(
            run_id=config.run_id,
            config=config,
            status=RunStatus.COMPLETED,
        )

        # No times set
        assert result.duration_seconds == 0.0

        # Set times
        result.start_time = datetime(2024, 1, 1, 12, 0, 0)
        result.end_time = datetime(2024, 1, 1, 12, 1, 30)

        assert result.duration_seconds == 90.0

    def test_pass_rate_calculation(self):
        """Test pass rate calculation."""
        config = RunConfig()
        result = RunResult(
            run_id=config.run_id,
            config=config,
            status=RunStatus.COMPLETED,
            total_tests=10,
            passed_tests=7,
            failed_tests=3,
        )

        assert result.pass_rate == 0.7

    def test_pass_rate_zero_tests(self):
        """Test pass rate with zero tests."""
        config = RunConfig()
        result = RunResult(
            run_id=config.run_id,
            config=config,
            status=RunStatus.COMPLETED,
            total_tests=0,
        )

        assert result.pass_rate == 0.0

    def test_to_dict(self):
        """Test serialization to dictionary."""
        config = RunConfig(name="Test")
        result = RunResult(
            run_id=config.run_id,
            config=config,
            status=RunStatus.COMPLETED,
            total_tests=5,
            passed_tests=4,
        )

        data = result.to_dict()

        assert data["run_id"] == config.run_id
        assert data["config"]["name"] == "Test"
        assert data["status"] == "completed"
        assert data["total_tests"] == 5
        assert data["pass_rate"] == 0.8


class TestGetRunner:
    """Tests for singleton runner."""

    def test_get_runner_singleton(self):
        """Test that get_runner returns same instance."""
        runner1 = get_runner()
        runner2 = get_runner()

        assert runner1 is runner2


# Run with: pytest tests/test_harness.py -v
if __name__ == "__main__":
    pytest.main([__file__, "-v"])
