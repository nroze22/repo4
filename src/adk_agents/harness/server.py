"""
FastAPI Server for the Testing Harness.

Provides REST API and WebSocket endpoints for the evaluation UI.
"""

from __future__ import annotations

import asyncio
import json
import os
from datetime import datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

from fastapi import FastAPI, WebSocket, WebSocketDisconnect, HTTPException, Query
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from adk_agents.harness.runner import (
    EvaluationRunner,
    RunConfig,
    RunResult,
    RunStatus,
    ProgressEvent,
    get_runner,
)


# Pydantic models for API
class CreateRunRequest(BaseModel):
    """Request to create a new evaluation run."""
    name: str = "Evaluation Run"
    benchmarks: list[str] = Field(default_factory=list)
    model_id: str = "mock"
    model_config: dict[str, Any] = Field(default_factory=dict)
    use_semantic_eval: bool = False
    tags: list[str] = Field(default_factory=list)


class RunSummary(BaseModel):
    """Summary of a run for listing."""
    run_id: str
    name: str
    status: str
    benchmarks: list[str]
    total_tests: int
    passed_tests: int
    pass_rate: float
    duration_seconds: float
    created_at: str


# WebSocket connection manager
class ConnectionManager:
    """Manages WebSocket connections for streaming updates."""

    def __init__(self):
        self.active_connections: dict[str, list[WebSocket]] = {}

    async def connect(self, websocket: WebSocket, run_id: str):
        await websocket.accept()
        if run_id not in self.active_connections:
            self.active_connections[run_id] = []
        self.active_connections[run_id].append(websocket)

    def disconnect(self, websocket: WebSocket, run_id: str):
        if run_id in self.active_connections:
            if websocket in self.active_connections[run_id]:
                self.active_connections[run_id].remove(websocket)
            if not self.active_connections[run_id]:
                del self.active_connections[run_id]

    async def broadcast(self, run_id: str, message: dict):
        if run_id in self.active_connections:
            dead_connections = []
            for connection in self.active_connections[run_id]:
                try:
                    await connection.send_json(message)
                except Exception:
                    dead_connections.append(connection)
            for conn in dead_connections:
                self.disconnect(conn, run_id)


manager = ConnectionManager()


def create_app() -> FastAPI:
    """Create and configure the FastAPI application."""
    app = FastAPI(
        title="ADK Agents Testing Harness",
        description="STAX-like evaluation and testing UI for AI agents",
        version="1.0.0",
    )

    # CORS middleware
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    runner = get_runner()

    # ============================================
    # API Endpoints
    # ============================================

    @app.get("/api/benchmarks")
    async def list_benchmarks():
        """List all available benchmarks."""
        return runner.get_available_benchmarks()

    @app.get("/api/runs")
    async def list_runs():
        """List all evaluation runs."""
        runs = runner.get_all_runs()
        return [
            RunSummary(
                run_id=r.run_id,
                name=r.config.name,
                status=r.status.value,
                benchmarks=r.config.benchmarks,
                total_tests=r.total_tests,
                passed_tests=r.passed_tests,
                pass_rate=r.pass_rate,
                duration_seconds=r.duration_seconds,
                created_at=r.config.created_at.isoformat(),
            ).model_dump()
            for r in sorted(runs, key=lambda x: x.config.created_at, reverse=True)
        ]

    @app.get("/api/runs/{run_id}")
    async def get_run(run_id: str):
        """Get detailed results for a specific run."""
        run = runner.get_run(run_id)
        if not run:
            raise HTTPException(status_code=404, detail="Run not found")
        return run.to_dict()

    @app.post("/api/runs")
    async def create_run(request: CreateRunRequest):
        """Create and start a new evaluation run."""
        config = RunConfig(
            name=request.name,
            benchmarks=request.benchmarks,
            model_id=request.model_id,
            model_config=request.model_config,
            use_semantic_eval=request.use_semantic_eval,
            tags=request.tags,
        )

        # Start run in background
        async def progress_callback(event: ProgressEvent):
            await manager.broadcast(config.run_id, {
                "event_type": event.event_type,
                "timestamp": event.timestamp,
                "data": event.data,
            })

        asyncio.create_task(
            runner.run_evaluation(config, progress_callback=progress_callback)
        )

        return {"run_id": config.run_id, "status": "started"}

    @app.post("/api/runs/{run_id}/cancel")
    async def cancel_run(run_id: str):
        """Cancel a running evaluation."""
        if runner.cancel_run(run_id):
            return {"status": "cancelled"}
        raise HTTPException(status_code=404, detail="Run not found or not running")

    @app.delete("/api/runs/{run_id}")
    async def delete_run(run_id: str):
        """Delete a run from history."""
        if run_id in runner.runs:
            del runner.runs[run_id]
            return {"status": "deleted"}
        raise HTTPException(status_code=404, detail="Run not found")

    @app.get("/api/runs/{run_id}/export")
    async def export_run(run_id: str, format: str = Query("json")):
        """Export run results in various formats."""
        run = runner.get_run(run_id)
        if not run:
            raise HTTPException(status_code=404, detail="Run not found")

        if format == "json":
            return JSONResponse(
                content=run.to_dict(),
                headers={"Content-Disposition": f"attachment; filename=run_{run_id}.json"}
            )
        elif format == "csv":
            # Generate CSV
            import csv
            import io
            output = io.StringIO()
            writer = csv.writer(output)
            writer.writerow(["Benchmark", "Test ID", "Status", "Score", "Latency (ms)", "Input", "Expected", "Actual"])

            for benchmark, results in run.benchmarks_results.items():
                for r in results:
                    writer.writerow([
                        benchmark,
                        r.test_case_id,
                        r.status.value,
                        r.score,
                        r.latency_ms,
                        r.input[:100],
                        r.expected_output[:100],
                        r.actual_output[:100],
                    ])

            return HTMLResponse(
                content=output.getvalue(),
                media_type="text/csv",
                headers={"Content-Disposition": f"attachment; filename=run_{run_id}.csv"}
            )

        raise HTTPException(status_code=400, detail="Unsupported format")

    @app.get("/api/compare")
    async def compare_runs(run_ids: str = Query(...)):
        """Compare multiple runs."""
        ids = run_ids.split(",")
        results = []

        for run_id in ids:
            run = runner.get_run(run_id.strip())
            if run:
                results.append({
                    "run_id": run.run_id,
                    "name": run.config.name,
                    "status": run.status.value,
                    "benchmarks": run.config.benchmarks,
                    "pass_rate": run.pass_rate,
                    "aggregate_metrics": run.aggregate_metrics,
                    "duration_seconds": run.duration_seconds,
                    "created_at": run.config.created_at.isoformat(),
                })

        return results

    # ============================================
    # WebSocket Endpoint
    # ============================================

    @app.websocket("/ws/{run_id}")
    async def websocket_endpoint(websocket: WebSocket, run_id: str):
        """WebSocket endpoint for streaming run progress."""
        await manager.connect(websocket, run_id)
        try:
            while True:
                # Keep connection alive, wait for client messages
                data = await websocket.receive_text()
                if data == "ping":
                    await websocket.send_json({"type": "pong"})
        except WebSocketDisconnect:
            manager.disconnect(websocket, run_id)

    # ============================================
    # UI Endpoint
    # ============================================

    @app.get("/", response_class=HTMLResponse)
    async def serve_ui():
        """Serve the main UI."""
        return get_ui_html()

    return app


def get_ui_html() -> str:
    """Get the complete UI HTML."""
    return '''<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>ADK Agents Testing Harness</title>
    <script src="https://cdn.tailwindcss.com"></script>
    <script src="https://cdn.jsdelivr.net/npm/chart.js"></script>
    <link rel="stylesheet" href="https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.4.0/css/all.min.css">
    <style>
        @keyframes pulse-slow { 0%, 100% { opacity: 1; } 50% { opacity: 0.7; } }
        .animate-pulse-slow { animation: pulse-slow 2s ease-in-out infinite; }
        .glass { background: rgba(255, 255, 255, 0.1); backdrop-filter: blur(10px); }
        .gradient-bg { background: linear-gradient(135deg, #1a1a2e 0%, #16213e 50%, #0f3460 100%); }
        .card-hover { transition: all 0.3s ease; }
        .card-hover:hover { transform: translateY(-2px); box-shadow: 0 10px 40px rgba(0,0,0,0.3); }
        .status-running { animation: pulse-slow 1.5s ease-in-out infinite; }
        ::-webkit-scrollbar { width: 8px; }
        ::-webkit-scrollbar-track { background: #1a1a2e; }
        ::-webkit-scrollbar-thumb { background: #4a5568; border-radius: 4px; }
        ::-webkit-scrollbar-thumb:hover { background: #718096; }
    </style>
</head>
<body class="gradient-bg min-h-screen text-white">
    <div id="app" class="container mx-auto px-4 py-8">
        <!-- Header -->
        <header class="mb-8">
            <div class="flex items-center justify-between">
                <div class="flex items-center gap-4">
                    <div class="w-12 h-12 rounded-xl bg-gradient-to-br from-blue-500 to-purple-600 flex items-center justify-center">
                        <i class="fas fa-flask text-2xl"></i>
                    </div>
                    <div>
                        <h1 class="text-3xl font-bold bg-gradient-to-r from-blue-400 to-purple-500 bg-clip-text text-transparent">
                            ADK Agents Testing Harness
                        </h1>
                        <p class="text-gray-400">Comprehensive AI Agent Evaluation Platform</p>
                    </div>
                </div>
                <button onclick="showNewRunModal()" class="px-6 py-3 bg-gradient-to-r from-blue-500 to-purple-600 rounded-lg font-semibold hover:opacity-90 transition-opacity flex items-center gap-2">
                    <i class="fas fa-play"></i> New Evaluation
                </button>
            </div>
        </header>

        <!-- Stats Overview -->
        <div id="stats-overview" class="grid grid-cols-1 md:grid-cols-4 gap-4 mb-8">
            <div class="glass rounded-xl p-6 card-hover">
                <div class="flex items-center justify-between">
                    <div>
                        <p class="text-gray-400 text-sm">Total Runs</p>
                        <p id="stat-total-runs" class="text-3xl font-bold">0</p>
                    </div>
                    <div class="w-12 h-12 rounded-lg bg-blue-500/20 flex items-center justify-center">
                        <i class="fas fa-chart-line text-blue-400 text-xl"></i>
                    </div>
                </div>
            </div>
            <div class="glass rounded-xl p-6 card-hover">
                <div class="flex items-center justify-between">
                    <div>
                        <p class="text-gray-400 text-sm">Avg Pass Rate</p>
                        <p id="stat-avg-pass-rate" class="text-3xl font-bold">0%</p>
                    </div>
                    <div class="w-12 h-12 rounded-lg bg-green-500/20 flex items-center justify-center">
                        <i class="fas fa-check-circle text-green-400 text-xl"></i>
                    </div>
                </div>
            </div>
            <div class="glass rounded-xl p-6 card-hover">
                <div class="flex items-center justify-between">
                    <div>
                        <p class="text-gray-400 text-sm">Tests Executed</p>
                        <p id="stat-total-tests" class="text-3xl font-bold">0</p>
                    </div>
                    <div class="w-12 h-12 rounded-lg bg-purple-500/20 flex items-center justify-center">
                        <i class="fas fa-vial text-purple-400 text-xl"></i>
                    </div>
                </div>
            </div>
            <div class="glass rounded-xl p-6 card-hover">
                <div class="flex items-center justify-between">
                    <div>
                        <p class="text-gray-400 text-sm">Active Runs</p>
                        <p id="stat-active-runs" class="text-3xl font-bold">0</p>
                    </div>
                    <div class="w-12 h-12 rounded-lg bg-yellow-500/20 flex items-center justify-center">
                        <i class="fas fa-spinner text-yellow-400 text-xl"></i>
                    </div>
                </div>
            </div>
        </div>

        <!-- Main Content -->
        <div class="grid grid-cols-1 lg:grid-cols-3 gap-8">
            <!-- Runs List -->
            <div class="lg:col-span-2">
                <div class="glass rounded-xl p-6">
                    <div class="flex items-center justify-between mb-6">
                        <h2 class="text-xl font-semibold flex items-center gap-2">
                            <i class="fas fa-history text-blue-400"></i> Evaluation Runs
                        </h2>
                        <button onclick="refreshRuns()" class="px-3 py-1 text-sm bg-white/10 rounded-lg hover:bg-white/20 transition-colors">
                            <i class="fas fa-sync-alt"></i> Refresh
                        </button>
                    </div>
                    <div id="runs-list" class="space-y-4">
                        <p class="text-gray-400 text-center py-8">No evaluation runs yet. Click "New Evaluation" to start.</p>
                    </div>
                </div>
            </div>

            <!-- Benchmarks Panel -->
            <div>
                <div class="glass rounded-xl p-6">
                    <h2 class="text-xl font-semibold mb-6 flex items-center gap-2">
                        <i class="fas fa-tasks text-purple-400"></i> Available Benchmarks
                    </h2>
                    <div id="benchmarks-list" class="space-y-3">
                        <p class="text-gray-400 text-center py-4">Loading benchmarks...</p>
                    </div>
                </div>
            </div>
        </div>

        <!-- Run Details Modal -->
        <div id="run-details-modal" class="fixed inset-0 bg-black/50 backdrop-blur-sm hidden z-50 overflow-y-auto">
            <div class="container mx-auto px-4 py-8">
                <div class="glass rounded-2xl p-8 max-w-6xl mx-auto">
                    <div class="flex items-center justify-between mb-6">
                        <h2 id="modal-run-title" class="text-2xl font-bold">Run Details</h2>
                        <button onclick="closeRunDetails()" class="w-10 h-10 rounded-lg bg-white/10 hover:bg-white/20 flex items-center justify-center">
                            <i class="fas fa-times"></i>
                        </button>
                    </div>
                    <div id="run-details-content">
                        <!-- Content loaded dynamically -->
                    </div>
                </div>
            </div>
        </div>

        <!-- New Run Modal -->
        <div id="new-run-modal" class="fixed inset-0 bg-black/50 backdrop-blur-sm hidden z-50">
            <div class="container mx-auto px-4 py-8">
                <div class="glass rounded-2xl p-8 max-w-2xl mx-auto">
                    <div class="flex items-center justify-between mb-6">
                        <h2 class="text-2xl font-bold">New Evaluation Run</h2>
                        <button onclick="closeNewRunModal()" class="w-10 h-10 rounded-lg bg-white/10 hover:bg-white/20 flex items-center justify-center">
                            <i class="fas fa-times"></i>
                        </button>
                    </div>
                    <form id="new-run-form" onsubmit="startRun(event)">
                        <div class="space-y-6">
                            <div>
                                <label class="block text-sm font-medium mb-2">Run Name</label>
                                <input type="text" id="run-name" value="Evaluation Run"
                                    class="w-full px-4 py-3 bg-white/10 rounded-lg border border-white/20 focus:border-blue-500 focus:outline-none">
                            </div>
                            <div>
                                <label class="block text-sm font-medium mb-2">Select Benchmarks</label>
                                <div id="benchmark-checkboxes" class="grid grid-cols-2 gap-3 max-h-64 overflow-y-auto p-2">
                                    <!-- Dynamically populated -->
                                </div>
                            </div>
                            <div>
                                <label class="block text-sm font-medium mb-2">Model</label>
                                <select id="model-select" class="w-full px-4 py-3 bg-white/10 rounded-lg border border-white/20 focus:border-blue-500 focus:outline-none">
                                    <option value="mock">Mock Agent (Demo)</option>
                                    <option value="gemini-1.5-pro">Gemini 1.5 Pro</option>
                                    <option value="gemini-1.5-flash">Gemini 1.5 Flash</option>
                                    <option value="gpt-4-turbo">GPT-4 Turbo</option>
                                    <option value="claude-3-opus">Claude 3 Opus</option>
                                </select>
                            </div>
                            <div class="flex items-center gap-3">
                                <input type="checkbox" id="use-semantic" class="w-5 h-5 rounded bg-white/10 border-white/20">
                                <label for="use-semantic">Use Semantic Evaluation (embeddings)</label>
                            </div>
                            <button type="submit" class="w-full py-4 bg-gradient-to-r from-blue-500 to-purple-600 rounded-lg font-semibold hover:opacity-90 transition-opacity">
                                <i class="fas fa-play mr-2"></i> Start Evaluation
                            </button>
                        </div>
                    </form>
                </div>
            </div>
        </div>

        <!-- Live Run Modal -->
        <div id="live-run-modal" class="fixed inset-0 bg-black/50 backdrop-blur-sm hidden z-50">
            <div class="container mx-auto px-4 py-8">
                <div class="glass rounded-2xl p-8 max-w-4xl mx-auto">
                    <div class="flex items-center justify-between mb-6">
                        <h2 class="text-2xl font-bold flex items-center gap-3">
                            <span class="w-3 h-3 bg-green-500 rounded-full status-running"></span>
                            <span id="live-run-title">Running Evaluation...</span>
                        </h2>
                        <button onclick="cancelCurrentRun()" class="px-4 py-2 bg-red-500/20 text-red-400 rounded-lg hover:bg-red-500/30 transition-colors">
                            <i class="fas fa-stop mr-2"></i> Cancel
                        </button>
                    </div>
                    <div id="live-run-content">
                        <!-- Progress bar -->
                        <div class="mb-6">
                            <div class="flex justify-between text-sm mb-2">
                                <span id="live-progress-text">Starting...</span>
                                <span id="live-progress-percent">0%</span>
                            </div>
                            <div class="h-3 bg-white/10 rounded-full overflow-hidden">
                                <div id="live-progress-bar" class="h-full bg-gradient-to-r from-blue-500 to-purple-600 transition-all duration-300" style="width: 0%"></div>
                            </div>
                        </div>
                        <!-- Stats -->
                        <div class="grid grid-cols-4 gap-4 mb-6">
                            <div class="bg-white/5 rounded-lg p-4 text-center">
                                <p class="text-2xl font-bold text-green-400" id="live-passed">0</p>
                                <p class="text-xs text-gray-400">Passed</p>
                            </div>
                            <div class="bg-white/5 rounded-lg p-4 text-center">
                                <p class="text-2xl font-bold text-red-400" id="live-failed">0</p>
                                <p class="text-xs text-gray-400">Failed</p>
                            </div>
                            <div class="bg-white/5 rounded-lg p-4 text-center">
                                <p class="text-2xl font-bold text-yellow-400" id="live-remaining">0</p>
                                <p class="text-xs text-gray-400">Remaining</p>
                            </div>
                            <div class="bg-white/5 rounded-lg p-4 text-center">
                                <p class="text-2xl font-bold text-blue-400" id="live-avg-score">0%</p>
                                <p class="text-xs text-gray-400">Avg Score</p>
                            </div>
                        </div>
                        <!-- Log -->
                        <div class="bg-black/30 rounded-lg p-4 h-64 overflow-y-auto font-mono text-sm" id="live-log">
                            <p class="text-gray-400">Waiting for events...</p>
                        </div>
                    </div>
                </div>
            </div>
        </div>
    </div>

    <script>
        // State
        let benchmarks = [];
        let runs = [];
        let currentRunId = null;
        let ws = null;
        let liveStats = { passed: 0, failed: 0, total: 0, scores: [] };

        // Initialize
        document.addEventListener('DOMContentLoaded', () => {
            loadBenchmarks();
            refreshRuns();
            setInterval(refreshRuns, 10000);
        });

        // API calls
        async function loadBenchmarks() {
            try {
                const response = await fetch('/api/benchmarks');
                benchmarks = await response.json();
                renderBenchmarks();
                renderBenchmarkCheckboxes();
            } catch (error) {
                console.error('Failed to load benchmarks:', error);
            }
        }

        async function refreshRuns() {
            try {
                const response = await fetch('/api/runs');
                runs = await response.json();
                renderRuns();
                updateStats();
            } catch (error) {
                console.error('Failed to load runs:', error);
            }
        }

        async function loadRunDetails(runId) {
            try {
                const response = await fetch(`/api/runs/${runId}`);
                const run = await response.json();
                showRunDetails(run);
            } catch (error) {
                console.error('Failed to load run details:', error);
            }
        }

        // Render functions
        function renderBenchmarks() {
            const container = document.getElementById('benchmarks-list');
            if (benchmarks.length === 0) {
                container.innerHTML = '<p class="text-gray-400 text-center py-4">No benchmarks available</p>';
                return;
            }

            container.innerHTML = benchmarks.map(b => `
                <div class="bg-white/5 rounded-lg p-4 card-hover">
                    <div class="flex items-center justify-between mb-2">
                        <span class="font-medium">${b.name}</span>
                        <span class="text-xs px-2 py-1 bg-blue-500/20 text-blue-400 rounded">${b.category}</span>
                    </div>
                    <p class="text-sm text-gray-400 mb-2">${b.description || 'No description'}</p>
                    <div class="flex items-center justify-between text-xs text-gray-500">
                        <span><i class="fas fa-vial mr-1"></i> ${b.num_tests} tests</span>
                        <span>${b.difficulties.join(', ')}</span>
                    </div>
                </div>
            `).join('');
        }

        function renderBenchmarkCheckboxes() {
            const container = document.getElementById('benchmark-checkboxes');
            container.innerHTML = benchmarks.map(b => `
                <label class="flex items-center gap-3 p-3 bg-white/5 rounded-lg cursor-pointer hover:bg-white/10 transition-colors">
                    <input type="checkbox" name="benchmark" value="${b.name}" class="w-5 h-5 rounded bg-white/10 border-white/20">
                    <div>
                        <p class="font-medium">${b.name}</p>
                        <p class="text-xs text-gray-400">${b.num_tests} tests</p>
                    </div>
                </label>
            `).join('');
        }

        function renderRuns() {
            const container = document.getElementById('runs-list');
            if (runs.length === 0) {
                container.innerHTML = '<p class="text-gray-400 text-center py-8">No evaluation runs yet. Click "New Evaluation" to start.</p>';
                return;
            }

            container.innerHTML = runs.map(run => `
                <div class="bg-white/5 rounded-lg p-4 card-hover cursor-pointer" onclick="loadRunDetails('${run.run_id}')">
                    <div class="flex items-center justify-between mb-3">
                        <div class="flex items-center gap-3">
                            ${getStatusIcon(run.status)}
                            <div>
                                <p class="font-medium">${run.name}</p>
                                <p class="text-xs text-gray-400">${formatDate(run.created_at)}</p>
                            </div>
                        </div>
                        <div class="flex items-center gap-2">
                            ${run.status === 'running' ? `
                                <button onclick="event.stopPropagation(); cancelRun('${run.run_id}')" class="px-3 py-1 text-xs bg-red-500/20 text-red-400 rounded hover:bg-red-500/30">
                                    Cancel
                                </button>
                            ` : ''}
                            <span class="text-lg font-bold ${getPassRateColor(run.pass_rate)}">${(run.pass_rate * 100).toFixed(1)}%</span>
                        </div>
                    </div>
                    <div class="flex items-center gap-4 text-sm text-gray-400">
                        <span><i class="fas fa-check-circle text-green-400 mr-1"></i> ${run.passed_tests}/${run.total_tests}</span>
                        <span><i class="fas fa-clock mr-1"></i> ${run.duration_seconds.toFixed(1)}s</span>
                        <span class="flex gap-1">${run.benchmarks.map(b => `<span class="px-2 py-0.5 bg-blue-500/20 text-blue-400 rounded text-xs">${b}</span>`).join('')}</span>
                    </div>
                </div>
            `).join('');
        }

        function updateStats() {
            const totalRuns = runs.length;
            const avgPassRate = runs.length > 0 ? runs.reduce((sum, r) => sum + r.pass_rate, 0) / runs.length : 0;
            const totalTests = runs.reduce((sum, r) => sum + r.total_tests, 0);
            const activeRuns = runs.filter(r => r.status === 'running').length;

            document.getElementById('stat-total-runs').textContent = totalRuns;
            document.getElementById('stat-avg-pass-rate').textContent = (avgPassRate * 100).toFixed(1) + '%';
            document.getElementById('stat-total-tests').textContent = totalTests;
            document.getElementById('stat-active-runs').textContent = activeRuns;
        }

        // Modal functions
        function showNewRunModal() {
            document.getElementById('new-run-modal').classList.remove('hidden');
        }

        function closeNewRunModal() {
            document.getElementById('new-run-modal').classList.add('hidden');
        }

        function showRunDetails(run) {
            document.getElementById('modal-run-title').textContent = run.config.name;
            document.getElementById('run-details-modal').classList.remove('hidden');

            const content = document.getElementById('run-details-content');
            content.innerHTML = `
                <!-- Summary Stats -->
                <div class="grid grid-cols-4 gap-4 mb-6">
                    <div class="bg-white/5 rounded-lg p-4 text-center">
                        <p class="text-3xl font-bold ${getPassRateColor(run.pass_rate)}">${(run.pass_rate * 100).toFixed(1)}%</p>
                        <p class="text-sm text-gray-400">Pass Rate</p>
                    </div>
                    <div class="bg-white/5 rounded-lg p-4 text-center">
                        <p class="text-3xl font-bold text-green-400">${run.passed_tests}</p>
                        <p class="text-sm text-gray-400">Passed</p>
                    </div>
                    <div class="bg-white/5 rounded-lg p-4 text-center">
                        <p class="text-3xl font-bold text-red-400">${run.failed_tests}</p>
                        <p class="text-sm text-gray-400">Failed</p>
                    </div>
                    <div class="bg-white/5 rounded-lg p-4 text-center">
                        <p class="text-3xl font-bold text-blue-400">${run.duration_seconds.toFixed(1)}s</p>
                        <p class="text-sm text-gray-400">Duration</p>
                    </div>
                </div>

                <!-- Metrics Chart -->
                <div class="grid grid-cols-2 gap-6 mb-6">
                    <div class="bg-white/5 rounded-lg p-4">
                        <h3 class="font-medium mb-4">Aggregate Metrics</h3>
                        <canvas id="metrics-chart" height="200"></canvas>
                    </div>
                    <div class="bg-white/5 rounded-lg p-4">
                        <h3 class="font-medium mb-4">Benchmark Breakdown</h3>
                        <canvas id="benchmark-chart" height="200"></canvas>
                    </div>
                </div>

                <!-- Detailed Results -->
                <div class="bg-white/5 rounded-lg p-4">
                    <h3 class="font-medium mb-4">Test Results</h3>
                    <div class="space-y-2 max-h-96 overflow-y-auto">
                        ${Object.entries(run.benchmarks_results).map(([benchmark, results]) => `
                            <div class="mb-4">
                                <h4 class="font-medium text-blue-400 mb-2">${benchmark}</h4>
                                ${results.map(r => `
                                    <div class="bg-black/20 rounded p-3 mb-2 text-sm">
                                        <div class="flex items-center justify-between mb-2">
                                            <span class="flex items-center gap-2">
                                                ${r.status === 'passed' ? '<i class="fas fa-check-circle text-green-400"></i>' : '<i class="fas fa-times-circle text-red-400"></i>'}
                                                <span class="font-mono">${r.test_case_id}</span>
                                            </span>
                                            <span class="text-gray-400">${r.latency_ms.toFixed(0)}ms | Score: ${(r.score * 100).toFixed(0)}%</span>
                                        </div>
                                        <div class="grid grid-cols-2 gap-4 text-xs">
                                            <div>
                                                <p class="text-gray-500">Expected:</p>
                                                <p class="font-mono text-gray-300">${escapeHtml(r.expected_output)}</p>
                                            </div>
                                            <div>
                                                <p class="text-gray-500">Actual:</p>
                                                <p class="font-mono text-gray-300">${escapeHtml(r.actual_output)}</p>
                                            </div>
                                        </div>
                                    </div>
                                `).join('')}
                            </div>
                        `).join('')}
                    </div>
                </div>

                <!-- Export Buttons -->
                <div class="flex gap-4 mt-6">
                    <a href="/api/runs/${run.run_id}/export?format=json" class="px-4 py-2 bg-white/10 rounded-lg hover:bg-white/20 transition-colors">
                        <i class="fas fa-download mr-2"></i> Export JSON
                    </a>
                    <a href="/api/runs/${run.run_id}/export?format=csv" class="px-4 py-2 bg-white/10 rounded-lg hover:bg-white/20 transition-colors">
                        <i class="fas fa-file-csv mr-2"></i> Export CSV
                    </a>
                </div>
            `;

            // Render charts
            setTimeout(() => {
                renderMetricsChart(run);
                renderBenchmarkChart(run);
            }, 100);
        }

        function closeRunDetails() {
            document.getElementById('run-details-modal').classList.add('hidden');
        }

        function showLiveRunModal() {
            document.getElementById('live-run-modal').classList.remove('hidden');
            liveStats = { passed: 0, failed: 0, total: 0, scores: [] };
            document.getElementById('live-log').innerHTML = '<p class="text-gray-400">Connecting...</p>';
        }

        function closeLiveRunModal() {
            document.getElementById('live-run-modal').classList.add('hidden');
            if (ws) {
                ws.close();
                ws = null;
            }
        }

        // Run management
        async function startRun(event) {
            event.preventDefault();

            const name = document.getElementById('run-name').value;
            const selectedBenchmarks = Array.from(document.querySelectorAll('input[name="benchmark"]:checked')).map(cb => cb.value);
            const modelId = document.getElementById('model-select').value;
            const useSemantic = document.getElementById('use-semantic').checked;

            if (selectedBenchmarks.length === 0) {
                alert('Please select at least one benchmark');
                return;
            }

            try {
                const response = await fetch('/api/runs', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({
                        name,
                        benchmarks: selectedBenchmarks,
                        model_id: modelId,
                        use_semantic_eval: useSemantic,
                    }),
                });

                const result = await response.json();
                currentRunId = result.run_id;

                closeNewRunModal();
                showLiveRunModal();
                document.getElementById('live-run-title').textContent = name;

                // Calculate total tests
                liveStats.total = selectedBenchmarks.reduce((sum, bName) => {
                    const b = benchmarks.find(x => x.name === bName);
                    return sum + (b ? b.num_tests : 0);
                }, 0);
                document.getElementById('live-remaining').textContent = liveStats.total;

                // Connect WebSocket
                connectWebSocket(result.run_id);

            } catch (error) {
                console.error('Failed to start run:', error);
                alert('Failed to start evaluation');
            }
        }

        async function cancelRun(runId) {
            try {
                await fetch(`/api/runs/${runId}/cancel`, { method: 'POST' });
                refreshRuns();
            } catch (error) {
                console.error('Failed to cancel run:', error);
            }
        }

        function cancelCurrentRun() {
            if (currentRunId) {
                cancelRun(currentRunId);
                closeLiveRunModal();
            }
        }

        function connectWebSocket(runId) {
            const protocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
            ws = new WebSocket(`${protocol}//${window.location.host}/ws/${runId}`);

            ws.onopen = () => {
                addLog('Connected to evaluation stream', 'info');
            };

            ws.onmessage = (event) => {
                const data = JSON.parse(event.data);
                handleEvent(data);
            };

            ws.onclose = () => {
                addLog('Connection closed', 'info');
            };

            ws.onerror = (error) => {
                addLog('WebSocket error', 'error');
            };
        }

        function handleEvent(event) {
            const type = event.event_type;
            const data = event.data;

            switch (type) {
                case 'start':
                    addLog(`Starting evaluation with ${data.benchmarks.length} benchmarks`, 'info');
                    break;

                case 'benchmark_start':
                    addLog(`Starting benchmark: ${data.benchmark} (${data.num_tests} tests)`, 'info');
                    break;

                case 'test_start':
                    document.getElementById('live-progress-text').textContent = `Running: ${data.benchmark} - ${data.test_id}`;
                    break;

                case 'test_complete':
                    if (data.status === 'passed') {
                        liveStats.passed++;
                        addLog(`✓ ${data.test_id}: PASSED (${(data.score * 100).toFixed(0)}%)`, 'success');
                    } else {
                        liveStats.failed++;
                        addLog(`✗ ${data.test_id}: FAILED (${(data.score * 100).toFixed(0)}%)`, 'error');
                    }
                    liveStats.scores.push(data.score);
                    updateLiveStats();
                    break;

                case 'benchmark_complete':
                    addLog(`Completed: ${data.benchmark} - ${(data.pass_rate * 100).toFixed(1)}% pass rate`, 'info');
                    break;

                case 'complete':
                    addLog(`Evaluation complete! Pass rate: ${(data.pass_rate * 100).toFixed(1)}%`, 'success');
                    document.getElementById('live-progress-bar').style.width = '100%';
                    document.getElementById('live-progress-percent').textContent = '100%';
                    document.getElementById('live-progress-text').textContent = 'Completed!';
                    setTimeout(() => {
                        closeLiveRunModal();
                        refreshRuns();
                    }, 2000);
                    break;

                case 'error':
                    addLog(`Error: ${data.error}`, 'error');
                    break;
            }
        }

        function updateLiveStats() {
            const completed = liveStats.passed + liveStats.failed;
            const remaining = liveStats.total - completed;
            const progress = (completed / liveStats.total) * 100;
            const avgScore = liveStats.scores.length > 0
                ? (liveStats.scores.reduce((a, b) => a + b, 0) / liveStats.scores.length * 100).toFixed(0)
                : 0;

            document.getElementById('live-passed').textContent = liveStats.passed;
            document.getElementById('live-failed').textContent = liveStats.failed;
            document.getElementById('live-remaining').textContent = remaining;
            document.getElementById('live-avg-score').textContent = avgScore + '%';
            document.getElementById('live-progress-bar').style.width = progress + '%';
            document.getElementById('live-progress-percent').textContent = progress.toFixed(0) + '%';
        }

        function addLog(message, type = 'info') {
            const log = document.getElementById('live-log');
            const colors = {
                info: 'text-gray-300',
                success: 'text-green-400',
                error: 'text-red-400',
                warning: 'text-yellow-400',
            };
            const time = new Date().toLocaleTimeString();
            log.innerHTML += `<p class="${colors[type]}">[${time}] ${message}</p>`;
            log.scrollTop = log.scrollHeight;
        }

        // Chart rendering
        function renderMetricsChart(run) {
            const ctx = document.getElementById('metrics-chart');
            if (!ctx) return;

            const metrics = run.aggregate_metrics;
            new Chart(ctx, {
                type: 'radar',
                data: {
                    labels: ['Accuracy', 'Pass Rate', 'Speed', 'Reliability'],
                    datasets: [{
                        label: 'Metrics',
                        data: [
                            (metrics.overall_accuracy || 0) * 100,
                            (metrics.overall_pass_rate || 0) * 100,
                            Math.max(0, 100 - (metrics.avg_latency_ms || 0) / 10),
                            (1 - (metrics.error_rate || 0)) * 100,
                        ],
                        backgroundColor: 'rgba(99, 102, 241, 0.2)',
                        borderColor: 'rgba(99, 102, 241, 1)',
                        borderWidth: 2,
                    }]
                },
                options: {
                    scales: {
                        r: {
                            beginAtZero: true,
                            max: 100,
                            ticks: { color: '#9ca3af' },
                            grid: { color: 'rgba(255,255,255,0.1)' },
                            pointLabels: { color: '#e5e7eb' },
                        }
                    },
                    plugins: { legend: { display: false } }
                }
            });
        }

        function renderBenchmarkChart(run) {
            const ctx = document.getElementById('benchmark-chart');
            if (!ctx) return;

            const labels = Object.keys(run.benchmarks_results);
            const passRates = labels.map(b => {
                const results = run.benchmarks_results[b];
                const passed = results.filter(r => r.status === 'passed').length;
                return (passed / results.length) * 100;
            });

            new Chart(ctx, {
                type: 'bar',
                data: {
                    labels,
                    datasets: [{
                        label: 'Pass Rate %',
                        data: passRates,
                        backgroundColor: passRates.map(p =>
                            p >= 80 ? 'rgba(34, 197, 94, 0.5)' :
                            p >= 50 ? 'rgba(234, 179, 8, 0.5)' :
                            'rgba(239, 68, 68, 0.5)'
                        ),
                        borderColor: passRates.map(p =>
                            p >= 80 ? 'rgba(34, 197, 94, 1)' :
                            p >= 50 ? 'rgba(234, 179, 8, 1)' :
                            'rgba(239, 68, 68, 1)'
                        ),
                        borderWidth: 1,
                    }]
                },
                options: {
                    scales: {
                        y: {
                            beginAtZero: true,
                            max: 100,
                            ticks: { color: '#9ca3af' },
                            grid: { color: 'rgba(255,255,255,0.1)' },
                        },
                        x: {
                            ticks: { color: '#9ca3af' },
                            grid: { display: false },
                        }
                    },
                    plugins: { legend: { display: false } }
                }
            });
        }

        // Utility functions
        function getStatusIcon(status) {
            const icons = {
                pending: '<span class="w-8 h-8 rounded-lg bg-gray-500/20 flex items-center justify-center"><i class="fas fa-clock text-gray-400"></i></span>',
                running: '<span class="w-8 h-8 rounded-lg bg-blue-500/20 flex items-center justify-center status-running"><i class="fas fa-spinner fa-spin text-blue-400"></i></span>',
                completed: '<span class="w-8 h-8 rounded-lg bg-green-500/20 flex items-center justify-center"><i class="fas fa-check text-green-400"></i></span>',
                failed: '<span class="w-8 h-8 rounded-lg bg-red-500/20 flex items-center justify-center"><i class="fas fa-times text-red-400"></i></span>',
                cancelled: '<span class="w-8 h-8 rounded-lg bg-yellow-500/20 flex items-center justify-center"><i class="fas fa-ban text-yellow-400"></i></span>',
            };
            return icons[status] || icons.pending;
        }

        function getPassRateColor(rate) {
            if (rate >= 0.8) return 'text-green-400';
            if (rate >= 0.5) return 'text-yellow-400';
            return 'text-red-400';
        }

        function formatDate(isoString) {
            return new Date(isoString).toLocaleString();
        }

        function escapeHtml(text) {
            if (!text) return '';
            const div = document.createElement('div');
            div.textContent = text;
            return div.innerHTML;
        }
    </script>
</body>
</html>'''


def run_harness(host: str = "0.0.0.0", port: int = 8080):
    """Run the testing harness server."""
    import uvicorn
    app = create_app()
    uvicorn.run(app, host=host, port=port)


if __name__ == "__main__":
    run_harness()
