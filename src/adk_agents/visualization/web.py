"""
Web-based Visualization for ADK Agents.

Real-time web interface for monitoring and visualizing agent execution.
"""

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Callable
from uuid import UUID, uuid4

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles


class ConnectionManager:
    """Manage WebSocket connections for real-time updates."""

    def __init__(self):
        self.active_connections: list[WebSocket] = []

    async def connect(self, websocket: WebSocket) -> None:
        """Accept and register a new connection."""
        await websocket.accept()
        self.active_connections.append(websocket)

    def disconnect(self, websocket: WebSocket) -> None:
        """Remove a connection."""
        self.active_connections.remove(websocket)

    async def broadcast(self, message: dict[str, Any]) -> None:
        """Broadcast a message to all connections."""
        for connection in self.active_connections:
            try:
                await connection.send_json(message)
            except Exception:
                pass


class WebVisualizer:
    """
    Web-based visualization interface.

    Provides:
    - Real-time thought tree visualization
    - Interactive graph exploration
    - Live execution monitoring
    - Export capabilities
    """

    def __init__(self, host: str = "localhost", port: int = 8080):
        self.host = host
        self.port = port
        self.app = FastAPI(title="ADK Agents Visualizer")
        self.manager = ConnectionManager()
        self._setup_routes()
        self._state: dict[str, Any] = {}

    def _setup_routes(self) -> None:
        """Set up FastAPI routes."""

        @self.app.get("/", response_class=HTMLResponse)
        async def root():
            return self._get_html_template()

        @self.app.websocket("/ws")
        async def websocket_endpoint(websocket: WebSocket):
            await self.manager.connect(websocket)
            try:
                # Send initial state
                await websocket.send_json({
                    "type": "init",
                    "data": self._state,
                })

                while True:
                    data = await websocket.receive_text()
                    message = json.loads(data)
                    await self._handle_message(websocket, message)

            except WebSocketDisconnect:
                self.manager.disconnect(websocket)

        @self.app.get("/api/state")
        async def get_state():
            return self._state

        @self.app.get("/api/thought-tree")
        async def get_thought_tree():
            return self._state.get("thought_tree", {})

        @self.app.get("/api/task-graph")
        async def get_task_graph():
            return self._state.get("task_graph", {})

    async def _handle_message(
        self,
        websocket: WebSocket,
        message: dict[str, Any],
    ) -> None:
        """Handle incoming WebSocket messages."""
        msg_type = message.get("type")

        if msg_type == "subscribe":
            # Subscribe to specific updates
            pass
        elif msg_type == "command":
            # Handle commands
            pass

    async def update_thought_tree(self, thought_tree_data: dict[str, Any]) -> None:
        """Update and broadcast thought tree state."""
        self._state["thought_tree"] = thought_tree_data
        await self.manager.broadcast({
            "type": "thought_tree_update",
            "data": thought_tree_data,
            "timestamp": datetime.now().isoformat(),
        })

    async def update_task_graph(self, task_graph_data: dict[str, Any]) -> None:
        """Update and broadcast task graph state."""
        self._state["task_graph"] = task_graph_data
        await self.manager.broadcast({
            "type": "task_graph_update",
            "data": task_graph_data,
            "timestamp": datetime.now().isoformat(),
        })

    async def send_event(self, event_type: str, data: dict[str, Any]) -> None:
        """Send a custom event to all clients."""
        await self.manager.broadcast({
            "type": event_type,
            "data": data,
            "timestamp": datetime.now().isoformat(),
        })

    def _get_html_template(self) -> str:
        """Get the main HTML template."""
        return '''<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>ADK Agents Visualizer</title>
    <script src="https://cdn.jsdelivr.net/npm/d3@7"></script>
    <script src="https://cdn.jsdelivr.net/npm/dagre-d3@0.6.4/dist/dagre-d3.min.js"></script>
    <style>
        * { margin: 0; padding: 0; box-sizing: border-box; }
        body {
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
            background: #0f1419;
            color: #e7e9ea;
            min-height: 100vh;
        }
        .container { display: flex; height: 100vh; }
        .sidebar {
            width: 300px;
            background: #16202a;
            border-right: 1px solid #2f3336;
            padding: 20px;
            overflow-y: auto;
        }
        .main {
            flex: 1;
            display: flex;
            flex-direction: column;
        }
        .header {
            padding: 20px;
            background: #16202a;
            border-bottom: 1px solid #2f3336;
        }
        .header h1 { font-size: 1.5rem; color: #1d9bf0; }
        .graph-container {
            flex: 1;
            overflow: hidden;
            position: relative;
        }
        #graph { width: 100%; height: 100%; }
        .node rect {
            stroke: #2f3336;
            stroke-width: 2px;
        }
        .node.observation rect { fill: #0891b2; }
        .node.analysis rect { fill: #3b82f6; }
        .node.hypothesis rect { fill: #a855f7; }
        .node.plan rect { fill: #eab308; }
        .node.action rect { fill: #22c55e; }
        .node.reflection rect { fill: #6366f1; }
        .node.conclusion rect { fill: #10b981; }
        .node.error rect { fill: #ef4444; }
        .node text { fill: #fff; font-size: 12px; }
        .edgePath path {
            stroke: #4b5563;
            stroke-width: 2px;
            fill: none;
        }
        .edgePath marker { fill: #4b5563; }
        .stats { margin-top: 20px; }
        .stat-item {
            display: flex;
            justify-content: space-between;
            padding: 10px 0;
            border-bottom: 1px solid #2f3336;
        }
        .stat-label { color: #71767b; }
        .stat-value { font-weight: bold; }
        .events {
            margin-top: 20px;
            max-height: 300px;
            overflow-y: auto;
        }
        .event {
            padding: 10px;
            margin-bottom: 5px;
            background: #1e2a36;
            border-radius: 5px;
            font-size: 0.85rem;
        }
        .event-time { color: #71767b; font-size: 0.75rem; }
        .controls {
            padding: 10px 20px;
            background: #16202a;
            border-top: 1px solid #2f3336;
            display: flex;
            gap: 10px;
        }
        button {
            background: #1d9bf0;
            color: white;
            border: none;
            padding: 8px 16px;
            border-radius: 5px;
            cursor: pointer;
        }
        button:hover { background: #1a8cd8; }
        .status {
            display: flex;
            align-items: center;
            gap: 8px;
        }
        .status-dot {
            width: 8px;
            height: 8px;
            border-radius: 50%;
            background: #22c55e;
        }
        .status-dot.disconnected { background: #ef4444; }
    </style>
</head>
<body>
    <div class="container">
        <aside class="sidebar">
            <div class="status">
                <span class="status-dot" id="status-dot"></span>
                <span id="status-text">Connecting...</span>
            </div>

            <div class="stats">
                <h3>Statistics</h3>
                <div class="stat-item">
                    <span class="stat-label">Nodes</span>
                    <span class="stat-value" id="stat-nodes">0</span>
                </div>
                <div class="stat-item">
                    <span class="stat-label">Branches</span>
                    <span class="stat-value" id="stat-branches">0</span>
                </div>
                <div class="stat-item">
                    <span class="stat-label">Max Depth</span>
                    <span class="stat-value" id="stat-depth">0</span>
                </div>
                <div class="stat-item">
                    <span class="stat-label">Avg Confidence</span>
                    <span class="stat-value" id="stat-confidence">-</span>
                </div>
            </div>

            <div class="events">
                <h3>Events</h3>
                <div id="event-list"></div>
            </div>
        </aside>

        <main class="main">
            <header class="header">
                <h1>🧠 ADK Agents Thought Tree Visualizer</h1>
            </header>

            <div class="graph-container">
                <svg id="graph"></svg>
            </div>

            <div class="controls">
                <button onclick="resetZoom()">Reset View</button>
                <button onclick="exportGraph()">Export</button>
                <button onclick="toggleAutoLayout()">Auto Layout</button>
            </div>
        </main>
    </div>

    <script>
        let ws;
        let graphData = { nodes: [], edges: [] };
        let svg, inner, g, render, zoom;
        let autoLayout = true;

        function connect() {
            ws = new WebSocket(`ws://${window.location.host}/ws`);

            ws.onopen = () => {
                document.getElementById('status-dot').classList.remove('disconnected');
                document.getElementById('status-text').textContent = 'Connected';
            };

            ws.onclose = () => {
                document.getElementById('status-dot').classList.add('disconnected');
                document.getElementById('status-text').textContent = 'Disconnected';
                setTimeout(connect, 3000);
            };

            ws.onmessage = (event) => {
                const message = JSON.parse(event.data);
                handleMessage(message);
            };
        }

        function handleMessage(message) {
            addEvent(message.type, message.timestamp);

            switch (message.type) {
                case 'init':
                case 'thought_tree_update':
                    if (message.data.thought_tree) {
                        updateGraph(message.data.thought_tree);
                    } else if (message.data.nodes) {
                        updateGraph(message.data);
                    }
                    break;
            }
        }

        function updateGraph(data) {
            graphData = data;
            updateStats(data);
            renderGraph();
        }

        function updateStats(data) {
            document.getElementById('stat-nodes').textContent = data.nodes?.length || 0;
            document.getElementById('stat-branches').textContent = data.branches?.length || 0;

            const nodes = data.nodes || [];
            if (nodes.length > 0) {
                const maxDepth = Math.max(...nodes.map(n => n.depth || 0));
                document.getElementById('stat-depth').textContent = maxDepth;

                const avgConf = nodes.reduce((sum, n) => sum + (n.confidence || 0), 0) / nodes.length;
                document.getElementById('stat-confidence').textContent = (avgConf * 100).toFixed(0) + '%';
            }
        }

        function renderGraph() {
            if (!graphData.nodes || graphData.nodes.length === 0) return;

            g = new dagreD3.graphlib.Graph().setGraph({
                rankdir: 'TB',
                marginx: 20,
                marginy: 20,
                ranksep: 50,
                nodesep: 30,
            });

            graphData.nodes.forEach(node => {
                const label = node.label || node.content?.substring(0, 30) || node.id;
                g.setNode(node.id, {
                    label: label,
                    class: node.type || 'default',
                    rx: 5,
                    ry: 5,
                });
            });

            graphData.edges.forEach(edge => {
                g.setEdge(edge.source, edge.target, {
                    curve: d3.curveBasis,
                });
            });

            inner.call(render, g);

            if (autoLayout) {
                const graphWidth = g.graph().width;
                const graphHeight = g.graph().height;
                const svgWidth = svg.node().getBoundingClientRect().width;
                const svgHeight = svg.node().getBoundingClientRect().height;

                const scale = Math.min(
                    svgWidth / (graphWidth + 100),
                    svgHeight / (graphHeight + 100),
                    1
                );

                const xOffset = (svgWidth - graphWidth * scale) / 2;
                const yOffset = (svgHeight - graphHeight * scale) / 2;

                svg.call(zoom.transform, d3.zoomIdentity
                    .translate(xOffset, yOffset)
                    .scale(scale));
            }
        }

        function addEvent(type, timestamp) {
            const eventList = document.getElementById('event-list');
            const event = document.createElement('div');
            event.className = 'event';
            event.innerHTML = `
                <div>${type}</div>
                <div class="event-time">${new Date(timestamp).toLocaleTimeString()}</div>
            `;
            eventList.insertBefore(event, eventList.firstChild);

            while (eventList.children.length > 50) {
                eventList.removeChild(eventList.lastChild);
            }
        }

        function resetZoom() {
            svg.call(zoom.transform, d3.zoomIdentity);
        }

        function toggleAutoLayout() {
            autoLayout = !autoLayout;
        }

        function exportGraph() {
            const svgData = new XMLSerializer().serializeToString(svg.node());
            const blob = new Blob([svgData], { type: 'image/svg+xml' });
            const url = URL.createObjectURL(blob);
            const a = document.createElement('a');
            a.href = url;
            a.download = 'thought-tree.svg';
            a.click();
        }

        // Initialize
        svg = d3.select('#graph');
        inner = svg.append('g');
        render = new dagreD3.render();

        zoom = d3.zoom().on('zoom', (event) => {
            inner.attr('transform', event.transform);
        });
        svg.call(zoom);

        connect();
    </script>
</body>
</html>'''


class VisualizationServer:
    """
    Standalone visualization server.

    Can be run independently to visualize agent execution
    from multiple sources.
    """

    def __init__(
        self,
        host: str = "localhost",
        port: int = 8080,
    ):
        self.visualizer = WebVisualizer(host, port)
        self._server = None

    async def start(self) -> None:
        """Start the visualization server."""
        import uvicorn

        config = uvicorn.Config(
            self.visualizer.app,
            host=self.visualizer.host,
            port=self.visualizer.port,
            log_level="info",
        )
        self._server = uvicorn.Server(config)
        await self._server.serve()

    async def stop(self) -> None:
        """Stop the visualization server."""
        if self._server:
            self._server.should_exit = True

    def run(self) -> None:
        """Run the server synchronously."""
        import uvicorn

        uvicorn.run(
            self.visualizer.app,
            host=self.visualizer.host,
            port=self.visualizer.port,
        )
