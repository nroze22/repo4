"""
Graph Exporters for ADK Agents.

Export thought trees and task graphs to various formats.
"""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any


class GraphExporter(ABC):
    """Abstract base class for graph exporters."""

    @abstractmethod
    def export(self, graph_data: dict[str, Any]) -> str:
        """Export graph to string representation."""
        pass

    def export_to_file(self, graph_data: dict[str, Any], filepath: str) -> None:
        """Export graph to a file."""
        content = self.export(graph_data)
        with open(filepath, "w") as f:
            f.write(content)


class MermaidExporter(GraphExporter):
    """
    Export graphs to Mermaid diagram format.

    Mermaid is a popular text-based diagramming tool
    that renders in many markdown viewers.
    """

    SHAPE_MAP = {
        "observation": "([{label}])",
        "analysis": "[{label}]",
        "hypothesis": "{{{label}}}",
        "plan": "[/{label}/]",
        "action": ">{label}]",
        "reflection": "({label})",
        "conclusion": "[({label})]",
        "error": "[[{label}]]",
        "default": "[{label}]",
    }

    STYLE_MAP = {
        "observation": "fill:#0891b2,color:#fff",
        "analysis": "fill:#3b82f6,color:#fff",
        "hypothesis": "fill:#a855f7,color:#fff",
        "plan": "fill:#eab308,color:#000",
        "action": "fill:#22c55e,color:#fff",
        "reflection": "fill:#6366f1,color:#fff",
        "conclusion": "fill:#10b981,color:#fff",
        "error": "fill:#ef4444,color:#fff",
    }

    def export(self, graph_data: dict[str, Any]) -> str:
        """Export to Mermaid format."""
        lines = ["graph TD"]

        nodes = graph_data.get("nodes", [])
        edges = graph_data.get("edges", [])

        # Define nodes
        for node in nodes:
            node_id = self._sanitize_id(node.get("id", ""))
            label = self._escape_label(node.get("label", node.get("content", "")[:30]))
            node_type = node.get("type", "default")
            shape = self.SHAPE_MAP.get(node_type, self.SHAPE_MAP["default"])
            node_def = f"    {node_id}{shape.format(label=label)}"
            lines.append(node_def)

        lines.append("")

        # Define edges
        for edge in edges:
            source = self._sanitize_id(edge.get("source", ""))
            target = self._sanitize_id(edge.get("target", ""))
            lines.append(f"    {source} --> {target}")

        lines.append("")

        # Add styles
        for node in nodes:
            node_id = self._sanitize_id(node.get("id", ""))
            node_type = node.get("type", "default")
            style = self.STYLE_MAP.get(node_type)
            if style:
                lines.append(f"    style {node_id} {style}")

        return "\n".join(lines)

    def _sanitize_id(self, node_id: str) -> str:
        """Sanitize node ID for Mermaid."""
        # Replace characters that cause issues in Mermaid
        sanitized = str(node_id).replace("-", "_").replace(" ", "_")
        return f"node_{sanitized[:8]}"

    def _escape_label(self, label: str) -> str:
        """Escape special characters in labels."""
        return label.replace('"', "'").replace("\n", " ").replace("[", "(").replace("]", ")")


class DOTExporter(GraphExporter):
    """
    Export graphs to DOT (Graphviz) format.

    DOT is a graph description language used by
    Graphviz for creating diagrams.
    """

    COLOR_MAP = {
        "observation": "#0891b2",
        "analysis": "#3b82f6",
        "hypothesis": "#a855f7",
        "plan": "#eab308",
        "action": "#22c55e",
        "reflection": "#6366f1",
        "conclusion": "#10b981",
        "error": "#ef4444",
    }

    SHAPE_MAP = {
        "observation": "ellipse",
        "analysis": "box",
        "hypothesis": "diamond",
        "plan": "parallelogram",
        "action": "hexagon",
        "reflection": "oval",
        "conclusion": "doubleoctagon",
        "error": "octagon",
    }

    def export(self, graph_data: dict[str, Any]) -> str:
        """Export to DOT format."""
        lines = [
            "digraph ThoughtTree {",
            "    rankdir=TB;",
            "    node [fontname=\"Helvetica\", fontsize=10];",
            "    edge [color=\"#666666\"];",
            "",
        ]

        nodes = graph_data.get("nodes", [])
        edges = graph_data.get("edges", [])

        # Define nodes
        for node in nodes:
            node_id = self._sanitize_id(node.get("id", ""))
            label = self._escape_label(node.get("label", node.get("content", "")[:40]))
            node_type = node.get("type", "default")

            color = self.COLOR_MAP.get(node_type, "#888888")
            shape = self.SHAPE_MAP.get(node_type, "box")

            attrs = [
                f'label="{label}"',
                f'shape={shape}',
                f'fillcolor="{color}"',
                'style=filled',
                'fontcolor="white"',
            ]

            confidence = node.get("confidence", 0)
            if confidence > 0:
                attrs.append(f'tooltip="Confidence: {confidence:.0%}"')

            lines.append(f'    {node_id} [{", ".join(attrs)}];')

        lines.append("")

        # Define edges
        for edge in edges:
            source = self._sanitize_id(edge.get("source", ""))
            target = self._sanitize_id(edge.get("target", ""))
            lines.append(f"    {source} -> {target};")

        lines.append("}")

        return "\n".join(lines)

    def _sanitize_id(self, node_id: str) -> str:
        """Sanitize node ID for DOT."""
        sanitized = str(node_id).replace("-", "_").replace(" ", "_")
        return f"node_{sanitized[:8]}"

    def _escape_label(self, label: str) -> str:
        """Escape special characters in labels."""
        return label.replace('"', '\\"').replace("\n", "\\n")


class JSONExporter(GraphExporter):
    """
    Export graphs to JSON format.

    Provides a complete, machine-readable representation
    of the graph structure.
    """

    def __init__(
        self,
        pretty: bool = True,
        include_metadata: bool = True,
    ):
        self.pretty = pretty
        self.include_metadata = include_metadata

    def export(self, graph_data: dict[str, Any]) -> str:
        """Export to JSON format."""
        output = {
            "nodes": [],
            "edges": [],
        }

        nodes = graph_data.get("nodes", [])
        edges = graph_data.get("edges", [])

        for node in nodes:
            node_export = {
                "id": node.get("id"),
                "type": node.get("type"),
                "label": node.get("label", node.get("content", "")[:100]),
            }

            if self.include_metadata:
                node_export.update({
                    "depth": node.get("depth", 0),
                    "confidence": node.get("confidence", 0),
                    "status": node.get("status"),
                    "branch_id": node.get("branch_id"),
                })

            output["nodes"].append(node_export)

        for edge in edges:
            output["edges"].append({
                "source": edge.get("source"),
                "target": edge.get("target"),
            })

        if self.include_metadata:
            output["metadata"] = {
                "node_count": len(nodes),
                "edge_count": len(edges),
                "branches": graph_data.get("branches", []),
            }

        if self.pretty:
            return json.dumps(output, indent=2)
        return json.dumps(output)


class HTMLExporter(GraphExporter):
    """
    Export graphs to standalone HTML files.

    Creates a self-contained HTML file with embedded
    visualization using D3.js.
    """

    def export(self, graph_data: dict[str, Any]) -> str:
        """Export to HTML format."""
        json_data = json.dumps(graph_data)

        return f'''<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Thought Tree Visualization</title>
    <script src="https://cdn.jsdelivr.net/npm/d3@7"></script>
    <style>
        body {{
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
            margin: 0;
            padding: 20px;
            background: #1a1a2e;
            color: #eee;
        }}
        h1 {{ text-align: center; color: #4cc9f0; }}
        #graph {{ width: 100%; height: 80vh; }}
        .node circle {{
            stroke: #fff;
            stroke-width: 2px;
        }}
        .node text {{
            font-size: 11px;
            fill: #fff;
        }}
        .link {{
            fill: none;
            stroke: #666;
            stroke-width: 2px;
        }}
        .tooltip {{
            position: absolute;
            background: rgba(0, 0, 0, 0.8);
            color: #fff;
            padding: 8px 12px;
            border-radius: 4px;
            font-size: 12px;
            pointer-events: none;
        }}
    </style>
</head>
<body>
    <h1>🧠 Thought Tree Visualization</h1>
    <div id="graph"></div>
    <script>
        const data = {json_data};

        const width = document.getElementById('graph').clientWidth;
        const height = document.getElementById('graph').clientHeight || 600;

        const colorMap = {{
            observation: '#0891b2',
            analysis: '#3b82f6',
            hypothesis: '#a855f7',
            plan: '#eab308',
            action: '#22c55e',
            reflection: '#6366f1',
            conclusion: '#10b981',
            error: '#ef4444',
        }};

        const svg = d3.select('#graph')
            .append('svg')
            .attr('width', width)
            .attr('height', height);

        const g = svg.append('g');

        // Add zoom
        const zoom = d3.zoom()
            .scaleExtent([0.1, 4])
            .on('zoom', (event) => g.attr('transform', event.transform));
        svg.call(zoom);

        // Create hierarchical layout
        const nodes = data.nodes || [];
        const edges = data.edges || [];

        const nodeMap = new Map(nodes.map(n => [n.id, n]));

        // Build tree structure
        const root = nodes.find(n => !edges.some(e => e.target === n.id)) || nodes[0];
        if (!root) {{
            console.log('No nodes to display');
        }} else {{
            // Create simulation
            const simulation = d3.forceSimulation(nodes)
                .force('link', d3.forceLink(edges)
                    .id(d => d.id)
                    .distance(80))
                .force('charge', d3.forceManyBody().strength(-200))
                .force('center', d3.forceCenter(width / 2, height / 2));

            // Draw links
            const link = g.selectAll('.link')
                .data(edges)
                .enter()
                .append('line')
                .attr('class', 'link');

            // Draw nodes
            const node = g.selectAll('.node')
                .data(nodes)
                .enter()
                .append('g')
                .attr('class', 'node')
                .call(d3.drag()
                    .on('start', dragstarted)
                    .on('drag', dragged)
                    .on('end', dragended));

            node.append('circle')
                .attr('r', 20)
                .attr('fill', d => colorMap[d.type] || '#888');

            node.append('text')
                .attr('dy', 4)
                .attr('text-anchor', 'middle')
                .text(d => (d.label || '').substring(0, 10));

            // Tooltip
            const tooltip = d3.select('body')
                .append('div')
                .attr('class', 'tooltip')
                .style('opacity', 0);

            node.on('mouseover', (event, d) => {{
                tooltip.transition().duration(200).style('opacity', 0.9);
                tooltip.html(`
                    <strong>${{d.label || d.id}}</strong><br/>
                    Type: ${{d.type}}<br/>
                    Confidence: ${{((d.confidence || 0) * 100).toFixed(0)}}%
                `)
                .style('left', (event.pageX + 10) + 'px')
                .style('top', (event.pageY - 28) + 'px');
            }})
            .on('mouseout', () => {{
                tooltip.transition().duration(500).style('opacity', 0);
            }});

            simulation.on('tick', () => {{
                link
                    .attr('x1', d => d.source.x)
                    .attr('y1', d => d.source.y)
                    .attr('x2', d => d.target.x)
                    .attr('y2', d => d.target.y);

                node.attr('transform', d => `translate(${{d.x}},${{d.y}})`);
            }});

            function dragstarted(event) {{
                if (!event.active) simulation.alphaTarget(0.3).restart();
                event.subject.fx = event.subject.x;
                event.subject.fy = event.subject.y;
            }}

            function dragged(event) {{
                event.subject.fx = event.x;
                event.subject.fy = event.y;
            }}

            function dragended(event) {{
                if (!event.active) simulation.alphaTarget(0);
                event.subject.fx = null;
                event.subject.fy = null;
            }}
        }}
    </script>
</body>
</html>'''
