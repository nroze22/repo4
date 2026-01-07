"""
Data Processing Tools for ADK Agents.

Tools for working with JSON, CSV, and text data.
"""

from __future__ import annotations

import csv
import io
import json
import re
from typing import Any

from adk_agents.core.tools import Tool, ToolDefinition, ToolParameter, ToolError


class JSONProcessorTool(Tool):
    """Process and transform JSON data."""

    def __init__(self, timeout_seconds: float = 30.0):
        super().__init__(
            name="json_processor",
            description="Parse, query, and transform JSON data",
            timeout_seconds=timeout_seconds,
            tags=["data", "json", "transform"],
        )

    def get_definition(self) -> ToolDefinition:
        return ToolDefinition(
            name=self.name,
            description=self.description,
            parameters=[
                ToolParameter(
                    name="data",
                    type="str",
                    description="JSON string or data to process",
                    required=True,
                ),
                ToolParameter(
                    name="operation",
                    type="str",
                    description="Operation: 'parse', 'query', 'transform', 'validate', 'format'",
                    required=True,
                    enum=["parse", "query", "transform", "validate", "format"],
                ),
                ToolParameter(
                    name="path",
                    type="str",
                    description="JSONPath expression for query operation",
                    required=False,
                ),
                ToolParameter(
                    name="transform_expr",
                    type="str",
                    description="Python expression for transform operation",
                    required=False,
                ),
            ],
            returns="dict",
            returns_description="Processed JSON result",
            tags=self.tags,
        )

    async def execute(
        self,
        data: str | dict | list,
        operation: str,
        path: str | None = None,
        transform_expr: str | None = None,
    ) -> dict[str, Any]:
        """Process JSON data."""
        # Parse if string
        if isinstance(data, str):
            try:
                parsed = json.loads(data)
            except json.JSONDecodeError as e:
                if operation == "validate":
                    return {"valid": False, "error": str(e)}
                raise ToolError(f"Invalid JSON: {e}", tool_name=self.name)
        else:
            parsed = data

        if operation == "parse":
            return {
                "result": parsed,
                "type": type(parsed).__name__,
                "size": len(parsed) if isinstance(parsed, (list, dict)) else None,
            }

        elif operation == "validate":
            return {
                "valid": True,
                "type": type(parsed).__name__,
                "size": len(parsed) if isinstance(parsed, (list, dict)) else None,
            }

        elif operation == "format":
            return {
                "result": json.dumps(parsed, indent=2, sort_keys=True),
                "formatted": True,
            }

        elif operation == "query":
            if not path:
                raise ToolError("Path required for query operation", tool_name=self.name)

            result = self._query_path(parsed, path)
            return {
                "path": path,
                "result": result,
                "found": result is not None,
            }

        elif operation == "transform":
            if not transform_expr:
                raise ToolError("Transform expression required", tool_name=self.name)

            result = self._transform(parsed, transform_expr)
            return {
                "result": result,
                "transformed": True,
            }

        else:
            raise ToolError(f"Unknown operation: {operation}", tool_name=self.name)

    def _query_path(self, data: Any, path: str) -> Any:
        """Query data using a simple path expression."""
        parts = path.strip("$.").split(".")
        current = data

        for part in parts:
            if not part:
                continue

            # Handle array index
            if "[" in part:
                key, idx = part.rstrip("]").split("[")
                if key:
                    current = current.get(key) if isinstance(current, dict) else None
                if current is None:
                    return None
                idx = int(idx)
                current = current[idx] if isinstance(current, list) and len(current) > idx else None
            else:
                if isinstance(current, dict):
                    current = current.get(part)
                else:
                    return None

            if current is None:
                return None

        return current

    def _transform(self, data: Any, expr: str) -> Any:
        """Transform data using a simple expression."""
        # Create a safe evaluation context
        context = {
            "data": data,
            "len": len,
            "str": str,
            "int": int,
            "float": float,
            "list": list,
            "dict": dict,
            "sorted": sorted,
            "reversed": reversed,
            "enumerate": enumerate,
            "zip": zip,
            "map": map,
            "filter": filter,
            "sum": sum,
            "min": min,
            "max": max,
        }

        try:
            return eval(expr, {"__builtins__": {}}, context)
        except Exception as e:
            raise ToolError(f"Transform error: {e}", tool_name=self.name)


class CSVProcessorTool(Tool):
    """Process and analyze CSV data."""

    def __init__(
        self,
        timeout_seconds: float = 30.0,
        max_rows: int = 10000,
    ):
        super().__init__(
            name="csv_processor",
            description="Parse and analyze CSV data",
            timeout_seconds=timeout_seconds,
            tags=["data", "csv", "tabular"],
        )
        self.max_rows = max_rows

    def get_definition(self) -> ToolDefinition:
        return ToolDefinition(
            name=self.name,
            description=self.description,
            parameters=[
                ToolParameter(
                    name="data",
                    type="str",
                    description="CSV string data",
                    required=True,
                ),
                ToolParameter(
                    name="operation",
                    type="str",
                    description="Operation: 'parse', 'summary', 'filter', 'sort', 'to_json'",
                    required=True,
                    enum=["parse", "summary", "filter", "sort", "to_json"],
                ),
                ToolParameter(
                    name="column",
                    type="str",
                    description="Column name for operations",
                    required=False,
                ),
                ToolParameter(
                    name="filter_expr",
                    type="str",
                    description="Filter expression (e.g., 'age > 30')",
                    required=False,
                ),
                ToolParameter(
                    name="ascending",
                    type="bool",
                    description="Sort order for sort operation",
                    required=False,
                    default=True,
                ),
            ],
            returns="dict",
            returns_description="Processed CSV result",
            tags=self.tags,
        )

    async def execute(
        self,
        data: str,
        operation: str,
        column: str | None = None,
        filter_expr: str | None = None,
        ascending: bool = True,
    ) -> dict[str, Any]:
        """Process CSV data."""
        # Parse CSV
        reader = csv.DictReader(io.StringIO(data))
        rows = list(reader)[:self.max_rows]
        headers = reader.fieldnames or []

        if operation == "parse":
            return {
                "headers": headers,
                "rows": rows[:100],  # Limit returned rows
                "total_rows": len(rows),
                "truncated": len(rows) >= self.max_rows,
            }

        elif operation == "summary":
            summary = {
                "headers": headers,
                "row_count": len(rows),
                "columns": {},
            }

            for header in headers:
                values = [r.get(header, "") for r in rows if r.get(header)]
                col_summary = {
                    "non_null_count": len(values),
                    "unique_count": len(set(values)),
                    "sample_values": list(set(values))[:5],
                }

                # Try numeric analysis
                try:
                    numeric_values = [float(v) for v in values if v]
                    if numeric_values:
                        col_summary["numeric"] = True
                        col_summary["min"] = min(numeric_values)
                        col_summary["max"] = max(numeric_values)
                        col_summary["mean"] = sum(numeric_values) / len(numeric_values)
                except (ValueError, TypeError):
                    col_summary["numeric"] = False

                summary["columns"][header] = col_summary

            return summary

        elif operation == "filter":
            if not filter_expr:
                raise ToolError("Filter expression required", tool_name=self.name)

            filtered = []
            for row in rows:
                try:
                    # Create evaluation context with row values
                    context = {k: self._coerce_value(v) for k, v in row.items()}
                    if eval(filter_expr, {"__builtins__": {}}, context):
                        filtered.append(row)
                except Exception:
                    continue

            return {
                "headers": headers,
                "rows": filtered[:100],
                "total_filtered": len(filtered),
                "original_count": len(rows),
            }

        elif operation == "sort":
            if not column:
                raise ToolError("Column name required for sort", tool_name=self.name)

            if column not in headers:
                raise ToolError(f"Column '{column}' not found", tool_name=self.name)

            sorted_rows = sorted(
                rows,
                key=lambda r: self._coerce_value(r.get(column, "")),
                reverse=not ascending,
            )

            return {
                "headers": headers,
                "rows": sorted_rows[:100],
                "total_rows": len(sorted_rows),
                "sorted_by": column,
                "ascending": ascending,
            }

        elif operation == "to_json":
            return {
                "result": rows,
                "count": len(rows),
            }

        else:
            raise ToolError(f"Unknown operation: {operation}", tool_name=self.name)

    def _coerce_value(self, value: str) -> int | float | str:
        """Try to coerce a string value to numeric type."""
        try:
            if "." in value:
                return float(value)
            return int(value)
        except (ValueError, TypeError):
            return value


class TextAnalyzerTool(Tool):
    """Analyze and process text content."""

    def __init__(self, timeout_seconds: float = 30.0):
        super().__init__(
            name="text_analyzer",
            description="Analyze text content for patterns, statistics, and extraction",
            timeout_seconds=timeout_seconds,
            tags=["text", "analysis", "nlp"],
        )

    def get_definition(self) -> ToolDefinition:
        return ToolDefinition(
            name=self.name,
            description=self.description,
            parameters=[
                ToolParameter(
                    name="text",
                    type="str",
                    description="Text to analyze",
                    required=True,
                ),
                ToolParameter(
                    name="operation",
                    type="str",
                    description="Operation: 'stats', 'extract', 'find', 'summarize'",
                    required=True,
                    enum=["stats", "extract", "find", "summarize"],
                ),
                ToolParameter(
                    name="pattern",
                    type="str",
                    description="Regex pattern for find/extract operations",
                    required=False,
                ),
                ToolParameter(
                    name="extract_type",
                    type="str",
                    description="Type to extract: 'emails', 'urls', 'phones', 'numbers'",
                    required=False,
                    enum=["emails", "urls", "phones", "numbers"],
                ),
            ],
            returns="dict",
            returns_description="Text analysis results",
            tags=self.tags,
        )

    async def execute(
        self,
        text: str,
        operation: str,
        pattern: str | None = None,
        extract_type: str | None = None,
    ) -> dict[str, Any]:
        """Analyze text."""
        if operation == "stats":
            return self._get_stats(text)

        elif operation == "extract":
            if extract_type:
                return self._extract_entities(text, extract_type)
            elif pattern:
                return self._extract_pattern(text, pattern)
            else:
                raise ToolError(
                    "Either extract_type or pattern required",
                    tool_name=self.name,
                )

        elif operation == "find":
            if not pattern:
                raise ToolError("Pattern required for find operation", tool_name=self.name)
            return self._find_pattern(text, pattern)

        elif operation == "summarize":
            return self._summarize(text)

        else:
            raise ToolError(f"Unknown operation: {operation}", tool_name=self.name)

    def _get_stats(self, text: str) -> dict[str, Any]:
        """Get text statistics."""
        words = text.split()
        sentences = re.split(r"[.!?]+", text)
        paragraphs = text.split("\n\n")

        # Word frequency
        word_freq: dict[str, int] = {}
        for word in words:
            clean_word = re.sub(r"[^\w]", "", word.lower())
            if clean_word:
                word_freq[clean_word] = word_freq.get(clean_word, 0) + 1

        top_words = sorted(word_freq.items(), key=lambda x: x[1], reverse=True)[:20]

        return {
            "character_count": len(text),
            "word_count": len(words),
            "sentence_count": len([s for s in sentences if s.strip()]),
            "paragraph_count": len([p for p in paragraphs if p.strip()]),
            "average_word_length": sum(len(w) for w in words) / len(words) if words else 0,
            "top_words": dict(top_words),
        }

    def _extract_entities(self, text: str, entity_type: str) -> dict[str, Any]:
        """Extract specific entity types."""
        patterns = {
            "emails": r"[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}",
            "urls": r"https?://[^\s<>\"{}|\\^`\[\]]+",
            "phones": r"\+?[\d\s\-\(\)]{10,}",
            "numbers": r"-?\d+\.?\d*",
        }

        pattern = patterns.get(entity_type)
        if not pattern:
            raise ToolError(f"Unknown entity type: {entity_type}", tool_name=self.name)

        matches = re.findall(pattern, text)
        unique_matches = list(set(matches))

        return {
            "entity_type": entity_type,
            "matches": unique_matches,
            "count": len(unique_matches),
            "total_occurrences": len(matches),
        }

    def _extract_pattern(self, text: str, pattern: str) -> dict[str, Any]:
        """Extract matches for a custom pattern."""
        try:
            regex = re.compile(pattern)
        except re.error as e:
            raise ToolError(f"Invalid regex: {e}", tool_name=self.name)

        matches = regex.findall(text)
        return {
            "pattern": pattern,
            "matches": matches[:100],
            "count": len(matches),
        }

    def _find_pattern(self, text: str, pattern: str) -> dict[str, Any]:
        """Find pattern with context."""
        try:
            regex = re.compile(pattern, re.IGNORECASE)
        except re.error as e:
            raise ToolError(f"Invalid regex: {e}", tool_name=self.name)

        results = []
        for match in regex.finditer(text):
            start = max(0, match.start() - 50)
            end = min(len(text), match.end() + 50)
            results.append({
                "match": match.group(),
                "position": match.start(),
                "context": text[start:end],
            })

        return {
            "pattern": pattern,
            "matches": results[:50],
            "total_count": len(results),
        }

    def _summarize(self, text: str) -> dict[str, Any]:
        """Create a simple extractive summary."""
        sentences = re.split(r"(?<=[.!?])\s+", text)
        sentences = [s.strip() for s in sentences if s.strip()]

        if not sentences:
            return {"summary": "", "sentence_count": 0}

        # Score sentences by position and length
        scored = []
        for i, sentence in enumerate(sentences):
            # Prefer earlier sentences and medium-length ones
            position_score = 1.0 / (i + 1)
            length_score = min(len(sentence.split()) / 20, 1.0)
            score = position_score * 0.6 + length_score * 0.4
            scored.append((score, sentence))

        # Select top sentences
        scored.sort(reverse=True)
        num_sentences = min(3, len(scored))
        summary_sentences = [s for _, s in scored[:num_sentences]]

        return {
            "summary": " ".join(summary_sentences),
            "original_sentences": len(sentences),
            "summary_sentences": len(summary_sentences),
        }
