"""
File Operation Tools for ADK Agents.

Safe file system operations with path validation.
"""

from __future__ import annotations

import asyncio
import fnmatch
import os
from pathlib import Path
from typing import Any

from adk_agents.core.tools import Tool, ToolDefinition, ToolParameter, ToolError


class ReadFileTool(Tool):
    """Read file contents with various options."""

    def __init__(
        self,
        allowed_paths: list[str] | None = None,
        max_file_size: int = 10_000_000,  # 10MB
        timeout_seconds: float = 30.0,
    ):
        super().__init__(
            name="read_file",
            description="Read contents of a file",
            timeout_seconds=timeout_seconds,
            tags=["file", "read", "io"],
        )
        self.allowed_paths = [Path(p).resolve() for p in (allowed_paths or ["."])]
        self.max_file_size = max_file_size

    def get_definition(self) -> ToolDefinition:
        return ToolDefinition(
            name=self.name,
            description=self.description,
            parameters=[
                ToolParameter(
                    name="path",
                    type="str",
                    description="Path to the file to read",
                    required=True,
                ),
                ToolParameter(
                    name="encoding",
                    type="str",
                    description="File encoding",
                    required=False,
                    default="utf-8",
                ),
                ToolParameter(
                    name="start_line",
                    type="int",
                    description="Start reading from this line (1-indexed)",
                    required=False,
                ),
                ToolParameter(
                    name="end_line",
                    type="int",
                    description="Stop reading at this line (inclusive)",
                    required=False,
                ),
            ],
            returns="dict",
            returns_description="File contents and metadata",
            tags=self.tags,
        )

    def _validate_path(self, path: str) -> Path:
        """Validate and resolve the file path."""
        resolved = Path(path).resolve()

        # Check if path is within allowed directories
        if self.allowed_paths:
            allowed = any(
                str(resolved).startswith(str(allowed))
                for allowed in self.allowed_paths
            )
            if not allowed:
                raise ToolError(
                    f"Path '{path}' is not within allowed directories",
                    tool_name=self.name,
                )

        return resolved

    async def execute(
        self,
        path: str,
        encoding: str = "utf-8",
        start_line: int | None = None,
        end_line: int | None = None,
    ) -> dict[str, Any]:
        """Read file contents."""
        resolved_path = self._validate_path(path)

        if not resolved_path.exists():
            raise ToolError(f"File not found: {path}", tool_name=self.name)

        if not resolved_path.is_file():
            raise ToolError(f"Not a file: {path}", tool_name=self.name)

        # Check file size
        file_size = resolved_path.stat().st_size
        if file_size > self.max_file_size:
            raise ToolError(
                f"File too large: {file_size} bytes (max: {self.max_file_size})",
                tool_name=self.name,
            )

        # Read file
        try:
            content = await asyncio.to_thread(
                resolved_path.read_text,
                encoding=encoding,
            )
        except UnicodeDecodeError as e:
            raise ToolError(f"Encoding error: {e}", tool_name=self.name)

        lines = content.splitlines()
        total_lines = len(lines)

        # Apply line filtering
        if start_line is not None or end_line is not None:
            start_idx = (start_line - 1) if start_line else 0
            end_idx = end_line if end_line else len(lines)
            lines = lines[start_idx:end_idx]
            content = "\n".join(lines)

        return {
            "path": str(resolved_path),
            "content": content,
            "size_bytes": file_size,
            "total_lines": total_lines,
            "lines_returned": len(lines),
            "encoding": encoding,
        }


class WriteFileTool(Tool):
    """Write content to a file."""

    def __init__(
        self,
        allowed_paths: list[str] | None = None,
        max_file_size: int = 10_000_000,
        timeout_seconds: float = 30.0,
        create_dirs: bool = True,
    ):
        super().__init__(
            name="write_file",
            description="Write content to a file",
            timeout_seconds=timeout_seconds,
            tags=["file", "write", "io"],
        )
        self.allowed_paths = [Path(p).resolve() for p in (allowed_paths or ["."])]
        self.max_file_size = max_file_size
        self.create_dirs = create_dirs

    def get_definition(self) -> ToolDefinition:
        return ToolDefinition(
            name=self.name,
            description=self.description,
            parameters=[
                ToolParameter(
                    name="path",
                    type="str",
                    description="Path to the file to write",
                    required=True,
                ),
                ToolParameter(
                    name="content",
                    type="str",
                    description="Content to write to the file",
                    required=True,
                ),
                ToolParameter(
                    name="encoding",
                    type="str",
                    description="File encoding",
                    required=False,
                    default="utf-8",
                ),
                ToolParameter(
                    name="mode",
                    type="str",
                    description="Write mode: 'overwrite' or 'append'",
                    required=False,
                    default="overwrite",
                    enum=["overwrite", "append"],
                ),
            ],
            returns="dict",
            returns_description="Write operation result",
            tags=self.tags,
        )

    def _validate_path(self, path: str) -> Path:
        """Validate and resolve the file path."""
        resolved = Path(path).resolve()

        if self.allowed_paths:
            allowed = any(
                str(resolved).startswith(str(allowed))
                for allowed in self.allowed_paths
            )
            if not allowed:
                raise ToolError(
                    f"Path '{path}' is not within allowed directories",
                    tool_name=self.name,
                )

        return resolved

    async def execute(
        self,
        path: str,
        content: str,
        encoding: str = "utf-8",
        mode: str = "overwrite",
    ) -> dict[str, Any]:
        """Write content to a file."""
        resolved_path = self._validate_path(path)

        # Check content size
        content_size = len(content.encode(encoding))
        if content_size > self.max_file_size:
            raise ToolError(
                f"Content too large: {content_size} bytes (max: {self.max_file_size})",
                tool_name=self.name,
            )

        # Create parent directories if needed
        if self.create_dirs and not resolved_path.parent.exists():
            await asyncio.to_thread(resolved_path.parent.mkdir, parents=True, exist_ok=True)

        # Write file
        write_mode = "a" if mode == "append" else "w"

        def write_file():
            with open(resolved_path, write_mode, encoding=encoding) as f:
                f.write(content)
            return resolved_path.stat().st_size

        final_size = await asyncio.to_thread(write_file)

        return {
            "path": str(resolved_path),
            "size_bytes": final_size,
            "mode": mode,
            "success": True,
        }


class ListDirectoryTool(Tool):
    """List contents of a directory."""

    def __init__(
        self,
        allowed_paths: list[str] | None = None,
        max_results: int = 1000,
        timeout_seconds: float = 30.0,
    ):
        super().__init__(
            name="list_directory",
            description="List contents of a directory",
            timeout_seconds=timeout_seconds,
            tags=["file", "directory", "list"],
        )
        self.allowed_paths = [Path(p).resolve() for p in (allowed_paths or ["."])]
        self.max_results = max_results

    def get_definition(self) -> ToolDefinition:
        return ToolDefinition(
            name=self.name,
            description=self.description,
            parameters=[
                ToolParameter(
                    name="path",
                    type="str",
                    description="Directory path to list",
                    required=True,
                ),
                ToolParameter(
                    name="pattern",
                    type="str",
                    description="Glob pattern to filter results",
                    required=False,
                ),
                ToolParameter(
                    name="recursive",
                    type="bool",
                    description="List recursively",
                    required=False,
                    default=False,
                ),
                ToolParameter(
                    name="include_hidden",
                    type="bool",
                    description="Include hidden files/directories",
                    required=False,
                    default=False,
                ),
            ],
            returns="dict",
            returns_description="Directory listing with file metadata",
            tags=self.tags,
        )

    async def execute(
        self,
        path: str,
        pattern: str | None = None,
        recursive: bool = False,
        include_hidden: bool = False,
    ) -> dict[str, Any]:
        """List directory contents."""
        resolved_path = Path(path).resolve()

        # Validate path
        if self.allowed_paths:
            allowed = any(
                str(resolved_path).startswith(str(allowed))
                for allowed in self.allowed_paths
            )
            if not allowed:
                raise ToolError(
                    f"Path '{path}' is not within allowed directories",
                    tool_name=self.name,
                )

        if not resolved_path.exists():
            raise ToolError(f"Directory not found: {path}", tool_name=self.name)

        if not resolved_path.is_dir():
            raise ToolError(f"Not a directory: {path}", tool_name=self.name)

        def list_dir():
            entries = []
            iterator = resolved_path.rglob("*") if recursive else resolved_path.iterdir()

            for entry in iterator:
                # Skip hidden files if not requested
                if not include_hidden and entry.name.startswith("."):
                    continue

                # Apply pattern filter
                if pattern and not fnmatch.fnmatch(entry.name, pattern):
                    continue

                try:
                    stat = entry.stat()
                    entries.append({
                        "name": entry.name,
                        "path": str(entry),
                        "is_file": entry.is_file(),
                        "is_dir": entry.is_dir(),
                        "size_bytes": stat.st_size if entry.is_file() else None,
                        "modified": stat.st_mtime,
                    })
                except (PermissionError, OSError):
                    continue

                if len(entries) >= self.max_results:
                    break

            return entries

        entries = await asyncio.to_thread(list_dir)

        return {
            "path": str(resolved_path),
            "entries": entries,
            "count": len(entries),
            "truncated": len(entries) >= self.max_results,
        }


class SearchFilesTool(Tool):
    """Search for files by name or content."""

    def __init__(
        self,
        allowed_paths: list[str] | None = None,
        max_results: int = 100,
        timeout_seconds: float = 60.0,
    ):
        super().__init__(
            name="search_files",
            description="Search for files by name or content pattern",
            timeout_seconds=timeout_seconds,
            tags=["file", "search", "find"],
        )
        self.allowed_paths = [Path(p).resolve() for p in (allowed_paths or ["."])]
        self.max_results = max_results

    def get_definition(self) -> ToolDefinition:
        return ToolDefinition(
            name=self.name,
            description=self.description,
            parameters=[
                ToolParameter(
                    name="path",
                    type="str",
                    description="Root directory to search",
                    required=True,
                ),
                ToolParameter(
                    name="name_pattern",
                    type="str",
                    description="Glob pattern for file names",
                    required=False,
                ),
                ToolParameter(
                    name="content_pattern",
                    type="str",
                    description="Regex pattern to search in file contents",
                    required=False,
                ),
                ToolParameter(
                    name="file_types",
                    type="list",
                    description="List of file extensions to include",
                    required=False,
                ),
            ],
            returns="dict",
            returns_description="List of matching files with context",
            tags=self.tags,
        )

    async def execute(
        self,
        path: str,
        name_pattern: str | None = None,
        content_pattern: str | None = None,
        file_types: list[str] | None = None,
    ) -> dict[str, Any]:
        """Search for files."""
        import re

        resolved_path = Path(path).resolve()

        # Validate path
        if self.allowed_paths:
            allowed = any(
                str(resolved_path).startswith(str(allowed))
                for allowed in self.allowed_paths
            )
            if not allowed:
                raise ToolError(
                    f"Path '{path}' is not within allowed directories",
                    tool_name=self.name,
                )

        if not resolved_path.exists():
            raise ToolError(f"Directory not found: {path}", tool_name=self.name)

        content_regex = None
        if content_pattern:
            try:
                content_regex = re.compile(content_pattern, re.IGNORECASE)
            except re.error as e:
                raise ToolError(f"Invalid regex pattern: {e}", tool_name=self.name)

        def search():
            results = []

            for entry in resolved_path.rglob("*"):
                if not entry.is_file():
                    continue

                # Check name pattern
                if name_pattern and not fnmatch.fnmatch(entry.name, name_pattern):
                    continue

                # Check file types
                if file_types and entry.suffix.lstrip(".") not in file_types:
                    continue

                match_info = {
                    "path": str(entry),
                    "name": entry.name,
                    "size_bytes": entry.stat().st_size,
                }

                # Check content pattern
                if content_regex:
                    try:
                        content = entry.read_text(errors="ignore")
                        matches = list(content_regex.finditer(content))
                        if not matches:
                            continue

                        # Add match context
                        match_info["matches"] = []
                        for m in matches[:5]:  # Limit matches per file
                            start = max(0, m.start() - 50)
                            end = min(len(content), m.end() + 50)
                            context = content[start:end]
                            match_info["matches"].append({
                                "text": m.group(),
                                "context": context,
                                "position": m.start(),
                            })
                    except (PermissionError, OSError):
                        continue

                results.append(match_info)

                if len(results) >= self.max_results:
                    break

            return results

        results = await asyncio.to_thread(search)

        return {
            "root_path": str(resolved_path),
            "results": results,
            "count": len(results),
            "truncated": len(results) >= self.max_results,
        }
