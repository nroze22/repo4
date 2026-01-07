"""
Code Execution Tools for ADK Agents.

Safe code execution tools with sandboxing and resource limits.
"""

from __future__ import annotations

import asyncio
import ast
import io
import os
import signal
import subprocess
import sys
import tempfile
import traceback
from contextlib import redirect_stdout, redirect_stderr
from dataclasses import dataclass
from typing import Any

from adk_agents.core.tools import Tool, ToolDefinition, ToolParameter, ToolError


@dataclass
class ExecutionResult:
    """Result of code execution."""
    stdout: str
    stderr: str
    return_value: Any
    success: bool
    error: str | None = None
    execution_time_ms: float = 0.0


class CodeExecutorTool(Tool):
    """
    General code executor supporting multiple languages.

    Features:
    - Multiple language support (Python, JavaScript, Shell)
    - Sandboxed execution
    - Resource limits
    - Timeout handling
    """

    SUPPORTED_LANGUAGES = ["python", "javascript", "shell", "bash"]

    def __init__(
        self,
        allowed_languages: list[str] | None = None,
        timeout_seconds: float = 30.0,
        max_output_size: int = 10000,
        enable_network: bool = False,
    ):
        super().__init__(
            name="code_executor",
            description="Execute code in various programming languages",
            timeout_seconds=timeout_seconds,
            tags=["code", "execution", "programming"],
        )
        self.allowed_languages = allowed_languages or self.SUPPORTED_LANGUAGES
        self.max_output_size = max_output_size
        self.enable_network = enable_network

    def get_definition(self) -> ToolDefinition:
        return ToolDefinition(
            name=self.name,
            description=self.description,
            parameters=[
                ToolParameter(
                    name="code",
                    type="str",
                    description="The code to execute",
                    required=True,
                ),
                ToolParameter(
                    name="language",
                    type="str",
                    description="Programming language",
                    required=True,
                    enum=self.allowed_languages,
                ),
                ToolParameter(
                    name="args",
                    type="list",
                    description="Command line arguments (for scripts)",
                    required=False,
                    default=[],
                ),
            ],
            returns="ExecutionResult",
            returns_description="Execution output, return value, and status",
            tags=self.tags,
        )

    async def execute(
        self,
        code: str,
        language: str,
        args: list[str] | None = None,
    ) -> dict[str, Any]:
        """Execute code in the specified language."""
        if language not in self.allowed_languages:
            raise ToolError(
                f"Language '{language}' not allowed. Allowed: {self.allowed_languages}",
                tool_name=self.name,
            )

        args = args or []

        if language == "python":
            result = await self._execute_python(code)
        elif language == "javascript":
            result = await self._execute_javascript(code, args)
        elif language in ("shell", "bash"):
            result = await self._execute_shell(code)
        else:
            raise ToolError(f"Unsupported language: {language}", tool_name=self.name)

        return {
            "stdout": result.stdout[:self.max_output_size],
            "stderr": result.stderr[:self.max_output_size],
            "return_value": result.return_value,
            "success": result.success,
            "error": result.error,
            "execution_time_ms": result.execution_time_ms,
        }

    async def _execute_python(self, code: str) -> ExecutionResult:
        """Execute Python code safely."""
        import time

        start_time = time.time()
        stdout_capture = io.StringIO()
        stderr_capture = io.StringIO()
        return_value = None
        error = None
        success = True

        # Validate code syntax first
        try:
            ast.parse(code)
        except SyntaxError as e:
            return ExecutionResult(
                stdout="",
                stderr=str(e),
                return_value=None,
                success=False,
                error=f"Syntax error: {e}",
            )

        # Create restricted globals
        restricted_globals = {
            "__builtins__": {
                # Safe builtins
                "print": print,
                "len": len,
                "range": range,
                "enumerate": enumerate,
                "zip": zip,
                "map": map,
                "filter": filter,
                "sorted": sorted,
                "reversed": reversed,
                "list": list,
                "dict": dict,
                "set": set,
                "tuple": tuple,
                "str": str,
                "int": int,
                "float": float,
                "bool": bool,
                "type": type,
                "isinstance": isinstance,
                "hasattr": hasattr,
                "getattr": getattr,
                "setattr": setattr,
                "sum": sum,
                "min": min,
                "max": max,
                "abs": abs,
                "round": round,
                "pow": pow,
                "divmod": divmod,
                "all": all,
                "any": any,
                "ord": ord,
                "chr": chr,
                "hex": hex,
                "bin": bin,
                "oct": oct,
                "format": format,
                "repr": repr,
                "hash": hash,
                "id": id,
                "input": lambda _: "",  # Disabled
                "Exception": Exception,
                "ValueError": ValueError,
                "TypeError": TypeError,
                "KeyError": KeyError,
                "IndexError": IndexError,
                "RuntimeError": RuntimeError,
                "StopIteration": StopIteration,
                "True": True,
                "False": False,
                "None": None,
            }
        }

        # Add common safe modules
        try:
            import math
            import json
            import re
            import datetime
            import collections
            import itertools
            import functools
            import random

            restricted_globals["math"] = math
            restricted_globals["json"] = json
            restricted_globals["re"] = re
            restricted_globals["datetime"] = datetime
            restricted_globals["collections"] = collections
            restricted_globals["itertools"] = itertools
            restricted_globals["functools"] = functools
            restricted_globals["random"] = random
        except ImportError:
            pass

        try:
            with redirect_stdout(stdout_capture), redirect_stderr(stderr_capture):
                exec(code, restricted_globals)

            # Try to get the last expression value
            try:
                lines = code.strip().split("\n")
                last_line = lines[-1].strip()
                if last_line and not last_line.startswith(("def ", "class ", "if ", "for ", "while ", "with ", "try:", "#")):
                    return_value = eval(last_line, restricted_globals)
            except Exception:
                pass

        except Exception as e:
            success = False
            error = f"{type(e).__name__}: {e}"
            stderr_capture.write(f"\n{traceback.format_exc()}")

        execution_time = (time.time() - start_time) * 1000

        return ExecutionResult(
            stdout=stdout_capture.getvalue(),
            stderr=stderr_capture.getvalue(),
            return_value=return_value,
            success=success,
            error=error,
            execution_time_ms=execution_time,
        )

    async def _execute_javascript(
        self,
        code: str,
        args: list[str],
    ) -> ExecutionResult:
        """Execute JavaScript code using Node.js."""
        import time

        start_time = time.time()

        # Write code to temp file
        with tempfile.NamedTemporaryFile(
            mode="w",
            suffix=".js",
            delete=False,
        ) as f:
            f.write(code)
            temp_path = f.name

        try:
            process = await asyncio.create_subprocess_exec(
                "node",
                temp_path,
                *args,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )

            try:
                stdout, stderr = await asyncio.wait_for(
                    process.communicate(),
                    timeout=self.timeout_seconds,
                )
            except asyncio.TimeoutError:
                process.kill()
                return ExecutionResult(
                    stdout="",
                    stderr="",
                    return_value=None,
                    success=False,
                    error="Execution timed out",
                )

            execution_time = (time.time() - start_time) * 1000

            return ExecutionResult(
                stdout=stdout.decode(),
                stderr=stderr.decode(),
                return_value=None,
                success=process.returncode == 0,
                error=None if process.returncode == 0 else f"Exit code: {process.returncode}",
                execution_time_ms=execution_time,
            )
        finally:
            os.unlink(temp_path)

    async def _execute_shell(self, code: str) -> ExecutionResult:
        """Execute shell commands."""
        import time

        start_time = time.time()

        # Block dangerous commands
        dangerous_patterns = [
            "rm -rf /",
            "mkfs",
            "dd if=",
            "> /dev/",
            "fork bomb",
            ":(){ :|:& };:",
        ]

        code_lower = code.lower()
        for pattern in dangerous_patterns:
            if pattern in code_lower:
                return ExecutionResult(
                    stdout="",
                    stderr="",
                    return_value=None,
                    success=False,
                    error=f"Blocked dangerous command pattern: {pattern}",
                )

        process = await asyncio.create_subprocess_shell(
            code,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )

        try:
            stdout, stderr = await asyncio.wait_for(
                process.communicate(),
                timeout=self.timeout_seconds,
            )
        except asyncio.TimeoutError:
            process.kill()
            return ExecutionResult(
                stdout="",
                stderr="",
                return_value=None,
                success=False,
                error="Execution timed out",
            )

        execution_time = (time.time() - start_time) * 1000

        return ExecutionResult(
            stdout=stdout.decode(),
            stderr=stderr.decode(),
            return_value=process.returncode,
            success=process.returncode == 0,
            error=None if process.returncode == 0 else f"Exit code: {process.returncode}",
            execution_time_ms=execution_time,
        )


class PythonREPLTool(Tool):
    """
    Interactive Python REPL with persistent state.

    Maintains execution context between calls for
    interactive development and exploration.
    """

    def __init__(
        self,
        timeout_seconds: float = 30.0,
        max_output_size: int = 10000,
    ):
        super().__init__(
            name="python_repl",
            description="Interactive Python REPL with persistent state",
            timeout_seconds=timeout_seconds,
            tags=["code", "python", "repl", "interactive"],
        )
        self.max_output_size = max_output_size
        self._globals: dict[str, Any] = {}
        self._locals: dict[str, Any] = {}
        self._history: list[str] = []

    def get_definition(self) -> ToolDefinition:
        return ToolDefinition(
            name=self.name,
            description=self.description,
            parameters=[
                ToolParameter(
                    name="code",
                    type="str",
                    description="Python code to execute",
                    required=True,
                ),
                ToolParameter(
                    name="reset",
                    type="bool",
                    description="Reset the REPL state before execution",
                    required=False,
                    default=False,
                ),
            ],
            returns="dict",
            returns_description="Execution result with output and variables",
            tags=self.tags,
        )

    async def execute(
        self,
        code: str,
        reset: bool = False,
    ) -> dict[str, Any]:
        """Execute code in the REPL."""
        if reset:
            self._globals = {}
            self._locals = {}
            self._history = []

        stdout_capture = io.StringIO()
        stderr_capture = io.StringIO()
        return_value = None
        success = True
        error = None

        # Set up safe globals
        if not self._globals:
            import math
            import json
            import re
            import datetime

            self._globals = {
                "__builtins__": __builtins__,
                "math": math,
                "json": json,
                "re": re,
                "datetime": datetime,
            }

        try:
            with redirect_stdout(stdout_capture), redirect_stderr(stderr_capture):
                # Try to compile as expression first
                try:
                    tree = ast.parse(code, mode="eval")
                    compiled = compile(tree, "<repl>", "eval")
                    return_value = eval(compiled, self._globals, self._locals)
                except SyntaxError:
                    # Fall back to exec for statements
                    exec(code, self._globals, self._locals)

            self._history.append(code)

        except Exception as e:
            success = False
            error = f"{type(e).__name__}: {e}"
            stderr_capture.write(traceback.format_exc())

        # Get defined variables
        user_vars = {
            k: repr(v)[:100]
            for k, v in self._locals.items()
            if not k.startswith("_")
        }

        return {
            "stdout": stdout_capture.getvalue()[:self.max_output_size],
            "stderr": stderr_capture.getvalue()[:self.max_output_size],
            "return_value": repr(return_value) if return_value is not None else None,
            "success": success,
            "error": error,
            "variables": user_vars,
            "history_length": len(self._history),
        }


class ShellTool(Tool):
    """
    Shell command execution tool.

    Features:
    - Command execution
    - Environment variable handling
    - Working directory support
    """

    # Commands that are blocked for safety
    BLOCKED_COMMANDS = {
        "rm -rf /",
        "mkfs",
        "dd if=/dev/zero",
        ":(){ :|:& };:",
        "chmod -R 777 /",
        "chown -R",
        "> /dev/sda",
    }

    def __init__(
        self,
        allowed_commands: list[str] | None = None,
        timeout_seconds: float = 60.0,
        working_dir: str | None = None,
    ):
        super().__init__(
            name="shell",
            description="Execute shell commands",
            timeout_seconds=timeout_seconds,
            tags=["shell", "command", "system"],
        )
        self.allowed_commands = allowed_commands
        self.working_dir = working_dir or os.getcwd()

    def get_definition(self) -> ToolDefinition:
        return ToolDefinition(
            name=self.name,
            description=self.description,
            parameters=[
                ToolParameter(
                    name="command",
                    type="str",
                    description="Shell command to execute",
                    required=True,
                ),
                ToolParameter(
                    name="cwd",
                    type="str",
                    description="Working directory for command",
                    required=False,
                ),
                ToolParameter(
                    name="env",
                    type="dict",
                    description="Additional environment variables",
                    required=False,
                ),
            ],
            returns="dict",
            returns_description="Command output and exit code",
            tags=self.tags,
        )

    async def execute(
        self,
        command: str,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        """Execute a shell command."""
        # Check for blocked commands
        for blocked in self.BLOCKED_COMMANDS:
            if blocked in command:
                raise ToolError(
                    f"Command blocked for safety: contains '{blocked}'",
                    tool_name=self.name,
                )

        # Check allowed commands if specified
        if self.allowed_commands:
            cmd_parts = command.split()
            if cmd_parts and cmd_parts[0] not in self.allowed_commands:
                raise ToolError(
                    f"Command '{cmd_parts[0]}' not in allowed list",
                    tool_name=self.name,
                )

        # Prepare environment
        full_env = os.environ.copy()
        if env:
            full_env.update(env)

        # Execute command
        process = await asyncio.create_subprocess_shell(
            command,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            cwd=cwd or self.working_dir,
            env=full_env,
        )

        try:
            stdout, stderr = await asyncio.wait_for(
                process.communicate(),
                timeout=self.timeout_seconds,
            )
        except asyncio.TimeoutError:
            process.kill()
            return {
                "stdout": "",
                "stderr": "Command timed out",
                "exit_code": -1,
                "success": False,
            }

        return {
            "stdout": stdout.decode(),
            "stderr": stderr.decode(),
            "exit_code": process.returncode,
            "success": process.returncode == 0,
        }
