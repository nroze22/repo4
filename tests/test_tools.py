"""Tests for tools."""

import pytest

from adk_agents.core.tools import (
    Tool,
    ToolDefinition,
    ToolParameter,
    ToolResult,
    ToolRegistry,
    tool,
)


class TestToolDecorator:
    """Tests for the @tool decorator."""

    def test_create_tool_from_function(self):
        """Test creating a tool from an async function."""
        @tool(name="test_tool", description="A test tool")
        async def test_func(query: str, limit: int = 10) -> str:
            return f"Result: {query}, limit={limit}"

        assert test_func.name == "test_tool"
        assert test_func.description == "A test tool"

    def test_tool_definition(self):
        """Test that tool definition is correctly generated."""
        @tool(name="search", description="Search for items")
        async def search(query: str, max_results: int = 5) -> list:
            return []

        definition = search.get_definition()

        assert definition.name == "search"
        assert len(definition.parameters) == 2
        assert definition.parameters[0].name == "query"
        assert definition.parameters[1].name == "max_results"

    @pytest.mark.asyncio
    async def test_tool_execution(self):
        """Test executing a tool."""
        @tool(name="echo")
        async def echo(message: str) -> str:
            return f"Echo: {message}"

        result = await echo(message="hello")

        assert result.success
        assert result.result == "Echo: hello"


class TestToolResult:
    """Tests for ToolResult."""

    def test_ok_result(self):
        """Test creating a successful result."""
        result = ToolResult.ok(
            tool_name="test",
            result="success",
            extra_info="metadata",
        )

        assert result.success
        assert result.result == "success"
        assert result.metadata["extra_info"] == "metadata"

    def test_fail_result(self):
        """Test creating a failed result."""
        result = ToolResult.fail(
            tool_name="test",
            error="Something went wrong",
        )

        assert not result.success
        assert result.error == "Something went wrong"


class TestToolRegistry:
    """Tests for ToolRegistry."""

    def test_register_tool(self):
        """Test registering a tool."""
        @tool(name="registered_tool", tags=["test"])
        async def my_tool() -> str:
            return "result"

        registry = ToolRegistry()
        registry.register(my_tool)

        assert "registered_tool" in registry.list_names()

    def test_get_tool(self):
        """Test getting a tool by name."""
        @tool(name="get_test")
        async def my_tool() -> str:
            return "result"

        registry = ToolRegistry()
        registry.register(my_tool)

        retrieved = registry.get("get_test")
        assert retrieved is not None
        assert retrieved.name == "get_test"

    def test_get_by_tag(self):
        """Test getting tools by tag."""
        @tool(name="tool1", tags=["category_a"])
        async def tool1() -> str:
            return ""

        @tool(name="tool2", tags=["category_a", "category_b"])
        async def tool2() -> str:
            return ""

        @tool(name="tool3", tags=["category_b"])
        async def tool3() -> str:
            return ""

        registry = ToolRegistry()
        registry.register(tool1)
        registry.register(tool2)
        registry.register(tool3)

        category_a_tools = registry.get_by_tag("category_a")
        assert len(category_a_tools) == 2

    @pytest.mark.asyncio
    async def test_execute_tool(self):
        """Test executing a tool through the registry."""
        @tool(name="exec_test")
        async def my_tool(value: int) -> int:
            return value * 2

        registry = ToolRegistry()
        registry.register(my_tool)

        result = await registry.execute("exec_test", value=5)

        assert result.success
        assert result.result == 10

    @pytest.mark.asyncio
    async def test_execute_many_parallel(self):
        """Test executing multiple tools in parallel."""
        @tool(name="double")
        async def double(x: int) -> int:
            return x * 2

        @tool(name="triple")
        async def triple(x: int) -> int:
            return x * 3

        registry = ToolRegistry()
        registry.register(double)
        registry.register(triple)

        results = await registry.execute_many([
            ("double", {"x": 5}),
            ("triple", {"x": 5}),
        ], parallel=True)

        assert len(results) == 2
        assert results[0].result == 10
        assert results[1].result == 15


class TestToolDefinition:
    """Tests for ToolDefinition."""

    def test_to_json_schema(self):
        """Test converting to JSON schema."""
        definition = ToolDefinition(
            name="test",
            description="A test tool",
            parameters=[
                ToolParameter(
                    name="query",
                    type="str",
                    description="Search query",
                    required=True,
                ),
                ToolParameter(
                    name="limit",
                    type="int",
                    description="Max results",
                    required=False,
                    default=10,
                ),
            ],
        )

        schema = definition.to_json_schema()

        assert schema["type"] == "object"
        assert "query" in schema["properties"]
        assert "limit" in schema["properties"]
        assert "query" in schema["required"]
        assert "limit" not in schema["required"]
