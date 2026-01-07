"""
Math and Statistics Tools for ADK Agents.

Tools for mathematical calculations and statistical analysis.
"""

from __future__ import annotations

import math
import statistics
from typing import Any

from adk_agents.core.tools import Tool, ToolDefinition, ToolParameter, ToolError


class CalculatorTool(Tool):
    """
    Advanced calculator supporting mathematical expressions.

    Features:
    - Basic arithmetic
    - Scientific functions
    - Expression evaluation
    - Unit conversions
    """

    SAFE_FUNCTIONS = {
        # Basic math
        "abs": abs,
        "round": round,
        "min": min,
        "max": max,
        "sum": sum,
        "pow": pow,
        # Math module functions
        "sqrt": math.sqrt,
        "log": math.log,
        "log10": math.log10,
        "log2": math.log2,
        "exp": math.exp,
        "sin": math.sin,
        "cos": math.cos,
        "tan": math.tan,
        "asin": math.asin,
        "acos": math.acos,
        "atan": math.atan,
        "atan2": math.atan2,
        "sinh": math.sinh,
        "cosh": math.cosh,
        "tanh": math.tanh,
        "degrees": math.degrees,
        "radians": math.radians,
        "floor": math.floor,
        "ceil": math.ceil,
        "factorial": math.factorial,
        "gcd": math.gcd,
        # Constants
        "pi": math.pi,
        "e": math.e,
        "tau": math.tau,
        "inf": math.inf,
    }

    def __init__(self, timeout_seconds: float = 10.0):
        super().__init__(
            name="calculator",
            description="Evaluate mathematical expressions and perform calculations",
            timeout_seconds=timeout_seconds,
            tags=["math", "calculator", "computation"],
        )

    def get_definition(self) -> ToolDefinition:
        return ToolDefinition(
            name=self.name,
            description=self.description,
            parameters=[
                ToolParameter(
                    name="expression",
                    type="str",
                    description="Mathematical expression to evaluate (e.g., '2 + 2', 'sqrt(16)', 'sin(pi/2)')",
                    required=True,
                ),
                ToolParameter(
                    name="precision",
                    type="int",
                    description="Number of decimal places for result",
                    required=False,
                    default=10,
                ),
            ],
            returns="dict",
            returns_description="Calculation result with step breakdown",
            tags=self.tags,
            examples=[
                {"expression": "2 + 2", "result": 4},
                {"expression": "sqrt(16) * 2", "result": 8.0},
                {"expression": "sin(pi/2)", "result": 1.0},
            ],
        )

    async def execute(
        self,
        expression: str,
        precision: int = 10,
    ) -> dict[str, Any]:
        """Evaluate a mathematical expression."""
        # Clean and validate expression
        cleaned = expression.strip()

        # Block potentially dangerous operations
        dangerous = ["import", "exec", "eval", "open", "file", "__", "globals", "locals"]
        for d in dangerous:
            if d in cleaned.lower():
                raise ToolError(f"Expression contains blocked keyword: {d}", tool_name=self.name)

        try:
            # Create safe evaluation context
            safe_dict = {"__builtins__": {}}
            safe_dict.update(self.SAFE_FUNCTIONS)

            result = eval(cleaned, safe_dict)

            # Format result
            if isinstance(result, float):
                if math.isinf(result):
                    formatted = "infinity" if result > 0 else "-infinity"
                elif math.isnan(result):
                    formatted = "undefined (NaN)"
                else:
                    formatted = round(result, precision)
            else:
                formatted = result

            return {
                "expression": cleaned,
                "result": formatted,
                "type": type(result).__name__,
            }

        except ZeroDivisionError:
            return {
                "expression": cleaned,
                "result": None,
                "error": "Division by zero",
            }
        except ValueError as e:
            return {
                "expression": cleaned,
                "result": None,
                "error": f"Math error: {e}",
            }
        except Exception as e:
            raise ToolError(f"Calculation error: {e}", tool_name=self.name)


class StatisticsTool(Tool):
    """
    Statistical analysis tool.

    Supports:
    - Descriptive statistics
    - Correlation analysis
    - Distribution analysis
    """

    def __init__(self, timeout_seconds: float = 30.0):
        super().__init__(
            name="statistics",
            description="Perform statistical analysis on numerical data",
            timeout_seconds=timeout_seconds,
            tags=["math", "statistics", "analysis"],
        )

    def get_definition(self) -> ToolDefinition:
        return ToolDefinition(
            name=self.name,
            description=self.description,
            parameters=[
                ToolParameter(
                    name="data",
                    type="list",
                    description="List of numerical values",
                    required=True,
                ),
                ToolParameter(
                    name="operation",
                    type="str",
                    description="Operation: 'describe', 'correlation', 'percentiles', 'histogram'",
                    required=False,
                    default="describe",
                    enum=["describe", "correlation", "percentiles", "histogram"],
                ),
                ToolParameter(
                    name="second_data",
                    type="list",
                    description="Second data set for correlation",
                    required=False,
                ),
                ToolParameter(
                    name="bins",
                    type="int",
                    description="Number of bins for histogram",
                    required=False,
                    default=10,
                ),
            ],
            returns="dict",
            returns_description="Statistical analysis results",
            tags=self.tags,
        )

    async def execute(
        self,
        data: list[float | int],
        operation: str = "describe",
        second_data: list[float | int] | None = None,
        bins: int = 10,
    ) -> dict[str, Any]:
        """Perform statistical analysis."""
        # Convert to float
        try:
            values = [float(x) for x in data]
        except (ValueError, TypeError) as e:
            raise ToolError(f"Invalid data: {e}", tool_name=self.name)

        if not values:
            raise ToolError("Data list is empty", tool_name=self.name)

        if operation == "describe":
            return self._describe(values)
        elif operation == "correlation":
            if not second_data:
                raise ToolError("Second data set required for correlation", tool_name=self.name)
            return self._correlation(values, second_data)
        elif operation == "percentiles":
            return self._percentiles(values)
        elif operation == "histogram":
            return self._histogram(values, bins)
        else:
            raise ToolError(f"Unknown operation: {operation}", tool_name=self.name)

    def _describe(self, values: list[float]) -> dict[str, Any]:
        """Calculate descriptive statistics."""
        n = len(values)
        sorted_values = sorted(values)

        result = {
            "count": n,
            "sum": sum(values),
            "mean": statistics.mean(values),
            "min": min(values),
            "max": max(values),
            "range": max(values) - min(values),
        }

        if n > 1:
            result["variance"] = statistics.variance(values)
            result["std_dev"] = statistics.stdev(values)
            result["median"] = statistics.median(values)

            # Mode (may raise StatisticsError if no unique mode)
            try:
                result["mode"] = statistics.mode(values)
            except statistics.StatisticsError:
                result["mode"] = None

            # Quartiles
            mid = n // 2
            if n % 2 == 0:
                result["q1"] = statistics.median(sorted_values[:mid])
                result["q3"] = statistics.median(sorted_values[mid:])
            else:
                result["q1"] = statistics.median(sorted_values[:mid])
                result["q3"] = statistics.median(sorted_values[mid + 1:])

            result["iqr"] = result["q3"] - result["q1"]

        return result

    def _correlation(
        self,
        x: list[float],
        y_data: list[float | int],
    ) -> dict[str, Any]:
        """Calculate correlation between two datasets."""
        try:
            y = [float(v) for v in y_data]
        except (ValueError, TypeError) as e:
            raise ToolError(f"Invalid second data: {e}", tool_name=self.name)

        if len(x) != len(y):
            raise ToolError(
                f"Data lengths must match: {len(x)} vs {len(y)}",
                tool_name=self.name,
            )

        n = len(x)
        if n < 2:
            raise ToolError("At least 2 data points required", tool_name=self.name)

        # Calculate Pearson correlation
        mean_x = sum(x) / n
        mean_y = sum(y) / n

        numerator = sum((x[i] - mean_x) * (y[i] - mean_y) for i in range(n))
        denom_x = math.sqrt(sum((xi - mean_x) ** 2 for xi in x))
        denom_y = math.sqrt(sum((yi - mean_y) ** 2 for yi in y))

        if denom_x == 0 or denom_y == 0:
            correlation = 0.0
        else:
            correlation = numerator / (denom_x * denom_y)

        # Calculate covariance
        covariance = numerator / (n - 1)

        # Interpretation
        if abs(correlation) > 0.7:
            strength = "strong"
        elif abs(correlation) > 0.4:
            strength = "moderate"
        elif abs(correlation) > 0.2:
            strength = "weak"
        else:
            strength = "very weak or none"

        direction = "positive" if correlation > 0 else "negative" if correlation < 0 else "no"

        return {
            "correlation": round(correlation, 6),
            "covariance": round(covariance, 6),
            "r_squared": round(correlation ** 2, 6),
            "interpretation": f"{strength} {direction} correlation",
            "n": n,
        }

    def _percentiles(self, values: list[float]) -> dict[str, Any]:
        """Calculate various percentiles."""
        sorted_values = sorted(values)
        n = len(sorted_values)

        def percentile(p: float) -> float:
            idx = (n - 1) * p / 100
            lower = int(idx)
            upper = min(lower + 1, n - 1)
            weight = idx - lower
            return sorted_values[lower] * (1 - weight) + sorted_values[upper] * weight

        percentiles = {
            f"p{p}": round(percentile(p), 6)
            for p in [1, 5, 10, 25, 50, 75, 90, 95, 99]
        }

        return {
            "percentiles": percentiles,
            "n": n,
        }

    def _histogram(self, values: list[float], bins: int) -> dict[str, Any]:
        """Create histogram data."""
        min_val = min(values)
        max_val = max(values)
        bin_width = (max_val - min_val) / bins if max_val != min_val else 1

        # Create bins
        histogram = []
        for i in range(bins):
            bin_start = min_val + i * bin_width
            bin_end = bin_start + bin_width

            count = sum(
                1 for v in values
                if (bin_start <= v < bin_end) or (i == bins - 1 and v == max_val)
            )

            histogram.append({
                "bin_start": round(bin_start, 4),
                "bin_end": round(bin_end, 4),
                "count": count,
                "frequency": round(count / len(values), 4),
            })

        return {
            "histogram": histogram,
            "bin_count": bins,
            "bin_width": round(bin_width, 4),
            "total_count": len(values),
        }
