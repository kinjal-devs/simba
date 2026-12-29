"""Safe deterministic tools: no eval, shell, filesystem, or network access."""
from __future__ import annotations

import ast
import math
from dataclasses import dataclass
from typing import Any, Callable


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    handler: Callable[[dict[str, Any]], Any]


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}

    def register(self, tool: Tool) -> None:
        if not tool.name or not tool.name.replace("_", "").isalnum():
            raise ValueError("tool name must be a simple identifier")
        if tool.name in self._tools:
            raise ValueError(f"tool already registered: {tool.name}")
        self._tools[tool.name] = tool

    def describe(self) -> list[dict[str, str]]:
        return [{"name": t.name, "description": t.description} for t in self._tools.values()]

    def invoke(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        if name not in self._tools:
            return {"ok": False, "error": "unknown_tool", "tool": name}
        if not isinstance(arguments, dict):
            return {"ok": False, "error": "arguments_must_be_object", "tool": name}
        try:
            return {"ok": True, "tool": name, "result": self._tools[name].handler(arguments)}
        except (ValueError, TypeError, ZeroDivisionError, OverflowError) as exc:
            return {"ok": False, "tool": name, "error": "invalid_arguments", "detail": str(exc)[:240]}
        except Exception:
            return {"ok": False, "tool": name, "error": "tool_failure"}


def evaluate_arithmetic(expression: str) -> int | float:
    if not isinstance(expression, str) or not expression or len(expression) > 256:
        raise ValueError("expression must contain 1..256 characters")
    try:
        root = ast.parse(expression, mode="eval")
    except SyntaxError as exc:
        raise ValueError("invalid arithmetic expression") from exc
    if len(list(ast.walk(root))) > 64:
        raise ValueError("expression is too complex")

    def visit(node: ast.AST) -> int | float:
        if isinstance(node, ast.Expression):
            return visit(node.body)
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            if abs(node.value) > 1e100:
                raise ValueError("numeric literal out of range")
            return node.value
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            value = visit(node.operand)
            return value if isinstance(node.op, ast.UAdd) else -value
        if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv, ast.Mod, ast.Pow)):
            left, right = visit(node.left), visit(node.right)
            if isinstance(node.op, ast.Pow) and abs(right) > 12:
                raise ValueError("exponent exceeds limit")
            ops = {ast.Add: lambda: left + right, ast.Sub: lambda: left - right,
                   ast.Mult: lambda: left * right, ast.Div: lambda: left / right,
                   ast.FloorDiv: lambda: left // right, ast.Mod: lambda: left % right,
                   ast.Pow: lambda: left ** right}
            result = ops[type(node.op)]()
            if not math.isfinite(float(result)) or abs(result) > 1e100:
                raise ValueError("result out of range")
            return result
        raise ValueError("only numeric constants and basic arithmetic are allowed")

    return visit(root)


def calculator_tool(arguments: dict[str, Any]) -> int | float:
    expression = arguments.get("expression")
    if not isinstance(expression, str):
        raise TypeError("expression must be a string")
    return evaluate_arithmetic(expression)


_UNITS = {"m": ("length", 1.0), "km": ("length", 1000.0), "cm": ("length", .01),
          "mm": ("length", .001), "mi": ("length", 1609.344), "kg": ("mass", 1.0),
          "g": ("mass", .001), "lb": ("mass", .45359237), "s": ("time", 1.0),
          "min": ("time", 60.0), "h": ("time", 3600.0)}


def unit_converter_tool(arguments: dict[str, Any]) -> float:
    value, source, target = arguments.get("value"), arguments.get("from"), arguments.get("to")
    if type(value) not in (int, float) or not math.isfinite(float(value)):
        raise ValueError("value must be finite")
    if source not in _UNITS or target not in _UNITS:
        raise ValueError("unsupported unit")
    source_kind, source_scale = _UNITS[source]
    target_kind, target_scale = _UNITS[target]
    if source_kind != target_kind:
        raise ValueError("units belong to different dimensions")
    return float(value) * source_scale / target_scale


def default_registry() -> ToolRegistry:
    registry = ToolRegistry()
    registry.register(Tool("calculator", "Evaluate bounded basic arithmetic.", calculator_tool))
    registry.register(Tool("unit_converter", "Convert supported length, mass, and time units.", unit_converter_tool))
    return registry
