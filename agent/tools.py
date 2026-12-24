"""Custom tools used by the agent.

The calculator is intentionally implemented with Python's AST module rather than
``eval`` so that the example is safe to expose as an agent tool.
"""

from __future__ import annotations

import ast
import math
import operator
from typing import Callable

from langchain.tools import tool


_BINARY_OPERATORS: dict[type[ast.operator], Callable[[float, float], float]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY_OPERATORS: dict[type[ast.unaryop], Callable[[float], float]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}


def _evaluate_node(node: ast.AST) -> float:
    """Evaluate a restricted arithmetic expression node."""
    if isinstance(node, ast.Expression):
        return _evaluate_node(node.body)

    if (
        isinstance(node, ast.Constant)
        and isinstance(node.value, (int, float))
        and not isinstance(node.value, bool)
    ):
        return float(node.value)

    if isinstance(node, ast.BinOp) and type(node.op) in _BINARY_OPERATORS:
        left = _evaluate_node(node.left)
        right = _evaluate_node(node.right)

        # Keep exponentiation bounded to reduce the risk of expensive expressions.
        if isinstance(node.op, ast.Pow) and abs(right) > 10:
            raise ValueError("Exponent magnitude must be 10 or less.")

        result = _BINARY_OPERATORS[type(node.op)](left, right)
        if not isinstance(result, (int, float)):
            raise ValueError("Complex numbers are not supported.")
        if not math.isfinite(result) or abs(result) > 1e100:
            raise ValueError("The result is outside the supported numeric range.")
        return result

    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPERATORS:
        return _UNARY_OPERATORS[type(node.op)](_evaluate_node(node.operand))

    raise ValueError("Only basic arithmetic is allowed: numbers, +, -, *, /, //, %, **.")


@tool
def calculate_expression(expression: str) -> str:
    """Calculate a basic arithmetic expression accurately.

    Use this for arithmetic such as '(12 * 4) / 3' or '2 ** 8'.
    Only numbers, parentheses, +, -, *, /, //, %, and ** are supported.
    """
    if not isinstance(expression, str) or not expression.strip():
        return "Error: expression must be a non-empty string."
    if len(expression) > 120:
        return "Error: expression is too long."

    try:
        tree = ast.parse(expression, mode="eval")
        if sum(1 for _ in ast.walk(tree)) > 40:
            return "Error: expression is too complex."
        result = _evaluate_node(tree)
        if result.is_integer():
            return str(int(result))
        return str(result)
    except (SyntaxError, ValueError, ZeroDivisionError, OverflowError, TypeError) as exc:
        return f"Error: {exc}"
