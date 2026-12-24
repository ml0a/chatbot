from agent.tools import calculate_expression


def run_tool(expression: str) -> str:
    """Invoke the LangChain StructuredTool using its public invoke interface."""
    return calculate_expression.invoke({"expression": expression})


def test_calculator_handles_basic_arithmetic() -> None:
    assert run_tool("(12 * 4) / 3") == "16"
    assert run_tool("2 ** 8") == "256"
    assert run_tool("-5 + 9") == "4"


def test_calculator_rejects_non_arithmetic_code() -> None:
    result = run_tool("__import__('os').getcwd()")
    assert result.startswith("Error:")


def test_calculator_limits_large_exponents() -> None:
    result = run_tool("2 ** 100")
    assert "Exponent magnitude" in result


def test_calculator_handles_division_by_zero() -> None:
    result = run_tool("10 / 0")
    assert result.startswith("Error:")
