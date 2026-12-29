from simba_core.agents.runner import AgentRunner
from simba_core.agents.tools import Tool, ToolRegistry, default_registry, evaluate_arithmetic


def test_calculator_and_converter():
    registry = default_registry()
    assert registry.invoke("calculator", {"expression": "17 * 6"})["result"] == 102
    assert registry.invoke("unit_converter", {"value": 1, "from": "km", "to": "m"})["result"] == 1000


def test_calculator_rejects_code_and_large_exponents():
    for expression in ("__import__('os').system('id')", "2 ** 1000"):
        try:
            evaluate_arithmetic(expression)
        except ValueError:
            pass
        else:
            raise AssertionError("unsafe expression accepted")


def test_unknown_tool_fails_closed():
    assert default_registry().invoke("shell", {})["error"] == "unknown_tool"


def test_agent_runner_tool_roundtrip_and_step_limit():
    responses = iter([{"tool_call": {"name": "calculator", "arguments": {"expression": "5+6"}}}, {"content": "11"}])
    result = AgentRunner(lambda _m: next(responses), default_registry(), 2).run("compute five plus six")
    assert result["content"] == "11" and result["trace"][0]["result"] == 11
    loop = AgentRunner(lambda _m: {"tool_call": {"name": "calculator", "arguments": {"expression": "1+1"}}}, default_registry(), 1)
    assert loop.run("compute")["status"] == "step_limit"


def test_duplicate_tool_registration_rejected():
    registry = ToolRegistry()
    registry.register(Tool("one", "test", lambda _a: 1))
    try:
        registry.register(Tool("one", "duplicate", lambda _a: 2))
    except ValueError:
        pass
    else:
        raise AssertionError("duplicate accepted")
