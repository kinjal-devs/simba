# M8 — Agent & Tool Intelligence

M8 adds a bounded local agent loop backed by an explicit tool allow-list. The default tools are a deterministic arithmetic calculator and a unit converter. The calculator parses a strict arithmetic AST allow-list; it does not execute Python, shell commands, or arbitrary model-generated code.

## Contracts

- ToolRegistry registers named functions and refuses duplicate or unknown tool names.
- AgentRunner accepts a model callback and a registry, validates tool-call structure, records tool results, and stops after a configured maximum number of steps.
- The default registry exposes only calculator and unit_converter.
- Task-sliced evaluation summaries report scores only for supplied, pre-scored examples; they do not certify general reasoning or coding ability.

## Safety and limitations

Tool execution is local and allow-listed. Unexpected exceptions are allowed to surface for debugging rather than being silently swallowed. No shell, arbitrary code execution, filesystem access, remote tools, or paid API is included. A production agent still needs a model adapter that emits the documented tool-call structure and explicit application-level permission checks for any future side-effecting tools.

## Test

Run: python -m pytest tests/test_agents.py tests/test_advanced_eval.py -q
