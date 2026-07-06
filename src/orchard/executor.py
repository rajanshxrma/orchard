"""Runs a single step against an outputs context. Shared by the top-level graph
nodes and by `map` steps' inner per-item loop (which isn't a real LangGraph
fan-out -- see compiler.py for why that tradeoff was made).
"""

from __future__ import annotations

from typing import Any

from orchard.backends import get_backend
from orchard.templating import render
from orchard.tools import REGISTRY
from orchard.workflow import Step


def execute_step(step: Step, outputs: dict[str, Any]) -> Any:
    if step.type == "tool":
        if step.tool not in REGISTRY:
            raise ValueError(f"Unknown tool '{step.tool}' in step '{step.id}' (known: {sorted(REGISTRY)})")
        rendered_args = render(step.args, outputs)
        return REGISTRY[step.tool](**rendered_args)

    if step.type == "llm":
        prompt = render(step.prompt, outputs)
        backend = get_backend(step.backend, instructions=step.instructions)
        return backend.generate(prompt)

    if step.type == "branch":
        return _execute_branch(step, outputs)

    if step.type == "map":
        return _execute_map(step, outputs)

    raise ValueError(f"Unknown step type '{step.type}'")


def _execute_branch(step: Step, outputs: dict[str, Any]) -> str:
    prompt = render(step.prompt, outputs)
    backend = get_backend(step.backend, instructions=step.instructions)
    response = backend.generate(prompt).strip().lower()

    for label in step.routes:
        if label.lower() in response:
            return label

    if step.default:
        return step.default

    raise RuntimeError(
        f"Branch step '{step.id}' got a response ('{response}') that didn't match any "
        f"route ({sorted(step.routes)}) and no 'default' was set."
    )


def _execute_map(step: Step, outputs: dict[str, Any]) -> list[Any]:
    resolved = render(step.over, outputs)
    if isinstance(resolved, str):
        items = [line for line in resolved.splitlines() if line.strip()]
    else:
        items = list(resolved)

    results = []
    for item in items:
        local_outputs = dict(outputs)
        local_outputs[step.item_var] = item
        last_result = None
        for nested_step in step.steps:
            last_result = execute_step(nested_step, local_outputs)
            local_outputs[nested_step.id] = last_result
        results.append(last_result)
    return results
