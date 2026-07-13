"""YAML workflow parsing and validation.

A workflow is a flat, ordered list of steps. Steps run in list order unless a
`branch` step's `routes` redirect control elsewhere -- see compiler.py for how
that wiring works and its one real constraint (branch targets must not also
be reachable as the next sequential step).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import yaml

VALID_TYPES = {"tool", "llm", "branch", "map"}
VALID_BACKENDS = {"afm", "mlx"}


@dataclass
class Step:
    id: str
    type: str
    # tool
    tool: Optional[str] = None
    args: dict[str, Any] = field(default_factory=dict)
    # llm / branch
    backend: Optional[str] = None
    instructions: Optional[str] = None
    prompt: Optional[str] = None
    # branch
    routes: dict[str, str] = field(default_factory=dict)
    default: Optional[str] = None
    # map
    over: Optional[str] = None
    item_var: Optional[str] = None
    steps: list["Step"] = field(default_factory=list)


@dataclass
class Workflow:
    name: str
    description: str
    steps: list[Step]


def _parse_step(raw: dict[str, Any], where: str) -> Step:
    if not isinstance(raw, dict):
        raise ValueError(f"Step in {where} must be a mapping, got {type(raw).__name__}")
    if "id" not in raw:
        raise ValueError(f"Step in {where} is missing required field 'id'")
    if "type" not in raw:
        raise ValueError(f"Step '{raw['id']}' is missing required field 'type'")
    if raw["type"] not in VALID_TYPES:
        raise ValueError(f"Step '{raw['id']}' has invalid type '{raw['type']}' (expected one of {VALID_TYPES})")

    step = Step(id=raw["id"], type=raw["type"])

    if step.type == "tool":
        if "tool" not in raw:
            raise ValueError(f"Tool step '{step.id}' is missing required field 'tool'")
        step.tool = raw["tool"]
        step.args = raw.get("args", {})

    elif step.type == "llm":
        if "prompt" not in raw:
            raise ValueError(f"LLM step '{step.id}' is missing required field 'prompt'")
        step.backend = raw.get("backend", "afm")
        if step.backend not in VALID_BACKENDS:
            raise ValueError(f"LLM step '{step.id}' has invalid backend '{step.backend}'")
        step.prompt = raw["prompt"]
        step.instructions = raw.get("instructions")

    elif step.type == "branch":
        if "prompt" not in raw:
            raise ValueError(f"Branch step '{step.id}' is missing required field 'prompt'")
        if "routes" not in raw or not raw["routes"]:
            raise ValueError(f"Branch step '{step.id}' is missing required field 'routes'")
        if not isinstance(raw["routes"], dict):
            raise ValueError(f"Branch step '{step.id}' field 'routes' must be a mapping of choice to step id")
        step.backend = raw.get("backend", "afm")
        step.prompt = raw["prompt"]
        step.instructions = raw.get("instructions")
        step.routes = raw["routes"]
        step.default = raw.get("default")

    elif step.type == "map":
        if "over" not in raw:
            raise ValueError(f"Map step '{step.id}' is missing required field 'over'")
        if "steps" not in raw or not raw["steps"]:
            raise ValueError(f"Map step '{step.id}' is missing required field 'steps'")
        if not isinstance(raw["steps"], list):
            raise ValueError(f"Map step '{step.id}' field 'steps' must be a list")
        step.over = raw["over"]
        step.item_var = raw.get("item_var", "item")
        step.steps = [_parse_step(s, f"map step '{step.id}'") for s in raw["steps"]]
        for nested in step.steps:
            if nested.type == "branch":
                raise ValueError(
                    f"Map step '{step.id}' contains a branch step ('{nested.id}') -- "
                    "branch requires real graph conditional edges and isn't supported inside a map's inner loop."
                )

    return step


def load_workflow(path: str | Path) -> Workflow:
    raw = yaml.safe_load(Path(path).read_text())
    if not isinstance(raw, dict):
        raise ValueError("Workflow file must be a YAML mapping with top-level 'name' and 'steps'")
    if "name" not in raw:
        raise ValueError("Workflow is missing required top-level field 'name'")
    if "steps" not in raw or not raw["steps"]:
        raise ValueError("Workflow is missing required top-level field 'steps'")
    if not isinstance(raw["steps"], list):
        raise ValueError("Workflow field 'steps' must be a list")

    steps = [_parse_step(s, "workflow") for s in raw["steps"]]

    seen_ids = set()
    for step in steps:
        if step.id in seen_ids:
            raise ValueError(f"Duplicate step id '{step.id}'")
        seen_ids.add(step.id)

    for step in steps:
        if step.type == "branch":
            for target in step.routes.values():
                if target != "END" and target not in seen_ids:
                    raise ValueError(f"Branch step '{step.id}' routes to unknown step id '{target}'")
            if step.default and step.default != "END" and step.default not in seen_ids:
                raise ValueError(f"Branch step '{step.id}' default routes to unknown step id '{step.default}'")

    return Workflow(name=raw["name"], description=raw.get("description", ""), steps=steps)
