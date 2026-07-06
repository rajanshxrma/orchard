"""Renders `{{ step_id }}` / `{{ step_id.key }}` references against prior step outputs.

Uses Jinja2 (already a transitive dependency of langchain-core) rather than a
bespoke templating format -- it's already installed and handles dict/attribute
access for free.
"""

from __future__ import annotations

from typing import Any

from jinja2 import Environment, StrictUndefined

_env = Environment(undefined=StrictUndefined)


def render(value: Any, context: dict[str, Any]) -> Any:
    """Recursively render Jinja2 templates in strings, dict values, and list items."""
    if isinstance(value, str):
        return _env.from_string(value).render(**context)
    if isinstance(value, dict):
        return {k: render(v, context) for k, v in value.items()}
    if isinstance(value, list):
        return [render(v, context) for v in value]
    return value
