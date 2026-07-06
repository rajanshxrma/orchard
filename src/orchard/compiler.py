"""Compiles a parsed Workflow into a runnable LangGraph graph.

Wiring rules:
- A step reachable only via some branch's `routes`/`default` is a "branch target",
  not part of the main sequential chain (the "spine"). The spine is every step
  NOT used as a branch target, in YAML order; spine steps chain spine[i] -> spine[i+1],
  last spine step -> END.
- A `branch` step's node writes its resolved route label into outputs[step.id], and
  a router function reads that value back to pick the next node via `routes`
  (+ optional `default`) -- no automatic spine edge leaves a branch step.
- A branch target step's own outgoing edge resumes the spine at whatever follows
  its originating branch step -- e.g. two terminal alternatives (mammal_path,
  reptile_path) both after a branch that's last in the spine both go straight to
  END, rather than accidentally chaining into each other because they happen to
  sit next to each other in the YAML list. If more than one branch targets the
  same step id, the first branch (in YAML order) that references it decides
  where it resumes -- a known limitation, not expected to matter for workflows
  where each branch target is only used by one branch.
- `map` steps are a single graph node whose body runs a plain Python loop internally
  (see executor.py) rather than a native LangGraph fan-out/Send. That's a deliberate
  MVP simplification: real parallel fan-out would need per-item graph state most of
  this project's on-device backends can't actually exploit anyway (both backends
  are single in-process model instances, so "parallel" steps would still serialize
  on the model itself).
"""

from __future__ import annotations

from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph

from orchard.executor import execute_step
from orchard.workflow import Step, Workflow


class WorkflowState(TypedDict):
    outputs: dict[str, Any]


def _make_node(step: Step):
    def node(state: WorkflowState) -> dict[str, Any]:
        result = execute_step(step, state["outputs"])
        new_outputs = dict(state["outputs"])
        new_outputs[step.id] = result
        return {"outputs": new_outputs}

    return node


def _make_router(step: Step):
    path_map = {label: (END if target == "END" else target) for label, target in step.routes.items()}
    if step.default:
        path_map["__default__"] = END if step.default == "END" else step.default

    def router(state: WorkflowState) -> str:
        label = state["outputs"][step.id]
        return label if label in step.routes else "__default__"

    return router, path_map


def _branch_targets_and_owners(workflow: Workflow) -> dict[str, Step]:
    """Maps each branch-target step id to the (first, in YAML order) branch Step that owns it."""
    owners: dict[str, Step] = {}
    for step in workflow.steps:
        if step.type != "branch":
            continue
        targets = list(step.routes.values()) + ([step.default] if step.default else [])
        for target in targets:
            if target != "END" and target not in owners:
                owners[target] = step
    return owners


def build_graph(workflow: Workflow):
    graph = StateGraph(WorkflowState)

    for step in workflow.steps:
        graph.add_node(step.id, _make_node(step))

    target_owners = _branch_targets_and_owners(workflow)
    spine = [s for s in workflow.steps if s.id not in target_owners]
    if not spine or spine[0].id != workflow.steps[0].id:
        raise ValueError(
            "The first step in a workflow can't be a branch target -- "
            "it needs to be reachable directly from the start."
        )

    spine_next = {s.id: (spine[i + 1].id if i + 1 < len(spine) else END) for i, s in enumerate(spine)}

    graph.add_edge(START, spine[0].id)

    for step in workflow.steps:
        if step.type == "branch":
            router, path_map = _make_router(step)
            graph.add_conditional_edges(step.id, router, path_map)
        elif step.id in target_owners:
            owning_branch = target_owners[step.id]
            graph.add_edge(step.id, spine_next[owning_branch.id])
        else:
            graph.add_edge(step.id, spine_next[step.id])

    return graph.compile()


def run_workflow(workflow: Workflow) -> dict[str, Any]:
    app = build_graph(workflow)
    final_state = app.invoke({"outputs": {}})
    return final_state["outputs"]
