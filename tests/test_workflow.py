"""Pure YAML parsing/validation tests -- no device calls, fast."""

import pytest

from orchard.workflow import load_workflow


def _write(tmp_path, text):
    path = tmp_path / "wf.yaml"
    path.write_text(text)
    return path


def test_loads_minimal_llm_workflow(tmp_path):
    path = _write(
        tmp_path,
        """
        name: test
        steps:
          - id: a
            type: llm
            backend: mlx
            prompt: "hi"
        """,
    )
    wf = load_workflow(path)
    assert wf.name == "test"
    assert len(wf.steps) == 1
    assert wf.steps[0].backend == "mlx"


def test_rejects_invalid_step_type(tmp_path):
    path = _write(
        tmp_path,
        """
        name: test
        steps:
          - id: a
            type: not_a_real_type
        """,
    )
    with pytest.raises(ValueError, match="invalid type"):
        load_workflow(path)


def test_rejects_duplicate_step_ids(tmp_path):
    path = _write(
        tmp_path,
        """
        name: test
        steps:
          - id: a
            type: llm
            backend: mlx
            prompt: "hi"
          - id: a
            type: llm
            backend: mlx
            prompt: "hi again"
        """,
    )
    with pytest.raises(ValueError, match="Duplicate step id"):
        load_workflow(path)


def test_rejects_branch_routing_to_unknown_step(tmp_path):
    path = _write(
        tmp_path,
        """
        name: test
        steps:
          - id: decide
            type: branch
            backend: afm
            prompt: "pick one"
            routes:
              yes: nowhere
        """,
    )
    with pytest.raises(ValueError, match="unknown step id"):
        load_workflow(path)


def test_rejects_branch_nested_inside_map(tmp_path):
    path = _write(
        tmp_path,
        """
        name: test
        steps:
          - id: m
            type: map
            over: "{{ nothing }}"
            steps:
              - id: nested_branch
                type: branch
                backend: afm
                prompt: "pick"
                routes:
                  a: m
        """,
    )
    with pytest.raises(ValueError, match="branch requires real graph conditional edges"):
        load_workflow(path)


def test_rejects_empty_file(tmp_path):
    path = _write(tmp_path, "")
    with pytest.raises(ValueError, match="must be a YAML mapping"):
        load_workflow(path)


def test_rejects_non_mapping_document(tmp_path):
    path = _write(tmp_path, "- just\n- a\n- list\n")
    with pytest.raises(ValueError, match="must be a YAML mapping"):
        load_workflow(path)


def test_rejects_non_mapping_step(tmp_path):
    path = _write(
        tmp_path,
        """
        name: test
        steps:
          - just a string
        """,
    )
    with pytest.raises(ValueError, match="must be a mapping"):
        load_workflow(path)


def test_rejects_scalar_steps(tmp_path):
    path = _write(tmp_path, "name: test\nsteps: 5\n")
    with pytest.raises(ValueError, match="'steps' must be a list"):
        load_workflow(path)


def test_rejects_non_mapping_routes(tmp_path):
    path = _write(
        tmp_path,
        """
        name: test
        steps:
          - id: b
            type: branch
            prompt: "pick"
            routes: not-a-mapping
        """,
    )
    with pytest.raises(ValueError, match="'routes' must be a mapping"):
        load_workflow(path)


def test_rejects_scalar_map_steps(tmp_path):
    path = _write(
        tmp_path,
        """
        name: test
        steps:
          - id: m
            type: map
            over: "{{ xs }}"
            steps: 3
        """,
    )
    with pytest.raises(ValueError, match="'steps' must be a list"):
        load_workflow(path)
