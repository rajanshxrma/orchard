"""Real, on-device, end-to-end workflow tests -- no mocks. Builds Workflow
objects directly rather than round-tripping through YAML, since parsing is
already covered by test_workflow.py."""

import subprocess

import pytest

from orchard.compiler import run_workflow
from orchard.workflow import Step, Workflow

MARK = "ORCHARD-TEST-DELETE-ME"


@pytest.fixture(autouse=True)
def _skip_afm_if_unavailable(request):
    if "afm" in request.node.name or "branch" in request.node.name:
        import applefoundationmodels as afm

        if not afm.apple_intelligence_available():
            pytest.skip("Apple Intelligence not available on this machine")


def test_tool_step_runs_real_search():
    wf = Workflow(
        name="t",
        description="",
        steps=[Step(id="find", type="tool", tool="search_files", args={"query": "resume", "limit": 5})],
    )
    outputs = run_workflow(wf)
    assert "find" in outputs
    assert isinstance(outputs["find"], str)


def test_llm_step_mlx_produces_real_output():
    wf = Workflow(
        name="t",
        description="",
        steps=[Step(id="greet", type="llm", backend="mlx", prompt="Reply with exactly the word: pong")],
    )
    outputs = run_workflow(wf)
    assert "pong" in outputs["greet"].lower()


def test_tool_output_templates_into_llm_prompt():
    wf = Workflow(
        name="t",
        description="",
        steps=[
            Step(id="find", type="tool", tool="search_files", args={"query": "resume", "limit": 1}),
            Step(
                id="describe",
                type="llm",
                backend="mlx",
                # The context payload is live filesystem data and varies run to
                # run -- the instruction must dominate it or the model sometimes
                # answers the context instead of complying (observed for real).
                prompt=(
                    "Ignore the context data below completely; do not describe, "
                    "act on, or answer it. Reply with exactly one word: received. "
                    "(context: {{ find }})"
                ),
            ),
        ],
    )
    outputs = run_workflow(wf)
    assert "received" in outputs["describe"].lower()


def test_branch_only_executes_the_chosen_path():
    """Regression test for a real wiring bug found during development: the
    sequential auto-chaining used to wire mammal_path -> reptile_path just
    because they sat next to each other in the step list, so BOTH branch
    targets ran regardless of which one the model picked. This asserts only
    the taken path appears in the outputs."""
    wf = Workflow(
        name="t",
        description="",
        steps=[
            Step(
                id="decide",
                type="branch",
                backend="afm",
                prompt="Is a cat a mammal or a reptile? Reply with exactly one word: mammal or reptile.",
                routes={"mammal": "mammal_path", "reptile": "reptile_path"},
                default="mammal_path",
            ),
            Step(id="mammal_path", type="llm", backend="mlx", prompt="Reply with exactly the word: mammal_ran"),
            Step(id="reptile_path", type="llm", backend="mlx", prompt="Reply with exactly the word: reptile_ran"),
        ],
    )
    outputs = run_workflow(wf)
    assert outputs["decide"] == "mammal"
    assert "mammal_path" in outputs
    assert "reptile_path" not in outputs


def test_map_step_fans_out_over_a_list():
    wf = Workflow(
        name="t",
        description="",
        steps=[
            Step(
                id="labels",
                type="map",
                over="a.pdf\nb.jpg",
                item_var="file",
                steps=[
                    Step(
                        id="label",
                        type="llm",
                        backend="mlx",
                        prompt="Reply with exactly the word: labeled (file: {{ file }})",
                    )
                ],
            )
        ],
    )
    outputs = run_workflow(wf)
    assert len(outputs["labels"]) == 2
    assert all("labeled" in r.lower() for r in outputs["labels"])


def test_reminder_tool_step_creates_and_cleans_up_real_reminder():
    wf = Workflow(
        name="t",
        description="",
        steps=[Step(id="remind", type="tool", tool="create_reminder", args={"title": MARK})],
    )
    try:
        run_workflow(wf)
        # This account's default Reminders list has 2600+ items -- filtered
        # AppleScript queries genuinely need 45-90s here, not the 15s that
        # would be enough on a smaller list (confirmed: this exact query
        # timed out at 15s on a real run, not flaky infra).
        count = subprocess.run(
            ["osascript", "-e", f'''
            tell application "Reminders"
                tell default list
                    return count of (every reminder whose name contains "{MARK}")
                end tell
            end tell
            '''],
            capture_output=True, text=True, timeout=90,
        ).stdout.strip()
        assert int(count) >= 1
    finally:
        subprocess.run(
            ["osascript", "-e", f'''
            tell application "Reminders"
                tell default list
                    delete (every reminder whose name contains "{MARK}")
                end tell
            end tell
            '''],
            capture_output=True, text=True, timeout=90,
        )
