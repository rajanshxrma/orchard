# orchard

An on-device agentic workflow engine for macOS. Declarative YAML pipelines, compiled to a [LangGraph](https://github.com/langchain-ai/langgraph) graph, running entirely on Apple's on-device models -- no cloud calls, no API key.

![demo](assets/demo.gif)

```yaml
name: file-summary-email
steps:
  - id: find_file
    type: tool
    tool: search_files
    args: { query: "resume", limit: 1 }

  - id: summarize
    type: llm
    backend: mlx
    prompt: "Summarize this file based on its name: {{ find_file }}"

  - id: draft
    type: tool
    tool: draft_email
    args: { to: "you@example.com", subject: "summary", body: "{{ summarize }}" }
```

```
orchard run examples/file_summary_email.yaml
```

This is the third piece of a small on-device stack: [langchain-apple-foundation-models](https://github.com/rajanshxrma/langchain-apple-foundation-models) (the model provider) → [private-agent](https://github.com/rajanshxrma/private-agent) (a single agent with tools) → **orchard** (multi-step orchestration across those same tools, with model-decided routing between them).

## Why not just use Shortcuts?

Shortcuts got a "Use Model" action at WWDC25 -- a single on-device model call inside an automation is already a built-in macOS feature. orchard isn't trying to rebuild that. The actual gap it fills is **agentic orchestration**: a model that decides *which branch* of a workflow to take, hybrid routing between two different on-device backends based on what each step needs, and a `map` step that fans a tool's output back out into per-item model calls -- expressed as code/YAML, not a GUI automation.

## Install

```
pip install -e .
orchard run examples/smart_reminder.yaml
```

Requires macOS 26+ with Apple Intelligence enabled, Apple Silicon.

## Step types

| Type | What it does |
|---|---|
| `tool` | Calls a Python tool function (file search, calendar, reminders, mail) with templated args |
| `llm` | Calls an on-device backend (`afm` or `mlx`) with a templated prompt |
| `branch` | An on-device model picks a label; execution routes to that label's target step and nowhere else |
| `map` | Fans a resolved list out into a per-item sub-pipeline, collecting each item's last step output |

Every `{{ step_id }}` in a prompt or tool arg is a [Jinja2](https://jinja.palletsprojects.com/) reference to an earlier step's output, resolved via a real template engine (not a bespoke string-replace).

### Backends: why two, and when each runs

| Backend | Measured latency | Use it for |
|---|---|---|
| `afm` -- Apple Foundation Models via `langchain-apple-foundation-models` | 6.58s median (20-call sample, short prompt) | Steps that need real tool-calling or a model whose behavior orchard's own `private-agent` already validated |
| `mlx` -- local `Llama-3.2-3B-Instruct-4bit` | 1.34s median (10-call sample, 50 tokens) | Plain generate/summarize/classify/label steps where speed matters more than tool access |

Both numbers come from `private-agent`'s benchmark run (same M1/16GB hardware, same underlying model calls) -- see [Benchmarks](#benchmarks).

## Architecture

```mermaid
flowchart LR
    YAML["workflow.yaml"] --> Parse["workflow.py<br/>parse + validate"]
    Parse --> Compile["compiler.py<br/>build LangGraph StateGraph"]
    Compile --> Graph["compiled graph"]

    Graph --> Tool["tool node<br/>calls a Python function"]
    Graph --> LLM["llm node<br/>afm or mlx backend"]
    Graph --> Branch["branch node<br/>model picks a route label"]
    Graph --> Map["map node<br/>Python loop over resolved list"]

    Branch -->|"router reads the label back"| Next["next node via routes"]
```

Every node reads and writes a single `outputs` dict keyed by step id -- the state LangGraph threads through the graph. `execute_step()` in `executor.py` is the one place that knows how to run each step type; the compiler just wires nodes and edges around it.

### A real wiring bug this project found

The first version of the branch-routing compiler chained every step to "whatever comes next in the YAML list," full stop. A branch that routed to two terminal alternatives sitting next to each other in the file -- `mammal_path` then `reptile_path` -- ran **both** of them: the branch correctly picked `mammal_path`, but the sequential auto-wiring also connected `mammal_path -> reptile_path` because they were adjacent in the list, regardless of the branch's decision.

Fixed by separating steps into a "spine" (the default sequential chain) and "branch targets" (steps only reachable via some branch's `routes`), and giving each branch target its own resume point -- whatever follows its owning branch in the spine, not whatever happens to sit next to it in the file. `tests/test_engine.py::test_branch_only_executes_the_chosen_path` is a regression test for exactly this.

### map is a loop, not a native LangGraph fan-out

`map` steps run their inner pipeline in a plain Python `for` loop inside a single graph node, rather than using LangGraph's `Send`/parallel-branch primitives. This was a deliberate scope call: both backends here are single in-process model instances (one MLX model loaded once, one AFM session), so "parallel" branches would still serialize on the model itself -- a native fan-out would add real complexity for no real concurrency gain on this hardware.

## Benchmarks

| Backend | Median | Mean | Range | Sample |
|---|---|---|---|---|
| Apple on-device Foundation Model (`afm`) | 6.58s | 6.29s | 3.52s - 6.78s | 20 calls, short prompt |
| MLX local (`Llama-3.2-3B-Instruct-4bit`) (`mlx`) | 1.34s | 1.40s | 1.27s - 1.68s | 10 calls, 50 tokens |

Same hardware and methodology as `private-agent`'s benchmarks (M1, 16GB RAM) -- reused here because the underlying model calls are identical, not re-measured redundantly.

## Known limitations (found by actually testing this, not guessed)

- **AppleScript string interpolation needed real escaping.** An `llm` step's output fed into `draft_email`'s body contained a literal `"` character (the model naturally quoted the filename in its answer), which broke the generated AppleScript with a syntax error. Fixed with a shared `escape()` helper applied to every free-text field across the calendar/reminders/mail tools -- ported from `private-agent`, this bug didn't exist there because its tests never happened to generate a quote character.
- **Branch targets shared by more than one branch pick the first branch's resume point.** If two different `branch` steps route to the same target step id, that step's single outgoing edge is decided by whichever branch references it first in the YAML -- not a problem for workflows where each target belongs to one branch (all three examples here), but a real constraint worth knowing before writing a more tangled workflow.
- **`map`'s inner steps can't be `branch`.** Branch routing needs real LangGraph conditional edges; a `map` step's body is a plain Python loop, so nesting a branch inside it isn't supported (raises a clear error at load time rather than silently doing the wrong thing).
- **No multi-turn state across steps.** Each `llm`/`branch` step is a fresh single-turn call to its backend -- a workflow can pass prior outputs forward via templating, but there's no shared conversation history the way a single agent session has one.
- **No CLI parameters into a workflow yet.** Workflows are fully self-contained YAML; there's no `--var key=value` for overriding a step's args at run time. All three example workflows hardcode their inputs for that reason.

## License

MIT
