"""CLI entrypoint: `orchard run <workflow.yaml>` (or `python -m orchard run ...`)."""

import argparse
import sys

from orchard.compiler import run_workflow
from orchard.workflow import load_workflow


def main() -> None:
    parser = argparse.ArgumentParser(prog="orchard")
    subparsers = parser.add_subparsers(dest="command", required=True)

    run_parser = subparsers.add_parser("run", help="Run a workflow YAML file")
    run_parser.add_argument("path", help="Path to the workflow YAML file")

    args = parser.parse_args()

    if args.command == "run":
        workflow = load_workflow(args.path)
        print(f"Running '{workflow.name}'" + (f" -- {workflow.description}" if workflow.description else ""))
        outputs = run_workflow(workflow)
        print()
        for step_id, value in outputs.items():
            print(f"[{step_id}]")
            print(value)
            print()


if __name__ == "__main__":
    main()
