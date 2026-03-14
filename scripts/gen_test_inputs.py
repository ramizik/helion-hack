#!/usr/bin/env python3
"""
Generates test or benchmark input files from task.yml for the eval harness.

Usage:
    python gen_test_inputs.py <problem_dir> <mode>
    mode: "test" or "benchmark"

Output: prints lines like "B: 1; T: 64; H: 2; K: 64; V: 64; seed: 4242" to stdout
"""
import sys
import yaml
from pathlib import Path


def main():
    if len(sys.argv) < 3:
        print("Usage: gen_test_inputs.py <problem_dir> <test|benchmark>", file=sys.stderr)
        sys.exit(1)

    problem_dir = Path(sys.argv[1])
    mode = sys.argv[2]

    task_yml = problem_dir / "task.yml"
    if not task_yml.exists():
        print(f"Error: {task_yml} not found", file=sys.stderr)
        sys.exit(1)

    with open(task_yml) as f:
        config = yaml.safe_load(f)

    # "test" mode uses "tests" key, "benchmark" mode uses "benchmarks" key
    key = "tests" if mode == "test" else "benchmarks"
    cases = config.get(key, [])

    if not cases:
        print(f"Error: no '{key}' found in {task_yml}", file=sys.stderr)
        sys.exit(1)

    # Output each case as semicolon-separated key: value pairs (eval.py format)
    for case in cases:
        parts = [f"{k}: {v}" for k, v in case.items()]
        print("; ".join(parts))


if __name__ == "__main__":
    main()
