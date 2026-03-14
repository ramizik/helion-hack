#!/usr/bin/env python3
"""
Quick local correctness check — runs directly without the Popcorn eval harness.
Faster feedback loop: imports reference + submission, runs one test case, prints result.

Usage:
    python scripts/quick_check.py <problem> [test_index]

Examples:
    python scripts/quick_check.py fp8_quant          # Run all test cases
    python scripts/quick_check.py chunk_fwd_h 0      # Run only test case 0
    python scripts/quick_check.py all                 # Run all problems
"""
import sys
import os
import importlib
import yaml
import time
from pathlib import Path

# Map short names to directory names
PROBLEM_DIRS = {
    "fp8_quant": "fp8_quant_py",
    "causal_conv1d": "causal_conv1d_py",
    "chunk_fwd_h": "gated_deltanet_chunk_fwd_h_py",
    "chunk_fwd_o": "gated_deltanet_chunk_fwd_o_py",
    "recompute_w_u": "gated_deltanet_recompute_w_u_py",
}

# Priority order
ALL_PROBLEMS = ["fp8_quant", "causal_conv1d", "recompute_w_u", "chunk_fwd_o", "chunk_fwd_h"]

ROOT = Path(__file__).resolve().parent.parent
PROBLEMS_DIR = ROOT / "problems"


def load_test_cases(problem_dir: Path) -> list[dict]:
    """Load test cases from task.yml."""
    with open(problem_dir / "task.yml") as f:
        config = yaml.safe_load(f)
    return config.get("tests", [])


def run_check(problem: str, test_idx: int | None = None) -> bool:
    """Run correctness check for one problem. Returns True if all tests pass."""
    dir_name = PROBLEM_DIRS.get(problem)
    if not dir_name:
        print(f"Unknown problem: {problem}")
        return False

    problem_dir = PROBLEMS_DIR / dir_name
    submission_path = problem_dir / "submission.py"

    if not submission_path.exists():
        print(f"  SKIP {problem}: no submission.py")
        return False

    # Check if submission is still the template
    content = submission_path.read_text()
    if content.strip().endswith("pass"):
        print(f"  SKIP {problem}: submission.py is still the template")
        return False

    # Add problem directory to sys.path so imports work
    sys.path.insert(0, str(problem_dir))
    # Also add the problems dir for utils
    if str(PROBLEMS_DIR) not in sys.path:
        sys.path.insert(0, str(PROBLEMS_DIR))

    try:
        # Force reimport in case modules were loaded from a different problem
        for mod_name in ["task", "reference", "submission"]:
            if mod_name in sys.modules:
                del sys.modules[mod_name]

        import torch
        reference = importlib.import_module("reference")
        submission = importlib.import_module("submission")

        test_cases = load_test_cases(problem_dir)
        if test_idx is not None:
            test_cases = [test_cases[test_idx]]

        all_pass = True
        for i, case in enumerate(test_cases):
            idx = test_idx if test_idx is not None else i
            case_str = "; ".join(f"{k}: {v}" for k, v in case.items())

            try:
                # Generate input
                data = reference.generate_input(**case)
                torch.cuda.synchronize()

                # Clone data so submission can't corrupt it
                def clone_data(d):
                    if isinstance(d, tuple):
                        return tuple(clone_data(x) for x in d)
                    elif isinstance(d, list):
                        return [clone_data(x) for x in d]
                    elif isinstance(d, torch.Tensor):
                        return d.clone()
                    return d

                # Time the kernel
                start = time.perf_counter()
                output = submission.custom_kernel(clone_data(data))
                torch.cuda.synchronize()
                elapsed = time.perf_counter() - start

                # Check correctness
                passed, msg = reference.check_implementation(data, output)

                if passed:
                    print(f"  PASS test {idx}: {case_str} ({elapsed*1000:.1f}ms)")
                else:
                    print(f"  FAIL test {idx}: {case_str}")
                    print(f"       {msg[:200]}")
                    all_pass = False

            except Exception as e:
                print(f"  ERROR test {idx}: {case_str}")
                print(f"       {type(e).__name__}: {e}")
                all_pass = False

        return all_pass

    finally:
        # Clean up sys.path
        if str(problem_dir) in sys.path:
            sys.path.remove(str(problem_dir))


def main():
    if len(sys.argv) < 2:
        print("Usage: python scripts/quick_check.py <problem|all> [test_index]")
        print(f"Problems: {', '.join(PROBLEM_DIRS.keys())}, all")
        sys.exit(1)

    problem = sys.argv[1]
    test_idx = int(sys.argv[2]) if len(sys.argv) > 2 else None

    if problem == "all":
        print("=" * 50)
        print("  Quick Correctness Check — All Problems")
        print("=" * 50)
        results = {}
        for p in ALL_PROBLEMS:
            print(f"\n>>> {p}")
            results[p] = run_check(p)
        print("\n" + "=" * 50)
        passed = sum(1 for v in results.values() if v)
        total = len(ALL_PROBLEMS)
        print(f"  {passed}/{total} problems passed")
        print(f"  Potential points: {passed * 100}/500 correctness")
        print("=" * 50)
        sys.exit(0 if passed == total else 1)
    else:
        print(f">>> {problem}")
        ok = run_check(problem, test_idx)
        sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
