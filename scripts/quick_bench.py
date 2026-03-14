#!/usr/bin/env python3
"""
Quick local benchmark — runs directly without the Popcorn eval harness.
Uses CUDA events for accurate GPU timing, matches the official eval methodology.

Usage:
    python scripts/quick_bench.py <problem> [num_runs]

Examples:
    python scripts/quick_bench.py causal_conv1d       # Default 20 runs per shape
    python scripts/quick_bench.py chunk_fwd_h 50      # 50 runs per shape
    python scripts/quick_bench.py all                  # Benchmark all problems
"""
import sys
import os
import importlib
import yaml
import math
import time
from pathlib import Path

PROBLEM_DIRS = {
    "fp8_quant": "fp8_quant_py",
    "causal_conv1d": "causal_conv1d_py",
    "chunk_fwd_h": "gated_deltanet_chunk_fwd_h_py",
    "chunk_fwd_o": "gated_deltanet_chunk_fwd_o_py",
    "recompute_w_u": "gated_deltanet_recompute_w_u_py",
}

ALL_PROBLEMS = ["fp8_quant", "causal_conv1d", "recompute_w_u", "chunk_fwd_o", "chunk_fwd_h"]

ROOT = Path(__file__).resolve().parent.parent
PROBLEMS_DIR = ROOT / "problems"


def load_bench_cases(problem_dir: Path) -> list[dict]:
    """Load benchmark cases from task.yml."""
    with open(problem_dir / "task.yml") as f:
        config = yaml.safe_load(f)
    return config.get("benchmarks", [])


def clear_l2_cache():
    """Flush L2 cache by writing a large dummy tensor (matches eval.py)."""
    import torch
    dummy = torch.empty((32, 1024, 1024), dtype=torch.int64, device="cuda")
    dummy.fill_(42)
    del dummy


def format_ns(ns: float) -> str:
    """Format nanoseconds to human-readable string."""
    if ns < 1000:
        return f"{ns:.1f} ns"
    elif ns < 1e6:
        return f"{ns/1e3:.2f} us"
    elif ns < 1e9:
        return f"{ns/1e6:.2f} ms"
    else:
        return f"{ns/1e9:.3f} s"


def run_bench(problem: str, num_runs: int = 20) -> float | None:
    """Benchmark one problem. Returns geometric mean in ns, or None on failure."""
    dir_name = PROBLEM_DIRS.get(problem)
    if not dir_name:
        print(f"Unknown problem: {problem}")
        return None

    problem_dir = PROBLEMS_DIR / dir_name
    submission_path = problem_dir / "submission.py"

    if not submission_path.exists():
        print(f"  SKIP {problem}: no submission.py")
        return None

    content = submission_path.read_text()
    if content.strip().endswith("pass"):
        print(f"  SKIP {problem}: submission.py is still the template")
        return None

    sys.path.insert(0, str(problem_dir))
    if str(PROBLEMS_DIR) not in sys.path:
        sys.path.insert(0, str(PROBLEMS_DIR))

    try:
        for mod_name in ["task", "reference", "submission"]:
            if mod_name in sys.modules:
                del sys.modules[mod_name]

        import torch
        reference = importlib.import_module("reference")
        submission = importlib.import_module("submission")

        bench_cases = load_bench_cases(problem_dir)
        all_means = []

        # Header
        print(f"\n  {'Shape':<55} {'Mean':>12} {'Best':>12} {'Runs':>6}")
        print(f"  {'-'*55} {'-'*12} {'-'*12} {'-'*6}")

        for case in bench_cases:
            case_str = "; ".join(f"{k}: {v}" for k, v in case.items())
            short = case_str[:55]

            try:
                # Generate input
                data = reference.generate_input(**case)

                def clone_data(d):
                    if isinstance(d, tuple):
                        return tuple(clone_data(x) for x in d)
                    elif isinstance(d, list):
                        return [clone_data(x) for x in d]
                    elif isinstance(d, torch.Tensor):
                        return d.clone()
                    return d

                # Correctness check first
                torch.cuda.synchronize()
                check_data = clone_data(data)
                output = submission.custom_kernel(clone_data(data))
                torch.cuda.synchronize()
                passed, msg = reference.check_implementation(check_data, output)
                del output

                if not passed:
                    print(f"  {short:<55} {'FAIL (incorrect)':>30}")
                    continue

                # Warmup (2 runs)
                for _ in range(2):
                    submission.custom_kernel(clone_data(data))
                torch.cuda.synchronize()

                # Timed runs
                durations = []
                for _ in range(num_runs):
                    torch.cuda.synchronize()
                    clear_l2_cache()

                    start = torch.cuda.Event(enable_timing=True)
                    end = torch.cuda.Event(enable_timing=True)

                    start.record()
                    submission.custom_kernel(clone_data(data))
                    end.record()

                    torch.cuda.synchronize()
                    # elapsed_time returns milliseconds, convert to nanoseconds
                    duration_ns = start.elapsed_time(end) * 1e6
                    durations.append(duration_ns)

                mean_ns = sum(durations) / len(durations)
                best_ns = min(durations)
                all_means.append(mean_ns)

                print(f"  {short:<55} {format_ns(mean_ns):>12} {format_ns(best_ns):>12} {len(durations):>6}")

            except Exception as e:
                print(f"  {short:<55} ERROR: {type(e).__name__}: {e}")

        # Geometric mean
        if all_means and all(v > 0 for v in all_means):
            geomean = math.exp(sum(math.log(v) for v in all_means) / len(all_means))
            print(f"\n  Geometric mean: {format_ns(geomean)} (official ranking metric)")
            return geomean
        return None

    finally:
        if str(problem_dir) in sys.path:
            sys.path.remove(str(problem_dir))


def main():
    if len(sys.argv) < 2:
        print("Usage: python scripts/quick_bench.py <problem|all> [num_runs]")
        print(f"Problems: {', '.join(PROBLEM_DIRS.keys())}, all")
        sys.exit(1)

    problem = sys.argv[1]
    num_runs = int(sys.argv[2]) if len(sys.argv) > 2 else 20

    if problem == "all":
        print("=" * 60)
        print("  Performance Benchmarks — All Problems")
        print(f"  ({num_runs} runs per shape, CUDA event timing)")
        print("=" * 60)
        results = {}
        for p in ALL_PROBLEMS:
            print(f"\n>>> {p}")
            results[p] = run_bench(p, num_runs)
        print("\n" + "=" * 60)
        print("  Summary (geometric means):")
        for p in ALL_PROBLEMS:
            gm = results.get(p)
            status = format_ns(gm) if gm else "N/A"
            print(f"    {p:<20} {status}")
        print("=" * 60)
    else:
        print(f">>> {problem} ({num_runs} runs per shape)")
        run_bench(problem, num_runs)


if __name__ == "__main__":
    main()
