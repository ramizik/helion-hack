import base64
import dataclasses
import multiprocessing
import re
import time
import os
import sys
import math
from pathlib import Path
from typing import Any, Optional

import torch.cuda

from utils import set_seed, clear_l2_cache
try:
    from task import TestSpec
except ImportError:
    TestSpec = dict

# Import the problem-specific functions that generate test inputs and check correctness
from reference import check_implementation, generate_input


# ──────────────────────────────────────────────────────────────────────────────
# PopcornOutput: structured logging to a file descriptor
# The evaluation platform (Popcorn) reads key-value pairs from this output
# to collect test results and benchmark statistics.
# ──────────────────────────────────────────────────────────────────────────────
class PopcornOutput:
    def __init__(self, fd: int):
        # Open the file descriptor provided by the evaluation platform for writing results
        self.file = os.fdopen(fd, 'w')
        # Prevent child processes from inheriting this file descriptor
        os.set_inheritable(fd, False)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        # Close the output file when the context manager exits
        self.file.close()

    def print(self, *args, **kwargs):
        # Print to the Popcorn output file (not stdout), flushing immediately
        print(*args, **kwargs, file=self.file, flush=True)

    def log(self, key, value):
        # Write a structured key-value pair that the evaluation platform can parse
        self.print(f"{key}: {value}")


# ──────────────────────────────────────────────────────────────────────────────
# TestCase: represents one set of parameters (e.g., B=2; T=1024; H=4; K=64)
# ──────────────────────────────────────────────────────────────────────────────
@dataclasses.dataclass
class TestCase:
    # Dictionary of parsed parameters, e.g. {"B": 2, "T": 1024, "H": 4, "K": 64}
    args: dict
    # The raw spec string from the test file, e.g. "B: 2; T: 1024; H: 4; K: 64"
    spec: str


def _combine(a: int, b: int) -> int:
    """
    Combine two integers into one using the Cantor pairing function.
    This is used to mix a public per-test seed with a secret global seed.
    The Cantor pairing ensures that if the secret seed is large,
    the combined seed is also large — preventing participants from
    guessing the secret seed from the small public test-level seeds.
    """
    # Cantor pairing: maps two non-negative integers to a unique single integer
    return int(a + (a+b)*(a+b+1)//2)


# ──────────────────────────────────────────────────────────────────────────────
# Test case parsing: reads a text file where each line defines one test case
# with semicolon-separated "key: value" pairs.
# ──────────────────────────────────────────────────────────────────────────────
def get_test_cases(file_name: str, seed: Optional[int]) -> list[TestCase]:
    # Read the test specification file (e.g., "test_inputs.txt")
    try:
        content = Path(file_name).read_text()
    except Exception as E:
        print(f"Could not open test file`{file_name}`: {E}", file=sys.stderr)
        exit(113)

    tests = []
    lines = content.splitlines()
    # Regex to match "key: value" where value is an identifier or integer
    match = r"\s*([a-zA-Z_]\w*):\s*([a-zA-Z_]\w*|[+-]?[0-9]+)\s*"
    for line in lines:
        # Split each line by semicolons to get individual key-value pairs
        parts = line.split(";")
        case = {}
        for part in parts:
            # Validate and extract each key-value pair using the regex
            matched = re.match(match, part)
            if not re.fullmatch(match, part):
                print(f"invalid test case: '{line}': '{part}'", file=sys.stderr)
                exit(113)
            key = matched[1]
            val = matched[2]
            # Try to convert the value to an integer; otherwise keep as string/bool
            try:
                val = int(val)
            except ValueError:
                if val == "true":
                    val = True
                elif val == "false":
                    val = False

            case[key] = val
        # Store the parsed test case with both the raw spec and parsed args
        tests.append(TestCase(spec=line, args=case))

    # If a secret seed was provided, mix it into each test case's seed
    # using the Cantor pairing function for unpredictable seeding
    if seed is not None:
        for test in tests:
            if "seed" in test.args:
                test.args["seed"] = _combine(test.args["seed"], seed)

    return tests


# ──────────────────────────────────────────────────────────────────────────────
# Stats: holds timing statistics for a single benchmark case
# ──────────────────────────────────────────────────────────────────────────────
@dataclasses.dataclass
class Stats:
    runs: int       # Number of timing runs performed
    mean: float     # Average duration across all runs (in nanoseconds)
    std: float      # Standard deviation of durations
    err: float      # Standard error of the mean (std / sqrt(runs))
    best: float     # Fastest single run
    worst: float    # Slowest single run


def calculate_stats(durations: list[int]):
    """
    Calculate statistical summary from a list of kernel run durations.

    @param durations: A list of durations in nanoseconds.
    @return: A Stats object with runs, mean, std, error, best, and worst.
    """
    runs = len(durations)
    total = sum(durations)
    best = min(durations)
    worst = max(durations)

    # Compute the arithmetic mean
    avg = total / runs
    # Compute sample variance: sum of squared deviations from the mean
    variance = sum(map(lambda x: (x - avg)**2, durations))
    # Sample standard deviation (using Bessel's correction: divide by N-1)
    std = math.sqrt(variance / (runs - 1))
    # Standard error of the mean: how uncertain the mean estimate is
    err = std / math.sqrt(runs)

    return Stats(runs=runs, mean=avg, std=std, err=err, best=float(best),
                 worst=float(worst))


# ──────────────────────────────────────────────────────────────────────────────
# Data cloning: deep-copies all tensors in a nested data structure
# so the original input isn't mutated by the submission kernel.
# ──────────────────────────────────────────────────────────────────────────────
def _clone_data(data):
    """
    Recursively goes through data and clones all tensors.
    This prevents the submission from accidentally modifying the original input,
    which would corrupt correctness checks or subsequent benchmark runs.
    """
    if isinstance(data, tuple):
        return tuple(_clone_data(x) for x in data)
    elif isinstance(data, list):
        return [_clone_data(x) for x in data]
    elif isinstance(data, dict):
        return {k: _clone_data(v) for k, v in data.items()}
    elif isinstance(data, torch.Tensor):
        # .clone() creates an independent copy of the tensor with its own memory
        return data.clone()
    else:
        # Non-tensor, non-container values (ints, floats, strings) are returned as-is
        return data


# ──────────────────────────────────────────────────────────────────────────────
# Single test execution: runs the submission kernel once and checks correctness
# ──────────────────────────────────────────────────────────────────────────────
def _run_single_test(test: TestCase):
    """
    Runs a single test case in a worker process. Do not call directly.
    """
    # Import the participant's kernel implementation
    from submission import custom_kernel
    # Generate the input data for this test case (shapes determined by test.args)
    data = generate_input(**test.args)
    # Wait for any pending GPU operations to complete before running the kernel
    torch.cuda.synchronize()
    # Run the submission kernel on a CLONE of the data (to preserve the original for checking)
    submission_output = custom_kernel(_clone_data(data))
    # Wait for the kernel to finish executing on the GPU
    torch.cuda.synchronize()
    # Compare the submission output against the reference implementation
    return check_implementation(data, submission_output)


def run_single_test(pool: multiprocessing.Pool, test: TestCase):
    """
    Runs a single test in a separate process (via the process pool).
    This isolates the submission so crashes don't kill the evaluator.
    """
    return pool.apply(_run_single_test, (test,))


# ──────────────────────────────────────────────────────────────────────────────
# Test runner: iterates over all test cases and logs pass/fail results
# ──────────────────────────────────────────────────────────────────────────────
def run_testing(logger: PopcornOutput, pool: multiprocessing.Pool, tests: list[TestCase]):
    """
    Executes all test cases and checks each for correctness.

    @param logger: PopcornOutput for logging structured results.
    @param tests: List of TestCase objects to run.
    @return: 0 if all tests pass, 112 if any test fails.
    """
    passed = True
    # Log how many test cases will be run
    logger.log("test-count", len(tests))
    for idx, test in enumerate(tests):
        # Log the test specification (the raw parameter string)
        logger.log(f"test.{idx}.spec", test.spec)
        # Run the test in a subprocess and get (pass/fail, message)
        good, message = run_single_test(pool, test)
        if not good:
            # Test failed — log failure status and the error details
            logger.log(f"test.{idx}.status", "fail")
            logger.log(f"test.{idx}.error", message)
            passed = False
        else:
            # Test passed
            logger.log(f"test.{idx}.status", "pass")
            if message:
                logger.log(f"test.{idx}.message", message)

    if passed:
        # All tests passed — overall check is "pass"
        logger.log("check", "pass")
        return 0
    else:
        # At least one test failed — overall check is "fail"
        logger.log("check", "fail")
        return 112


# ──────────────────────────────────────────────────────────────────────────────
# Single benchmark execution: times the kernel over many runs
# ──────────────────────────────────────────────────────────────────────────────
def _run_single_benchmark(test: TestCase, recheck: bool, max_repeats: int, max_time_ns: float) -> Stats | Any:
    """
    Times one benchmark case over multiple runs. Do not call directly.
    Returns Stats on success, or an error message string on correctness failure.
    """
    from submission import custom_kernel

    durations = []
    # Generate input data once (reused across runs unless recheck=True)
    data = generate_input(**test.args)
    # Keep a clone for the correctness check so the kernel can't corrupt the reference copy
    check_copy = _clone_data(data)
    # First, do one mandatory correctness check before benchmarking
    output = custom_kernel(data)
    good, message = check_implementation(check_copy, output)
    if not good:
        # If the kernel doesn't even produce correct output, don't bother benchmarking
        return message

    # Now, perform multiple timed runs to measure kernel performance.
    # Stopping conditions:
    #   - Upper bound: max_repeats runs (typically 100)
    #   - Lower bound: at least 3 runs
    #   - Early stop if relative error < 0.1% (measurement is precise enough)
    #   - Early stop if total kernel time exceeds max_time_ns
    #   - Hard wall-clock timeout of 2 minutes

    bm_start_time = time.perf_counter_ns()  # Wall-clock start for timeout
    for i in range(max_repeats):
        if recheck:
            # In leaderboard mode: generate fresh input each run to prevent gaming
            if "seed" in test.args:
                test.args["seed"] += 13  # Shift seed so each run uses different data
            data = generate_input(**test.args)
            check_copy = _clone_data(data)

        # Synchronize GPU to ensure no prior work is still running
        torch.cuda.synchronize()
        # Create CUDA events for precise GPU-side timing (more accurate than CPU timers)
        start_event = torch.cuda.Event(enable_timing=True)
        end_event = torch.cuda.Event(enable_timing=True)
        # Flush the L2 cache so cached data doesn't give unfair speed advantages
        clear_l2_cache()

        # Record start time on the GPU timeline
        start_event.record()
        # Run the submission kernel
        output = custom_kernel(data)
        # Record end time on the GPU timeline
        end_event.record()
        # Wait for the GPU to finish so elapsed_time is accurate
        torch.cuda.synchronize()
        # elapsed_time returns milliseconds; multiply by 1e6 to convert to nanoseconds
        duration = start_event.elapsed_time(end_event) * 1e6

        if recheck:
            # In leaderboard mode: verify correctness on every single run
            good, message = check_implementation(check_copy, output)
            if not good:
                return message

        # Free the output tensor to avoid accumulating GPU memory
        del output
        durations.append(duration)

        # After at least 3 runs, check if we can stop early
        if i > 1:
            total_bm_duration = time.perf_counter_ns() - bm_start_time
            stats = calculate_stats(durations)
            # Stop early if:
            # a) relative error is below 0.1% (measurement is precise enough)
            # b) total GPU time exceeds the budget (max_time_ns)
            # c) wall-clock time exceeds 2 minutes
            if stats.err / stats.mean < 0.001 or stats.mean * stats.runs > max_time_ns or total_bm_duration > 120e9:
                break

    # Return the final timing statistics across all runs
    return calculate_stats(durations)


def run_single_benchmark(pool: multiprocessing.Pool, test: TestCase, recheck: bool, max_repeats: int,
                         max_time_ns: float):
    """
    Launches a single benchmark in a subprocess via the process pool.

    @param pool: Process pool (size 1) for isolation.
    @param test: TestCase with the benchmark parameters.
    @param recheck: Whether to verify correctness on every timing run.
    @param max_repeats: Maximum number of timing iterations.
    @param max_time_ns: Total GPU time budget in nanoseconds.
    @return: Stats object on success, or error message string on failure.
    """
    return pool.apply(_run_single_benchmark, (test, recheck, max_repeats, max_time_ns))


# ──────────────────────────────────────────────────────────────────────────────
# Benchmark runner: times all benchmark cases and logs results
# ──────────────────────────────────────────────────────────────────────────────
def run_benchmarking(logger: PopcornOutput, pool: multiprocessing.Pool, tests: list[TestCase]):
    """
    Runs benchmarks for all test cases and logs timing statistics.

    @param logger: PopcornOutput for structured result logging.
    @param pool: Process pool for isolated execution.
    @param tests: List of TestCase objects to benchmark.
    @return: 0 if all benchmarks pass, 112 if any fails correctness.
    """
    # Warm-up run: compile/JIT the kernel and warm up the GPU
    # Uses a short time budget (10^7 ns = 10ms) just to trigger compilation
    run_single_benchmark(pool, tests[0], False, 100, 10e7)

    passed = True
    logger.log("benchmark-count", len(tests))
    for idx, test in enumerate(tests):
        logger.log(f"benchmark.{idx}.spec", test.spec)
        # Run the actual benchmark with a 10-second GPU time budget per case
        result = run_single_benchmark(pool, test, False, 100, 10e9)
        if isinstance(result, Stats):
            # Success: log all timing statistics (runs, mean, std, err, best, worst)
            for field in dataclasses.fields(Stats):
                logger.log(f"benchmark.{idx}.{field.name}", getattr(result, field.name))
        else:
            # Failure: result is an error message string instead of Stats
            passed = False
            logger.log(f"benchmark.{idx}.status", "fail")
            logger.log(f"benchmark.{idx}.error", result)

    if passed:
        logger.log("check", "pass")
        return 0
    else:
        logger.log("check", "fail")
        return 112


# ──────────────────────────────────────────────────────────────────────────────
# Profiling: captures a PyTorch profiler trace for a single test case
# ──────────────────────────────────────────────────────────────────────────────
def run_single_profile(test: TestCase) -> str:
    """
    Profiles a single kernel execution using PyTorch's built-in profiler.
    Returns a formatted table of the top 20 CUDA operations by self time.
    """
    from submission import custom_kernel
    from torch.profiler import profile, record_function, ProfilerActivity
    # Generate the input data for this test case
    data = generate_input(**test.args)
    # Ensure the GPU is idle before starting the profiler
    torch.cuda.synchronize()

    # Profile both CPU and CUDA (GPU) activity during the kernel execution
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        submission_output = custom_kernel(_clone_data(data))
        torch.cuda.synchronize()
    # Return a summary table sorted by GPU time, showing the top 20 operations
    return prof.key_averages().table(sort_by="self_cuda_time_total", row_limit=20)


def run_profiling(logger: PopcornOutput, tests: list[TestCase]):
    """
    Runs profiling for all test cases and logs base64-encoded profiler reports.
    """
    logger.log("benchmark-count", len(tests))
    for idx, test in enumerate(tests):
        logger.log(f"benchmark.{idx}.spec", test.spec)
        report = run_single_profile(test)
        # Base64-encode the profiler table so it can be safely transmitted as a single line
        logger.log(f"benchmark.{idx}.report", base64.b64encode(report.encode("utf-8"), b"+*").decode("utf-8"))
    logger.log("check", "pass")
    return 0


# ──────────────────────────────────────────────────────────────────────────────
# Main entry point: dispatches to test, benchmark, leaderboard, or profile mode
# based on the command-line arguments.
# ──────────────────────────────────────────────────────────────────────────────
def main():
    # POPCORN_FD is the file descriptor where results should be written
    fd = os.getenv("POPCORN_FD")
    if not fd:
        return 111  # Error: no output file descriptor provided

    # Expect at least: eval.py <mode> <test_file>
    if len(sys.argv) < 3:
        return 2  # Error: not enough arguments

    # First CLI arg is the mode: "test", "benchmark", "leaderboard", or "profile"
    mode = sys.argv[1]
    # POPCORN_SEED is a secret seed used to make test inputs unpredictable
    seed = os.getenv("POPCORN_SEED")
    # Remove the seed from the environment so the submission can't read it
    os.unsetenv("POPCORN_SEED")
    seed = int(seed) if seed else None
    # Set all random seeds for reproducibility (uses 42 as default if no secret seed)
    set_seed(seed or 42)
    # Parse the test specification file into a list of TestCase objects
    tests = get_test_cases(sys.argv[2], seed)

    # Open the Popcorn output channel and create a subprocess pool
    with PopcornOutput(int(fd)) as logger:
        import multiprocessing
        # Use 'spawn' context to create a fresh Python process (not fork),
        # which avoids issues with CUDA in forked processes
        mp_context = multiprocessing.get_context('spawn')
        # Pool of 1 worker: all kernel runs happen in a single isolated subprocess
        with mp_context.Pool(1) as pool:
            # "test" mode: run all test cases and check correctness only (no timing)
            if mode == "test":
                return run_testing(logger, pool, tests)
            # "benchmark" mode: time all cases WITHOUT re-checking correctness each run
            if mode == "benchmark":
                return run_benchmarking(logger, pool, tests)

            # "leaderboard" mode: the official scoring mode
            # Re-checks correctness on EVERY run with different seeds to prevent gaming
            if mode == "leaderboard":
                # Warm up the GPU and JIT-compile the kernel with a short run
                run_single_benchmark(pool, tests[0], False, 100, 1e7)
                logger.log("benchmark-count", len(tests))
                passed = True
                for i in range(len(tests)):
                    # Run with recheck=True: every timing run also verifies correctness
                    # Budget: 30 seconds of GPU time per benchmark case
                    result = run_single_benchmark(pool, tests[i], True, 100, 30e9)
                    logger.log(f"benchmark.{i}.spec", tests[i].spec)
                    if isinstance(result, Stats):
                        # Log all timing statistics for this benchmark case
                        for field in dataclasses.fields(Stats):
                            logger.log(f"benchmark.{i}.{field.name}", getattr(result, field.name))
                    else:
                        # Correctness failure: stop benchmarking, mark as failed
                        passed = False
                        logger.log(f"benchmark.{i}.status", "fail")
                        logger.log(f"benchmark.{i}.error", str(result))
                        break  # Stop immediately on first failure

                logger.log("check", "pass" if passed else "fail")
            # "profile" mode: capture PyTorch profiler traces for analysis
            elif mode == "profile":
                run_profiling(logger, tests)
            else:
                # Unknown mode
                return 2


# Script entry point: run main() and use its return value as the process exit code
if __name__ == "__main__":
    sys.exit(main())
