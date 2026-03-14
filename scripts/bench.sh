#!/usr/bin/env bash
# ============================================================================
# bench.sh — Run performance benchmarks for hackathon kernel submissions
# ============================================================================
#
# Usage:
#   ./scripts/bench.sh <problem>          # Benchmark one problem
#   ./scripts/bench.sh all                # Benchmark all 5 problems
#   ./scripts/bench.sh <problem> --verbose # Show full eval output
#
# Problems: fp8_quant, causal_conv1d, chunk_fwd_h, chunk_fwd_o, recompute_w_u
#
# Examples:
#   ./scripts/bench.sh causal_conv1d
#   ./scripts/bench.sh all
# ============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(dirname "$SCRIPT_DIR")"
PROBLEMS_DIR="$ROOT_DIR/problems"

# Activate virtual environment
source "$ROOT_DIR/.venv/bin/activate"

# ── Problem name mapping ────────────────────────────────────────────────────
declare -A PROBLEM_DIRS=(
    ["fp8_quant"]="fp8_quant_py"
    ["causal_conv1d"]="causal_conv1d_py"
    ["chunk_fwd_h"]="gated_deltanet_chunk_fwd_h_py"
    ["chunk_fwd_o"]="gated_deltanet_chunk_fwd_o_py"
    ["recompute_w_u"]="gated_deltanet_recompute_w_u_py"
)

ALL_PROBLEMS=("fp8_quant" "causal_conv1d" "recompute_w_u" "chunk_fwd_o" "chunk_fwd_h")

# ── Color output helpers ────────────────────────────────────────────────────
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
CYAN='\033[0;36m'
NC='\033[0m'

pass_msg() { echo -e "${GREEN}PASS${NC} $1"; }
fail_msg() { echo -e "${RED}FAIL${NC} $1"; }
info_msg() { echo -e "${BLUE}>>>${NC} $1"; }
warn_msg() { echo -e "${YELLOW}WARNING${NC} $1"; }
perf_msg() { echo -e "${CYAN}PERF${NC} $1"; }

# ── Format nanoseconds to human-readable ────────────────────────────────────
format_time() {
    local ns="$1"
    # Use python for float arithmetic
    python3 -c "
ns = $ns
if ns < 1000:
    print(f'{ns:.1f} ns')
elif ns < 1e6:
    print(f'{ns/1e3:.2f} us')
elif ns < 1e9:
    print(f'{ns/1e6:.2f} ms')
else:
    print(f'{ns/1e9:.3f} s')
"
}

# ── Run benchmark for one problem ───────────────────────────────────────────
bench_one() {
    local problem="$1"
    local verbose="${2:-}"
    local dir_name="${PROBLEM_DIRS[$problem]:-}"

    if [ -z "$dir_name" ]; then
        echo "Unknown problem: $problem"
        echo "Valid problems: ${!PROBLEM_DIRS[*]}"
        return 1
    fi

    local problem_dir="$PROBLEMS_DIR/$dir_name"

    # Check submission exists
    if [ ! -f "$problem_dir/submission.py" ]; then
        warn_msg "$problem: no submission.py found"
        return 1
    fi

    if grep -q "^    pass$" "$problem_dir/submission.py" 2>/dev/null; then
        warn_msg "$problem: submission.py is still the template"
        return 1
    fi

    info_msg "Benchmarking $problem..."

    # Generate benchmark input file from task.yml
    local bench_input
    bench_input=$(mktemp)
    python "$SCRIPT_DIR/gen_test_inputs.py" "$problem_dir" benchmark > "$bench_input"

    # Run eval.py in benchmark mode
    local output_file
    output_file=$(mktemp)
    local stderr_file
    stderr_file=$(mktemp)

    local exit_code=0
    (
        cd "$problem_dir"
        POPCORN_FD=3 python eval.py benchmark "$bench_input" 3>"$output_file" 2>"$stderr_file"
    ) || exit_code=$?

    if [ "$verbose" = "--verbose" ] || [ "$verbose" = "-v" ]; then
        echo "--- eval output ---"
        cat "$output_file"
        echo "--- stderr ---"
        cat "$stderr_file"
        echo "--- end ---"
    fi

    # Parse results
    local total_benchmarks
    total_benchmarks=$(grep "^benchmark-count:" "$output_file" 2>/dev/null | cut -d' ' -f2 || echo "0")
    local check_result
    check_result=$(grep "^check:" "$output_file" 2>/dev/null | cut -d' ' -f2 || echo "unknown")

    if [ "$check_result" != "pass" ]; then
        fail_msg "$problem: correctness check failed during benchmarking"
        # Show errors
        local i=0
        while [ "$i" -lt "${total_benchmarks:-0}" ]; do
            local error
            error=$(grep "^benchmark\.$i\.error:" "$output_file" 2>/dev/null | sed 's/^benchmark\.[0-9]*\.error: //' || echo "")
            if [ -n "$error" ]; then
                echo "  Error: $error"
            fi
            ((i++)) || true
        done
        rm -f "$bench_input" "$output_file" "$stderr_file"
        return 112
    fi

    # Display timing results as a table
    echo ""
    printf "  %-50s %12s %12s %8s\n" "Shape" "Mean" "Best" "Runs"
    printf "  %-50s %12s %12s %8s\n" "-----" "----" "----" "----"

    local means=()
    local i=0
    while [ "$i" -lt "${total_benchmarks:-0}" ]; do
        local spec
        spec=$(grep "^benchmark\.$i\.spec:" "$output_file" 2>/dev/null | sed 's/^benchmark\.[0-9]*\.spec: //' || echo "?")
        local mean
        mean=$(grep "^benchmark\.$i\.mean:" "$output_file" 2>/dev/null | cut -d' ' -f2 || echo "0")
        local best
        best=$(grep "^benchmark\.$i\.best:" "$output_file" 2>/dev/null | cut -d' ' -f2 || echo "0")
        local runs
        runs=$(grep "^benchmark\.$i\.runs:" "$output_file" 2>/dev/null | cut -d' ' -f2 || echo "0")

        # Truncate spec for display
        local short_spec
        short_spec=$(echo "$spec" | head -c 50)

        local mean_fmt
        mean_fmt=$(format_time "$mean")
        local best_fmt
        best_fmt=$(format_time "$best")

        printf "  %-50s %12s %12s %8s\n" "$short_spec" "$mean_fmt" "$best_fmt" "$runs"

        means+=("$mean")
        ((i++)) || true
    done

    # Compute geometric mean of all benchmark cases (the official ranking metric)
    if [ ${#means[@]} -gt 0 ]; then
        local geomean
        geomean=$(python3 -c "
import math
vals = [float(x) for x in '${means[*]}'.split()]
if all(v > 0 for v in vals):
    gm = math.exp(sum(math.log(v) for v in vals) / len(vals))
    # Format to human-readable
    if gm < 1000:
        print(f'{gm:.1f} ns')
    elif gm < 1e6:
        print(f'{gm/1e3:.2f} us')
    elif gm < 1e9:
        print(f'{gm/1e6:.2f} ms')
    else:
        print(f'{gm/1e9:.3f} s')
else:
    print('N/A')
")
        echo ""
        perf_msg "$problem: geometric mean = $geomean (official ranking metric)"
    fi

    rm -f "$bench_input" "$output_file" "$stderr_file"
    return 0
}

# ── Main ────────────────────────────────────────────────────────────────────
usage() {
    echo "Usage: $0 <problem|all> [--verbose]"
    echo ""
    echo "Problems:"
    echo "  fp8_quant      - Per-group FP8 quantization (correctness only)"
    echo "  causal_conv1d  - Causal depthwise 1D convolution"
    echo "  chunk_fwd_h    - Gated DeltaNet inter-chunk state recurrence"
    echo "  chunk_fwd_o    - Gated DeltaNet output computation"
    echo "  recompute_w_u  - Gated DeltaNet WY transform"
    echo "  all            - Benchmark all problems"
    echo ""
    echo "Ranking: geometric mean across all benchmark shapes (lower = better)"
}

if [ $# -lt 1 ]; then
    usage
    exit 1
fi

PROBLEM="$1"
VERBOSE="${2:-}"

if [ "$PROBLEM" = "all" ]; then
    echo "============================================"
    echo "  Performance Benchmarks — All Problems"
    echo "============================================"
    echo ""
    for p in "${ALL_PROBLEMS[@]}"; do
        bench_one "$p" "$VERBOSE"
        echo ""
    done
    echo "============================================"
    echo "  Done. Ranking = geometric mean per problem."
    echo "  Only top 10 per kernel earn perf points."
    echo "============================================"
elif [ "$PROBLEM" = "-h" ] || [ "$PROBLEM" = "--help" ]; then
    usage
else
    bench_one "$PROBLEM" "$VERBOSE"
fi
