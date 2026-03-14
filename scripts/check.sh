#!/usr/bin/env bash
# ============================================================================
# check.sh — Run correctness checks for hackathon kernel submissions
# ============================================================================
#
# Usage:
#   ./scripts/check.sh <problem>          # Check one problem
#   ./scripts/check.sh all                # Check all 5 problems
#   ./scripts/check.sh <problem> --verbose # Show full eval output
#
# Problems: fp8_quant, causal_conv1d, chunk_fwd_h, chunk_fwd_o, recompute_w_u
#
# Examples:
#   ./scripts/check.sh fp8_quant
#   ./scripts/check.sh chunk_fwd_h --verbose
#   ./scripts/check.sh all
# ============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(dirname "$SCRIPT_DIR")"
PROBLEMS_DIR="$ROOT_DIR/problems"

# Activate virtual environment
source "$ROOT_DIR/.venv/bin/activate"

# ── Problem name mapping (short name → directory name) ──────────────────────
declare -A PROBLEM_DIRS=(
    ["fp8_quant"]="fp8_quant_py"
    ["causal_conv1d"]="causal_conv1d_py"
    ["chunk_fwd_h"]="gated_deltanet_chunk_fwd_h_py"
    ["chunk_fwd_o"]="gated_deltanet_chunk_fwd_o_py"
    ["recompute_w_u"]="gated_deltanet_recompute_w_u_py"
)

# All problem short names in priority order (easiest first)
ALL_PROBLEMS=("fp8_quant" "causal_conv1d" "recompute_w_u" "chunk_fwd_o" "chunk_fwd_h")

# ── Color output helpers ────────────────────────────────────────────────────
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

pass_msg() { echo -e "${GREEN}PASS${NC} $1"; }
fail_msg() { echo -e "${RED}FAIL${NC} $1"; }
info_msg() { echo -e "${BLUE}>>>${NC} $1"; }
warn_msg() { echo -e "${YELLOW}WARNING${NC} $1"; }

# ── Run correctness check for one problem ───────────────────────────────────
check_one() {
    local problem="$1"
    local verbose="${2:-}"
    local dir_name="${PROBLEM_DIRS[$problem]:-}"

    if [ -z "$dir_name" ]; then
        echo "Unknown problem: $problem"
        echo "Valid problems: ${!PROBLEM_DIRS[*]}"
        return 1
    fi

    local problem_dir="$PROBLEMS_DIR/$dir_name"

    # Check that submission.py exists and isn't just the template
    if [ ! -f "$problem_dir/submission.py" ]; then
        warn_msg "$problem: no submission.py found"
        return 1
    fi

    if grep -q "^    pass$" "$problem_dir/submission.py" 2>/dev/null; then
        warn_msg "$problem: submission.py is still the template (contains only 'pass')"
        return 1
    fi

    info_msg "Checking $problem..."

    # Generate test input file from task.yml
    local test_input
    test_input=$(mktemp)
    python "$SCRIPT_DIR/gen_test_inputs.py" "$problem_dir" test > "$test_input"

    # Run eval.py in test mode from the problem directory
    # POPCORN_FD=3 tells eval.py to write structured output to fd 3
    # We redirect fd 3 to a temp file for parsing
    local output_file
    output_file=$(mktemp)

    local exit_code=0
    (
        cd "$problem_dir"
        POPCORN_FD=3 python eval.py test "$test_input" 3>"$output_file" 2>&1
    ) || exit_code=$?

    # Parse results from the structured output
    local total_tests
    total_tests=$(grep "^test-count:" "$output_file" 2>/dev/null | cut -d' ' -f2 || echo "0")
    local check_result
    check_result=$(grep "^check:" "$output_file" 2>/dev/null | cut -d' ' -f2 || echo "unknown")

    if [ "$verbose" = "--verbose" ] || [ "$verbose" = "-v" ]; then
        echo "--- eval output ---"
        cat "$output_file"
        echo "--- end ---"
    fi

    # Count pass/fail
    local passed=0
    local failed=0
    local i=0
    while [ "$i" -lt "${total_tests:-0}" ]; do
        local status
        status=$(grep "^test\.$i\.status:" "$output_file" 2>/dev/null | cut -d' ' -f2 || echo "unknown")
        local spec
        spec=$(grep "^test\.$i\.spec:" "$output_file" 2>/dev/null | sed 's/^test\.[0-9]*\.spec: //' || echo "")

        if [ "$status" = "pass" ]; then
            ((passed++)) || true
            [ "$verbose" = "--verbose" ] || [ "$verbose" = "-v" ] && pass_msg "  Test $i: $spec"
        else
            ((failed++)) || true
            local error
            error=$(grep "^test\.$i\.error:" "$output_file" 2>/dev/null | sed 's/^test\.[0-9]*\.error: //' || echo "no details")
            fail_msg "  Test $i: $spec"
            echo "    Error: $error"
        fi
        ((i++)) || true
    done

    # Summary
    if [ "$check_result" = "pass" ]; then
        pass_msg "$problem: $passed/$total_tests tests passed (100 correctness points)"
    else
        fail_msg "$problem: $passed/$total_tests tests passed ($failed failed)"
    fi

    # Clean up temp files
    rm -f "$test_input" "$output_file"

    return $exit_code
}

# ── Main ────────────────────────────────────────────────────────────────────
usage() {
    echo "Usage: $0 <problem|all> [--verbose]"
    echo ""
    echo "Problems:"
    echo "  fp8_quant      - Per-group FP8 quantization (100 pts, no perf scoring)"
    echo "  causal_conv1d  - Causal depthwise 1D convolution (100+1000 pts)"
    echo "  chunk_fwd_h    - Gated DeltaNet inter-chunk state recurrence (100+1000 pts)"
    echo "  chunk_fwd_o    - Gated DeltaNet output computation (100+1000 pts)"
    echo "  recompute_w_u  - Gated DeltaNet WY transform (100+1000 pts)"
    echo "  all            - Check all problems"
    echo ""
    echo "Options:"
    echo "  --verbose, -v  - Show full eval harness output"
}

if [ $# -lt 1 ]; then
    usage
    exit 1
fi

PROBLEM="$1"
VERBOSE="${2:-}"

if [ "$PROBLEM" = "all" ]; then
    echo "============================================"
    echo "  Correctness Check — All Problems"
    echo "============================================"
    echo ""
    total_pass=0
    total_fail=0
    total_skip=0
    for p in "${ALL_PROBLEMS[@]}"; do
        if check_one "$p" "$VERBOSE"; then
            ((total_pass++)) || true
        else
            exit_code=$?
            if [ $exit_code -eq 1 ]; then
                ((total_skip++)) || true
            else
                ((total_fail++)) || true
            fi
        fi
        echo ""
    done
    echo "============================================"
    echo "  Summary: $total_pass passed, $total_fail failed, $total_skip skipped"
    echo "  Potential correctness points: $((total_pass * 100)) / 500"
    echo "============================================"
elif [ "$PROBLEM" = "-h" ] || [ "$PROBLEM" = "--help" ]; then
    usage
else
    check_one "$PROBLEM" "$VERBOSE"
fi
