#!/usr/bin/env bash
set -euo pipefail

FUNCTIONAL_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
DATA_DIR="${FUNCTIONAL_DIR}/../data"
CSL_DIR="${CSL_DIR:-}"
if [[ -z "$CSL_DIR" ]]; then
    echo "CSL_DIR must point to a built CosmoSIS standard library." >&2
    exit 2
fi

if [[ -n "${CLGPRY_FUNCTIONAL_OUTPUT_DIR:-}" ]]; then
    OUTPUT_DIR="$CLGPRY_FUNCTIONAL_OUTPUT_DIR"
    mkdir -p "$OUTPUT_DIR"
else
    OUTPUT_DIR="$(mktemp -d "${TMPDIR:-/tmp}/clgpry-functional.XXXXXX")"
fi
OUTPUT_DIR="$(cd "$OUTPUT_DIR" && pwd)"

EXTRA_ARGS=()
case "${CLGPRY_FUNCTIONAL_TEST_ONLY:-false}" in
    1|true|TRUE)
        EXTRA_ARGS+=(--test-only)
        ;;
esac

echo "Running functional test; output directory: $OUTPUT_DIR"
run_pipeline() (
    local mode="$1"
    local run_dir="$OUTPUT_DIR"
    local mode_args=()
    if [[ "$mode" == cobaya ]]; then
        mode_args+=(--use-cobaya)
    fi
    if [[ ${#EXTRA_ARGS[@]} -gt 0 ]]; then
        run_dir="$(mktemp -d "$OUTPUT_DIR/${mode}.XXXXXX")"
    fi
    cd "$run_dir"
    clgpry-run \
        --priors-path "$DATA_DIR/priors_file.ini" \
        --likelihood-source "$DATA_DIR/likelihood_file.py" \
        --sampler-ini "$DATA_DIR/sampler_file.ini" \
        --data-sacc-path "$DATA_DIR/clusters_sacc_file_cov.sacc" \
        --checkpoint "$run_dir/GPRY_OUTPUT" \
        --random-seed 42 \
        "${mode_args[@]}" \
        "${EXTRA_ARGS[@]}"

    if [[ ${#EXTRA_ARGS[@]} -gt 0 ]]; then
        python - "$run_dir/benchmark_info.json" "$mode" <<'PY'
import json
import sys

with open(sys.argv[1]) as benchmark_file:
    benchmark = json.load(benchmark_file)
if benchmark["status"] != "success":
    raise SystemExit(f"Functional {sys.argv[2]} run failed: {benchmark['status']}")
if not benchmark["arguments"]["test_only"] or benchmark["arguments"]["use_cobaya"] != (sys.argv[2] == "cobaya"):
    raise SystemExit(f"Unexpected functional run arguments: {benchmark['arguments']}")
print(f"Functional {sys.argv[2]} likelihood test passed")
PY
    fi
)

run_pipeline cobaya
run_pipeline default

if [[ ${#EXTRA_ARGS[@]} -eq 0 ]]; then
    CORNER_PLOT="$OUTPUT_DIR/GPRY_OUTPUT/images/surrogate_corner.png"
    if [[ ! -s "$CORNER_PLOT" ]]; then
        echo "Expected sampler output was not generated: $CORNER_PLOT" >&2
        exit 1
    fi
    echo "Functional sampler output generated: $CORNER_PLOT"
fi

