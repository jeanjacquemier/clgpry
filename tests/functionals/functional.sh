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
cd "$OUTPUT_DIR"
clgpry-run \
    --priors-path "$DATA_DIR/priors_file.ini" \
    --likelihood-source "$DATA_DIR/likelihood_file.py" \
    --sampler-ini "$DATA_DIR/sampler_file.ini" \
    --data-sacc-path "$DATA_DIR/clusters_sacc_file_cov.sacc" \
    --checkpoint "$OUTPUT_DIR/GPRY_OUTPUT" \
    --random-seed 42 \
    --use-cobaya \
    "${EXTRA_ARGS[@]}"

clgpry-run \
    --priors-path "$DATA_DIR/priors_file.ini" \
    --likelihood-source "$DATA_DIR/likelihood_file.py" \
    --sampler-ini "$DATA_DIR/sampler_file.ini" \
    --data-sacc-path "$DATA_DIR/clusters_sacc_file_cov.sacc" \
    --checkpoint "$OUTPUT_DIR/GPRY_OUTPUT" \
    --random-seed 42 \
    "${EXTRA_ARGS[@]}"    

if [[ ${#EXTRA_ARGS[@]} -gt 0 ]]; then
    python - "$OUTPUT_DIR/loglike_values.npy" <<'PY'
import sys

import numpy as np

values = np.load(sys.argv[1])
if values.size != 2 or not np.isfinite(values).all():
    raise SystemExit(
        f"Expected two finite likelihood evaluations, got {values!r}"
    )
print(f"Functional likelihood evaluations passed: {values}")
PY
else
    CORNER_PLOT="$OUTPUT_DIR/GPRY_OUTPUT/images/surrogate_corner.png"
    if [[ ! -s "$CORNER_PLOT" ]]; then
        echo "Expected sampler output was not generated: $CORNER_PLOT" >&2
        exit 1
    fi
    echo "Functional sampler output generated: $CORNER_PLOT"
fi
