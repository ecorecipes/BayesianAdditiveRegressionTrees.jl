#!/usr/bin/env bash
#
# Generate the StochTree 0.4.5 golden parity fixtures.
#
#   test/reference/stochtree/generate-fixtures.sh <output directory> [compact|full]
#
# Steps:
#   1. build the instrumented engine if it is not built (build-instrumented.sh);
#   2. write the cases (make-cases.jl);
#   3. run the instrumented engine on every case through its public `bart()`
#      (run-engine.R), with its event stream switched on;
#   4. where the unpatched engine is installed in the reference environment,
#      run it on the same cases and require byte-identical results: the
#      instrumentation must not change what the engine computes;
#   5. transcribe the event streams into the fixture format (make-fixtures.jl).
#
# `compact` (the default) writes the small sets kept in the repository under
# test/fixtures/; `full` keeps every tree update and is what CI uploads.
#
# Work files go under $REFERENCE_DIR/stochtree-instrumented/work
# (git-ignored). The output directory must not already hold the two sets.
#
# Environment:
#   REFERENCE_DIR     the reference environment (default test/reference/.env)
#   REFERENCE_RUNNER  label recorded in the manifests (default "local")
#   REFERENCE_JULIA   Julia command, may include arguments (default "julia")

set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
[[ $# -ge 1 && $# -le 2 ]] || { echo "usage: generate-fixtures.sh <output directory> [compact|full]" >&2; exit 2; }
out="$1"
mode="${2:-compact}"
case "$mode" in compact|full) ;; *) echo "generate-fixtures.sh: mode must be compact or full, got '$mode'" >&2; exit 2 ;; esac

export REFERENCE_DIR="${REFERENCE_DIR:-$here/../.env}"
mkdir -p "$REFERENCE_DIR"
REFERENCE_DIR="$(cd "$REFERENCE_DIR" && pwd -P)"
runner="${REFERENCE_RUNNER:-local}"
read -r -a julia_cmd <<< "${REFERENCE_JULIA:-julia}"

sha256_of() {
    if command -v sha256sum > /dev/null 2>&1; then
        sha256sum "$1" | cut -d' ' -f1
    else
        shasum -a 256 "$1" | cut -d' ' -f1
    fi
}

engine="$REFERENCE_DIR/stochtree-instrumented"
if [[ ! -f "$engine/build-info.txt" ]] ||
    ! grep -q "patch_sha256=$(sha256_of "$here/instrumentation.patch")" "$engine/build-info.txt"; then
    "$here/build-instrumented.sh"
fi
instrumented_lib="$engine/r-lib"
stock_lib="$REFERENCE_DIR/r-lib"

work="$engine/work"
if [[ -d "$work" ]]; then
    find "$work" -mindepth 1 -delete
fi
mkdir -p "$work/cases"

"${julia_cmd[@]}" --startup-file=no "$here/make-cases.jl" "$work/cases"

libs_instrumented="$instrumented_lib"
[[ -d "$stock_lib" ]] && libs_instrumented="$instrumented_lib:$stock_lib"

for case_dir in "$work"/cases/*/; do
    case_dir="${case_dir%/}"
    name="$(basename "$case_dir")"
    echo "==> engine run: $name"
    steps="$(grep '^steps=' "$case_dir/case.txt" | cut -d= -f2)"
    (
        export STOCHTREE_PARITY_LOG="$case_dir/events.bin"
        if [[ "$steps" == "true" ]]; then export STOCHTREE_PARITY_STEPS=1; fi
        R_LIBS="$libs_instrumented" Rscript --vanilla "$here/run-engine.R" \
            "$case_dir" "$case_dir/instrumented" "$instrumented_lib"
    )
    if [[ -d "$stock_lib/stochtree" ]]; then
        R_LIBS="$stock_lib" Rscript --vanilla "$here/run-engine.R" \
            "$case_dir" "$case_dir/stock" "$stock_lib"
        identical=true
        for f in scalars sigma2_global sigma2_leaf y_hat_train; do
            cmp -s "$case_dir/instrumented/$f.f64le" "$case_dir/stock/$f.f64le" || identical=false
        done
        echo "$identical" > "$case_dir/stock-identical.txt"
        if [[ "$identical" != "true" ]]; then
            echo "generate-fixtures.sh: the instrumented and the unpatched engine disagree on case $name" >&2
            exit 1
        fi
    fi
done

# Replicate runs for the statistical check: the engine on the "small" case
# under thirty-two other seeds, with no event stream. Only what bart() returns
# is kept.
mkdir -p "$work/replicates"
for seed in $(seq 1001 1032); do
    rep="$work/replicates/seed-$seed"
    mkdir -p "$rep"
    cp "$work/cases/small/X.f64le" "$work/cases/small/y.f64le" "$rep/"
    sed -e "s/^seed=.*/seed=$seed/" -e "s/^num_mcmc=.*/num_mcmc=150/" \
        "$work/cases/small/case.txt" > "$rep/case.txt"
    R_LIBS="$libs_instrumented" Rscript --vanilla "$here/run-engine.R" \
        "$rep" "$rep/instrumented" "$instrumented_lib"
done
echo "==> engine runs: 32 replicates of small"

# What the manifests record about where the numbers came from.
reference_manifest="$REFERENCE_DIR/manifest.json"
if [[ ! -f "$reference_manifest" ]]; then
    echo "generate-fixtures.sh: $reference_manifest is missing; run test/reference/setup.sh first" >&2
    exit 1
fi
lenient=false
grep -Eq '"lenient"[[:space:]]*:[[:space:]]*true' "$reference_manifest" && lenient=true
note="Generated on the pinned reference runner."
if [[ "$lenient" == "true" ]]; then
    note="DEVELOPMENT EVIDENCE: generated on a machine that is not the reference platform (lenient reference manifest). The record is the set the CI workflow parity-fixtures produces on ubuntu-24.04."
fi
{
    cat "$engine/build-info.txt"
    echo "runner=$runner"
    echo "reference_manifest_sha256=$(sha256_of "$reference_manifest")"
    echo "reference_manifest_lenient=$lenient"
    echo "note=$note"
} > "$work/cases/platform.txt"

"${julia_cmd[@]}" --startup-file=no --project="$here" -e 'using Pkg; Pkg.instantiate()'
"${julia_cmd[@]}" --startup-file=no --project="$here" "$here/make-fixtures.jl" "$work" "$out" "$mode"
