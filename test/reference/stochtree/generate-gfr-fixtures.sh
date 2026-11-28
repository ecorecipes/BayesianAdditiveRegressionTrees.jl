#!/usr/bin/env bash
#
# Generate the StochTree 0.4.5 grow-from-root parity fixtures (milestone M7).
#
#   test/reference/stochtree/generate-gfr-fixtures.sh <output directory> [compact|full]
#
# Steps, as in generate-fixtures.sh:
#   1. build a second instrumented engine, with instrumentation-gfr.patch
#      applied after instrumentation.patch, if it is not built;
#   2. write the cases (make-gfr-cases.jl);
#   3. run the instrumented engine on every case through its public `bart()`
#      (run-engine.R, which reads num_gfr and cutpoint_grid_size from the case);
#   4. run the unpatched engine of the reference environment on the same cases
#      and require byte-identical results;
#   5. transcribe the event streams (make-gfr-fixtures.jl) into the set
#      stochtree-0.4.5-gfr.
#
# Work files go under $REFERENCE_DIR/stochtree-instrumented-gfr/work
# (git-ignored).

set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
[[ $# -ge 1 && $# -le 2 ]] || { echo "usage: generate-gfr-fixtures.sh <output directory> [compact|full]" >&2; exit 2; }
out="$1"
mode="${2:-compact}"
case "$mode" in compact|full) ;; *) echo "generate-gfr-fixtures.sh: mode must be compact or full, got '$mode'" >&2; exit 2 ;; esac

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

engine="$REFERENCE_DIR/stochtree-instrumented-gfr"
if [[ ! -f "$engine/build-info.txt" ]] ||
    ! grep -q "patch_sha256=$(sha256_of "$here/instrumentation.patch")" "$engine/build-info.txt" ||
    ! grep -q "extra_patch_sha256=$(sha256_of "$here/instrumentation-gfr.patch")" "$engine/build-info.txt"; then
    STOCHTREE_INSTRUMENTED_OUT="$engine" STOCHTREE_EXTRA_PATCH="$here/instrumentation-gfr.patch" \
        "$here/build-instrumented.sh"
fi
instrumented_lib="$engine/r-lib"
stock_lib="$REFERENCE_DIR/r-lib"

work="$engine/work"
if [[ -d "$work" ]]; then
    find "$work" -mindepth 1 -delete
fi
mkdir -p "$work/cases"

"${julia_cmd[@]}" --startup-file=no "$here/make-gfr-cases.jl" "$work/cases"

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
            echo "generate-gfr-fixtures.sh: the instrumented and the unpatched engine disagree on case $name" >&2
            exit 1
        fi
    fi
done

reference_manifest="$REFERENCE_DIR/manifest.json"
if [[ ! -f "$reference_manifest" ]]; then
    echo "generate-gfr-fixtures.sh: $reference_manifest is missing; run test/reference/setup.sh first" >&2
    exit 1
fi
lenient=false
grep -Eq '"lenient"[[:space:]]*:[[:space:]]*true' "$reference_manifest" && lenient=true
note="Generated on the pinned reference runner."
if [[ "$lenient" == "true" ]]; then
    note="DEVELOPMENT EVIDENCE: generated on a machine that is not the reference platform (lenient reference manifest)."
fi
{
    cat "$engine/build-info.txt"
    echo "runner=$runner"
    echo "reference_manifest_sha256=$(sha256_of "$reference_manifest")"
    echo "reference_manifest_lenient=$lenient"
    echo "note=$note"
} > "$work/cases/platform.txt"

"${julia_cmd[@]}" --startup-file=no --project="$here" -e 'using Pkg; Pkg.instantiate()'
"${julia_cmd[@]}" --startup-file=no --project="$here" "$here/make-gfr-fixtures.jl" "$work" "$out" "$mode"
