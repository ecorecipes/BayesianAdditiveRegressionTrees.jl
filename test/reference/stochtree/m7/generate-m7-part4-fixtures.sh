#!/usr/bin/env bash
#
# Generate the StochTree 0.4.5 parity fixtures of milestone M7, part 4
# (Bayesian causal forests and complementary log-log outcomes).
#
#   test/reference/stochtree/m7/generate-m7-part4-fixtures.sh <output directory>
#
# Steps:
#   1. write the cases (make-m7-part4-cases.jl);
#   2. run the unpatched engine of the reference environment on every case
#      through its public bcf() and bart() (run-engine-m7-part4.R);
#   3. transcribe the outputs (make-m7-part4-fixtures.jl) into the set
#      stochtree-0.4.5-m7-part4.
#
# No kernel harness is built: neither model goes through Eigen on the path the
# cases exercise. Work files go under $REFERENCE_DIR/stochtree-m7-part4/work
# (git-ignored).

set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
[[ $# -eq 1 ]] || { echo "usage: generate-m7-part4-fixtures.sh <output directory>" >&2; exit 2; }
out="$1"

export REFERENCE_DIR="${REFERENCE_DIR:-$here/../../.env}"
REFERENCE_DIR="$(cd "$REFERENCE_DIR" && pwd -P)"
runner="${REFERENCE_RUNNER:-local}"
read -r -a julia_cmd <<< "${REFERENCE_JULIA:-julia}"
stock_lib="$REFERENCE_DIR/r-lib"
[[ -d "$stock_lib/stochtree" ]] || { echo "generate-m7-part4-fixtures.sh: no stochtree in $stock_lib; run test/reference/setup.sh" >&2; exit 1; }

sha256_of() {
    if command -v sha256sum > /dev/null 2>&1; then
        sha256sum "$1" | cut -d' ' -f1
    else
        shasum -a 256 "$1" | cut -d' ' -f1
    fi
}

work="$REFERENCE_DIR/stochtree-m7-part4/work"
if [[ -d "$work" ]]; then
    find "$work" -mindepth 1 -delete
fi
mkdir -p "$work/cases"

"${julia_cmd[@]}" --startup-file=no "$here/make-m7-part4-cases.jl" "$work/cases"

for case_dir in "$work"/cases/*/; do
    case_dir="${case_dir%/}"
    echo "==> engine run: $(basename "$case_dir")"
    R_LIBS="$stock_lib" Rscript --vanilla "$here/run-engine-m7-part4.R" \
        "$case_dir" "$case_dir/stock" "$stock_lib"
done

reference_manifest="$REFERENCE_DIR/manifest.json"
[[ -f "$reference_manifest" ]] || { echo "generate-m7-part4-fixtures.sh: $reference_manifest is missing" >&2; exit 1; }
lenient=false
grep -Eq '"lenient"[[:space:]]*:[[:space:]]*true' "$reference_manifest" && lenient=true
note="Generated on the pinned reference runner."
if [[ "$lenient" == "true" ]]; then
    note="DEVELOPMENT EVIDENCE: generated on a machine that is not the reference platform (lenient reference manifest)."
fi
{
    echo "archive_sha256=$(sha256_of "$REFERENCE_DIR/downloads/stochtree_0.4.5.tar.gz")"
    echo "compiler=$($(R CMD config CXX17 | cut -d' ' -f1) --version | head -n 1)"
    echo "r_version=$(R --version | head -n 1)"
    echo "runner=$runner"
    echo "reference_manifest_sha256=$(sha256_of "$reference_manifest")"
    echo "reference_manifest_lenient=$lenient"
    echo "note=$note"
} > "$work/cases/platform.txt"

"${julia_cmd[@]}" --startup-file=no --project="$here/.." -e 'using Pkg; Pkg.instantiate()'
"${julia_cmd[@]}" --startup-file=no --project="$here/.." "$here/make-m7-part4-fixtures.jl" \
    "$work" "$out"
