#!/usr/bin/env bash
#
# Generate the fixtures of backlog gap 30 (reading a model saved by
# StochTree 0.4.5) into the set stochtree-0.4.5-import.
#
#   test/reference/stochtree/import/generate-import-fixtures.sh <output directory>
#
# Runs the unpatched engine of the reference environment through its public
# bart(), bcf(), save*ModelToJsonFile, create*ModelFromJsonFile and predict()
# (run-engine-import.R), then writes manifest.json beside the files. No
# instrumented build and no Julia step are needed: the fixtures are the saved
# models and what StochTree's own predict() returns for them.
#
# Environment:
#   REFERENCE_DIR     the reference environment (default test/reference/.env)
#   REFERENCE_RUNNER  label recorded in the manifest (default "local")

set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
[[ $# -eq 1 ]] || { echo "usage: generate-import-fixtures.sh <output directory>" >&2; exit 2; }
out="$1"
[[ ! -e "$out/manifest.json" ]] || { echo "generate-import-fixtures.sh: $out already holds a set" >&2; exit 1; }

export REFERENCE_DIR="${REFERENCE_DIR:-$here/../../.env}"
REFERENCE_DIR="$(cd "$REFERENCE_DIR" && pwd -P)"
runner="${REFERENCE_RUNNER:-local}"
stock_lib="$REFERENCE_DIR/r-lib"
[[ -d "$stock_lib/stochtree" ]] || { echo "generate-import-fixtures.sh: no stochtree in $stock_lib; run test/reference/setup.sh" >&2; exit 1; }

sha256_of() {
    if command -v sha256sum > /dev/null 2>&1; then
        sha256sum "$1" | cut -d' ' -f1
    else
        shasum -a 256 "$1" | cut -d' ' -f1
    fi
}

mkdir -p "$out"
OMP_NUM_THREADS=1 R_LIBS="$stock_lib" Rscript --vanilla "$here/run-engine-import.R" "$out"

reference_manifest="$REFERENCE_DIR/manifest.json"
[[ -f "$reference_manifest" ]] || { echo "generate-import-fixtures.sh: $reference_manifest is missing" >&2; exit 1; }
lenient=false
grep -Eq '"lenient"[[:space:]]*:[[:space:]]*true' "$reference_manifest" && lenient=true
note="Generated on the pinned reference runner."
if [[ "$lenient" == "true" ]]; then
    note="DEVELOPMENT EVIDENCE: generated on a machine that is not the reference platform (lenient reference manifest)."
fi
engine_version="$(sed -n 's/^stochtree_version=//p' "$out/engine.txt")"
r_version="$(sed -n 's/^r_version=//p' "$out/engine.txt")"
rm "$out/engine.txt"

{
    echo "{"
    echo "  \"set_id\": \"stochtree-0.4.5-import\","
    echo "  \"description\": \"Models saved by StochTree's R package with saveBARTModelToJsonFile and saveBCFModelToJsonFile, and the posterior draws its predict() returns for them after createBARTModelFromJsonFile or createBCFModelFromJsonFile, on new rows (backlog gap 30). <case>.model.json is the saved model as written; <case>.inputs.csv the new rows with a header; <case>.<term>.<scale>.csv the draws, rows by samples, 17 significant digits.\","
    echo "  \"generated_at\": \"$(date -u +%Y-%m-%dT%H:%M:%SZ)\","
    echo "  \"engine\": {\"id\": \"stochtree\", \"version\": \"$engine_version\", \"component\": \"stochtree-r (unpatched build of the reference environment)\", \"archive_sha256\": \"$(sha256_of "$REFERENCE_DIR/downloads/stochtree_0.4.5.tar.gz")\"},"
    echo "  \"r_version\": \"$r_version\","
    echo "  \"generator\": {\"script\": \"test/reference/stochtree/import/run-engine-import.R\", \"sha256\": \"$(sha256_of "$here/run-engine-import.R")\"},"
    echo "  \"platform\": {\"os\": \"$(uname -s)\", \"arch\": \"$(uname -m)\", \"note\": \"$note\"},"
    echo "  \"reference_environment\": {\"manifest_sha256\": \"$(sha256_of "$reference_manifest")\", \"lenient\": $lenient, \"runner\": \"$runner\"},"
    echo "  \"files\": {"
    first=true
    for f in "$out"/*; do
        name="$(basename "$f")"
        [[ "$name" == "manifest.json" ]] && continue
        $first || echo ","
        first=false
        printf '    "%s": "%s"' "$name" "$(sha256_of "$f")"
    done
    echo ""
    echo "  }"
    echo "}"
} > "$out/manifest.json"
echo "wrote $out"
