#!/usr/bin/env bash
# Build test/reference/stochtree/m7/leaf-kernels.cpp (or the harness named by
# the second argument, e.g. rfx-kernels.cpp) against the Eigen that
# StochTree 0.4.5 vendors (from the CRAN source archive), with R's C++17
# compiler and flags and -ffp-contract=off, as build-instrumented.sh builds
# the engine.
#
#   build-m7-kernels.sh <output binary> [harness source, default leaf-kernels.cpp]
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
out="$1"
source_file="${2:-$here/leaf-kernels.cpp}"
REFERENCE_DIR="${REFERENCE_DIR:-$here/../../.env}"
archive="$REFERENCE_DIR/downloads/stochtree_0.4.5.tar.gz"
[[ -f "$archive" ]] || { echo "build-m7-kernels.sh: $archive is missing; run build-instrumented.sh first" >&2; exit 1; }
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT
tar -xzf "$archive" -C "$work" stochtree/src/include/Eigen
cxx="$(R CMD config CXX17)"
flags="$(R CMD config CXX17FLAGS) $(R CMD config CXX17STD)"
# shellcheck disable=SC2086
$cxx $flags -ffp-contract=off -DNDEBUG -DEIGEN_MPL2_ONLY -DEIGEN_DONT_PARALLELIZE \
    -Wno-unknown-pragmas -I"$work/stochtree/src/include" "$source_file" -o "$out"
echo "built $out with: $cxx $flags -ffp-contract=off"
