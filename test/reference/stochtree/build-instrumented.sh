#!/usr/bin/env bash
#
# Build the INSTRUMENTED StochTree 0.4.5 used to produce golden parity
# fixtures (lab/wiki/plan/parity-mode.md, lab/wiki/parity/stochtree-gaussian-mcmc.md).
#
# StochTree is MIT-licensed and on the port route, so its source may be
# patched. The patch (instrumentation.patch, next to this script) adds a
# logging header and calls to it; it changes no arithmetic. It touches only
# files that are StochTree's own: none of the eight headers its notice names
# as derived from Apache-2.0 projects, and nothing vendored.
#
# What this does:
#   1. takes the CRAN source archive stochtree_0.4.5.tar.gz (the one the
#      licence audit hashed), downloading it if the reference environment has
#      not already, and checks its SHA-256;
#   2. unpacks it, applies the patch;
#   3. installs it with R CMD INSTALL into a private library,
#      $REFERENCE_DIR/stochtree-instrumented/r-lib, with floating-point
#      contraction off, and audits the compile lines for the flag.
#
# Nothing is installed outside $REFERENCE_DIR (default test/reference/.env,
# git-ignored). The built library is never published; only the data it
# produces is.
#
# Usage: test/reference/stochtree/build-instrumented.sh
# Needs: R with the packages cpp11, BH and R6 on its library path (the
# reference environment's r-lib is added if it exists), a C++17 compiler,
# patch, and curl or wget if the archive must be downloaded.

set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
REFERENCE_DIR="${REFERENCE_DIR:-$here/../.env}"
mkdir -p "$REFERENCE_DIR"
REFERENCE_DIR="$(cd "$REFERENCE_DIR" && pwd -P)"

version=0.4.5
archive_sha256=9a6ad562fdf72e3dd69d1b173a8841db8610b9ddbc22166b31658cff4779e864
archive="$REFERENCE_DIR/downloads/stochtree_${version}.tar.gz"
# STOCHTREE_INSTRUMENTED_OUT and STOCHTREE_EXTRA_PATCH (milestone M7) build a
# second instrumented engine with a further patch applied after the first,
# without touching the default build.
out="${STOCHTREE_INSTRUMENTED_OUT:-$REFERENCE_DIR/stochtree-instrumented}"
extra_patch="${STOCHTREE_EXTRA_PATCH:-}"
lib="$out/r-lib"

sha256_of() {
    if command -v sha256sum > /dev/null 2>&1; then
        sha256sum "$1" | cut -d' ' -f1
    else
        shasum -a 256 "$1" | cut -d' ' -f1
    fi
}

fetch() {
    if command -v curl > /dev/null 2>&1; then
        curl -fsSL -o "$2" "$1"
    else
        wget -q -O "$2" "$1"
    fi
}

mkdir -p "$REFERENCE_DIR/downloads"
if [[ ! -f "$archive" ]]; then
    fetch "https://cran.r-project.org/src/contrib/stochtree_${version}.tar.gz" "$archive" ||
        fetch "https://cran.r-project.org/src/contrib/Archive/stochtree/stochtree_${version}.tar.gz" "$archive"
fi
got="$(sha256_of "$archive")"
if [[ "$got" != "$archive_sha256" ]]; then
    echo "build-instrumented.sh: $archive has SHA-256 $got, expected $archive_sha256" >&2
    exit 1
fi

# Start again every time: a half-patched tree must never be built.
if [[ -d "$out" ]]; then
    find "$out" -mindepth 1 -delete
fi
mkdir -p "$out/src" "$lib"
tar -xzf "$archive" -C "$out/src"
patch -d "$out/src/stochtree" -p1 --no-backup-if-mismatch < "$here/instrumentation.patch"
if [[ -n "$extra_patch" ]]; then
    patch -d "$out/src/stochtree" -p1 --no-backup-if-mismatch < "$extra_patch"
fi

# The compiler flags: the reference environment's Makevars if it exists,
# otherwise one written here. Either way contraction is off.
makevars="$out/Makevars"
for var in CFLAGS CXXFLAGS CXX11FLAGS CXX14FLAGS CXX17FLAGS CXX20FLAGS CXX23FLAGS FFLAGS FCFLAGS; do
    echo "${var} += -ffp-contract=off"
done > "$makevars"
: > "$out/Renviron"
: > "$out/Rprofile"

# The private library first; the reference environment's library after it for
# cpp11, BH and R6. R's own library is always searched last.
libs="$lib"
if [[ -d "$REFERENCE_DIR/r-lib" ]]; then
    libs="$lib:$REFERENCE_DIR/r-lib"
fi

log="$out/build.log"
if ! R_LIBS="$libs" R_MAKEVARS_USER="$makevars" R_ENVIRON_USER="$out/Renviron" \
    R_PROFILE_USER="$out/Rprofile" \
    R CMD INSTALL --no-docs --no-multiarch --no-test-load --library="$lib" \
    "$out/src/stochtree" > "$log" 2>&1; then
    tail -n 60 "$log" >&2
    echo "build-instrumented.sh: R CMD INSTALL failed; see $log" >&2
    exit 1
fi

# A compile line is one that compiles a C or C++ source file to an object,
# whatever the compiler is called.
compile_pattern=' -c [^ ]*\.(cpp|cc|c)( |$)'
compile_lines="$(grep -cE "$compile_pattern" "$log" || true)"
missing="$(grep -E "$compile_pattern" "$log" | grep -vc -- '-ffp-contract=off' || true)"
suspect="$(grep -E "$compile_pattern" "$log" | grep -cE -- '-march=|-mfma|-ffast-math|-Ofast' || true)"
compiler="$(R CMD config CXX17 2> /dev/null || echo unknown)"
compiler_version="$($compiler --version 2> /dev/null | head -n 1 || echo unknown)"

cat > "$out/build-info.txt" <<EOF
engine=stochtree
version=$version
archive_sha256=$archive_sha256
patch_sha256=$(sha256_of "$here/instrumentation.patch")
extra_patch_sha256=$([[ -n "$extra_patch" ]] && sha256_of "$extra_patch" || echo none)
compile_lines=$compile_lines
compile_lines_without_fp_contract_off=$missing
compile_lines_with_march_fma_or_fast_math=$suspect
compiler=$compiler_version
r_version=$(R --version | head -n 1)
EOF
cat "$out/build-info.txt"

if [[ "$compile_lines" == "0" || "$missing" != "0" ]]; then
    echo "build-instrumented.sh: the build did not use -ffp-contract=off on every compile line" >&2
    exit 1
fi
echo "instrumented stochtree $version installed in $lib"
