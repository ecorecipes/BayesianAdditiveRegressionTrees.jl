#!/usr/bin/env bash
#
# The bartz 0.14.0 virtual environment of the M9 fixed-depth comparisons
# (test/reference/test_bartz_oracles.jl and run_bartz_equivalence.jl). bartz
# needs Python 3.11 or later; the Python layer of setup.sh needs the pinned
# CPython 3.13 on Linux x86-64, so bartz gets its own environment, built here
# on any platform:
#
#   test/reference/setup_bartz.sh
#
# Writes REFERENCE_DIR/bartz-venv (default test/reference/.env/bartz-venv,
# git-ignored). The interpreter is BARTZ_PYTHON if set, otherwise CPython
# 3.13 obtained by uv (command UV, default `uv`) into
# REFERENCE_DIR/bartz-python. bartz comes from its PyPI sdist, checked
# against BARTZ_SDIST_SHA256 in pins.env, and its dependencies at the
# versions of requirements-bartz.txt.

set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
# shellcheck source=/dev/null
source "$here/pins.env"
REFERENCE_DIR="${REFERENCE_DIR:-$here/.env}"
venv="$REFERENCE_DIR/bartz-venv"
downloads="$REFERENCE_DIR/downloads"
mkdir -p "$downloads"

archive="$downloads/bartz-$BARTZ_VERSION.tar.gz"
if [[ ! -f "$archive" ]]; then
    curl -fsSL -o "$archive" \
        "https://files.pythonhosted.org/packages/source/b/bartz/bartz-$BARTZ_VERSION.tar.gz"
fi
actual="$(shasum -a 256 "$archive" | cut -d' ' -f1)"
if [[ "$actual" != "$BARTZ_SDIST_SHA256" ]]; then
    echo "bartz sdist SHA-256 is $actual, pinned $BARTZ_SDIST_SHA256" >&2
    exit 1
fi

if [[ -n "${BARTZ_PYTHON:-}" ]]; then
    "$BARTZ_PYTHON" -m venv "$venv"
    "$venv/bin/python" -m pip install --quiet -r "$here/requirements-bartz.txt" "$archive"
else
    uv="${UV:-uv}"
    export UV_PYTHON_INSTALL_DIR="$REFERENCE_DIR/bartz-python"
    "$uv" venv --quiet --python 3.13 "$venv"
    "$uv" pip install --quiet --python "$venv/bin/python" \
        -r "$here/requirements-bartz.txt" "$archive"
fi
"$venv/bin/python" -I -c 'import bartz, jax; print("bartz", bartz.__version__, "jax", jax.__version__)'
