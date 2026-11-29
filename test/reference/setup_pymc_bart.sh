#!/usr/bin/env bash
#
# The PyMC-BART 0.13.1 virtual environment of the M9 particle-Gibbs screen
# (test/reference/test_m9_pymc_bart_oracles.jl and
# run_m9_pymc_bart_equivalence.jl). The Python layer of setup.sh needs the
# pinned CPython 3.13 on Linux x86-64 (its lock has Linux hashes), so
# PyMC-BART gets its own environment, built here on any platform:
#
#   test/reference/setup_pymc_bart.sh
#
# Writes REFERENCE_DIR/pymc-bart-venv (default test/reference/.env/pymc-bart-venv,
# git-ignored) with the versions of requirements-pymc-bart.txt. The
# interpreter is PYMC_BART_PYTHON if set, otherwise the CPython 3.13 that
# setup_bartz.sh placed in REFERENCE_DIR/bartz-python, otherwise python3.13.

set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
REFERENCE_DIR="${REFERENCE_DIR:-$here/.env}"
venv="$REFERENCE_DIR/pymc-bart-venv"

python="${PYMC_BART_PYTHON:-}"
if [[ -z "$python" ]]; then
    python="$(ls "$REFERENCE_DIR"/bartz-python/cpython-3.13*/bin/python3.13 2> /dev/null | head -n 1 || true)"
fi
[[ -n "$python" ]] || python="python3.13"

"$python" -m venv "$venv"
"$venv/bin/python" -m pip install --quiet -r "$here/requirements-pymc-bart.txt"
"$venv/bin/python" -I -c 'import pymc, pymc_bart; print("pymc-bart", pymc_bart.__version__, "pymc", pymc.__version__)'
