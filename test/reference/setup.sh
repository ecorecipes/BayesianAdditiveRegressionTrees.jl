#!/usr/bin/env bash
#
# BART reference environment: every reviewed BART engine at a pinned release,
# installed directly on this machine into one project-local directory, with
# floating-point contraction off in every source build. The engines are RUN
# as black-box oracles; nothing here reads their source.
#
# The reference platform is the pinned CI runner (ubuntu-24.04, x86-64) with
# the R, Python, Java and Julia versions of pins.env; see README.md and
# decision 0009.
# On any other machine this script still works, as a smoke test: it then
# needs --lenient and writes a manifest marked "lenient": true.
#
# Everything is written under REFERENCE_DIR (default: test/reference/.env,
# git-ignored): the R library, the Python virtual environment, a Julia depot,
# downloads, logs and manifest.json. Nothing is installed into a system or
# user-global location, ~/.R/Makevars is neither read nor written, and sudo
# is never used. R, Python, a C/C++/Fortran toolchain and (for bartMachine) a
# JDK must already be on the machine; in CI the setup actions provide them.
#
# Usage:
#   test/reference/setup.sh [--lenient] [--download-only]
#
#   --lenient        allow a machine that is not the reference platform or
#                    whose R, Python or Julia differ from pins.env. Layers
#                    that cannot be installed there are skipped and said so,
#                    and a core engine that fails to build is recorded
#                    instead of stopping the setup. The manifest is marked
#                    lenient, lists the problems, and is not a reference
#                    manifest.
#   --download-only  download every R engine archive, check its SHA-256 and
#                    its declared package and version, and stop. Installs
#                    nothing.
#
# Switches (environment, 1 or 0):
#   WITH_BARTMACHINE=1  WITH_BARTBMA=1  WITH_BARTPY=1  WITH_XBART_R=1
#   WITH_FLEXBART=1
#   WITH_XBART_PY=1     WITH_BARTJL=1   optional engines, on by default
#   WITH_STOCHTREE_PY_SOURCE=0   rebuild stochtree (Python) from its sdist
#   OPTIONAL_SOFT_FAIL=1   an optional engine that fails is recorded in the
#                          manifest and setup continues; 0 stops instead
#   REFERENCE_STRICT_FP=0  1: fail if an R engine compile line lacks
#                          -ffp-contract=off
# Other environment:
#   REFERENCE_DIR       where everything goes (no whitespace in the path)
#   REFERENCE_PYTHON    Python interpreter to build the venv from (python3)
#   REFERENCE_JULIA     Julia command, may include arguments (julia)
#   REFERENCE_RUNNER    label recorded in the manifest (CI sets the runner
#                       label; default "local")

set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"

lenient=0
download_only=0
for arg in "$@"; do
    case "$arg" in
        --lenient) lenient=1 ;;
        --download-only) download_only=1 ;;
        -h|--help) awk 'NR > 1 && !/^#/ { exit } NR > 1 { sub(/^# ?/, ""); print }' "${BASH_SOURCE[0]}"; exit 0 ;;
        *) echo "setup.sh: unknown argument '$arg' (see --help)" >&2; exit 2 ;;
    esac
done

# ---- pins -------------------------------------------------------------------
set -a
# shellcheck source=pins.env
. "$here/pins.env"
set +a

WITH_BARTMACHINE="${WITH_BARTMACHINE:-1}"
WITH_BARTBMA="${WITH_BARTBMA:-1}"
WITH_BARTPY="${WITH_BARTPY:-1}"
WITH_XBART_R="${WITH_XBART_R:-1}"
WITH_XBART_PY="${WITH_XBART_PY:-1}"
WITH_BARTJL="${WITH_BARTJL:-1}"
WITH_FLEXBART="${WITH_FLEXBART:-1}"
WITH_STOCHTREE_PY_SOURCE="${WITH_STOCHTREE_PY_SOURCE:-0}"
WITH_SOFTBART="${WITH_SOFTBART:-1}"
OPTIONAL_SOFT_FAIL="${OPTIONAL_SOFT_FAIL:-1}"
export REFERENCE_STRICT_FP="${REFERENCE_STRICT_FP:-0}"
for switch in WITH_FLEXBART WITH_BARTMACHINE WITH_BARTBMA WITH_BARTPY WITH_XBART_R WITH_XBART_PY \
    WITH_BARTJL WITH_STOCHTREE_PY_SOURCE OPTIONAL_SOFT_FAIL REFERENCE_STRICT_FP \
    WITH_SOFTBART; do
    case "${!switch}" in
        0|1) ;;
        *) echo "setup.sh: $switch must be 0 or 1, got '${!switch}'" >&2; exit 2 ;;
    esac
done

# ---- where everything goes --------------------------------------------------
REFERENCE_DIR="${REFERENCE_DIR:-$here/.env}"
case "$REFERENCE_DIR" in
    *[[:space:]]*) echo "setup.sh: REFERENCE_DIR must not contain whitespace: '$REFERENCE_DIR'" >&2; exit 2 ;;
esac
mkdir -p "$REFERENCE_DIR"
REFERENCE_DIR="$(cd "$REFERENCE_DIR" && pwd -P)"
if [[ "$REFERENCE_DIR" == "/" || "$REFERENCE_DIR" == "$(cd "$HOME" && pwd -P)" ]]; then
    echo "setup.sh: refusing to use '$REFERENCE_DIR' as REFERENCE_DIR" >&2
    exit 2
fi
export REFERENCE_DIR
mkdir -p "$REFERENCE_DIR"/{downloads,engines.d,logs,status,r-lib}

log() { printf '\n==> %s\n' "$*"; }

sha256_of() {
    if command -v sha256sum > /dev/null 2>&1; then
        sha256sum "$1" | cut -d' ' -f1
    else
        shasum -a 256 "$1" | cut -d' ' -f1
    fi
}

# An optional layer failed: stop, or record and continue.
optional_failed() {
    if [[ "$OPTIONAL_SOFT_FAIL" == "1" ]]; then
        echo "SOFT FAILURE (recorded, setup continues): $1" >&2
    else
        echo "FAILURE: $1 (OPTIONAL_SOFT_FAIL=0)" >&2
        exit 1
    fi
}

# ---- an R session that sees only this environment ---------------------------
# R_LIBS_USER and R_LIBS_SITE both point at r-lib, so R's library path is
# r-lib plus its own base library. The user's Makevars, Renviron and Rprofile
# are replaced by files here, not edited: a personal ~/.Renviron could
# otherwise redirect the library, and a personal ~/.R/Makevars the flags.
#
# Floating-point contraction: GCC's default is -ffp-contract=fast, which may
# fuse a*b+c into one FMA where the target has it. Baseline x86-64 has no
# FMA, so this is a second line of defence against packages that raise the
# target themselves. install-r-engines.R then checks the compile lines in
# each engine's build log and records the result.
: > "$REFERENCE_DIR/Renviron"
: > "$REFERENCE_DIR/Rprofile"
for var in CFLAGS CXXFLAGS CXX11FLAGS CXX14FLAGS CXX17FLAGS CXX20FLAGS CXX23FLAGS FFLAGS FCFLAGS; do
    echo "${var} += -ffp-contract=off"
done > "$REFERENCE_DIR/Makevars"
# A package that links LAPACK (flexBART) is linked with R's FLIBS. On macOS,
# CRAN's R names the directories of a gfortran installation in FLIBS; when
# that installation is absent, the runtime libraries R itself ships are used.
flibs_dir="$(R CMD config FLIBS 2>/dev/null | tr ' ' '\n' | sed -n 's/^-L//p' | head -n 1)"
if [[ "$(uname -s)" == "Darwin" && -n "$flibs_dir" && ! -d "$flibs_dir" ]]; then
    r_lib_dir="$(R RHOME)/lib"
    echo "FLIBS = $r_lib_dir/libgfortran.5.dylib $r_lib_dir/libquadmath.0.dylib" >> "$REFERENCE_DIR/Makevars"
fi

# activate.sh is what a later step sources to use the environment: the same
# settings this script installs under, plus single-threaded numerics, because
# thread scheduling must not change reference output. A fixture script may
# raise the thread counts deliberately.
cat > "$REFERENCE_DIR/activate.sh" <<EOF
# Generated by test/reference/setup.sh. Source it; do not edit.
export REFERENCE_DIR="$REFERENCE_DIR"
export BART_REFERENCE_DIR="$REFERENCE_DIR"
export R_LIBS_USER="$REFERENCE_DIR/r-lib"
export R_LIBS_SITE="$REFERENCE_DIR/r-lib"
unset R_LIBS
export R_MAKEVARS_USER="$REFERENCE_DIR/Makevars"
export R_ENVIRON_USER="$REFERENCE_DIR/Renviron"
export R_PROFILE_USER="$REFERENCE_DIR/Rprofile"
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export RCPP_PARALLEL_NUM_THREADS=1
export LANG="\${LANG:-en_US.UTF-8}"
export TZ=Etc/UTC
if [ -d "$REFERENCE_DIR/venv/bin" ]; then
    export PATH="$REFERENCE_DIR/venv/bin:\$PATH"
fi
EOF
# shellcheck disable=SC1091
. "$REFERENCE_DIR/activate.sh"

command -v Rscript > /dev/null 2>&1 || { echo "setup.sh: Rscript is not on PATH" >&2; exit 1; }

# ---- download-only ----------------------------------------------------------
if [[ "$download_only" == "1" ]]; then
    log "Download-only check of the R engine archives"
    check_dir="$REFERENCE_DIR/download-check"
    for group in core flexbart bartmachine bartbma xbart; do
        REFERENCE_DIR="$check_dir" Rscript --vanilla "$here/install-r-engines.R" \
            --group "$group" --download-only
    done
    echo "Archives are in $check_dir/downloads. Nothing was installed."
    exit 0
fi

# ---- is this the reference platform? ----------------------------------------
deviations=()
os_name="$(uname -s)"
machine="$(uname -m)"
on_reference_platform=1
if [[ "$os_name" != "Linux" || "$machine" != "x86_64" ]]; then
    on_reference_platform=0
    deviations+=("platform is $os_name/$machine, the reference platform is Linux/x86_64")
fi

r_version="$(Rscript --vanilla -e 'cat(as.character(getRversion()))')"
[[ "$r_version" == "$R_VERSION" ]] || deviations+=("R is $r_version, pinned $R_VERSION")

read -r -a python_cmd <<< "${REFERENCE_PYTHON:-python3}"
python_version=""
if command -v "${python_cmd[0]}" > /dev/null 2>&1; then
    python_version="$("${python_cmd[@]}" -c 'import platform; print(platform.python_version())')"
fi
[[ "$python_version" == "$PYTHON_VERSION" ]] ||
    deviations+=("Python is ${python_version:-absent}, pinned $PYTHON_VERSION")

read -r -a julia_cmd <<< "${REFERENCE_JULIA:-julia}"
julia_version=""
if command -v "${julia_cmd[0]}" > /dev/null 2>&1; then
    julia_version="$("${julia_cmd[@]}" --startup-file=no -e 'print(VERSION)')"
fi
[[ "$julia_version" == "$JULIA_VERSION" ]] ||
    deviations+=("Julia is ${julia_version:-absent}, pinned $JULIA_VERSION")

if (( ${#deviations[@]} > 0 )); then
    echo "This machine differs from the pinned reference environment:" >&2
    printf '  - %s\n' "${deviations[@]}" >&2
    if [[ "$lenient" != "1" ]]; then
        echo "Stopping. Re-run with --lenient for a smoke-test environment; its manifest" >&2
        echo "is marked lenient and no fixture may be produced from it." >&2
        exit 1
    fi
    echo "Continuing because of --lenient. This is NOT a reference environment." >&2
fi

command -v gfortran > /dev/null 2>&1 ||
    echo "warning: gfortran is not on PATH; an engine with Fortran sources will fail to build" >&2

# ---- R engines --------------------------------------------------------------
# Dependencies come from a dated Posit Package Manager snapshot: prebuilt
# binaries for this distribution where the snapshot has them, source
# otherwise. Engines themselves are always built from their CRAN archives,
# whose hashes are pinned in install-r-engines.R.
export R_SNAPSHOT_SRC="https://packagemanager.posit.co/cran/${R_SNAPSHOT_DATE}"
export R_SNAPSHOT_BIN="$R_SNAPSHOT_SRC"
if [[ "$os_name" == "Linux" && -r /etc/os-release ]]; then
    codename="$(. /etc/os-release && echo "${VERSION_CODENAME:-}")"
    if [[ -n "$codename" ]]; then
        R_SNAPSHOT_BIN="https://packagemanager.posit.co/cran/__linux__/${codename}/${R_SNAPSHOT_DATE}"
    fi
fi

soft=()
if [[ "$OPTIONAL_SOFT_FAIL" == "1" ]]; then soft=(--soft); fi
install_r() { Rscript --vanilla "$here/install-r-engines.R" "$@"; }

# bcf (core group) and bartBMA link R's Fortran runtime (FLIBS). On macOS,
# R's Makeconf may name a gfortran version that is not the one installed (R
# 4.6 names 14.2.0, the CRAN gfortran installer for it may have left 12.2.0),
# and the runtime libraries R ships lack emutls_w. Then, and only for the
# core group and bartBMA, a copy of the project Makevars points FLIBS at the
# installed runtime; elsewhere nothing changes.
fortran_makevars="$R_MAKEVARS_USER"
if [[ "$os_name" == "Darwin" ]]; then
    flibs="$(R CMD config FLIBS 2> /dev/null || true)"
    first_dir="$(sed -n 's/^ *-L\([^ ]*\).*/\1/p' <<< "$flibs")"
    if [[ -n "$first_dir" && ! -d "$first_dir" ]]; then
        found="$(find "$(dirname "$first_dir")" -maxdepth 2 -name libgfortran.dylib 2> /dev/null |
            sort | tail -n 1)"
        if [[ -n "$found" ]]; then
            fdir="$(dirname "$found")"
            flags="-L$fdir"
            for lib in emutls_w heapt_w gfortran quadmath; do
                if ls "$fdir/lib$lib".* > /dev/null 2>&1; then flags+=" -l$lib"; fi
            done
            fortran_makevars="$REFERENCE_DIR/Makevars-fortran"
            { cat "$R_MAKEVARS_USER"; echo "FLIBS = $flags"; } > "$fortran_makevars"
            echo "FLIBS for bcf and bartBMA: $flags (R's Makeconf names the missing $first_dir)"
        fi
    fi
fi

# BART 2.9.10, dbarts 0.9-34, BayesTree 0.3-1.5, bcf 2.0.2,
# stochtree 0.4.5 (R). Strict: any mismatch stops the setup.
# Under --lenient a failure is recorded instead, so that the rest of the
# script can still be exercised on a machine that cannot build everything.
log "R engines: core (strict)"
if [[ "$lenient" == "1" ]]; then
    R_MAKEVARS_USER="$fortran_makevars" install_r --group core --soft
else
    R_MAKEVARS_USER="$fortran_makevars" install_r --group core
fi

if [[ "$WITH_FLEXBART" == "1" ]]; then
    log "R engines: flexBART $FLEXBART_VERSION (optional)"
    install_r --group flexbart ${soft[@]+"${soft[@]}"}
fi
# A JDK for bartMachine (M9), looked for without changing the system Java or
# any shell profile: JAVA_HOME when it is set and holds a java; otherwise, on
# macOS, a Homebrew openjdk@<JAVA_VERSION> keg (keg-only, so not on PATH) or
# what /usr/libexec/java_home reports for that version; on Linux, the
# directory actions/setup-java exports (JAVA_HOME_<v>_X64) or a distribution
# JDK under /usr/lib/jvm. The result is exported for this script only and
# written to activate.sh and to $REFERENCE_DIR/java_home, which the oracle
# harness reads; R's own configuration is never written (javareconf -e).
find_jdk() {
    local candidate
    local -a candidates=()
    [[ -n "${JAVA_HOME:-}" ]] && candidates+=("$JAVA_HOME")
    if [[ "$os_name" == "Darwin" ]]; then
        candidates+=("/opt/homebrew/opt/openjdk@${JAVA_VERSION}/libexec/openjdk.jdk/Contents/Home"
                     "/usr/local/opt/openjdk@${JAVA_VERSION}/libexec/openjdk.jdk/Contents/Home")
        candidate="$(/usr/libexec/java_home -v "$JAVA_VERSION" 2> /dev/null || true)"
        [[ -n "$candidate" ]] && candidates+=("$candidate")
    else
        local setup_java_var="JAVA_HOME_${JAVA_VERSION}_X64"
        [[ -n "${!setup_java_var:-}" ]] && candidates+=("${!setup_java_var}")
        candidates+=(/usr/lib/jvm/temurin-"${JAVA_VERSION}"-jdk-* /usr/lib/jvm/java-"${JAVA_VERSION}"-openjdk-*)
    fi
    for candidate in "${candidates[@]}"; do
        if [[ -x "$candidate/bin/java" && -x "$candidate/bin/javac" ]]; then
            echo "$candidate"
            return 0
        fi
    done
    return 1
}

if [[ "$WITH_BARTMACHINE" == "1" ]]; then
    log "R engines: bartMachine (optional; needs a JDK, Java >= $JAVA_VERSION)"
    if jdk="$(find_jdk)"; then
        export JAVA_HOME="$jdk"
        export PATH="$JAVA_HOME/bin:$PATH"
        echo "$JAVA_HOME" > "$REFERENCE_DIR/java_home"
        printf 'export JAVA_HOME=%q\nexport PATH="$JAVA_HOME/bin:$PATH"\n' "$JAVA_HOME" \
            >> "$REFERENCE_DIR/activate.sh"
        echo "JDK: $JAVA_HOME ($("$JAVA_HOME/bin/java" -version 2>&1 | head -n 1))"
    else
        rm -f "$REFERENCE_DIR/java_home"
        echo "No JDK found (JAVA_HOME unset or without java; no openjdk@$JAVA_VERSION found)" >&2
    fi
    # `R CMD javareconf -e <prog>` detects the JDK, exports the Java settings
    # and runs <prog>, without writing R's own configuration files (plain
    # javareconf would write into the R installation). It word-splits <prog>,
    # hence the wrapper file and the no-whitespace rule for REFERENCE_DIR.
    wrapper="$REFERENCE_DIR/install-bartmachine.sh"
    marker="$REFERENCE_DIR/status/bartmachine-installer-ran"
    rm -f "$marker"
    {
        echo '#!/usr/bin/env bash'
        printf 'touch %q\n' "$marker"
        printf 'exec Rscript --vanilla %q --group bartmachine' "$here/install-r-engines.R"
        if [[ "$OPTIONAL_SOFT_FAIL" == "1" ]]; then printf ' --soft'; fi
        echo
    } > "$wrapper"
    chmod +x "$wrapper"
    if R CMD javareconf -e "$wrapper" > "$REFERENCE_DIR/logs/javareconf.log" 2>&1; then
        cat "$REFERENCE_DIR/logs/javareconf.log"
    else
        cat "$REFERENCE_DIR/logs/javareconf.log" >&2
        # If no usable JDK was found the installer never ran. Run it directly
        # so that the failure is written to engines.d/ and reaches the
        # manifest instead of looking like an engine that was not requested.
        [[ -f "$marker" ]] || install_r --group bartmachine --soft || true
        optional_failed "bartMachine (see logs/javareconf.log and logs/bartmachine.install.log)"
    fi
fi

if [[ "$WITH_BARTBMA" == "1" ]]; then
    log "R engines: bartBMA (optional)"
    R_MAKEVARS_USER="$fortran_makevars" install_r --group bartbma ${soft[@]+"${soft[@]}"}
fi

if [[ "$WITH_SOFTBART" == "1" ]]; then
    log "R engines: SoftBart $SOFTBART_VERSION (optional)"
    install_r --group softbart ${soft[@]+"${soft[@]}"}
fi

if [[ "$WITH_XBART_R" == "1" ]]; then
    log "R engines: XBART at commit $XBART_COMMIT (optional)"
    install_r --group xbart ${soft[@]+"${soft[@]}"}
fi

# ---- Python -----------------------------------------------------------------
# requirements.txt is locked for CPython 3.13 on manylinux x86-64 with wheel
# hashes, so it can only be installed there. stochtree 0.4.5, pymc-bart 0.13.1
# (with bartrs 0.4.0) and bartz 0.14.0 are prebuilt wheels: their
# floating-point contraction setting was chosen by the upstream wheel build
# and cannot be controlled here.
venv="$REFERENCE_DIR/venv"
python_ok=0
if [[ "$on_reference_platform" != "1" ]]; then
    echo "Skipping the Python layer: the lock holds manylinux x86-64 wheels only." >&2
elif [[ "$python_version" != 3.13.* ]]; then
    echo "Skipping the Python layer: the lock needs CPython 3.13, found '${python_version:-none}'." >&2
else
    log "Python $python_version: virtual environment and locked packages (strict)"
    if [[ ! -x "$venv/bin/python" ||
          "$("$venv/bin/python" -c 'import platform; print(platform.python_version())' 2> /dev/null)" != "$python_version" ]]; then
        rm -rf "$venv"
        "${python_cmd[@]}" -m venv "$venv"
    fi
    lock_stamp="$(sha256_of "$here/requirements.txt") $python_version"
    if [[ -f "$venv/.lock-stamp" && "$(cat "$venv/.lock-stamp")" == "$lock_stamp" &&
          -f "$REFERENCE_DIR/pip-report.json" ]]; then
        echo "locked packages already installed from this requirements.txt; kept"
    else
        rm -f "$venv/.lock-stamp"
        "$venv/bin/python" -m pip install --no-cache-dir --require-hashes \
            --only-binary=:all: --report "$REFERENCE_DIR/pip-report.json" \
            -r "$here/requirements.txt"
        echo "$lock_stamp" > "$venv/.lock-stamp"
    fi
    python_ok=1
fi

# One optional source distribution, by exact version and hash, on top of the
# lock: pip_sdist <component> <distribution> <version> <sha256> [pip args].
# Compiled with contraction off; the compile lines are not audited.
pip_sdist() {
    local component="$1" dist="$2" version="$3" hash="$4"
    shift 4
    local stamp="$dist==$version sha256:$hash"
    if [[ -f "$REFERENCE_DIR/status/$component" && -f "$REFERENCE_DIR/status/$component.stamp" &&
          "$(cat "$REFERENCE_DIR/status/$component")" == "installed" &&
          "$(cat "$REFERENCE_DIR/status/$component.stamp")" == "$stamp" ]]; then
        echo "$component: already installed from this archive; kept"
        return 0
    fi
    rm -f "$REFERENCE_DIR/status/$component" "$REFERENCE_DIR/status/$component.stamp" \
        "$REFERENCE_DIR/pip-report-$component.json"
    echo "$dist==$version --hash=sha256:$hash" > "$REFERENCE_DIR/$component.requirements.txt"
    if CFLAGS="-O2 -ffp-contract=off" CXXFLAGS="-O2 -ffp-contract=off" FFLAGS="-O2 -ffp-contract=off" \
        "$venv/bin/python" -m pip install --no-cache-dir --require-hashes --no-deps \
            --no-binary "$dist" --report "$REFERENCE_DIR/pip-report-$component.json" "$@" \
            -r "$REFERENCE_DIR/$component.requirements.txt" > "$REFERENCE_DIR/logs/$component.log" 2>&1; then
        echo installed > "$REFERENCE_DIR/status/$component"
        echo "$stamp" > "$REFERENCE_DIR/status/$component.stamp"
        echo "$component: installed"
    else
        echo failed > "$REFERENCE_DIR/status/$component"
        optional_failed "$component (see logs/$component.log)"
    fi
}

if [[ "$python_ok" == "1" ]]; then
    # Optional: rebuild the stochtree Python extension from its sdist with
    # contraction off, replacing the wheel. The R build above is already
    # controlled; this matters only if Python-side stochtree fixtures are
    # wanted. Its status file is stochtree-py-source, kept apart from the
    # component so that a failure leaves the wheel's record intact.
    if [[ "$WITH_STOCHTREE_PY_SOURCE" == "1" ]]; then
        log "Python: stochtree $STOCHTREE_VERSION rebuilt from source (optional)"
        pip_sdist stochtree-py-source stochtree "$STOCHTREE_VERSION" "$STOCHTREE_SDIST_SHA256" \
            --force-reinstall
    fi
    # Optional: BartPy 0.0.2 (2019, sdist only). Its metadata requires the
    # retired `sklearn` distribution, so it is installed with --no-deps on top
    # of the locked environment.
    if [[ "$WITH_BARTPY" == "1" ]]; then
        log "Python: BartPy $BARTPY_VERSION (optional)"
        pip_sdist bartpy bartpy "$BARTPY_VERSION" "$BARTPY_SHA256" --no-build-isolation
    fi
    # Optional: the xbart Python package (2019-2020, sdist only on Linux). It
    # may not build on a current Python; the manifest then records the failure.
    if [[ "$WITH_XBART_PY" == "1" ]]; then
        log "Python: xbart $XBART_PY_VERSION (optional)"
        hash_var="XBART_PY_SHA256_${XBART_PY_VERSION//./_}"
        if [[ -z "${!hash_var:-}" ]]; then
            echo "setup.sh: pins.env has no hash for xbart $XBART_PY_VERSION" >&2
            exit 1
        fi
        pip_sdist xbart-py xbart "$XBART_PY_VERSION" "${!hash_var}" --no-build-isolation
    fi
fi

# ---- Julia: BART.jl ---------------------------------------------------------
# Optional: BART.jl (Butcher) at the pinned commit, in its own project and its
# own depot under REFERENCE_DIR, so that nothing is added to ~/.julia. The
# trailing ":" keeps Julia's bundled depots (standard library) on the path.
# Its Project.toml has no dependency bounds, so resolution may fail.
if [[ "$WITH_BARTJL" == "1" ]]; then
    log "Julia: BART.jl at commit $BARTJL_COMMIT (optional)"
    project="$REFERENCE_DIR/julia/bart-jl"
    if [[ -z "$julia_version" ]]; then
        echo failed > "$REFERENCE_DIR/status/bart-jl"
        echo "julia is not on PATH" > "$REFERENCE_DIR/logs/bart-jl.log"
        optional_failed "bart-jl (no julia on PATH)"
    elif [[ -f "$REFERENCE_DIR/status/bart-jl" && -f "$project/Manifest.toml" &&
            "$(cat "$REFERENCE_DIR/status/bart-jl")" == "$BARTJL_COMMIT $julia_version" ]]; then
        echo "bart-jl: already installed at this commit; kept"
    else
        rm -rf "$project" "$REFERENCE_DIR/status/bart-jl"
        mkdir -p "$project"
        if env -u JULIA_PROJECT -u JULIA_LOAD_PATH JULIA_DEPOT_PATH="$REFERENCE_DIR/julia-depot:" \
            "${julia_cmd[@]}" --startup-file=no --project="$project" -e '
                using Pkg
                Pkg.add(PackageSpec(url = "https://github.com/brandondbutcher/BART.jl", rev = ARGS[1]))
                Pkg.precompile()' "$BARTJL_COMMIT" > "$REFERENCE_DIR/logs/bart-jl.log" 2>&1; then
            echo "$BARTJL_COMMIT $julia_version" > "$REFERENCE_DIR/status/bart-jl"
            echo "bart-jl: installed"
        else
            echo failed > "$REFERENCE_DIR/status/bart-jl"
            optional_failed "bart-jl (see logs/bart-jl.log)"
        fi
    fi
fi

# ---- manifest ---------------------------------------------------------------
log "Manifest"
manifest_python=("${python_cmd[@]}")
if [[ "$python_ok" == "1" ]]; then manifest_python=("$venv/bin/python"); fi
manifest_args=(--output "$REFERENCE_DIR/manifest.json" --reference-dir "$REFERENCE_DIR")
if [[ "$lenient" == "1" ]]; then manifest_args+=(--lenient); fi
REFERENCE_RUNNER="${REFERENCE_RUNNER:-local}" \
REFERENCE_R_VERSION="$R_VERSION" REFERENCE_PYTHON_VERSION="$PYTHON_VERSION" \
REFERENCE_JULIA_VERSION="$JULIA_VERSION" REFERENCE_R_SNAPSHOT_DATE="$R_SNAPSHOT_DATE" \
REFERENCE_R_SNAPSHOT_BIN="$R_SNAPSHOT_BIN" REFERENCE_XBART_PY_VERSION="$XBART_PY_VERSION" \
REFERENCE_JULIA="${julia_cmd[*]}" \
REFERENCE_PINS_SHA256="$(sha256_of "$here/pins.env")" \
REFERENCE_LOCK_SHA256="$(sha256_of "$here/requirements.txt")" \
REFERENCE_INSTALLER_SHA256="$(sha256_of "$here/install-r-engines.R")" \
    "${manifest_python[@]}" "$here/write-manifest.py" "${manifest_args[@]}"

echo
echo "manifest: $REFERENCE_DIR/manifest.json (sha256 $(sha256_of "$REFERENCE_DIR/manifest.json"))"
echo "to use the environment: . $REFERENCE_DIR/activate.sh"
