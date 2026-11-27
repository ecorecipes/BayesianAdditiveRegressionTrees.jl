# syntax=docker/dockerfile:1
#
# BART reference environment: every reviewed BART engine at a pinned release,
# on one x86-64 Linux platform, compiled with floating-point contraction off.
# The engines are RUN as black-box oracles; nothing here reads their source.
#
# STATUS: written and statically checked only. This image has NOT been built.
# Docker is not available where it was written; the first build happens in
# .github/workflows/reference-image.yml. Expect to fix things on that run.
#
# Build context is this directory (test/reference):
#   docker buildx build --platform linux/amd64 -t bart-reference test/reference
#
# Layout: one base, then one layer per engine group. The core group is strict
# (any mismatch fails the build). Optional groups are switched by WITH_* args
# and, with OPTIONAL_SOFT_FAIL=1, record a failure in the manifest instead of
# failing the build, so one engine cannot block the image.

# ---- base image -------------------------------------------------------------
# rocker/r-ver builds a fixed R release from source on Ubuntu. Tag 4.6.2 is
# Ubuntu 26.04 ("resolute"). The digest is the multi-arch index observed on
# Docker Hub on 2026-11-27; its linux/amd64 image is
# sha256:26d32e198d62c006f2ef7880571134bd9b8e74bf12a5f0060710d9a092d465cb.
ARG BASE_IMAGE=rocker/r-ver:4.6.2@sha256:b344cf44c8cfb787d9e091cb88a9694fbc771e7600edaa7b545030babfc05bf3
FROM --platform=linux/amd64 ${BASE_IMAGE} AS reference

ARG BASE_IMAGE
SHELL ["/bin/bash", "-euo", "pipefail", "-c"]

# ---- pins -------------------------------------------------------------------
# Ubuntu archive snapshot for apt (compiler, JDK, system libraries). Set to an
# empty string to use the live archive if snapshot support misbehaves; the
# manifest records the versions that were actually installed either way.
ARG APT_SNAPSHOT=20261120T000000Z
# Dated Posit Package Manager snapshot for R dependencies (verified to answer
# on 2026-11-27). Dependencies come as prebuilt binaries from the "bin" URL;
# engines themselves are always built from their CRAN source archives.
ARG R_SNAPSHOT_DATE=2026-11-20
ARG R_SNAPSHOT_BIN=https://packagemanager.posit.co/cran/__linux__/resolute/${R_SNAPSHOT_DATE}
ARG R_SNAPSHOT_SRC=https://packagemanager.posit.co/cran/${R_SNAPSHOT_DATE}
# CPython from python-build-standalone, release 20261124.
ARG PYTHON_VERSION=3.13.18
ARG PYTHON_URL=https://github.com/astral-sh/python-build-standalone/releases/download/20261124/cpython-3.13.18%2B20261124-x86_64-unknown-linux-gnu-install_only.tar.gz
ARG PYTHON_SHA256=86ed5fcc8f99d3d85dad7336af68e914d9ce3559dc760dd6cf1f2d06df6601d5
# Julia 1.13 (the package's target); used by the reference test job and by the
# optional BART.jl layer.
ARG JULIA_VERSION=1.13.4
ARG JULIA_URL=https://julialang-s3.julialang.org/bin/linux/x64/1.13/julia-1.13.4-linux-x86_64.tar.gz
ARG JULIA_SHA256=cf1658f13b91facccd57d41464d7125a0e48a1d24f49062d71532d04d4ec4130

# ---- engine switches --------------------------------------------------------
ARG WITH_BARTMACHINE=1
ARG WITH_BARTBMA=1
ARG WITH_BARTPY=1
ARG WITH_STOCHTREE_PY_SOURCE=0
ARG WITH_XBART_PY=0
# 1: an optional engine that fails is recorded and the build continues.
# 0: any failure stops the build.
ARG OPTIONAL_SOFT_FAIL=1
# 1: fail if any engine compile line lacks -ffp-contract=off.
ARG REFERENCE_STRICT_FP=0

# TODO-PIN(xbart-r): the review observed "R metadata 1.1" and no release, and
# gives no commit. Leave empty to skip the layer. The licence audit examined
# default-branch HEAD on 2026-11-27, c2e3e3b6ed9a0337c74d6116d42289d9f8e3aac7;
# the maintainer must confirm that or another commit before it is pinned here.
ARG XBART_COMMIT=""
ARG XBART_SHA256=""
# The review observed "Python setup 0.1.7"; PyPI also carries 0.1.8.
# TODO-PIN(xbart-py): confirm which of the two the fixtures should use.
ARG XBART_PY_VERSION=0.1.7
# TODO-PIN(bart-jl): no release and no commit in the review. Leave empty to
# skip. Audit-time HEAD was 6aaaf428e0d3c7fc45ec206c6df2f5a387c8b14c.
ARG BARTJL_COMMIT=""

ENV REFERENCE_DIR=/opt/reference \
    R_SNAPSHOT_BIN=${R_SNAPSHOT_BIN} \
    R_SNAPSHOT_SRC=${R_SNAPSHOT_SRC} \
    REFERENCE_STRICT_FP=${REFERENCE_STRICT_FP} \
    DEBIAN_FRONTEND=noninteractive \
    LANG=en_US.UTF-8 \
    TZ=Etc/UTC \
    # Single-threaded numerics by default: thread scheduling must not change
    # reference output. A fixture script may raise these deliberately.
    OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    RCPP_PARALLEL_NUM_THREADS=1 \
    JULIA_NUM_THREADS=1 \
    JULIA_DEPOT_PATH=/opt/julia-depot \
    PATH=/opt/venv/bin:/opt/julia/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin

WORKDIR ${REFERENCE_DIR}
RUN mkdir -p downloads engines.d logs status

# ---- system packages --------------------------------------------------------
# The JDK is here only because bartMachine 1.4.2 declares Java (>= 21).
RUN snapshot=(); if [[ -n "${APT_SNAPSHOT}" ]]; then snapshot=(--snapshot "${APT_SNAPSHOT}"); fi; \
    apt-get update "${snapshot[@]}"; \
    apt-get install -y --no-install-recommends "${snapshot[@]}" \
        build-essential gfortran cmake pkg-config git curl ca-certificates jq \
        libcurl4-openssl-dev libssl-dev libxml2-dev zlib1g-dev libbz2-dev \
        liblzma-dev libpcre2-dev libicu-dev libpng-dev libjpeg-dev \
        libfontconfig1-dev libfreetype-dev libtbb-dev; \
    if [[ "${WITH_BARTMACHINE}" == "1" ]]; then \
        apt-get install -y --no-install-recommends "${snapshot[@]}" openjdk-21-jdk-headless; \
    fi; \
    rm -rf /var/lib/apt/lists/*

# ---- floating-point contraction off for every R source build ----------------
# GCC's default is -ffp-contract=fast, which may fuse a*b+c into one FMA where
# the target has it. Baseline x86-64 has no FMA, so this is a second line of
# defence against packages that raise the target themselves. Both the site
# file and the user file are written; install-r-engines.R then checks the
# compile lines in each engine's build log and records the result.
RUN mkdir -p /root/.R; \
    for var in CFLAGS CXXFLAGS CXX11FLAGS CXX14FLAGS CXX17FLAGS CXX20FLAGS CXX23FLAGS FFLAGS FCFLAGS; do \
        echo "${var} += -ffp-contract=off"; \
    done > /root/.R/Makevars; \
    cp /root/.R/Makevars "$(R RHOME)/etc/Makevars.site"; \
    printf 'options(repos = c(CRAN = "%s"))\n' "${R_SNAPSHOT_BIN}" >> "$(R RHOME)/etc/Rprofile.site"
# Flags for anything built outside R (Python sdists, CMake).
ENV CFLAGS="-O2 -ffp-contract=off" \
    CXXFLAGS="-O2 -ffp-contract=off" \
    FFLAGS="-O2 -ffp-contract=off"

COPY install-r-engines.R ${REFERENCE_DIR}/install-r-engines.R

# ---- R engines: core (strict) -----------------------------------------------
# BART 2.9.10, dbarts 0.9-34, BayesTree 0.3-1.5, SoftBart 1.0.3, bcf 2.0.2,
# flexBART 2.0.6, stochtree 0.4.5 (R).
RUN Rscript install-r-engines.R --group core

# ---- R engines: optional groups ---------------------------------------------
RUN if [[ "${WITH_BARTMACHINE}" == "1" ]]; then \
        soft=(); if [[ "${OPTIONAL_SOFT_FAIL}" == "1" ]]; then soft=(--soft); fi; \
        R CMD javareconf || [[ "${OPTIONAL_SOFT_FAIL}" == "1" ]]; \
        Rscript install-r-engines.R --group bartmachine "${soft[@]}"; \
    fi

RUN if [[ "${WITH_BARTBMA}" == "1" ]]; then \
        soft=(); if [[ "${OPTIONAL_SOFT_FAIL}" == "1" ]]; then soft=(--soft); fi; \
        Rscript install-r-engines.R --group bartbma "${soft[@]}"; \
    fi

RUN if [[ -n "${XBART_COMMIT}" ]]; then \
        soft=(); if [[ "${OPTIONAL_SOFT_FAIL}" == "1" ]]; then soft=(--soft); fi; \
        XBART_COMMIT="${XBART_COMMIT}" XBART_SHA256="${XBART_SHA256}" \
            Rscript install-r-engines.R --group xbart "${soft[@]}"; \
    fi

# ---- Python -----------------------------------------------------------------
RUN curl -fsSL -o downloads/python.tar.gz "${PYTHON_URL}"; \
    echo "${PYTHON_SHA256}  downloads/python.tar.gz" | sha256sum -c -; \
    mkdir -p /opt/python; \
    tar -xzf downloads/python.tar.gz -C /opt/python --strip-components=1; \
    /opt/python/bin/python3 -m venv /opt/venv; \
    [[ "$(/opt/venv/bin/python -c 'import platform; print(platform.python_version())')" == "${PYTHON_VERSION}" ]]

COPY requirements.txt ${REFERENCE_DIR}/requirements.txt

# stochtree 0.4.5, pymc-bart 0.13.1 (with bartrs 0.4.0), bartz 0.14.0 (strict).
# These are prebuilt wheels: their floating-point contraction setting was
# chosen by the upstream wheel build and cannot be controlled here.
RUN /opt/venv/bin/python -m pip install --no-cache-dir --require-hashes \
        --only-binary=:all: --report "${REFERENCE_DIR}/pip-report.json" \
        -r requirements.txt

# Optional: rebuild the stochtree Python extension from its sdist with
# contraction off, replacing the wheel. The R build above is already
# controlled; this matters only if Python-side stochtree fixtures are wanted.
RUN if [[ "${WITH_STOCHTREE_PY_SOURCE}" == "1" ]]; then \
        echo "stochtree==0.4.5 --hash=sha256:e585b1c0ef7fd3ace193987bbc73ab0cf7873a3d87da6a8eb24e3784e4e25751" > /tmp/stochtree-src.txt; \
        if /opt/venv/bin/python -m pip install --no-cache-dir --require-hashes --no-deps \
               --force-reinstall --no-binary stochtree \
               --report "${REFERENCE_DIR}/pip-report-stochtree-source.json" \
               -r /tmp/stochtree-src.txt > logs/stochtree-py-source.log 2>&1; then \
            echo source > status/stochtree-py.build; \
        else \
            echo failed > status/stochtree-py.build; \
            [[ "${OPTIONAL_SOFT_FAIL}" == "1" ]]; \
        fi; \
    fi

# Optional: BartPy 0.0.2 (2019, sdist only). Its metadata requires the retired
# `sklearn` distribution, so it is installed with --no-deps on top of the
# locked environment. Whether it runs against 2026 libraries is not known.
RUN if [[ "${WITH_BARTPY}" == "1" ]]; then \
        echo "bartpy==0.0.2 --hash=sha256:4abd5feff8229d113d1a65db1f6493d3d4340dd3ec6560a97e3bd03ddd5b1518" > /tmp/bartpy.txt; \
        if /opt/venv/bin/python -m pip install --no-cache-dir --require-hashes --no-deps \
               --no-build-isolation --no-binary bartpy \
               --report "${REFERENCE_DIR}/pip-report-bartpy.json" \
               -r /tmp/bartpy.txt > logs/bartpy.log 2>&1; then \
            echo installed > status/bartpy; \
        else \
            echo failed > status/bartpy; \
            [[ "${OPTIONAL_SOFT_FAIL}" == "1" ]]; \
        fi; \
    fi

# Optional, off by default: the xbart Python package (2019-2020, sdist only on
# Linux). It is unlikely to build on a current Python without changes.
RUN if [[ "${WITH_XBART_PY}" == "1" ]]; then \
        case "${XBART_PY_VERSION}" in \
            0.1.7) hash=90c1c019b0da2743fc172b6fc94e78a14c15b163c3c327cdb68ce52be930163e ;; \
            0.1.8) hash=a355f0f4096354d35ba29d7e561760b09cc1c330492b35a5077eba0702dcaa4b ;; \
            *) echo "no recorded hash for xbart ${XBART_PY_VERSION}" >&2; exit 1 ;; \
        esac; \
        echo "xbart==${XBART_PY_VERSION} --hash=sha256:${hash}" > /tmp/xbart.txt; \
        if /opt/venv/bin/python -m pip install --no-cache-dir --require-hashes --no-deps \
               --no-build-isolation --no-binary xbart \
               --report "${REFERENCE_DIR}/pip-report-xbart.json" \
               -r /tmp/xbart.txt > logs/xbart-py.log 2>&1; then \
            echo installed > status/xbart-py; \
        else \
            echo failed > status/xbart-py; \
            [[ "${OPTIONAL_SOFT_FAIL}" == "1" ]]; \
        fi; \
    fi

# ---- Julia ------------------------------------------------------------------
RUN curl -fsSL -o downloads/julia.tar.gz "${JULIA_URL}"; \
    echo "${JULIA_SHA256}  downloads/julia.tar.gz" | sha256sum -c -; \
    mkdir -p /opt/julia; \
    tar -xzf downloads/julia.tar.gz -C /opt/julia --strip-components=1; \
    [[ "$(julia -e 'print(VERSION)')" == "${JULIA_VERSION}" ]]

# Optional: BART.jl (Butcher) at a pinned commit, in its own environment. Its
# Project.toml has no dependency bounds, so resolution on Julia 1.13 may fail.
RUN if [[ -n "${BARTJL_COMMIT}" ]]; then \
        mkdir -p /opt/reference/julia/bart-jl; \
        if julia --project=/opt/reference/julia/bart-jl -e 'using Pkg; Pkg.add(PackageSpec(url="https://github.com/brandondbutcher/BART.jl", rev=ARGS[1])); Pkg.precompile()' \
               "${BARTJL_COMMIT}" > logs/bart-jl.log 2>&1; then \
            echo "${BARTJL_COMMIT}" > status/bart-jl; \
        else \
            echo failed > status/bart-jl; \
            [[ "${OPTIONAL_SOFT_FAIL}" == "1" ]]; \
        fi; \
    fi

# ---- manifest ---------------------------------------------------------------
COPY write-manifest.py manifest.schema.json ${REFERENCE_DIR}/
ENV REFERENCE_BASE_IMAGE=${BASE_IMAGE} \
    REFERENCE_APT_SNAPSHOT=${APT_SNAPSHOT} \
    REFERENCE_R_SNAPSHOT_DATE=${R_SNAPSHOT_DATE} \
    REFERENCE_PYTHON_URL=${PYTHON_URL} \
    REFERENCE_PYTHON_SHA256=${PYTHON_SHA256} \
    REFERENCE_JULIA_URL=${JULIA_URL} \
    REFERENCE_JULIA_SHA256=${JULIA_SHA256} \
    REFERENCE_XBART_PY_VERSION=${XBART_PY_VERSION}
RUN /opt/venv/bin/python write-manifest.py --output "${REFERENCE_DIR}/manifest.json"

# No licence label: the image aggregates engines under GPL, MIT and Apache
# terms and is not distributed. See lab/wiki/engines/licence-audit.md.
LABEL org.opencontainers.image.title="bart-reference" \
      org.opencontainers.image.description="Pinned BART reference engines, run as black-box oracles"

CMD ["/bin/bash"]
