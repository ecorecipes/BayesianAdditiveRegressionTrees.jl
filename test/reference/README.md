# Reference environment

**Status: not yet built or run.** Every file here was written on 27 November
2026 on a machine without Docker. The pins were checked against the registries
(see "What was checked"), but the image has never been built, no engine has
been installed by these scripts, and no fixture exists. The first build is the
first run of `.github/workflows/reference-image.yml`; expect it to need fixes.

## What it is for

The package is tested against fourteen existing BART engines. Each is
installed here at the release the software review observed, on one platform:
x86-64 Linux, with floating-point contraction switched off in every source
build. Two things depend on that:

- **Golden fixtures** for ported kernels are bit-level records. They are only
  comparable if produced on one platform with one compiler, one maths library
  and no fused multiply-add. See `lab/wiki/plan/parity-mode.md`.
- **Statistical-equivalence runs** against independent engines need the engine
  versions fixed, so a difference can be attributed to the package and not to
  an upstream release. See `lab/wiki/plan/testing-and-validation.md`.

## Clean-room note

The engines in this image are **run, not read**. Most are GPL, and the package
is MIT. The scripts here download release archives, check their hashes, read
each archive's `DESCRIPTION` or package metadata for the version, install it,
and call nothing else. Do not add anything to this directory that opens,
patches or prints engine source. Instrumented builds for variate tapes are
allowed only for engines on the port route, and belong to milestone M4.
The licence position of each engine is in `lab/wiki/engines/licence-audit.md`.

## Files

| File | Purpose |
| :---- | :---- |
| `Dockerfile` | The image: base, toolchain flags, one layer per engine group, manifest |
| `install-r-engines.R` | Installs R engines from exact CRAN archives; checks SHA-256, declared version and installed version; audits compile lines for the contraction flag |
| `requirements.txt` | Fully resolved Python lock with hashes, for CPython 3.13 on linux x86-64 |
| `write-manifest.py` | Run inside the image; writes `manifest.json` and fails on any version mismatch |
| `manifest.schema.json` | JSON Schema (2020-12) for `manifest.json` |

## Pins

| Layer | Pin |
| :---- | :---- |
| Base | `rocker/r-ver:4.6.2` by index digest `sha256:b344cf44…05bf3` (R 4.6.2 built from source, Ubuntu 26.04) |
| System packages | Ubuntu archive snapshot `20261120T000000Z` (`APT_SNAPSHOT`; empty string falls back to the live archive) |
| R dependencies | Posit Package Manager snapshot `2026-11-20`, prebuilt binaries |
| R engines | CRAN source archives, SHA-256 pinned in `install-r-engines.R` |
| Python | python-build-standalone CPython 3.13.18, release `20261124`, SHA-256 pinned |
| Python packages | `requirements.txt`, installed with `--require-hashes --only-binary=:all:` |
| Julia | 1.13.4, SHA-256 pinned |
| JDK | `openjdk-21-jdk-headless`, only because bartMachine 1.4.2 declares Java (>= 21) |

rocker/r-ver was chosen over a bare Ubuntu image because it compiles a named R
release from source rather than taking the distribution's R, so the R version
does not move with the apt snapshot.

Engine archives come from CRAN itself, not from the package-manager snapshot.
The snapshot serves source archives that differ byte for byte from CRAN's
(for example `BART_2.9.10.tar.gz` is 3,781,113 bytes on CRAN and 3,781,056 in
the snapshot), so only CRAN's files match the hashes recorded in the audit.
The installer tries the current CRAN URL and then the `Archive/` URL, because
CRAN moves a release there when a newer one is published.

## Engines

| Engine (review id) | Version | Source | Group | Default |
| :---- | :---- | :---- | :---- | :---- |
| BART (`bart-r`) | 2.9.10 | CRAN | core | on, strict |
| dbarts | 0.9-34 | CRAN | core | on, strict |
| BayesTree | 0.3-1.5 | CRAN | core | on, strict |
| SoftBart | 1.0.3 | CRAN | core | on, strict |
| bcf | 2.0.2 | CRAN | core | on, strict |
| flexBART | 2.0.6 | CRAN | core | on, strict |
| StochTree, R | 0.4.5 | CRAN | core | on, strict |
| StochTree, Python | 0.4.5 | PyPI wheel | lock | on, strict |
| PyMC-BART | 0.13.1, with `bartrs` 0.4.0 | PyPI wheels | lock | on, strict |
| bartz | 0.14.0 | PyPI wheel | lock | on, strict |
| bartMachine | 1.4.2, with bartMachineJARs 1.2.2 | CRAN | `WITH_BARTMACHINE` | on, soft |
| bartBMA | 1.0 | CRAN Archive | `WITH_BARTBMA` | on, soft |
| BartPy | 0.0.2 | PyPI sdist, `--no-deps` | `WITH_BARTPY` | on, soft |
| XBART, R | 1.1 at a commit | GitHub | `XBART_COMMIT` | **off, TODO-PIN** |
| XBART, Python | 0.1.7 or 0.1.8 | PyPI sdist | `WITH_XBART_PY` | **off, TODO-PIN** |
| BART.jl | 0.1.0 at a commit | GitHub | `BARTJL_COMMIT` | **off, TODO-PIN** |

"Strict" means any failure stops the build. "Soft" means that with
`OPTIONAL_SOFT_FAIL=1` (the default) a failure is written to the manifest with
status `failed` and the build continues, so one engine cannot block the image.
The groups are separate layers switched by build arguments, not separate
`FROM` stages.

### Pins that are not resolved

- **XBART, R.** The review records "R metadata 1.1" and no release or commit.
  `XBART_COMMIT` is empty, so the layer is skipped. The licence audit examined
  default-branch HEAD on 27 November 2026,
  `c2e3e3b6ed9a0337c74d6116d42289d9f8e3aac7`; the maintainer should confirm
  that commit or name another. Marker: `TODO-PIN(xbart-r)` in `Dockerfile`.
- **XBART, Python.** The review says "Python setup 0.1.7"; PyPI has 0.1.7
  (2019) and 0.1.8 (2020), both source-only on Linux. Default 0.1.7, layer
  off. Marker: `TODO-PIN(xbart-py)`.
- **BART.jl.** No release and no commit in the review. `BARTJL_COMMIT` is
  empty. Audit-time HEAD was `6aaaf428e0d3c7fc45ec206c6df2f5a387c8b14c`
  (16 June 2020). Marker: `TODO-PIN(bart-jl)`.
- **BartPy dependencies.** 0.0.2 dates from 2019 and declares unpinned
  dependencies, one of them the retired `sklearn` name. It is installed on top
  of the 2026 lock. A period-correct dependency set has not been worked out,
  and whether it imports is unknown.

## Floating-point contraction

GCC's default is `-ffp-contract=fast`. The image writes
`-ffp-contract=off` into both `~/.R/Makevars` and R's `Makevars.site` for C,
C++ (all standards) and Fortran, and exports the same flag in `CFLAGS`,
`CXXFLAGS` and `FFLAGS` for builds outside R.

A flag in a Makevars file is a request, not a guarantee: a package can pass
its own flags to a sub-build. So `install-r-engines.R` saves each engine's
build log, counts the compile lines and counts those that lack the flag, and
also counts lines carrying `-march=`, `-mfma` or `-ffast-math`. The counts go
into the manifest per engine. With `REFERENCE_STRICT_FP=1` a missing flag
fails the build.

What this does **not** control:

- **Prebuilt Python wheels** — stochtree, bartrs (the compiled part of
  PyMC-BART), jaxlib, numpy, scipy, numba. Their compiler flags were set by
  whoever built the wheel. `WITH_STOCHTREE_PY_SOURCE=1` rebuilds stochtree
  from its sdist with the flag, untested. The R build of stochtree is the
  controlled one.
- **Code generated at run time** — JAX (bartz) and Numba (PyMC-BART) compile
  their own machine code.
- **R dependencies** installed as prebuilt binaries from the snapshot. Header
  libraries that an engine compiles in (Rcpp, RcppArmadillo, BH, cpp11) do
  get the flag, because they are compiled as part of the engine.
- **BLAS and libm**, which are whatever the base image ships. The manifest
  records them.

Thread counts are pinned to one through `OMP_NUM_THREADS` and related
variables.

## How CI builds it

`.github/workflows/reference-image.yml` runs on manual dispatch only. It
builds for `linux/amd64` with Buildx, loads the image into the runner, copies
out `/opt/reference/manifest.json`, the build logs and the per-engine records,
validates the manifest against `manifest.schema.json`, and uploads them as an
artifact. It does not push the image anywhere. Until a registry is chosen, the
`test-reference` job has no image to pull; that decision is open.

To build locally on an x86-64 Linux machine with Docker:

```bash
docker buildx build --platform linux/amd64 --load -t bart-reference test/reference
docker run --rm bart-reference cat /opt/reference/manifest.json
```

Building under emulation on an Arm machine will be slow and is not the
reference platform.

## The manifest

`write-manifest.py` records the operating system, compilers, BLAS and LAPACK
as R and numpy see them, R, Python, Java and Julia versions, the contraction
settings, the full Python package list, and for every engine component its
requested version, installed version, status, source URL, archive SHA-256 and
build audit. It exits non-zero if a required component is missing or any
installed version differs from the requested one, or if the platform is not
x86-64. The image cannot know its own digest, so the workflow stores the image
id next to the manifest.

`--lenient` writes a manifest anyway and sets `"lenient": true`. That mode is
for dry runs outside the image and its output is not a reference manifest.

## How fixtures will be produced (milestone M4, not started)

1. Build the image in CI and record its id and manifest.
2. Run a fixture script from this directory inside the image. Each script
   takes a prepared workload and writes one record in the benchmark kit's
   output schema (`lab/reviews/bart-review/benchmark-kit/`).
3. Store the outputs as a Julia artifact with a hash. Each fixture records
   the script, the engine version and the image id it came from.
4. The ordinary test job reads fixtures from the artifact and needs no engine.

No adapter or fixture generator exists yet. None should be described as
working until its code, a smoke test and schema validation exist.

## What was checked

Checked on 27 November 2026, without Docker:

- Every CRAN archive downloads and matches its pinned SHA-256, and declares
  the expected package and version (`install-r-engines.R --download-only`, run
  locally under R 4.6.0 for all four groups).
- The Python lock resolves for CPython 3.13 on manylinux x86-64 (pip 26.0.1
  dry run), and every line of `requirements.txt` matches the resolver's
  report.
- The base image tag and digest, the package-manager snapshot, the Ubuntu
  snapshot, and the Python and Julia archives all answer.
- `write-manifest.py --lenient` runs on macOS and its output validates
  against the schema; without `--lenient` it exits 1 there, as intended.
- Syntax: the R script parses, every `RUN` body in the Dockerfile passes
  `bash -n`, the workflow parses as YAML, the schema is valid JSON and a valid
  2020-12 schema.

Not checked, because it needs the build: that the apt packages exist under
those names on Ubuntu 26.04, that `apt-get --snapshot` works in the base
image, that any engine compiles, that the R dependency binaries load, that
the contraction flag reaches every compile line, and that the Python engines
import.
