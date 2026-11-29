# Reference environment

**Status: defined; not yet run on the reference platform.** The engines are
installed directly on a machine by `setup.sh`. What has and has not been run is listed under "What was checked"; in short,
the script has been smoke-tested on a development machine that is not the
reference platform, and its first run on the pinned CI runner is the first
run of `.github/workflows/reference-environment.yml`. Expect that run to need
fixes. On a development machine three of the engines (dbarts, BART and
BayesTree) are run through black-box adapters by the classic-engine oracle
suite described under "Classic-engine oracles"; nothing has been run on the
reference platform.

## What it is for

The package is tested against fourteen existing BART engines. Each is
installed here at the release the software review observed, on one platform,
with floating-point contraction switched off in every source build. Two
things depend on that:

- **Golden fixtures** for ported kernels are bit-level records. They are only
  comparable if produced on one platform with one compiler, one maths library
  and no fused multiply-add. See `lab/wiki/plan/parity-mode.md` and
  `lab/wiki/specs/parity-fixture-format.md`.
- **Statistical-equivalence runs** against independent engines need the engine
  versions fixed, so a difference can be attributed to the package and not to
  an upstream release. See `lab/wiki/plan/testing-and-validation.md`.

## The reference platform

The reference platform is the GitHub-hosted runner with the label
**`ubuntu-24.04` on x86-64**, with R, Python, Java and Julia at the versions
in `pins.env`, and the engines installed by `setup.sh`.

A hosted runner is pinned by label, not by content: GitHub updates what is
behind a label, and the compiler and system libraries can change with it. So
the platform is identified by what was actually there, not by the label:

- `manifest.json` records the runner's `ImageVersion`, the compilers, libc, BLAS
  and every engine build. Its SHA-256 is the identity of one environment.
- Every parity fixture set records that hash. When the manifest changes, the
  fixtures made under the old one are regenerated, not reused.
- The CI cache of the installed engines is keyed on that runner version,
  so engines built by an older toolchain are never reported under a manifest
  that names a newer one.

## Clean-room note

The engines here are **run, not read**. Most are GPL, and the package is MIT.
The scripts download release archives, check their hashes, read each
archive's `DESCRIPTION` or package metadata for the version, install it, and
call nothing else. Do not add anything to this directory that opens, patches
or prints engine source. Instrumented builds for variate tapes are allowed
only for engines on the port route, and belong to milestone M4. The licence
position of each engine is in `lab/wiki/engines/licence-audit.md`.

## Files

| File | Purpose |
| :---- | :---- |
| `setup.sh` | Installs everything into one project-local directory and writes the manifest |
| `pins.env` | Runtime versions, the snapshot date, and the commits and hashes of engines that have no release |
| `install-r-engines.R` | Installs R engines from exact CRAN archives; checks SHA-256, declared version and installed version; audits compile lines for the contraction flag |
| `requirements.txt` | Fully resolved Python lock with hashes, for CPython 3.13 on linux x86-64 |
| `write-manifest.py` | Writes `manifest.json` and fails on any mismatch with the pins |
| `manifest.schema.json` | JSON Schema (2020-12) for `manifest.json`, schema version 2 |
| `parity-fixture.schema.json` | JSON Schema for golden parity fixture sets; see `lab/wiki/specs/parity-fixture-format.md` |
| `adapters/` | Black-box R adapters for dbarts, BART `wbart` and BayesTree, with their shared code; see "Classic-engine oracles" |
| `oracle_runner.jl` | Julia side of the oracles: workload preparation, adapter subprocesses, record validation, diagnostics and the equivalence screen |
| `equivalence-manifest.json` | The predeclared workloads, functionals, margins, chains, run lengths and seeds of the equivalence screen |
| `equivalence.jl`, `run_equivalence.jl`, `runner/` | One declared run; the script for the full plans; its Julia environment |
| `test_classic_oracles.jl` | The reference suite `Pkg.test()` runs when the engines are present |
| `engine_kernels.jl` | The engines' actual structure kernels (wbart grow/prune with kappa; dbarts and BayesTree change, swap and mixtures), rebuilt from the approved addenda as transition matrices on the tiny supports, with their stationary laws |
| `kernel_equivalence.jl`, `test_engine_kernels.jl` | Manifest section `kernel_stationary`: each engine against the stationary law of its specified kernel; the short plan and the addenda checks run from `test_classic_oracles.jl`, the full plan by `run_equivalence.jl --suite kernels` (`results/summary-kernels-full.json`) |
| `data/` | Fixed saved data of the Friedman workload |
| `results/` | Output of `run_equivalence.jl`: records (git-ignored) and `summary-*.json` (tracked) |
| `make_fixture_records.jl` | Regenerates the four small stored records under `test/fixtures/oracle-records/` |

## Running it

```bash
test/reference/setup.sh              # on the reference platform
test/reference/setup.sh --lenient    # anywhere else: a smoke test
test/reference/setup.sh --download-only   # fetch and hash the R archives only
. test/reference/.env/activate.sh    # use the environment in this shell
```

The machine must already have R, Python, a C, C++ and Fortran toolchain with
`make` and `cmake`, Julia, and a JDK for bartMachine. In CI the setup actions
provide them. For bartMachine the script looks for a JDK without changing the
system: `JAVA_HOME` when set, on macOS the keg-only Homebrew `openjdk@21`
(or `/usr/libexec/java_home -v 21`), on Linux the `actions/setup-java`
directory; it installs rJava, bartMachineJARs 1.2.2 and bartMachine 1.4.2
through `R CMD javareconf -e` (R's configuration is not written) and records
the JDK in `.env/java_home` and `activate.sh`. A failure is soft. On macOS,
bartBMA alone gets a `FLIBS` pointing at the installed gfortran runtime when
R's Makeconf names a missing one. The script never calls `sudo` and never installs a system
package.

Everything is written under `test/reference/.env/`, which is git-ignored:

| Path | Contents |
| :---- | :---- |
| `r-lib/` | The only R library the engines and their dependencies go into |
| `Makevars`, `Renviron`, `Rprofile` | Stand-ins for the user's files, selected through `R_MAKEVARS_USER`, `R_ENVIRON_USER` and `R_PROFILE_USER` |
| `venv/` | The Python virtual environment |
| `julia/`, `julia-depot/` | The BART.jl project and its own package depot |
| `downloads/`, `logs/`, `engines.d/`, `status/` | Archives, build logs and per-engine records |
| `manifest.json` | The manifest |
| `activate.sh` | Environment settings for anything that uses the engines |

Nothing is installed anywhere else. `~/.R/Makevars` is neither read nor
written, the user's R library and `~/.julia` are not touched, and
`install-r-engines.R` stops unless R's library path is `r-lib` plus R's own
base library.

On a machine that is not the reference platform, or whose R, Python or Julia
differ from `pins.env`, the script stops and says why. With `--lenient` it
continues, skips what cannot be installed there (the Python lock holds
manylinux x86-64 wheels only), and writes a manifest with `"lenient": true`.
That manifest is not a reference manifest, and no fixture may be produced
from such an environment.

A second run keeps whatever is already installed from the same archive, so a
restored CI cache is not rebuilt. Delete `test/reference/.env/` to start
again.

## Pins

| Layer | Pin |
| :---- | :---- |
| Runner | `ubuntu-24.04`, x86-64; its `ImageVersion` is recorded in the manifest |
| R | 4.6.2 (`r-lib/actions/setup-r` in CI) |
| R dependencies | Posit Package Manager snapshot `2026-11-20`; prebuilt binaries for the runner's distribution where the snapshot has them |
| R engines | CRAN source archives, SHA-256 pinned in `install-r-engines.R` |
| Python | CPython 3.13.18 (`actions/setup-python` in CI) |
| Python packages | `requirements.txt`, installed with `--require-hashes --only-binary=:all:` |
| Julia | 1.13.4 (`julia-actions/setup-julia` in CI) |
| JDK | Temurin 21, only because bartMachine 1.4.2 declares Java (>= 21) |
| Compilers, libc, BLAS | Whatever the runner ships; recorded in the manifest, not pinned |

Engine archives come from CRAN itself, not from the package-manager snapshot.
The snapshot serves source archives that differ byte for byte from CRAN's
(for example `BART_2.9.10.tar.gz` is 3,781,113 bytes on CRAN and 3,781,056 in
the snapshot), so only CRAN's files match the hashes recorded in the audit.
The installer tries the current CRAN URL and then the `Archive/` URL, because
CRAN moves a release there when a newer one is published.

## Engines

| Engine (review id) | Version | Source | Switch | Default |
| :---- | :---- | :---- | :---- | :---- |
| BART (`bart-r`) | 2.9.10 | CRAN | core | on, strict |
| dbarts | 0.9-34 | CRAN | core | on, strict |
| BayesTree | 0.3-1.5 | CRAN | core | on, strict |
| SoftBart | 1.0.3 | CRAN | `WITH_SOFTBART` | on, soft |
| bcf | 2.0.2 | CRAN | core | on, strict |
| flexBART | 2.0.6 | CRAN | core | on, strict |
| StochTree, R | 0.4.5 | CRAN | core | on, strict |
| StochTree, Python | 0.4.5 | PyPI wheel | lock | on, strict |
| PyMC-BART | 0.13.1, with `bartrs` 0.4.0 | PyPI wheels | lock | on, strict |
| bartz | 0.14.0 | PyPI wheel | lock | on, strict |
| bartMachine | 1.4.2, with bartMachineJARs 1.2.2 | CRAN | `WITH_BARTMACHINE` | on, soft |
| bartBMA | 1.0 | CRAN Archive | `WITH_BARTBMA` | on, soft |
| BartPy | 0.0.2 | PyPI sdist, `--no-deps` | `WITH_BARTPY` | on, soft |
| XBART, R | 1.1 at commit `c2e3e3b6…` | GitHub archive, SHA-256 pinned | `WITH_XBART_R` | on, soft |
| XBART, Python | 0.1.7 | PyPI sdist | `WITH_XBART_PY` | on, soft |
| BART.jl | 0.1.0 at commit `6aaaf428…` | GitHub | `WITH_BARTJL` | on, soft |

"Strict" means any failure stops the setup. "Soft" means that with
`OPTIONAL_SOFT_FAIL=1` (the default) a failure is written to the manifest with
status `failed` and the setup continues, so one engine cannot block the
environment. The last three are on by default so that the manifest records
whether they install at all. None has been installed on the reference
platform; see "What was checked" for a local attempt.

### Engines without a release

The review gives no release or full commit for three components. They are
pinned in `pins.env` as open decision D11 recommends: the head commit, by
full hash.

- **XBART, R.** `c2e3e3b6ed9a0337c74d6116d42289d9f8e3aac7`, the default-branch
  head the licence audit examined on 27 November 2026. The GitHub API gives
  its commit date as 4 April 2026, which is the latest-commit date the review
  records. The archive hash from the audit is pinned and was re-checked on
  27 November 2026.
- **XBART, Python.** 0.1.7, which is what the review observed ("Python setup
  0.1.7"). PyPI also has 0.1.8 (2020); its hash is kept in `pins.env` but it
  is not used. Both are source-only on Linux and date from 2019 and 2020, so
  a build failure on a current Python is likely.
- **BART.jl.** `6aaaf428e0d3c7fc45ec206c6df2f5a387c8b14c`, the default-branch
  head on the audit date and the commit whose prefix the review records. The
  GitHub API gives its commit date as 16 June 2020. Its `Project.toml` has no
  dependency bounds, so resolution on Julia 1.13 may fail.

The maintainer was shown this recommendation and answered "continue"; the
pins are adopted on that basis and await explicit confirmation
(`lab/wiki/plan/open-decisions.md`).

One dependency question remains. BartPy 0.0.2 dates from 2019 and declares
unpinned dependencies, one of them the retired `sklearn` name. It is
installed on top of the 2026 lock. A period-correct dependency set has not
been worked out.

## Floating-point contraction

GCC's default is `-ffp-contract=fast`. `setup.sh` writes
`-ffp-contract=off` for C, C++ (all standards) and Fortran into a Makevars
file of its own and points `R_MAKEVARS_USER` at it. For Python source
builds it sets the same flag in `CFLAGS`, `CXXFLAGS` and `FFLAGS` for that
build only.

A flag in a Makevars file is a request, not a guarantee: a package can pass
its own flags to a sub-build. So `install-r-engines.R` saves each engine's
build log, counts the compile lines and counts those that lack the flag, and
also counts lines carrying `-march=`, `-mfma` or `-ffast-math`. The counts go
into the manifest per engine. With `REFERENCE_STRICT_FP=1` a missing flag
fails the setup.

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
- **The compiler, BLAS and libm**, which are whatever the runner ships.
  The manifest records them.

`activate.sh` pins thread counts to one through `OMP_NUM_THREADS` and related
variables.

## How CI runs it

- `.github/actions/reference-environment` is a composite action: it reads
  `pins.env`, sets up R, Python, Java and Julia at those versions, restores
  the cache of `test/reference/.env`, runs `setup.sh`, validates the manifest
  against `manifest.schema.json`, and uploads the manifest, the build logs
  and the per-engine records as an artifact.
- `.github/workflows/reference-environment.yml` (manual dispatch) runs that
  action and nothing else. Use it to check the environment.
- The `test-reference` job in `.github/workflows/CI.yml` runs the action,
  sources `activate.sh`, and runs the test suite with
  `BART_REFERENCE_ONLY=true BART_REQUIRE_REFERENCE=true`. It is dispatched
  manually, with `run_reference` set. The suites it runs are those in
  `REFERENCE_FILES` in `test/runtests.jl`; with `run_equivalence` set it also
  runs the full plans of `equivalence-manifest.json`. It uploads the result
  records and summaries, which hold draws and numbers only. It is not run on
  pushes until the environment setup has completed once on the runner.

Third-party actions in these files are pinned by commit hash.

## The manifest

`write-manifest.py` records the runner label and `ImageVersion`, the operating
system, compilers, BLAS and LAPACK as R and numpy see them, R, Python, Java
and Julia versions, the contraction settings, the hashes of `pins.env`,
`requirements.txt` and `install-r-engines.R`, the full Python package list,
and for every engine component its requested version, installed version,
status, source URL, archive SHA-256 and build audit. It exits non-zero if a
required component is missing, any installed version differs from the
requested one, the platform is not linux x86-64, or R, Python or Julia differ
from `pins.env`.

`--lenient` writes a manifest anyway and sets `"lenient": true`. That mode is
for smoke tests on other machines and its output is not a reference manifest.

## How fixtures will be produced (milestone M4, not started)

1. Run the reference environment in CI and record its manifest and the
   manifest's SHA-256.
2. Run a fixture script from this directory in that environment. Parity
   fixtures are written in the format of `parity-fixture.schema.json`;
   statistical-equivalence records use the benchmark kit's output schema
   (`lab/reviews/bart-review/benchmark-kit/`).
3. Store the outputs as a Julia artifact with a hash. Each fixture set
   records the script and its hash, the engine version and the manifest hash
   it came from.
4. The ordinary test job reads fixtures from the artifact and needs no engine.

A generator is not described as working until its code, a smoke test and
schema validation exist. One parity generator exists, for StochTree; it is
described next. `test/fixtures/parity-example/` is synthetic and comes from
no engine.

## Classic-engine oracles

dbarts 0.9-34, BART 2.9.10 (`wbart`) and BayesTree 0.3-1.5 are restricted
engines: they are run, never read. Each has an adapter in `adapters/`, an R
script that takes a prepared workload directory and writes one record in the
benchmark kit's output schema
(`lab/reviews/bart-review/benchmark-kit/reference-output.schema.json`):

```bash
Rscript test/reference/adapters/dbarts.R <workload directory> <output.json>
Rscript test/reference/adapters/dbarts.R --capabilities
```

The adapters use base R and the engine only, so the reference environment
needs nothing more than `setup.sh` installs. A workload directory is written
by `OracleRunner.prepare_workload` (`oracle_runner.jl`): the data as canonical
TSV with their SHA-256, the frozen cutpoints, the dataset manifest, and
`settings.tsv` with every number of the realized model (response offset and
scale, leaf variance, inverse-gamma shape and scale, tree prior, the name of
the target profile and the model fingerprint), the kernel, the schedule and
one seed per chain.

An adapter states one target and checks the request against it before the
engine is called; a request it cannot honour is answered with
`unsupported_configuration`, `model_mismatch` or `input_error` and no draws.
It reads the realized settings back from the engine where the public
interface exposes them, and returns per-chain draws of `sigma2`, the
regression function at the frozen probes, the split count per feature, the
mean tree size derived from those counts and the Gaussian log likelihood, in
original units with chain and draw axes separate. Burn-in and sampling are
one engine call, so only its total wall time is reported. The Julia side
validates each record against the schema and makes the semantic checks the
kit lists (`OracleRunner.semantic_errors`).

| Adapter | Target it states | Reported as |
| :---- | :---- | :---- |
| `dbarts.R`, kernel `grow_prune_only` | Rule measure normalized over the grid, leaves non-empty; supplied cutpoints through `setCutPoints`; change and swap at total probability 1e-12 | `target_match = verified` |
| `dbarts.R`, kernel `engine_default` | The same, with the default move mixture | unverified; exact-predictive regime only |
| `bart-r.R` | Variable mass `1/p` over all columns, leaves of at least five rows; cutpoints through `xinfo`; scales through `fmean`, `sigmaf`, `lambda` | unverified; exact-predictive regime only |
| `bayestree.R` | Grid-normalized rule measure, split probability times 0.001 below five rows; all adjacent midpoints through `usequants` | unverified; exact-predictive regime only |

Why three of the four are unverified, and what was measured, is in
`lab/wiki/parity/`.

### Use by the benchmark kit (milestone M6)

The benchmark runner (`benchmark/run.jl`) drives the same adapters. For it
the adapters report more than the M4 runs need, without changing what those
runs do:

- every record has a `process_startup` timing (R's elapsed time at the entry
  of `adapter_main`: R startup, `common.R` and the engine package) and CPU
  seconds (`proc.time` user + system) for every timed phase, and the metric
  `engine_call_cpu_s`;
- `dbarts.R` times burn-in and retained sampling as two engine calls on the
  same sampler object when `settings.tsv` holds `benchmark_phases = split`,
  which only the benchmark runner writes; without it the adapter makes one
  call, as before;
- `stochtree.R` is a benchmark adapter for StochTree 0.4.5 (R), MCMC only,
  exact-predictive regime only, target unverified (it cannot take the frozen
  cutpoint grid). It is not one of the M4 oracles and is not in
  `oracle_runner.jl`'s `ENGINES`.

Peak resident memory of the R process is measured from outside by the
runner (`/usr/bin/time`), not by the adapters.

The screen is declared in `equivalence-manifest.json` before it is run. The
short plans run inside `Pkg.test()` (`test_classic_oracles.jl`); the full
plans are run by

```bash
julia +1.13 --project=test/reference/runner -e 'using Pkg; Pkg.instantiate()'
julia +1.13 -t 8 --project=test/reference/runner test/reference/run_equivalence.jl
```

which writes every record under `results/records/` and every comparison,
with its per-functional differences, standard errors, margins and
diagnostics, to `results/summary-full.json`. A run made on a development
machine, with a lenient environment manifest, is development evidence; the
record for the reference platform is the `test-reference` job dispatched with
`run_equivalence`.

## StochTree parity fixtures (`stochtree/`)

StochTree is MIT-licensed and on the port route, so its source may be read
and patched; this is the one place in this directory where an engine's
source is touched. Nothing here applies to any other engine.

| File | Purpose |
| :---- | :---- |
| `stochtree/instrumentation.patch` | Adds a logging header and calls to it to StochTree 0.4.5. Changes no arithmetic; touches none of the headers StochTree attributes to Apache-2.0 projects and nothing vendored |
| `stochtree/build-instrumented.sh` | Checks the pinned CRAN archive's SHA-256, applies the patch, installs into `.env/stochtree-instrumented/r-lib` with contraction off and audits the compile lines |
| `stochtree/make-cases.jl` | Writes the cases (data from integer arithmetic, identical on every platform) |
| `stochtree/run-engine.R` | Runs one case through the engine's public `bart()` and writes what it returned |
| `stochtree/generate-fixtures.sh` | The whole pipeline; also runs the unpatched engine and requires byte-identical results |
| `stochtree/make-fixtures.jl` | Transcribes the engine's event streams into the fixture format. Does not load the package |
| `stochtree/fixture_layout.jl` | Layout shared by the generator and the tests |
| `stochtree/check-fixtures.jl` | Runs the parity tests against a directory of sets and prints the maximum ULP distances |

```bash
test/reference/stochtree/generate-fixtures.sh <output directory> [compact|full]
julia test/reference/stochtree/check-fixtures.jl <output directory>
```

`compact` is what `test/fixtures/` holds; `full` keeps every tree update as a
step. The engine library is built under `.env/` and is never published; only
the data it produces is. The workflow `.github/workflows/parity-fixtures.yml`
(manual dispatch) does all of this on the reference runner and uploads the
sets, their hashes and the check logs. **It has not been run.** The sets in
`test/fixtures/` were generated on a development machine (macOS arm64) with
a lenient reference manifest, and say so in their manifests; see
`lab/wiki/parity/stochtree-gaussian-mcmc.md`.

## What was checked

Checked on 27 November 2026. None of this was on the reference platform.

- **Pins.** Every CRAN archive and the XBART commit archive download and
  match their pinned SHA-256, and declare the expected package and version
  (`setup.sh --download-only`, run locally). Both pinned commits exist; the
  GitHub API returned their dates. R 4.6.2 for Ubuntu 24.04, CPython 3.13.18
  for linux x64 (in the `actions/python-versions` manifest) and the dated
  package snapshot for Ubuntu 24.04 all answer. The Python lock was resolved
  for CPython 3.13 on manylinux x86-64 with pip 26.0.1 when it was written.
- **Local smoke test** (`setup.sh --lenient` on macOS arm64, R 4.6.0, Apple
  clang, no gfortran, no JDK, Julia 1.13.4). The script ran to the end and
  wrote a lenient manifest that validates against `manifest.schema.json`.
  BART, dbarts, BayesTree and stochtree (R) were built from their pinned
  archives into `r-lib`, and the compile-line audit found the contraction
  flag on every compile line of each (19, 39, 12 and 17 lines). BART.jl
  installed at the pinned commit on Julia 1.13.4, into the environment's own
  depot. A second run kept the engines already installed. SoftBart, bcf,
  flexBART and bartBMA failed at the link step for want of the Fortran
  runtime libraries on that machine, bartMachine failed for want of a JDK,
  and XBART (R) failed to compile; each failure was recorded and the run
  continued. The Python layer was skipped, as it must be off linux x86-64.
  Apart from temporary files, nothing was written outside
  `test/reference/.env/`.

  On that machine R's own library also holds packages the user installed
  earlier, so dependencies were taken from there when present. The run is
  therefore not hermetic and says nothing about the dependency snapshot.
- **The container build that preceded this setup** (CI run 46062190263,
  Ubuntu 26.04) installed the same CRAN archives and the same Python lock,
  fifteen components in all, with no problem in its manifest. It used a
  different base system and a different installer path, so it is evidence
  that the pins are installable, not that this setup works.
- **Syntax.** `setup.sh` passes `bash -n` (and ran under bash 3.2), the R
  script parses and ran, `write-manifest.py` compiles and ran, the workflows
  and the composite action parse as YAML, and both schemas are valid JSON.

Not checked, because it needs the pinned runner: that every engine compiles
with the runner's toolchain, that the dependency binaries from the snapshot
load, that a JDK set up by `actions/setup-java` is found through
`R CMD javareconf -e`, that the Python lock installs and the Python engines
import, that the BartPy and xbart source builds work, that the action
versions behave as written, and that the cache restores a usable
environment. The first dispatch of `reference-environment.yml` is that test.
The manifest schema was validated locally with the project's own JSON Schema
checker, which does not implement `format`; CI uses `check-jsonschema`.
