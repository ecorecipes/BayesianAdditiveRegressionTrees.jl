# CLAUDE.md

BayesianAdditiveRegressionTrees.jl is an MIT-licensed Julia package for
Bayesian additive regression trees. Milestones M0 to M9 of
`wiki/plan/roadmap.md` are merged: the classic model and its sampler
(`bart`, `BARTSampler`), the interface and sampler-core work of M5, the
performance work of M6, StochTree's models (M7), R BART's outcomes (M8) and
the specialist engines of M9 (flexBART, bartMachine, bartBMA, SoftBart,
bartz, PyMC-BART). M10 (completion, `wiki/milestones/m10-completion.md`)
is in progress: one naming scheme for the API (decision 0016: `bart`, `bcf`
and `bart_<model>` returning a `<Model>Fit`), release readiness without a
release (decision 0011). What is still open, engine by engine and milestone
by milestone, is on `wiki/plan/open-items.md`. Julia 1.13 is the
minimum (`Project.toml`). Read the
roadmap and the design pages under `wiki/plan/` before changing anything;
`lab/reviews/bart-review/AGENTS.md` holds the mathematics and the MVP
contract.

## `lab/` is local only

`lab/` (the wiki, the specifications, the software review, downloaded papers
and the reference engines' source under `lab/code/`) is the maintainer's
working folder on the development Mac. It is git-ignored and is not part of
the repository; there is no separate repository for it. Every path under
`lab/` in this file refers to that local folder, and a path written
`wiki/...` is the `wiki` folder inside it (tracked files never spell out
that full path: the org's public-sources check rejects it). An agent working in a git
worktree reaches it through a symlink from the worktree's `lab` to the main
checkout's `lab/` (`ln -s <main checkout>/lab lab`). The `.gitignore` entry
`/lab` ignores both the folder and the link; never force-add anything under
`lab/`.

Nothing the repository ships or runs may depend on `lab/`: the suite, the
docs build, the benchmark kit and the vignettes run without it. Inputs the
tests read live under `test/fixtures/` (the review's benchmark kit is in
`test/fixtures/bart-review/`). Docstrings, error messages, the docs, the
README and the vignettes never send a reader to a `lab/` path; cite the
decision number (`decision 0019`), the paper, a file that is in the
repository or the docs page. A code comment, a manifest, an adapter or a
stored record names a wiki page as
`design note <section>/<name>`, for example `design note specs/flexbart` for
`wiki/specs/flexbart.md`.

Correctness here means, in this order: **the analytic and exhaustive tests
pass** (closed-form kernels, complete enumeration of small state spaces,
detailed balance), and then **parity or statistical equivalence with a named
reference engine**. Parity shows a port is faithful; only the mathematics
shows it is right. Where a reference engine disagrees with an analytic test,
the divergence is recorded, not copied.

Three rules hold everywhere:

- Nothing is exported before it is implemented and tested.
- Nothing is silent. An unsupported option raises an error stating what was
  received; no algorithm is substituted on the caller's behalf.
- No claim without evidence. No speed claim, coverage claim or benchmark
  number appears in the README, docs or wiki unless a recorded run supports
  it. A planned adapter is not described as implemented, and a passing
  fixture test is not described as a benchmark.

## Verifying

```bash
julia --project=. -e 'using Pkg; Pkg.test()'
```

**This is the only run that counts as "the suite passes."** It is what CI runs
(`.github/workflows/CI.yml` → `julia-actions/julia-runtest`), and it differs
from an ad-hoc invocation:

- `Pkg.test()` uses `--check-bounds=yes`, which inhibits vectorization and
  changes floating-point reduction order.
- One process exposes load-order bugs a per-file harness hides.
- `julia --project=. test/runtests.jl` does not work: test-only dependencies
  live in `[extras]`, not the main project.

Use a Julia that satisfies the `julia` compat entry. If the default `julia`
on the machine is older, select the version explicitly, for example
`julia +1.13 --project=. -e 'using Pkg; Pkg.test()'`.

Read the log for `Some tests did not pass` rather than trusting an exit code;
wrapping a command as `( cmd; echo $? )` or piping it to `tail` reports the
wrapper's status, not the run's.

Environment switches for tests that need a live R or Python engine:

| Variable | Effect |
| :---- | :---- |
| `BART_SKIP_REFERENCE=true` | Skip tests that need a live reference engine |
| `BART_REQUIRE_REFERENCE=true` | A missing, empty or skipped reference suite is an error |
| `BART_REFERENCE_ONLY=true` | Run only the reference suites |
| `BART_TEST_PROGRESS=true` | Print each test file before it runs, and the worst z-scores of the sampler tests |
| `BART_TEST_LONG=true` | Run the long statistical checks: the Friedman sanity test on 20 seeds instead of 3 |

The reference suites are registered in `test/runtests.jl`
(`REFERENCE_FILES`): the classic engines (dbarts, BART `wbart`, BayesTree;
`test_classic_oracles.jl`), dbarts probit and weights (M5), R BART's M8
samplers, flexBART, bartz (fixed-depth and multivariate), SoftBart,
bartMachine, bartBMA and PyMC-BART. Each needs its engines at their pinned
releases, which `test/reference/setup.sh` (and `setup_bartz.sh`,
`setup_pymc_bart.sh`) install into the git-ignored `test/reference/.env/`;
the suites find that directory by themselves. Without the engines a suite is
skipped, and with `BART_REQUIRE_REFERENCE=true` their absence is an error.
A green run with engines absent is a weaker claim than the reference job's;
say which one you mean. `BART_SKIP_TURING=true` skips the Turing subprocess
test (`test/turing`).

The equivalence screen is declared in that manifest before it is run:
workloads, functionals, margins, chains, lengths and seeds. Do not change a
margin after a result; lengthen a chain, and record the change under the
manifest's `amendments`. A failed or inconclusive screen is a result to
report, never a pass, and a recorded divergence of an engine from its
specification is not a defect to fix in the package. The long runs are made
by `test/reference/run_equivalence.jl`, outside `Pkg.test()`; their
summaries are tracked under `test/reference/results/`, and the reports are
under `wiki/parity/` (local only).

Deterministic fixtures are compared at `atol = rtol = 1e-11`. That is not a
sampling tolerance. An assertion is not loosened to make it pass and not
tightened because it looks loose.

The digests in `test/test_fingerprints.jl` are pinned on purpose. If a change
moves one, either the change is wrong or the serialization format changed, in
which case bump the `format` string in `src/fingerprints.jl` and say so in
`CHANGELOG.md`. Do not just re-pin.

## Docs

```bash
julia --project=docs -e 'using Pkg; Pkg.instantiate()'
julia --project=docs docs/make.jl        # output: docs/build/ (gitignored)
```

Run this after touching any docstring. Doctests run in the build, and a
failing doctest, a broken cross-reference or a docstring missing from the
manual is an error. Julia attaches a docstring to the *immediately following*
expression, so inserting a definition between a docstring and its function
silently orphans it. `test/test_docstrings.jl` separately requires every
export to carry a docstring with an example.

The site documents only what exists. Add a page when its feature lands.

The sampler's statistical tests use fixed seeds and thresholds of 4.5 or 5
Monte Carlo standard errors, with a separate bound on each standard error so
that a comparison cannot pass by being uninformative. If one fails after a
change, treat it as a defect first. Do not reselect seeds, and lengthen a
chain rather than widen a bound.

## Vignettes

```bash
cd vignettes
julia +1.13 --project=. -e 'using Pkg; Pkg.instantiate()'
julia +1.13 --project=. generate_data.jl          # only if a generator changed
julia +1.13 --project=. -e 'using BayesianAdditiveRegressionTrees, CSV, DataFrames, Plots, MCMCChains, MCMCDiagnosticTools, StatsModels'   # warm the cache
export QUARTO_JULIA="$(julia +1.13 -e 'print(joinpath(Sys.BINDIR, "julia"))')"
quarto render 01_introduction/01_introduction.qmd --to gfm
(cd 01_introduction/R && quarto render 01_introduction.qmd --to gfm)
```

Quarto runs the `julia` on the path unless `QUARTO_JULIA` says otherwise, and
the default on this machine is too old for the package. Warm the cache before
rendering, or the first cell's output will contain precompilation progress.
The GFM render (`.md` and `_files/`) is checked in; re-render after changing a
`.qmd` or anything the vignette calls, and read the rendered numbers against
the prose, because the prose quotes none of them but describes what they
show. Data come only from `vignettes/generate_data.jl`.

An `R/` companion calls the reference engine through its public interface on
the same CSV files. It is not a validation and its text must not claim that
the two engines sample the same posterior; matched comparisons are M4.

## Benchmarks

The benchmark kit is in `benchmark/` (its README describes it); reports with
their hardware and software manifests are in `benchmark/reports/`
(decision 0020; the local originals are under `wiki/benchmarks/`, and a
change to one is made to its copy in the same change). A number goes into
the README, docs or wiki only from such a report, cited by name, date and
file. JET is
not a dependency: `benchmark/jet_audit.jl` (type stability of the sweep) and
`benchmark/jet_entry_points.jl` (error analysis of every fitting function)
run in a temporary environment.

## Clean-room roles

The package is MIT. Several reference engines are GPL or have an unconfirmed
licence. `wiki/plan/licensing-and-clean-room.md` is the policy; the route
table there says, engine by engine, whether code may be ported or must be
reimplemented from published material. **Declare your role at the start of a
session**, and do not hold both roles in one session.

- **Implementer** (the default for any session that edits `src/`). Works from
  specifications under `wiki/specs/`, papers, manuals and black-box runs
  of the engines. Does not open `lab/code/restricted/`, and does not download
  or read the source of a restricted engine (R BART, dbarts, BayesTree,
  SoftBart, bcf, flexBART, bartBMA, bartMachine, XBART; PyMC-BART is
  reimplemented from its paper). Writes from the cited derivation, not from
  recollection of an engine's code. A step that cannot be derived from the
  cited material is a gap in the specification: stop and request a
  specification entry rather than filling it from memory.
- **Specifier.** Reads restricted source and writes a functional
  specification: mathematics, defaults, documented and edge-case behaviour,
  observed outputs. No code, no pseudocode mirroring the source's structure,
  no identifiers or comments taken from the source. Cites the file and
  version examined without quoting it. Does not edit `src/`. The maintainer
  reads each specification and records a `verified` entry before an
  implementer uses it.

Permissively licensed engines (StochTree, bartz, Butcher's BART.jl, BartPy)
may be ported from `lab/code/permissive/`. A ported file carries a header
naming the upstream project, commit and licence, gets a provenance record in
the (local) wiki, and its notice is added to `THIRD_PARTY_NOTICES.md` in the
same change, where the record is named by its identifier
(`provenance/<name>`).

Dependencies follow the same rule: a runtime dependency must be permissively
licensed including the binaries it loads. `Rmath` (loads GPL `libRmath`) and
`RCall` are never runtime dependencies; they may appear only in test and
vignette environments.

## Files that are inputs

Do not modify anything under `test/fixtures/bart-review/`. The benchmark
kit there (the benchmark specification, the output schema,
`gaussian-kernel-fixtures.json` and the kit's README and generator) and the
dataset catalogue `datasets.csv` are byte-for-byte copies of the review's
files, retained as delivered; the test suite checks the fixture file's
SHA-256. The originals, with the review itself and `AGENTS.md`, stay under
the local `lab/reviews/`, which is not modified either. New fixtures are
added as new versioned files elsewhere under `test/fixtures/`.

## Wiki upkeep

`wiki/` is the project's working memory (`wiki/conventions.md`). It
is local only and never committed, but its upkeep is still required. Every
session that changes code or evidence ends with three actions in the main
checkout's `wiki/` (through the symlink from a worktree):

1. Update the milestone page under `wiki/milestones/` with what was
   implemented, which tests were run and their output, what is unresolved and
   the next work item.
2. Add or update the pages the work touched, including a provenance record
   for every new algorithm.
3. Add a dated line to `wiki/log.md`.

## Randomness

> Randomness that is an implementation detail of a reported quantity is seeded
> by default; randomness the caller explicitly asked for is not.

Sampling functions are unseeded unless given `rng` or `seed` (`bart` then
draws a seed from the default generator and records it), and a seed alone
must reproduce a multi-chain threaded run. Verify threaded
reproducibility with `JULIA_NUM_THREADS=2`; a single-threaded run cannot see
the difference. A `TransitionConfig` always declares its seed, because it is
the record of one particular run.
