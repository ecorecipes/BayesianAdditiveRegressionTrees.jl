# CLAUDE.md

BayesianAdditiveRegressionTrees.jl is an MIT-licensed Julia package for
Bayesian additive regression trees. Milestones M0 to M3 of
`lab/wiki/plan/roadmap.md` are done: the data layer, prior calibration, the
analytic Gaussian leaf kernels, trees, the tree prior, grow and prune
proposals, a Gaussian backfitting sampler (`bart`, `BARTSampler`),
prediction and intervals in original units, retention policies. M4 is
recorded on a development machine only: a compatibility profile for
StochTree and statistical comparisons with dbarts, BART and BayesTree
(`lab/wiki/parity/`). M5 is in progress in two strands
(`lab/wiki/milestones/m5-classic-completeness.md`). The interface strand has
added table input with a train-fitted preprocessing map (dummy and ordered
coding, missing-value imputation and indicators), capped cutpoint grids,
variable inclusion, partial dependence, convergence diagnostics through
MCMCDiagnosticTools, versioned save and load, and extensions for
StatsModels, CategoricalArrays, MLJ, MCMCChains, Plots (RecipesBase) and
JSON. The sampler-core strand has added change and swap moves, a probit
outcome (`ProbitOutcome`), known observation weights in two conventions,
split priors including the Dirichlet sparse prior, and an embeddable
sampler (`set_response!`, `set_offset!`, `set_weights!`); its state is on
that page. Julia 1.13 is the minimum (`Project.toml`). Read the
roadmap and the design pages under `lab/wiki/plan/` before changing anything;
`lab/reviews/bart-review/AGENTS.md` holds the mathematics and the MVP
contract.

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

One reference suite is registered, `test/reference/test_classic_oracles.jl`:
black-box adapters for dbarts, BART `wbart` and BayesTree and the short plans
of `test/reference/equivalence-manifest.json`. It needs the three engines at
their pinned releases, which `test/reference/setup.sh` installs into the
git-ignored `test/reference/.env/`; it finds that directory by itself, with
no `activate.sh`. Without the engines it is skipped, and with
`BART_REQUIRE_REFERENCE=true` their absence is an error. A green run with
engines absent is a weaker claim than the reference job's; say which one you
mean.

The equivalence screen is declared in that manifest before it is run:
workloads, functionals, margins, chains, lengths and seeds. Do not change a
margin after a result; lengthen a chain, and record the change under the
manifest's `amendments`. A failed or inconclusive screen is a result to
report, never a pass, and a recorded divergence of an engine from its
specification is not a defect to fix in the package. The long runs are made
by `test/reference/run_equivalence.jl`, outside `Pkg.test()`; the reports
are under `lab/wiki/parity/`.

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

`benchmark/` holds the workload preparation, the engine adapters
(`benchmark/src/BARTBench.jl`), the run plans in `workloads.json`, a
BenchmarkTools suite (`benchmarks.jl`), profiling, memory and JET audit
scripts, and recorded results under `benchmark/results/`. Reports are in
`lab/wiki/benchmarks/`. Declare a plan in `workloads.json` before running
it; record extensions as amendments. Do not add placeholder analyses or
invented numbers.

`test/test_pinned_draws.jl` holds SHA-256 digests of sampler output. An
optimisation must leave them unchanged; a change that moves one changes the
draws and needs a decision and re-validation, not a re-pin.

## Clean-room roles

The package is MIT. Several reference engines are GPL or have an unconfirmed
licence. `lab/wiki/plan/licensing-and-clean-room.md` is the policy; the route
table there says, engine by engine, whether code may be ported or must be
reimplemented from published material. **Declare your role at the start of a
session**, and do not hold both roles in one session.

- **Implementer** (the default for any session that edits `src/`). Works from
  specifications under `lab/wiki/specs/`, papers, manuals and black-box runs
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
the wiki, and its notice is added to `THIRD_PARTY_NOTICES.md` in the same
change.

Dependencies follow the same rule: a runtime dependency must be permissively
licensed including the binaries it loads. `Rmath` (loads GPL `libRmath`) and
`RCall` are never runtime dependencies; they may appear only in test and
vignette environments.

## Files that are inputs

Do not modify anything under `lab/reviews/`. The review, the benchmark
specification, the output schema and `gaussian-kernel-fixtures.json` are
retained as delivered; the test suite checks the fixture file's SHA-256. New
fixtures are added as new versioned files elsewhere.

## Wiki upkeep

`lab/wiki/` is the project's working memory (`lab/wiki/conventions.md`). Every
session that changes code or evidence ends with three actions:

1. Update the milestone page under `lab/wiki/milestones/` with what was
   implemented, which tests were run and their output, what is unresolved and
   the next work item.
2. Add or update the pages the work touched, including a provenance record
   for every new algorithm.
3. Add a dated line to `lab/wiki/log.md`.

## Randomness

> Randomness that is an implementation detail of a reported quantity is seeded
> by default; randomness the caller explicitly asked for is not.

Sampling functions are unseeded unless given `rng` or `seed` (`bart` then
draws a seed from the default generator and records it), and a seed alone
must reproduce a multi-chain threaded run. Verify threaded
reproducibility with `JULIA_NUM_THREADS=2`; a single-threaded run cannot see
the difference. A `TransitionConfig` always declares its seed, because it is
the record of one particular run.
