# BayesianAdditiveRegressionTrees.jl

[![CI](https://github.com/ecorecipes/BayesianAdditiveRegressionTrees.jl/actions/workflows/CI.yml/badge.svg)](https://github.com/ecorecipes/BayesianAdditiveRegressionTrees.jl/actions/workflows/CI.yml)

An MIT-licensed Julia package for Bayesian additive regression trees (BART).
It covers the models of the BART engines surveyed in the software review it
was planned from (BART,
dbarts, BayesTree, bartMachine, bartBMA, SoftBart, bcf, flexBART, XBART,
StochTree, bartz, PyMC-BART, BART.jl and BartPy) in idiomatic Julia on
permissively licensed dependencies.

## Status: release-ready work in progress, not released

Milestones M0 to M9 of the project's roadmap are merged
and M10 (completion) is in progress. The package is not registered and has
had no release: tagging, releasing and registering are the maintainer's
decision (decision 0011).
The version stays `0.1.0-DEV`. Every comparison with another engine listed
below was run on one development machine (an Apple M3 Pro, macOS arm64)
unless the table says otherwise; the pinned reference runner (GitHub's
`ubuntu-24.04`) has so far run only the StochTree Gaussian profile's
fixtures and the short classic-engine suite. Treat the package as work in
progress; the limitations below list the main gaps.

## What it fits

Every model is fitted by one function, `bart` for the classic model,
`bcf` for causal forests and `bart_<model>` for the others; each returns a
`<Model>Fit` (decision 0016).

| Function | Model | Exact or approximate |
| :---- | :---- | :---- |
| `bart` | Gaussian regression, probit and logit classification, known observation weights, split priors including the Dirichlet sparse prior, tables with categorical and missing values, grow-from-root warm start (`ngfr`) | exact MCMC (the warm-start sweeps are approximate and never saved) |
| `bart_multinomial`, `bart_survival`, `bart_competing_risks`, `bart_recurrent`, `bart_aft` | categorical outcomes and time-to-event models of R BART | exact MCMC |
| `bart_loglinear_multinomial` | multinomial logistic regression with a sum of trees per category's log function (Murray 2021) | exact MCMC |
| `bart_loglinear_count` | Poisson and negative binomial count regression with exposures, with or without zero inflation (Murray 2021) | exact MCMC |
| `bart_basis`, `bart_random_effects`, `bart_heteroskedastic`, `bcf`, `bart_cloglog` | leaf regression on a basis, additive random effects, a learned variance forest, Bayesian causal forests, complementary log-log outcomes (StochTree's models) | exact MCMC |
| `bart_flex` | categorical subset rules, network and nested priors, varying coefficients (flexBART) | exact MCMC |
| `bart_mia` | missingness incorporated in attributes, permutation variable selection, interaction detection (bartMachine) | exact MCMC |
| `bart_soft` | soft trees with learned bandwidths (SoftBart) | exact MCMC |
| `bart_fixed_depth`, `bart_multivariate` | fixed-depth trees with CPU and GPU (KernelAbstractions, Metal) backends; vector and mixed outcomes (bartz) | exact MCMC |
| `bart_particle_gibbs`, `PGBART`, `submodel_importance` | particle Gibbs with a likelihood supplied by the caller, usable inside Turing; several outputs with shared or separate trees; variable importance by submodels (PyMC-BART) | exact for the stated prior |
| `bart_bma` | BART-BMA, greedy model averaging of sums of trees (bartBMA) | approximate, labelled so |

Shared verbs: `predict` (posterior mean, or draws with `draws = true`),
`fitted`, `sigma`, `posterior_predictive`, `credible_interval`,
`predictive_interval`, `variable_inclusion`, all in the original units of
the response; not every fit type has every verb, and the manual's API
overview has the table. A `BARTFit` can be saved and loaded
(`save_fit`, `load_fit`, versioned format), summarised
(`partial_dependence`, `convergence_diagnostics`) and used through the
StatsModels, MLJ, MCMCChains, Plots and JSON extensions. `BARTSampler` is
one chain that can be embedded in another sampler (`set_response!`,
`set_offset!`, `set_weights!`).

## How it is checked

Correctness here means, in this order, the analytic and exhaustive tests
and then parity or statistical equivalence with a named engine. The test
suite checks the closed-form kernels against analytic fixtures and
high-precision arithmetic, the tree moves by complete enumeration of small
tree spaces with detailed balance for every pair of trees, and each sampler
against the exact posterior of small problems with Monte Carlo standard
errors. Algorithms from permissively licensed engines are ported and
compared bit for bit in an experimental compatibility mode; algorithms from
GPL engines are reimplemented from papers and manuals under a clean-room
protocol and compared statistically.

| Engine (release) | Package feature | Route | Evidence | Where run |
| :---- | :---- | :---- | :---- | :---- |
| StochTree 0.4.5 | Gaussian MCMC, grow-from-root, leaf regression, random effects, variance forest, BCF, cloglog | port (compatibility mode) and native reimplementation | P0, P1a, P1b bit parity of the profile (BCF in restricted cases) | Gaussian MCMC also on `ubuntu-24.04`; the rest on the dev Mac |
| dbarts 0.9-34 | `bart` | clean room | P2 equivalence with dbarts restricted to grow and prune | dev Mac; reduced checks also on `ubuntu-24.04` |
| BART 2.9.10 | `bart`, binary, categorical, survival, AFT, weights | clean room | P2 for probit, `mbart`, survival, competing risks, recurrent events, uncensored AFT, weights; `wbart`, logit and censored AFT differ for recorded reasons | dev Mac |
| BayesTree 0.3-1.5 | `bart` | clean room | differs from its stated target for a recorded reason; matches its specified kernel | dev Mac |
| flexBART 2.0.6 | `bart_flex` | clean room | P2 | dev Mac |
| bartMachine 1.4.2 | `bart_mia` | clean room | P2 (28 of 33 functionals pass, 5 without a verdict) | dev Mac |
| SoftBart 1.0.3 | `bart_soft` | clean room | P2 on one-tree and probit problems; Friedman regression inconclusive | dev Mac |
| bartBMA 1.0 | `bart_bma` | clean room | predictive comparison only; predictions disagree on Friedman data | dev Mac |
| bartz 0.14.0 | `bart_fixed_depth`, `bart_multivariate` | port | P0 kernels (within 2 ULP); P2 inconclusive on Friedman; P2 pass on the multivariate screen (21 of 21, also on `ubuntu-24.04`) | dev Mac (GPU: Metal only) |
| PyMC-BART 0.13.1 | `bart_particle_gibbs`, `PGBART` | reimplemented from the paper | P2 screen, different targets (the engine states no leaf prior) | dev Mac |
| bcf, XBART, BART.jl, BartPy | covered by `bcf`, grow-from-root and `bart` | from papers | not compared directly | none |

P-levels follow the compatibility-mode design: P0 kernels, P1a single
transitions, P1b whole runs bit for bit, P2 statistical equivalence. The
screens are declared in the manifests under `test/reference/` and their
summaries are under `test/reference/results/`; a recorded divergence of an
engine from its own specification is reported, not copied.

## Quick start

```julia
using BayesianAdditiveRegressionTrees
using Random

rng = Xoshiro(1)
X = rand(rng, 200, 3)
y = sin.(2pi .* X[:, 1]) .+ X[:, 2] .^ 2 .+ 0.2 .* randn(rng, 200)

fit = bart(X, y; nchains = 2, seed = 1)       # 200 trees, 1000 burn-in, 1000 draws per chain

Xnew = rand(rng, 5, 3)
predict(fit, Xnew)                             # posterior mean of f at new rows
predict(fit, Xnew; draws = true)               # 1000 × 2 × 5 array of draws
credible_interval(fit, Xnew; level = 0.9)      # for f(x)
predictive_interval(fit, Xnew; level = 0.9)    # for a new observation
sigma(fit)                                     # 1000 × 2 draws of the noise SD
```

The [Getting Started](docs/src/getting_started.md) page walks through this,
[The BART Model](docs/src/model.md) states the model and the sampler, and
the [vignettes](vignettes/README.md) analyse simulated data with a known
truth beside a companion in R or Python.

## Installation

Not registered. Julia 1.13 or later is required. From a clone:

```julia
using Pkg
Pkg.develop(path = "path/to/BayesianAdditiveRegressionTrees.jl")
```

## Scope and limitations

- **The models are the package's own.** Cutpoints are every midpoint
  between adjacent training values (or a capped grid), the rule prior gives
  mass only to rules that leave training rows on both sides, and a node
  that cannot split is a leaf. These choices differ in detail from other
  engines' defaults, and no equivalence with any default is claimed.
  Options of `bart` can state the tree priors of dbarts, BART and BayesTree
  for a matched comparison.
- **Approximate methods are labelled.** Grow-from-root sweeps and BART-BMA
  are approximate; nothing else is.
- **Uneven coverage of options.** Several models lack options the classic
  model has: several chains, observation weights, `Float32`, change and swap
  moves or grow-from-root for some of them; save and load exist for
  `BARTFit` only. An unsupported option raises an error naming it.
- **Noise calibration.** When `sigest` is not supplied it is estimated by
  least squares with stated fallbacks; the value and its origin are
  recorded in the fit. The default estimate ignores observation weights.
- **Convergence.** R-hat and effective sample sizes are computed for the
  noise standard deviation (with MCMCDiagnosticTools loaded). On the
  Friedman data of vignette 03 the noise standard deviation mixes slowly and
  fails the thresholds at the default length and at ten times it.
- **Default prior and the noise level.** On data with a strong signal and
  little noise the default prior with many trees can fit part of the noise,
  and the posterior of the noise standard deviation then sits below the
  true value; dbarts shows the same pattern.
- **Speed.** On one machine (Apple M3 Pro, one core), against dbarts
  restricted to grow and prune moves on the same model, the package's
  sampling took 1.6 to 2 times as long as dbarts' for the same effective
  sample size per draw (the M6 gate benchmark report of 2026-11-28, with its
  hardware and software manifest, `benchmark/reports/m6-2026-11-28.md`).
  No engine's chains passed the convergence thresholds in those runs. A
  sweep allocates nothing, and that is tested.
- **GPU.** The fixed-depth model's KernelAbstractions backend is tested on
  Apple Metal (in `Float32`) on the development machine only; CUDA, ROCm
  and oneAPI are untested, and CI has no GPU.
- **Compatibility mode** (`BayesianAdditiveRegressionTrees.Compat`) is
  experimental and unexported; it exists to check ports, not to fit models.
- **Reproducibility** from a seed holds on one machine and Julia version,
  including multi-chain threaded runs. Across platforms the draws can
  differ.

## Repository layout

| Path | Contents |
| :---- | :---- |
| `src/`, `test/`, `docs/` | The package, its tests and its Documenter site |
| `vignettes/` | Quarto vignettes with their data and R or Python companions |
| `benchmark/` | Benchmark apparatus, profiling and memory scripts; see its README |
| `test/fixtures/bart-review/` | The benchmark kit of the software review the plan is built on (inputs retained as delivered) |
| `test/reference/` | Reference-engine harness, equivalence manifests and run summaries |

See [CONTRIBUTING.md](CONTRIBUTING.md) for conventions and
[CLAUDE.md](CLAUDE.md) for the rules that agents working on the repository
follow, including the clean-room protocol.

## Licence

MIT; see [LICENSE](LICENSE). Notices for ported third-party code are kept in
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
