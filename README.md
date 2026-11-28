# BayesianAdditiveRegressionTrees.jl

[![CI](https://github.com/ecorecipes/BayesianAdditiveRegressionTrees.jl/actions/workflows/CI.yml/badge.svg)](https://github.com/ecorecipes/BayesianAdditiveRegressionTrees.jl/actions/workflows/CI.yml)

An MIT-licensed Julia package for Bayesian additive regression trees (BART),
under construction. It fits Gaussian BART regression models and predicts
from them.

## Status: milestone M5 in progress

M0 to M3 of the [roadmap](lab/wiki/plan/roadmap.md) are done, M4 (parity and
oracles) is recorded on a development machine, and M5 ("Classic
completeness") is in progress. The package fits Gaussian regression by
Markov chain Monte Carlo. Its predictors can be a matrix or a table with
categorical and missing values, and a fit can be summarized, diagnosed,
saved and used through StatsModels, MLJ, MCMCChains and Plots. It is not
registered and has had no release. Its sampler
has been compared with three classic R implementations on matched models
(milestone M4, in progress): it agrees with dbarts restricted to grow and
prune moves, and the other two were found not to sample the targets their
specifications state; see "Comparison with Other Engines" in the
documentation. Those runs were made on one development machine. Treat the
package as work in progress.

## Features

- `bart(X, y)`: fit a Gaussian BART model with one or several chains. A seed
  reproduces a multi-chain run whatever the number of threads.
- `predict` (posterior mean or draws of the regression function at new
  rows), `posterior_predictive` (draws of new outcomes), `credible_interval`
  (for the regression function) and `predictive_interval` (for a new
  observation), and `sigma`, all in the original units of the response.
  In-place and chunked forms are provided.
- Retention policies: keep the trees (compact: predictor index, cutpoint
  index and leaf values), the fitted draws at the training rows, the draws at
  fixed probe points, or summaries only. A fit without trees refuses
  prediction at new points and says so.
- `BARTSampler` and `sample!`: one chain as a mutable object that can be
  advanced, inspected and continued.
- Tables and formulas: `bart(table, y)` and, with StatsModels,
  `bart(@formula(y ~ x1 + x2), table)`. A train-fitted preprocessing map
  (`PredictorMap`) dummy codes unordered categoricals, codes ordered ones as
  integers, and handles missing values by explicit options (error, imputation,
  or imputation with indicator columns). It is kept in the fit, applied
  unchanged to new tables at prediction, and recorded in the model
  fingerprint.
- Cutpoint grids: every training midpoint (default), or at most `m` per
  predictor by quantiles (`QuantileGrid(m)`) or evenly spaced
  (`UniformGrid(m)`), or supplied grids.
- Diagnostics: `acceptance_rates`, `move_counts`, `tree_sizes`,
  `tree_depths`, `varcount`; `convergence_diagnostics` and the display of a
  fit report R-hat and effective sample sizes of the noise standard
  deviation, with plain warnings, when MCMCDiagnosticTools is loaded.
- Summaries: `variable_inclusion` (split counts and proportions, with a
  factor's dummy columns counted as one variable) and `partial_dependence`
  (with credible bands and ICE curves).
- `save_fit` and `load_fit`: a versioned, platform-independent format, binary
  on the standard library or JSON text with the JSON extension, with
  bit-identical predictions after a round trip.
- Extensions: StatsModels formulas, CategoricalArrays columns, an MLJ model
  (`BARTRegressor`), `MCMCChains.Chains(fit)`, MCMCDiagnosticTools, Plots
  recipes, JSON.
- StatsAPI verbs: `predict`, `predict!`, `fitted`, `residuals`, `response`,
  `nobs`, and `StatsAPI.fit(BARTFit, X, y)`.
- `Float64` by default, `Float32` on request.
- Every fit records its realized model and run as `GaussianModelConfig` and
  `TransitionConfig`, with a fingerprint of each. The model fingerprint
  identifies the posterior target; the transition fingerprint identifies the
  sampler run.
- The layers underneath are exported and tested on their own: validated
  training data with frozen cutpoint grids (`BARTData`), prior calibration
  (`calibrate_lambda`, `noise_scale_estimate`), the closed-form Gaussian leaf
  kernels, node-pool trees with observation partitions (`Tree`, `TreeState`),
  the tree prior (`TreePrior`, `logprior`, `draw_tree`) and the grow and prune
  proposals (`structure_step!`, `ProposalTrace`).
- Clear errors for everything else. An option the roadmap plans but the
  package does not implement raises an error that states what was received.

How it is tested: the closed-form kernels against analytic fixtures and
high-precision arithmetic; the tree moves by complete enumeration of small
tree spaces with detailed balance checked for every pair of trees; and the
whole sampler against the exact posterior of small problems (leaf values
integrated analytically, the noise variance numerically), with Monte Carlo
standard errors. The milestone pages under `lab/wiki/milestones/` give the
numbers.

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

The [Getting Started](docs/src/getting_started.md) page of the documentation
walks through this, [The BART Model](docs/src/model.md) states the model and
the sampler precisely, [Predictors](docs/src/predictors.md) covers tables,
categorical and missing values, and the [vignettes](vignettes/README.md)
analyse simulated data sets with a known truth.

## Aim

A registered package whose functionality covers the BART engines surveyed in
the [software review](lab/reviews/bart-review/BART-software-review.md), in
idiomatic Julia on permissively licensed dependencies. The order of work, and
the gate each milestone must pass, are in the roadmap. No speed or coverage
claim is made here until the corresponding milestone has produced the
evidence for it.

## Installation

Not registered. Julia 1.13 or later is required. From a clone:

```julia
using Pkg
Pkg.develop(path = "path/to/BayesianAdditiveRegressionTrees.jl")
```

## Scope and limitations

- **One model.** Gaussian regression with constant leaves. Classification
  and every other outcome model, heteroskedastic noise, survival and causal
  models are not implemented.
- **Predictors.** Categorical predictors are dummy coded or integer coded
  and missing values imputed (optionally with indicators) by a map fitted on
  the training rows. Missing values are not routed inside splits (BARTm) and
  categorical subset rules are not implemented; both are planned for later
  milestones.
- **The model is the package's own.** Cutpoints are every midpoint between
  adjacent training values, the rule prior gives mass only to rules that
  leave training rows on both sides, and a node that cannot split is a leaf
  with prior probability one. These choices are stated in the documentation
  and differ in detail from other implementations' defaults; no equivalence
  with any of them is claimed. Options of `bart` can state the tree priors
  of dbarts, BART and BayesTree for a matched comparison; they are not the
  defaults.
- **Noise calibration.** When `sigest` is not supplied it is estimated by
  least squares, with the sample standard deviation of the response as the
  fallback when no residual degree of freedom is left or the residual is
  zero, and an error for a constant response. The value used and how it was
  obtained are recorded in the fit. This rule is the package's own.
- **Moves.** Grow and prune by default. Change and swap moves are available
  (`change_weight`, `swap_weight`) and are exact for the package's tree
  priors; on the one workload measured they did not improve the effective
  sample size per sweep and took about twice as long per sweep.
- **Convergence.** R-hat and effective sample sizes are computed for the
  noise standard deviation (with MCMCDiagnosticTools loaded); passing them is
  necessary, not sufficient. On the Friedman data of vignette 03,
  chains of the default length, and of ten times that length, fail the
  thresholds on the noise standard deviation.
- **Default prior and the noise level.** On data with a strong signal and
  little noise, the default prior with many trees can fit part of the noise,
  and the posterior of the noise standard deviation then sits below the true
  value. The first vignette shows this on simulated data, and the dbarts
  companion beside it shows the same pattern.
- **Speed.** On one machine (Apple M3 Pro, one core), against dbarts
  restricted to grow and prune moves on the same model, the package's
  sampling took 1.6 to 2 times as long as dbarts' for the same effective
  sample size per draw, on Friedman data (n = 1,000 and 10,000) and Concrete
  ([M6 benchmark report](lab/wiki/benchmarks/m6-2026-11-28.md)). The package
  is slower than dbarts there; no engine's chains passed the convergence
  thresholds in those runs. A sweep allocates nothing, and that is tested.
- **Reproducibility** from a seed holds on one machine and Julia version.
  Across platforms the draws can differ.

The parts of M5 and everything after it on the
[roadmap](lab/wiki/plan/roadmap.md) that this list does not name are not
implemented.

## Repository layout

| Path | Contents |
| :---- | :---- |
| `src/`, `test/`, `docs/` | The package, its tests and its Documenter site |
| `vignettes/` | Quarto vignettes with their data and R companions |
| `benchmark/` | Benchmark apparatus, profiling and memory scripts; see its README |
| `lab/reviews/` | The software review and benchmark kit the plan is built on (read-only inputs) |
| `lab/wiki/` | Plans, designs, decisions and validation records |
| `lab/code/` | Git-ignored checkouts of reference engines |

See [CONTRIBUTING.md](CONTRIBUTING.md) for conventions and
[CLAUDE.md](CLAUDE.md) for the rules that agents working on the repository
follow, including the clean-room protocol.

## Licence

MIT; see [LICENSE](LICENSE). Notices for ported third-party code are kept in
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
