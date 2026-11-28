# BayesianAdditiveRegressionTrees.jl

[![CI](https://github.com/ecorecipes/BayesianAdditiveRegressionTrees.jl/actions/workflows/CI.yml/badge.svg)](https://github.com/ecorecipes/BayesianAdditiveRegressionTrees.jl/actions/workflows/CI.yml)

An MIT-licensed Julia package for Bayesian additive regression trees (BART),
under construction. It fits Gaussian BART regression models and predicts
from them.

## Status: milestone M3, one model

The package is at M3 ("Native Gaussian sampler") of its
[roadmap](lab/wiki/plan/roadmap.md). It fits **one model**: regression with
Gaussian noise on numeric predictors, by Markov chain Monte Carlo with grow
and prune moves. It is not registered and has had no release. Its sampler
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
- Simple diagnostics: `acceptance_rates`, `move_counts`, `tree_sizes`,
  `tree_depths`, `varcount`.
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
the sampler precisely, and the first
[vignette](vignettes/01_introduction/01_introduction.md) analyses a simulated
data set with a known truth.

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
- **Numeric predictors only.** Categorical predictors, missing values and
  observation weights raise an error. Input is a matrix; tables and formulas
  are not supported yet.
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
- **Moves.** Grow and prune only. Change and swap moves, which other engines
  use to improve mixing, are not implemented.
- **No convergence diagnostics.** R-hat and effective sample size are not
  computed. Run several chains and look at traces; the first vignette shows
  a case where chains of the default length do not agree closely.
- **Default prior and the noise level.** On data with a strong signal and
  little noise, the default prior with many trees can fit part of the noise,
  and the posterior of the noise standard deviation then sits below the true
  value. The first vignette shows this on simulated data, and the dbarts
  companion beside it shows the same pattern.
- **No serialization.** A fit cannot be saved to disk in a versioned format.
- **No performance work and no speed claim.** Nothing has been benchmarked.
  The sampler is written to allocate nothing per sweep, and that is tested;
  how fast it is has not been measured.
- **Reproducibility** from a seed holds on one machine and Julia version.
  Across platforms the draws can differ.

Everything after M3 on the [roadmap](lab/wiki/plan/roadmap.md) is not
implemented.

## Repository layout

| Path | Contents |
| :---- | :---- |
| `src/`, `test/`, `docs/` | The package, its tests and its Documenter site |
| `vignettes/` | Quarto vignettes with their data and R companions |
| `benchmark/` | Placeholder; see its README |
| `lab/reviews/` | The software review and benchmark kit the plan is built on (read-only inputs) |
| `lab/wiki/` | Plans, designs, decisions and validation records |
| `lab/code/` | Git-ignored checkouts of reference engines |

See [CONTRIBUTING.md](CONTRIBUTING.md) for conventions and
[CLAUDE.md](CLAUDE.md) for the rules that agents working on the repository
follow, including the clean-room protocol.

## Licence

MIT; see [LICENSE](LICENSE). Notices for ported third-party code are kept in
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md); there is none yet.
