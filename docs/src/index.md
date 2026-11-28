# BayesianAdditiveRegressionTrees.jl

An MIT-licensed Julia package for Bayesian additive regression trees (BART),
under construction.

BART models a response as a sum of many small regression trees, with priors
that keep each tree small and each leaf value modest, and explores the
posterior by Markov chain Monte Carlo. It gives a posterior distribution for
the regression function, so every prediction comes with an uncertainty.

## Status

The package is at milestone M3 ("Native Gaussian sampler") of its
[roadmap](https://github.com/ecorecipes/BayesianAdditiveRegressionTrees.jl/blob/main/lab/wiki/plan/roadmap.md).
It fits one model: regression with Gaussian noise on numeric predictors.

```@example
using BayesianAdditiveRegressionTrees

X = reshape(collect(0.0:0.01:1.99), 200, 1)
y = sin.(3 .* vec(X)) .+ 0.1 .* cos.(40 .* vec(X))

fit = bart(X, y; ntrees = 50, nburn = 200, nsave = 200, seed = 1)
```

What exists:

- [`bart`](@ref): fit the model with one or several chains and return a
  [`BARTFit`](@ref). See [Getting Started](getting_started.md).
- [`predict`](@ref predict(::BARTFit, ::Any)),
  [`posterior_predictive`](@ref), [`credible_interval`](@ref),
  [`predictive_interval`](@ref) and [`sigma`](@ref), all in the original
  units of the response.
- [`BARTSampler`](@ref) and [`sample!`](@ref): one chain as a mutable object
  that can be advanced and continued.
- Retention policies (trees, fitted draws, draws at fixed probes, summaries
  only) and simple diagnostics ([`acceptance_rates`](@ref),
  [`tree_sizes`](@ref), [`tree_depths`](@ref), [`varcount`](@ref)).
- The layers underneath, each usable and tested on its own: validated
  training data ([`BARTData`](@ref)), prior calibration
  ([`calibrate_lambda`](@ref), [`noise_scale_estimate`](@ref)), the
  closed-form Gaussian leaf kernels, node-pool trees with their observation
  partitions ([`Tree`](@ref), [`TreeState`](@ref)), the tree prior
  ([`TreePrior`](@ref)) and the grow and prune proposals
  ([`structure_step!`](@ref)).
- Configuration records and fingerprints ([`GaussianModelConfig`](@ref),
  [`TransitionConfig`](@ref), [`model_fingerprint`](@ref),
  [`transition_fingerprint`](@ref)).

What does not exist yet: classification and other outcome models,
categorical predictors, missing values, observation weights, sparsity
priors, change and swap proposals, convergence diagnostics, table and formula
input, saving a fit to disk, and any comparison with other BART
implementations. Options that the roadmap plans but the package does not
implement are rejected with an error that states what was received. Nothing
is substituted silently.

The model is the package's own; [The BART Model](model.md) states it and
lists the points on which it differs from the defaults of other
implementations. No speed or accuracy claim is made.

## Why two fingerprints

A BART fit has two separate identities. The *model* is the posterior target:
likelihood, priors with their numeric calibration, tree support, cutpoint grid
and routing rule. The *transition* is how that target is sampled: the kernel,
the proposal mix, the initial state, the run length and the seed. Two runs
with the same model fingerprint and different transition fingerprints target
the same posterior and can be compared statistically. Two runs with different
model fingerprints are different models, and a difference between them is not
a sampler defect.

```@example
using BayesianAdditiveRegressionTrees

X = reshape(collect(0.0:0.01:1.99), 200, 1)
y = sin.(3 .* vec(X))
short = bart(X, y; ntrees = 20, nburn = 10, nsave = 10, seed = 1)
long = bart(X, y; ntrees = 20, nburn = 50, nsave = 50, seed = 2)

(short.model_fingerprint == long.model_fingerprint,
    short.transition_fingerprint == long.transition_fingerprint)
```

## Installation

The package is not registered. From a clone of the repository:

```julia
using Pkg
Pkg.develop(path = "path/to/BayesianAdditiveRegressionTrees.jl")
```

Julia 1.13 or later is required.
