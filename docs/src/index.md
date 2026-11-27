# BayesianAdditiveRegressionTrees.jl

An MIT-licensed Julia package for Bayesian additive regression trees (BART),
under construction.

## Status

The package is at milestone M2 ("Trees, prior and local moves") of its
[roadmap](https://github.com/ecorecipes/BayesianAdditiveRegressionTrees.jl/blob/main/lab/wiki/plan/roadmap.md).
**It does not fit a model yet.** There is no sampler and no prediction: a
single tree can be proposed a grow or a prune move at fixed variances, and
nothing more. What exists is:

- [`GaussianModelConfig`](@ref): a validated, immutable description of one
  realized Gaussian BART posterior target.
- [`TransitionConfig`](@ref): a validated, immutable description of one
  sampler run (kernel, proposal weights, initial state, schedule, seed).
- [`model_fingerprint`](@ref) and [`transition_fingerprint`](@ref): SHA-256
  digests of a canonical serialization of each.
- [`BARTData`](@ref): validated training data with the response transform,
  frozen cutpoint grids and predictors stored as bin indices.
- [`calibrate_lambda`](@ref), [`leaf_scale`](@ref) and
  [`gaussian_model_config`](@ref): prior calibration, and a configuration
  realized from the data.
- [`leaf_log_marginal`](@ref), [`leaf_conditional`](@ref),
  [`noise_variance_conditional`](@ref) and their draws: the closed-form
  kernels of the Gaussian constant-leaf model, listed in the
  [API Reference](api.md).
- [`Tree`](@ref) and [`TreeState`](@ref): a node-pool tree and the partition
  of the training rows it induces, with [`legal_rules`](@ref) for the legal
  split rules of a node.
- [`TreePrior`](@ref) and [`logprior`](@ref): the prior of one tree given the
  training design, with forced terminal nodes, and [`draw_tree`](@ref) to
  simulate from it.
- [`structure_step!`](@ref): one grow or prune Metropolis-Hastings update of
  one tree at fixed variances, returning a [`ProposalTrace`](@ref) with every
  term of the acceptance ratio.

Options that the roadmap plans but the package does not implement (probit
outcomes, soft routing, change and swap proposals, and others) are rejected
with an error that states what was received. Nothing is substituted silently.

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

model = GaussianModelConfig(; response_offset = 0.0, response_scale = 1.0,
    sigest_transformed = 0.25, lambda = 0.012,
    cutpoints_sha256 = "0"^64, features_sha256 = "f"^64)
short = TransitionConfig(; seed = 1, initial_sigma2 = 0.0625, nsave = 100)
long = TransitionConfig(; seed = 2, initial_sigma2 = 0.0625, nsave = 5000)

(model_fingerprint(model), transition_fingerprint(short) == transition_fingerprint(long))
```

## Installation

The package is not registered. From a clone of the repository:

```julia
using Pkg
Pkg.develop(path = "path/to/BayesianAdditiveRegressionTrees.jl")
```

Julia 1.13 or later is required.
