# API Reference

```@docs
BayesianAdditiveRegressionTrees
```

## Configuration

```@docs
GaussianModelConfig
TransitionConfig
```

## Model configurations for other outcomes and split priors

Exported by milestone M5's sampler work; their docstrings describe them.

```@docs
AbstractModelConfig
ProbitModelConfig
probit_model_config
AbstractSplitPrior
UniformSplitPrior
FixedSplitPrior
DirichletSplitPrior
```

## Fingerprints

```@docs
model_fingerprint
transition_fingerprint
```

## Training data

```@docs
BARTData
bin_predictors
```

## Response transform

```@docs
ResponseTransform
transform_response
mean_to_original
sigma_to_original
variance_to_original
sigma_to_transformed
loglikelihood_to_original
```

## Prior calibration

```@docs
leaf_scale
calibrate_lambda
check_calibration
gaussian_model_config
```

## Gaussian leaf kernels

The noise variance `v` and the leaf prior variance `tau2` are variances on
the transformed response scale. Each kernel has an optimized form, which
reads sufficient statistics, and a slow reference form, which reads the
residuals; the test suite checks both against a dense-covariance calculation
and a high-precision calculation.

```@docs
LeafSufficientStats
leaf_sufficient_stats
leaf_log_marginal
leaf_log_marginal_reference
leaf_conditional
leaf_conditional_reference
draw_leaf_mean
noise_variance_conditional
draw_noise_variance
```

## Fitting and prediction

`bart`, `BARTFit`, `predict`, the intervals, `BARTSampler` and the
diagnostics are on their own page:
[API Reference: fitting and prediction](api_sampler.md).

## Trees, prior and moves

Trees, observation partitions, the tree prior and the grow and prune
proposals are on their own page: [API Reference: trees and moves](api_trees.md).

## Internals

Not exported, and not covered by any stability promise.

```@docs
BayesianAdditiveRegressionTrees.NotImplementedError
BayesianAdditiveRegressionTrees.NumericalStateError
```
