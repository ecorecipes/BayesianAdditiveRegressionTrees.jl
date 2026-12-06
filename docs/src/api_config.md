# API Reference: configuration and data

The records that identify a model and a run, the training data and the
response transform. Prior calibration and the analytic leaf kernels are on
[Prior Calibration and Leaf Kernels](api_kernels.md); the other API pages
are listed on the [API overview](api.md).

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
