# API Reference: fitting and prediction

The rest of the API is on the [API Reference](api.md) and
[API Reference: trees and moves](api_trees.md) pages. The mathematics of the
model is on [The BART Model](model.md).

## Fitting

```@docs
bart
BARTFit
StatsAPI.fit(::Type{<:BARTFit}, ::Any, ::Any)
```

## Noise calibration

```@docs
noise_scale_estimate
```

## Prediction

Draws of the regression function and draws of new outcomes are different
quantities, and so are the intervals built from them. Everything is in the
original units of the response.

```@docs
predict(::BARTFit, ::Any)
predict!(::AbstractArray, ::BARTFit, ::Any)
posterior_predictive
posterior_predictive!
credible_interval
predictive_interval
sigma
```

## Fitted values and residuals

```@docs
fitted(::BARTFit)
residuals(::BARTFit)
response(::BARTFit)
nobs(::BARTFit)
```

## The sampler

A [`BARTSampler`](@ref) is one chain that can be advanced, inspected and
advanced again. [`bart`](@ref) runs one per chain.

```@docs
BARTSampler
sample!
validate_sampler
```

## Diagnostics

Simple functionals of the chain. Convergence diagnostics (R-hat, effective
sample size) are not implemented yet.

```@docs
move_counts
acceptance_rates
tree_sizes
tree_depths
varcount
```
