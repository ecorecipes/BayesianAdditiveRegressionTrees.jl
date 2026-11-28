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
predict(::BARTFit{T}, ::Any) where {T}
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

### Embedding the sampler

```@docs
set_response!
set_offset!
set_weights!
split_state
fitted(::BARTSampler{T}) where {T}
predict(::BARTSampler{T}, ::AbstractMatrix) where {T}
```

## Outcomes and split priors in a fit

```@docs
AbstractOutcome
GaussianOutcome
ProbitOutcome
predict_latent
class_probabilities
split_probabilities
posterior_inclusion_probabilities
```

## Diagnostics

Simple functionals of the chain. Convergence diagnostics, variable
inclusion and partial dependence are on the [Diagnostics](diagnostics.md)
page.

```@docs
move_counts
acceptance_rates
tree_sizes
tree_depths
varcount
```

## Predictors, summaries and saved fits

The preprocessing map and the cutpoint rules are documented on
[Predictors](predictors.md), the summaries on [Diagnostics](diagnostics.md),
and saving, loading and the MLJ model on [Integrations](integrations.md).
