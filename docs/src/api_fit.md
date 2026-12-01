# API Reference: fitting and prediction

The rest of the API is listed on the [API overview](api.md). The mathematics of the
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
posterior_predictive(::BARTFit{T}, ::Any) where {T}
posterior_predictive!
credible_interval(::BARTFit, ::Any)
predictive_interval(::BARTFit, ::Any)
sigma(::BARTFit)
leaf_scale(::BARTFit)
```

The same verbs for the other fit types are documented on each model's page
and, for the fit types whose `predict` returns its draws, here:

```@docs
credible_interval(::Union{FixedDepthFit, FlexFit, MIAFit, SoftFit}, ::Any)
posterior_predictive(::Union{FixedDepthFit, FlexFit, MIAFit, SoftFit}, ::Any)
predictive_interval(::Union{FixedDepthFit, FlexFit, MIAFit, SoftFit}, ::Any)
credible_interval(::Union{MultivariateFit, MultinomialFit, CloglogFit}, ::Any)
posterior_predictive(::Union{CloglogFit, MultinomialFit}, ::Any)
```

## Fitted values and residuals

```@docs
fitted(::BARTFit)
residuals(::BARTFit)
response(::BARTFit)
nobs(::BARTFit)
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
