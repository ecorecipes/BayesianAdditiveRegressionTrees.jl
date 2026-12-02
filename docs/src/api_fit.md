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
credible_interval(::Union{MultivariateFit, MultinomialFit, CloglogFit, LogLinearMultinomialFit}, ::Any)
posterior_predictive(::Union{CloglogFit, MultinomialFit, LogLinearMultinomialFit}, ::Any)
```

## Extrapolation by local Gaussian processes

A tree predicts the same value everywhere in a leaf, also far outside the
training data that defined it. [`predict_gp`](@ref) replaces, for new rows
that fall outside the range of the training rows of a leaf, the leaf value by
a draw from a Gaussian process fitted to that leaf's partial residuals (the
XBART-GP rule of Wang, He and Hahn, 2024). It is a predictive rule built on
the posterior draws, not a posterior predictive distribution of the model:
the training data enter again at prediction. Rows inside every leaf's range
are predicted exactly as by `predict`.

```@docs
predict_gp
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
