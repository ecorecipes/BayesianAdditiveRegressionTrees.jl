# API Reference: the sampler

The rest of the API is listed on the [API overview](api.md).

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
set_predictor!
split_state
fitted(::BARTSampler{T}) where {T}
predict(::BARTSampler{T}, ::AbstractMatrix) where {T}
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
