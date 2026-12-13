# The draw-based verbs for fit types that already return their draws from
# `predict(fit, X; draws = true)` (milestone M11). Each method is formed from
# those draws exactly as for `BARTFit` (src/predict.jl): equal-tailed
# quantiles pooled over chains (type 7), and for posterior predictive draws a
# normal variate per element in the storage order of the result, scaled by
# the draw's noise standard deviation (Gaussian outcomes), or a Bernoulli draw
# from the draw's probability (probit outcomes).

# Fit types whose `predict(fit, X; draws = true, kwargs...)` gives draws of
# size `(nsave, nchains, nrows)` of a single outcome.
const _ScalarDrawsFit = Union{FixedDepthFit, FlexFit, MIAFit, SoftFit}

_binary_draws(fit::MIAFit) = fit.outcome !== :gaussian
_binary_draws(fit::SoftFit) = fit.outcome !== :gaussian
_binary_draws(fit::FlexFit) = fit.outcome !== :gaussian
_binary_draws(::FixedDepthFit) = false

"""
    sigma(fit::SoftFit) -> Matrix{Float64}

The draws of the noise standard deviation of a Gaussian soft-tree fit, in the
units of the response, `nsave × nchains` (a copy). A probit fit has no noise
scale, and asking for one is an error.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> X = reshape(collect(0.01:0.02:0.99), 50, 1);

julia> fit = bart_soft(X, vec(X); ntrees = 5, nburn = 20, nsave = 10, nchains = 2, seed = 4);

julia> size(sigma(fit)), all(>(0), sigma(fit))
((10, 2), true)
```
"""
function sigma(fit::SoftFit)
    fit.outcome === :gaussian || throw(
        ArgumentError(
            "a probit soft-tree fit has no noise scale (its latent variance is one)"
        )
    )
    return copy(fit.sigma)
end

"""
    credible_interval(fit::Union{FixedDepthFit, FlexFit, MIAFit, SoftFit}, X;
                      level = 0.95, kwargs...) -> (; lower, upper)

The equal-tailed `level` credible interval of the regression function at the
rows of `X` (of `P(y = 1)` for a probit fit), from the draws of
`predict(fit, X; draws = true, kwargs...)` pooled over chains, with the
quantiles of [`credible_interval`](@ref) for a [`BARTFit`](@ref). `kwargs`
are those of the fit's `predict` (for example `Z` of a [`FlexFit`](@ref)).

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> X = reshape(collect(0.0:0.05:1.95), 40, 1);

julia> fit = bart_fixed_depth(X, sin.(3 .* vec(X)); max_depth = 3, ntrees = 10, nburn = 50,
           nsave = 50, seed = 3);

julia> ci = credible_interval(fit, X[1:3, :]; level = 0.9);

julia> all(ci.lower .<= predict(fit, X[1:3, :]) .<= ci.upper)
true
```
"""
credible_interval(fit::_ScalarDrawsFit, X; level = 0.95, kwargs...) =
    _draws_interval(predict(fit, X; draws = true, kwargs...), level)

"""
    posterior_predictive(fit::Union{FixedDepthFit, FlexFit, MIAFit, SoftFit}, X;
                         rng = Random.default_rng(), kwargs...)

Draws of new outcomes at the rows of `X`, of size `(nsave, nchains, nrows)`:
for a Gaussian fit each draw of the regression function plus a normal error
with that draw's noise standard deviation ([`sigma`](@ref); for a
heteroskedastic `FlexFit` that draw's `σ(x)` at the row); for a probit (or
logit) fit a 0/1 outcome drawn with that draw's probability. The variates come from
`rng` in the storage order of the result. `kwargs` are those of the fit's
`predict`.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees, Random

julia> X = reshape(collect(0.0:0.05:1.95), 40, 1);

julia> fit = bart_fixed_depth(X, sin.(3 .* vec(X)); max_depth = 3, ntrees = 10, nburn = 20,
           nsave = 20, seed = 3);

julia> size(posterior_predictive(fit, X[1:3, :]; rng = Xoshiro(1)))
(20, 1, 3)
```
"""
function posterior_predictive(
        fit::_ScalarDrawsFit, X; rng::AbstractRNG = default_rng(),
        kwargs...
    )
    draws = predict(fit, X; draws = true, kwargs...)
    _binary_draws(fit) && return _bernoulli_draws!(draws, rng)
    return _add_gaussian_noise!(draws, _predictive_sd(fit, X), rng)
end

# The noise standard deviation of each draw (`nsave × nchains`), or of each
# draw and row (`nsave × nchains × nrows`) for a heteroskedastic flex fit.
_predictive_sd(fit, X) = sigma(fit)
function _predictive_sd(fit::FlexFit, X)
    _flex_heteroskedastic(fit) || return sigma(fit)
    nsave, nchains = size(fit.sigma)
    v = conditional_variance(fit, X)
    out = Array{Float64}(undef, nsave, nchains, size(v, 1))
    for c in 1:nchains, d in 1:nsave, i in axes(v, 1)
        out[d, c, i] = sqrt(v[i, (c - 1) * nsave + d])
    end
    return out
end

"""
    predictive_interval(fit::Union{FixedDepthFit, FlexFit, MIAFit, SoftFit}, X;
                        level = 0.95, rng = Random.default_rng(), kwargs...)
        -> (; lower, upper)

The equal-tailed `level` interval of the [`posterior_predictive`](@ref
posterior_predictive(::Union{FixedDepthFit, FlexFit, MIAFit, SoftFit}, ::Any))
draws at each row of `X` of a Gaussian fit. A probit fit has no informative
predictive interval of a 0/1 outcome, and asking for one is an error.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees, Random

julia> X = reshape(collect(0.0:0.05:1.95), 40, 1);

julia> fit = bart_fixed_depth(X, sin.(3 .* vec(X)); max_depth = 3, ntrees = 10, nburn = 50,
           nsave = 50, seed = 3);

julia> noisy = predictive_interval(fit, X[1:3, :]; rng = Xoshiro(1));

julia> smooth = credible_interval(fit, X[1:3, :]);

julia> all(noisy.upper .- noisy.lower .> smooth.upper .- smooth.lower)
true
```
"""
function predictive_interval(
        fit::_ScalarDrawsFit, X; level = 0.95,
        rng::AbstractRNG = default_rng(), kwargs...
    )
    _binary_draws(fit) && throw(
        ArgumentError(
            "a predictive interval of a 0/1 outcome is not informative; use " *
                "credible_interval of the probability"
        )
    )
    return _draws_interval(posterior_predictive(fit, X; rng = rng, kwargs...), level)
end

# Vector outcomes: draws of size `(nsave, nchains, nrows, K)` give `nrows × K`
# interval matrices.
function _draws_interval(draws::AbstractArray{T, 4}, level) where {T}
    nrows, K = size(draws, 3), size(draws, 4)
    lower = Matrix{T}(undef, nrows, K)
    upper = Matrix{T}(undef, nrows, K)
    for k in 1:K
        interval = _draws_interval(view(draws, :, :, :, k), level)
        lower[:, k] = interval.lower
        upper[:, k] = interval.upper
    end
    return (lower = lower, upper = upper)
end

"""
    credible_interval(fit::Union{MultivariateFit, MultinomialFit, CloglogFit,
                                 LogLinearMultinomialFit}, X;
                      level = 0.95, kwargs...) -> (; lower, upper)

For a fit with a vector of outcomes per row, the equal-tailed `level`
credible interval of each component at each row of `X`: `nrows × K` matrices
`lower` and `upper`, from the draws of `predict(fit, X; draws = true,
kwargs...)` pooled over chains (the components' means, or for the
categorical fits the class probabilities, in the column order of `predict`).

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> X = reshape(collect(0.0:0.05:1.95), 40, 1);

julia> fit = bart_multivariate(X, hcat(vec(X), -vec(X)); max_depth = 2, ntrees = 5,
           nburn = 5, nsave = 10, seed = 3);

julia> ci = credible_interval(fit, X[1:3, :]); size(ci.lower), all(ci.lower .<= ci.upper)
((3, 2), true)
```
"""
credible_interval(
    fit::Union{
        MultivariateFit, MultinomialFit, CloglogFit,
        LogLinearMultinomialFit,
    }, X; level = 0.95,
    kwargs...
) = _draws_interval(predict(fit, X; draws = true, kwargs...), level)

# Categorical outcomes: one category per element of `(nsave, nchains, nrows)`
# from the class probabilities `probabilities[d, c, i, :]`, by one uniform per
# element in the storage order of the result, inverted through the
# cumulative probabilities (the last category takes any rounding remainder).
function _categorical_draws(
        probabilities::AbstractArray{<:Real, 4}, labels::AbstractVector,
        rng::AbstractRNG
    )
    nsave, nchains, nrows, K = size(probabilities)
    K == length(labels) || throw(
        DimensionMismatch(
            "$(length(labels)) labels for $K class probabilities"
        )
    )
    out = Array{eltype(labels), 3}(undef, nsave, nchains, nrows)
    for i in 1:nrows, c in 1:nchains, d in 1:nsave
        u = rand(rng)
        k = 1
        cumulative = Float64(probabilities[d, c, i, 1])
        while u >= cumulative && k < K
            k += 1
            cumulative += Float64(probabilities[d, c, i, k])
        end
        out[d, c, i] = labels[k]
    end
    return out
end

"""
    posterior_predictive(fit::Union{CloglogFit, MultinomialFit, LogLinearMultinomialFit},
                         X;
                         rng = Random.default_rng()) -> Array{<:Any,3}

Draws of new categorical outcomes at the rows of `X`, of size
`(nsave, nchains, nrows)`: for each retained draw, one category drawn with
that draw's class probabilities (those of `predict(fit, X; draws = true)`).
The elements are category labels, `fit.labels` for a [`CloglogFit`](@ref)
and `fit.categories` for a [`MultinomialFit`](@ref) or a
[`LogLinearMultinomialFit`](@ref). One uniform variate is
taken from `rng` per element, in the storage order of the result, so the
call is reproducible given `rng` and unseeded without it. A predictive
interval of a categorical outcome is not defined; use
[`credible_interval`](@ref credible_interval(::Union{MultivariateFit, MultinomialFit, CloglogFit, LogLinearMultinomialFit}, ::Any))
of the class probabilities.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees, Random

julia> X = reshape(collect(0.0:0.05:2.95), 60, 1);

julia> y = [x < 1 ? 1 : x < 2 ? 2 : 3 for x in vec(X)];

julia> fit = bart_multinomial(X, y; ntrees = 10, nburn = 50, nsave = 40, seed = 1);

julia> outcomes = posterior_predictive(fit, X[1:3, :]; rng = Xoshiro(1));

julia> size(outcomes), all(in(fit.categories), outcomes)
((40, 1, 3), true)
```
"""
posterior_predictive(
    fit::Union{CloglogFit, MultinomialFit, LogLinearMultinomialFit}, X;
    rng::AbstractRNG = default_rng()
) =
    _categorical_draws(predict(fit, X; draws = true), _category_labels(fit), rng)

_category_labels(fit::CloglogFit) = fit.labels
_category_labels(fit::MultinomialFit) = fit.categories
_category_labels(fit::LogLinearMultinomialFit) = fit.categories
