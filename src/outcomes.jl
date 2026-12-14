# Outcome models: the dispatch layer between the tree ensemble and the
# observed response. Gaussian regression and binary probit regression.
#
# Probit is written from Albert and Chib (1993, "Bayesian analysis of binary
# and polychotomous response data", JASA 88, 669-679), as used for BART by
# Chipman, George and McCulloch (2010, "BART: Bayesian additive regression
# trees", Annals of Applied Statistics 4, section 4), and from
# the review's AGENTS.md, work item 8: exact 0/1 labels, a latent
# `z | f, y` that is normal with unit variance truncated to the side the label
# gives, probability `Phi(offset + f)`, a fixed offset and the latent-scale
# leaf calibration `3 / (k sqrt(m))` stated explicitly; no range scaling of
# the response and no sampled residual variance. The derivation is in
# design note specs/probit-outcome.

"""
    AbstractOutcome

The supertype of the outcome models: [`GaussianOutcome`](@ref) and
[`ProbitOutcome`](@ref). The outcome decides how the response enters the
sampler (directly, or through latent variables), whether a noise variance is
sampled, and what [`predict`](@ref predict(::BARTFit, ::Any)) returns.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> ProbitOutcome() isa AbstractOutcome
true
```
"""
abstract type AbstractOutcome end

"""
    GaussianOutcome()

Continuous response with Gaussian noise of unknown variance, `y = f(x) + ε`,
`ε ~ N(0, σ²)`, on the transformed response scale; the default of
[`bart`](@ref). Its model record is a [`GaussianModelConfig`](@ref).

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> GaussianOutcome()
GaussianOutcome()
```
"""
struct GaussianOutcome <: AbstractOutcome end

"""
    ProbitOutcome(; offset = nothing)

Binary response `y ∈ {0, 1}` with `P(y = 1 | x) = Φ(offset + f(x))`, sampled
by Albert and Chib's data augmentation: each sweep draws the latent
`z_i ~ N(offset + f(x_i), 1)` truncated to `z_i > 0` when `y_i = 1` and to
`z_i <= 0` when `y_i = 0`, and then updates the trees on `z - offset` with
noise variance one. Labels must be exactly 0 or 1 (integers, booleans or
floats); anything else is an error.

`offset = nothing` sets the offset to `Φ⁻¹(mean(y))` on the training labels
(recorded as `offset_source = :normal_quantile_of_mean`), which requires both
labels to occur; a number is used as given (`:supplied`). The leaf prior is
`N(0, (3 / (k sqrt(ntrees)))²)` on the latent scale, with `k = 2` by
default; the model record is a [`ProbitModelConfig`](@ref).

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> ProbitOutcome(; offset = -0.5).offset
-0.5
```
"""
struct ProbitOutcome <: AbstractOutcome
    offset::Union{Nothing, Float64}

    ProbitOutcome(; offset = nothing) =
        new(offset === nothing ? nothing : _check_finite("offset", offset))
end

# ─── The standard normal distribution ───────────────────────────────────────

# Phi(x) = erfc(-x / sqrt 2) / 2, accurate in both tails.
_normal_cdf(x::Float64) = erfc(-x / sqrt(2.0)) / 2
# Phi^{-1}(p) = -sqrt 2 erfcinv(2 p).
_normal_quantile(p::Float64) = -sqrt(2.0) * erfcinv(2 * p)

# A standard normal variate conditioned on exceeding `a`.
#
# For a <= 0 the event has probability at least one half, and a standard
# normal is drawn until it exceeds `a`. For a > 0 the variate is drawn by
# rejection from the translated exponential proposal of Robert (1995,
# "Simulation of truncated normal variables", Statistics and Computing 5,
# 121-125), written from the paper: x = a + E / lambda with E standard
# exponential and the rate lambda = (a + sqrt(a^2 + 4)) / 2 that maximizes the
# acceptance probability, accepted with probability exp(-(x - lambda)^2 / 2),
# that is when a second standard exponential exceeds (x - lambda)^2 / 2.
# The acceptance probability of the proposal is above 0.75 for every a > 0
# and tends to one as a grows, so neither branch loops for long, and no
# distribution function is inverted, so the far tail loses no accuracy.
function _rand_normal_above(rng::AbstractRNG, a::Float64)
    if a <= 0
        while true
            x = randn(rng)
            x > a && return x
        end
    end
    return a + _rand_normal_excess(rng, a)
end

# The excess `x - a` of that variate, drawn directly: for a > 0 it is E /
# lambda for an accepted proposal, which keeps its relative accuracy however
# large `a` is (at a = 1e8 the sum `a + excess` rounds to `a`).
function _rand_normal_excess(rng::AbstractRNG, a::Float64)
    if a <= 0
        while true
            x = randn(rng)
            x > a && return x - a
        end
    end
    # (a + sqrt(a^2 + 4)) / 2, written so that a^2 cannot overflow.
    lambda = a <= 1.0e150 ? (a + sqrt(a * a + 4)) / 2 : a
    while true
        excess = randexp(rng) / lambda
        d = (a - lambda) + excess
        randexp(rng) > d * d / 2 && return excess
    end
    return
end

# The latent of one observation: z ~ N(mean, 1) truncated to z > 0 for a
# label of one and to z <= 0 for a label of zero. When the truncation point
# is in the upper tail of the variate the latent is the excess itself, which
# is exact: for a label of one, z = mean + (-mean + excess) = excess.
@inline function _draw_probit_latent(rng::AbstractRNG, label::Bool, mean::Float64)
    if label
        return mean < 0 ? _rand_normal_excess(rng, -mean) :
            mean + _rand_normal_above(rng, -mean)
    end
    return mean > 0 ? -_rand_normal_excess(rng, mean) : mean - _rand_normal_above(rng, mean)
end

# ─── Labels and the realized probit model ───────────────────────────────────

function _check_binary_labels(y)
    y isa AbstractVector || throw(
        ArgumentError(
            "y must be a vector of 0/1 labels, got $(typeof(y))"
        )
    )
    labels = Vector{Bool}(undef, length(y))
    for (i, value) in enumerate(y)
        (value isa Real && !ismissing(value)) || throw(
            ArgumentError(
                "a probit response must hold exactly 0 or 1, got $(repr(value)) at $i"
            )
        )
        if value == 1
            labels[i] = true
        elseif value == 0
            labels[i] = false
        else
            throw(
                ArgumentError(
                    "a probit response must hold exactly 0 or 1, got $(repr(value)) at $i"
                )
            )
        end
    end
    return labels
end

# The offset of the probit model and how it was obtained.
function _probit_offset(outcome::ProbitOutcome, labels::Vector{Bool})
    outcome.offset === nothing || return (outcome.offset, :supplied)
    n = length(labels)
    ones_count = count(labels)
    (0 < ones_count < n) || throw(
        ArgumentError(
            "the default probit offset Phi^-1(mean(y)) needs both labels in the training " *
                "response, got $ones_count ones out of $n; supply ProbitOutcome(; offset)"
        )
    )
    return (_normal_quantile(ones_count / n), :normal_quantile_of_mean)
end

"""
    probit_model_config(data::BARTData, labels; offset = nothing, ntrees = 50, k = 2.0,
                        split_prior = UniformSplitPrior(), kwargs...) -> ProbitModelConfig

Build the realized [`ProbitModelConfig`](@ref) of a probit model on `data`
with the 0/1 training `labels`: the cutpoint and feature digests come from
`data`, the offset from `offset` or, by default, `Φ⁻¹(mean(labels))`, and the
split prior is realized for the number of predictors. Further keywords
(`alpha`, `beta`, `min_leaf_n`, `max_depth`, `model_id` and the tree-prior
policies) are passed to `ProbitModelConfig`.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> X = reshape([0.0, 1.0, 2.0, 3.0], 4, 1);

julia> data = BARTData(X, [0.0, 0.0, 1.0, 1.0]);

julia> config = probit_model_config(data, [0, 0, 1, 1]);

julia> config.offset, config.offset_source
(0.0, :normal_quantile_of_mean)
```
"""
function probit_model_config(
        data::BARTData, labels; offset = nothing, ntrees = 50,
        k = 2.0, split_prior = UniformSplitPrior(), kwargs...
    )
    _refuse_dart_omega(kwargs, "probit_model_config")
    bits = _check_binary_labels(labels)
    length(bits) == size(data.bins, 1) || throw(
        ArgumentError(
            "labels must have one element per row of the data ($(size(data.bins, 1))), got " *
                "$(length(bits))"
        )
    )
    value, source = _probit_offset(ProbitOutcome(; offset = offset), bits)
    return ProbitModelConfig(;
        offset = value, offset_source = source,
        cutpoints = data.cutpoint_source, cutpoints_sha256 = data.cutpoints_sha256,
        features_sha256 = data.features_sha256, ntrees = ntrees, k = k,
        split_prior = _realize_split_prior(split_prior, size(data.bins, 2)), kwargs...
    )
end

# The outcome of a realized model.
_outcome_of(::GaussianModelConfig) = GaussianOutcome()
_outcome_of(c::ProbitModelConfig) = ProbitOutcome(; offset = c.offset)
