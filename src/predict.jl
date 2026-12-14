# Prediction from retained trees, in original response units.
#
# Written from the review's AGENTS.md: "Return
# `f_original = c_y + s_y * f`, `sigma_original = s_y * sqrt(v)` ... Generate
# outcome draws as `c_y + s_y * (f + sqrt(v) * z)`, `z ~ N(0, 1)`.
# Mean-function credible intervals and noisy predictive intervals are
# different outputs." New rows are binned on the frozen training grids and
# routed by the same integer comparison as training rows: a value equal to a
# cutpoint goes left, and a value outside the training range is routed like
# any other. Nothing is clamped or extrapolated.

@noinline _throw_no_trees(fit::BARTFit) = throw(
    ArgumentError(
        "prediction at new points needs retained trees, but this fit retained " *
            "$(fit.retain); refit with retain = :trees (or a tuple that contains :trees)"
    )
)

function _check_new_matrix(fit::BARTFit, X)
    X isa AbstractMatrix || throw(
        ArgumentError(
            "Xnew must be an AbstractMatrix (rows are observations), got $(typeof(X))"
        )
    )
    p = length(fit.data.cutpoints)
    size(X, 2) == p || throw(
        ArgumentError(
            "Xnew must have the $p columns of the training data, got size $(size(X))"
        )
    )
    (fit.imputation !== nothing && any(_is_absent, X)) && throw(
        ArgumentError(
            "Xnew has a missing value; this fit imputed its training predictors by the hot " *
                "deck, but prediction does not impute (complete Xnew first, for example with " *
                "hotdeck_impute, or pass the rows as probes to bart)"
        )
    )
    return size(X, 1)
end

_check_chunk_size(chunk_size) = _check_integer("chunk_size", chunk_size; min = 1)

function _forests(fit::BARTFit)
    forests = fit.forests
    forests === nothing && _throw_no_trees(fit)
    return forests
end

# The offsets added to a prediction at the rows of `Xnew` (superset gap 18):
# required, one per row, for a fit made with offsets; optional for any other
# Gaussian fit; refused for a binary fit, whose values are probabilities.
function _prediction_offsets(fit::BARTFit{T}, offset, nrows::Int) where {T}
    if offset === nothing
        fit.offset === nothing && return nothing
        throw(
            ArgumentError(
                "this fit was made with per-row offsets, so a prediction at " *
                    "new rows needs offset = one value per row of Xnew (zeros give the tree " *
                    "ensemble c + s f(x) alone)"
            )
        )
    end
    fit.model isa _BinaryConfig && throw(
        ArgumentError(
            "offset at prediction applies to a " *
                "Gaussian fit; a $(_link_name(fit.model)) fit predicts probabilities, got an offset"
        )
    )
    return _check_offsets(T, offset, nrows, "row of Xnew")
end

function _add_prediction_offsets!(dest::AbstractArray, offsets)
    offsets === nothing && return dest
    if ndims(dest) == 1
        dest .+= offsets
    else
        for row in axes(dest, 3), chain in axes(dest, 2), draw in axes(dest, 1)
            dest[draw, chain, row] += offsets[row]
        end
    end
    return dest
end

# Draws of the regression function, original units, for the rows of one
# chunk: `dest[draw, chain, first_row + i - 1]` for row `i` of `bins`.
function _predict_draws_chunk!(
        dest::AbstractArray{<:Any, 3}, fit::BARTFit{T},
        forests::Vector{_ForestDraws{T}}, bins::AbstractMatrix, first_row::Int,
        acc::Vector{T}
    ) where {T}
    nsave = fit.transition.nsave
    for (chain, forest) in enumerate(forests)
        for draw in 1:nsave
            _retained_fits!(acc, forest, draw, bins)
            for i in axes(bins, 1)
                # Original units, or the probability for probit (outcome_predict.jl).
                dest[draw, chain, first_row + i - 1] = _draw_value(fit, acc[i])
            end
        end
    end
    return dest
end

# The posterior mean for the rows of one chunk. The mean is taken on the
# transformed scale in Float64, over chains and then draws, and mapped back.
#
# Each row's total is accumulated over the chains and then the draws, in that
# order, whether the rows are visited one at a time or, as here, a block at a
# time (the block form is milestone M6's; the totals are the same bit for
# bit).
function _predict_mean_chunk!(
        dest::AbstractVector, fit::BARTFit{T},
        forests::Vector{_ForestDraws{T}}, bins::AbstractMatrix, first_row::Int,
        acc::Vector{T}, totals::Vector{Float64}
    ) where {T}
    nsave = fit.transition.nsave
    ndraws = nsave * length(forests)
    nrows = size(bins, 1)
    fill!(totals, 0.0)
    for forest in forests, draw in 1:nsave
        _retained_fits!(acc, forest, draw, bins)
        for i in 1:nrows
            totals[i] += _mean_term(fit, acc[i])
        end
    end
    for i in 1:nrows
        dest[first_row + i - 1] = _mean_value(fit, totals[i] / ndraws)
    end
    return dest
end

"""
    predict!(dest, fit::BARTFit, Xnew; chunk_size = 1024, offset = nothing) -> dest

In-place form of [`predict`](@ref predict(::BARTFit, ::Any)), with the same
`offset` keyword. The shape of
`dest` chooses the quantity: a vector with one element per row of `Xnew`
receives the posterior mean of the regression function, and an array of size
`(nsave, nchains, nrows)` receives its draws. Rows are processed `chunk_size`
at a time, so the only allocations are the bin matrix of one chunk and two
work vectors of its length; the result does not depend on `chunk_size`.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> X = reshape(collect(0.0:0.05:1.95), 40, 1);

julia> fit = bart(X, sin.(3 .* vec(X)); ntrees = 10, nburn = 20, nsave = 20, seed = 3);

julia> Xnew = reshape([0.25, 0.5, 1.5], 3, 1);

julia> dest = zeros(3);

julia> predict!(dest, fit, Xnew; chunk_size = 2) == predict(fit, Xnew)
true

julia> draws = zeros(20, 1, 3);

julia> predict!(draws, fit, Xnew) == predict(fit, Xnew; draws = true)
true
```
"""
predict!(dest::AbstractArray, fit::BARTFit, Xnew; chunk_size = 1024, offset = nothing) =
    _predict!(
    dest, fit, _model_matrix(fit.data, Xnew); chunk_size = chunk_size,
    offset = offset
)

function _predict!(
        dest::AbstractArray, fit::BARTFit, Xnew; chunk_size = 1024,
        offset = nothing
    )
    offsets = _prediction_offsets(fit, offset, _check_new_matrix(fit, Xnew))
    _predict_ensemble!(dest, fit, Xnew; chunk_size = chunk_size)
    return _add_prediction_offsets!(dest, offsets)
end

# The prediction of the ensemble alone, without offsets.
function _predict_ensemble!(dest::AbstractArray, fit::BARTFit, Xnew; chunk_size = 1024)
    nrows = _check_new_matrix(fit, Xnew)
    chunk = _check_chunk_size(chunk_size)
    forests = _forests(fit)
    nsave, nchains = fit.transition.nsave, fit.transition.nchains
    if ndims(dest) == 1
        length(dest) == nrows || throw(
            ArgumentError(
                "dest must have one element per row of Xnew ($nrows), got length $(length(dest))"
            )
        )
    elseif ndims(dest) == 3
        size(dest) == (nsave, nchains, nrows) || throw(
            ArgumentError(
                "dest must have size (nsave, nchains, nrows) = $((nsave, nchains, nrows)), got " *
                    "$(size(dest))"
            )
        )
    else
        throw(
            ArgumentError(
                "dest must be a vector (posterior mean) or a three-dimensional array (draws), " *
                    "got an array with $(ndims(dest)) dimensions"
            )
        )
    end
    Base.require_one_based_indexing(dest)
    T = eltype(fit.sigma)
    acc = Vector{T}(undef, min(chunk, nrows))
    totals = ndims(dest) == 1 ? Vector{Float64}(undef, min(chunk, nrows)) : Float64[]
    for first_row in 1:chunk:nrows
        rows = first_row:min(first_row + chunk - 1, nrows)
        bins = bin_predictors(fit.data, view(Xnew, rows, :))
        if ndims(dest) == 1
            _predict_mean_chunk!(
                dest, fit, forests, bins, first_row, acc,
                resize!(totals, length(rows))
            )
        else
            _predict_draws_chunk!(dest, fit, forests, bins, first_row, acc)
        end
    end
    return dest
end

"""
    predict(fit::BARTFit, Xnew; draws = false, chunk_size = 1024, offset = nothing)
    predict(fit::BARTFit)

Predict the regression function `f` at the rows of `Xnew`, in the original
units of the response. By default the result is the posterior mean, a vector
with one element per row. With `draws = true` it is the array of posterior
draws of `f`, of size `(nsave, nchains, nrows)`. These are draws of the mean
function; for draws of new outcomes, which add noise, see
[`posterior_predictive`](@ref).

`Xnew` is a matrix with the model columns, or a Tables.jl table, which is
encoded by the fit's [`PredictorMap`](@ref) exactly as the training table was
(a fit from a table with categorical or missing-value encoding accepts only
a table). It is binned on the cutpoint grids frozen at training and routed
by the training rule: `x <= c` goes left, including a value equal to a cutpoint,
and values outside the training range follow the same rule with no clamping.
The fit must have retained trees (`retain = :trees`); otherwise an
`ArgumentError` says what it retained.

Without `Xnew` the result is the posterior mean at the training rows, which
every fit keeps ([`fitted`](@ref fitted(::BARTFit))).

`offset`: per-row offsets in the units of the response, one per row of
`Xnew`, added to the mean and to every draw. A fit made with
`bart(...; offset)` requires it (zeros give the tree ensemble `c + s f(x)`
alone), so that a prediction never silently drops the offset; any other
Gaussian fit accepts it. It is refused for a binary fit.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> X = reshape(collect(0.0:0.05:1.95), 40, 1);

julia> fit = bart(X, sin.(3 .* vec(X)); ntrees = 10, nburn = 20, nsave = 20, seed = 3);

julia> Xnew = reshape([0.25, 0.5, 100.0], 3, 1);

julia> mean_function = predict(fit, Xnew);

julia> draws = predict(fit, Xnew; draws = true);

julia> size(mean_function), size(draws)
((3,), (20, 1, 3))

julia> mean_function ≈ vec(sum(draws; dims = (1, 2))) ./ 20
true

julia> summary_only = bart(X, sin.(3 .* vec(X)); ntrees = 10, nburn = 5, nsave = 5,
           seed = 3, retain = :summary);

julia> predict(summary_only, Xnew)
ERROR: ArgumentError: prediction at new points needs retained trees, but this fit retained (:summary,); refit with retain = :trees (or a tuple that contains :trees)
[...]
```
"""
function predict(
        fit::BARTFit{T}, Xnew; draws::Bool = false, chunk_size = 1024,
        offset = nothing
    ) where {T}
    Xnew = _model_matrix(fit.data, Xnew)
    nrows = _check_new_matrix(fit, Xnew)
    _forests(fit)
    dest = draws ? Array{T, 3}(undef, fit.transition.nsave, fit.transition.nchains, nrows) :
        Vector{T}(undef, nrows)
    return _predict!(dest, fit, Xnew; chunk_size = chunk_size, offset = offset)
end

predict(fit::BARTFit) = copy(fit.fitted_mean)

"""
    posterior_predictive!(dest, fit::BARTFit, Xnew; rng = Random.default_rng(),
                          chunk_size = 1024, offset = nothing) -> dest

In-place form of [`posterior_predictive`](@ref): `dest` must have size
`(nsave, nchains, nrows)`. `offset` is that of
[`predict`](@ref predict(::BARTFit, ::Any)).

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees, Random

julia> X = reshape(collect(0.0:0.05:1.95), 40, 1);

julia> fit = bart(X, sin.(3 .* vec(X)); ntrees = 10, nburn = 20, nsave = 20, seed = 3);

julia> dest = zeros(20, 1, 2);

julia> posterior_predictive!(dest, fit, X[1:2, :]; rng = Xoshiro(1)) ==
           posterior_predictive(fit, X[1:2, :]; rng = Xoshiro(1))
true
```
"""
posterior_predictive!(
    dest::AbstractArray, fit::BARTFit, Xnew;
    rng::AbstractRNG = default_rng(), chunk_size = 1024, offset = nothing
) =
    _posterior_predictive!(
    dest, fit, _model_matrix(fit.data, Xnew); rng = rng,
    chunk_size = chunk_size, offset = offset
)

function _posterior_predictive!(
        dest::AbstractArray, fit::BARTFit{T}, Xnew;
        rng::AbstractRNG = default_rng(), chunk_size = 1024, offset = nothing
    ) where {T}
    ndims(dest) == 3 || throw(
        ArgumentError(
            "dest must be a three-dimensional array of size (nsave, nchains, nrows), got an " *
                "array with $(ndims(dest)) dimensions"
        )
    )
    offsets = _prediction_offsets(fit, offset, _check_new_matrix(fit, Xnew))
    _predict_ensemble!(dest, fit, Xnew; chunk_size = chunk_size)
    # Probit: Bernoulli outcomes from the predicted probabilities.
    fit.model isa _BinaryConfig && return _bernoulli_draws!(dest, rng)
    sigma = fit.sigma
    # The variates are taken in the storage order of `dest` (draw fastest,
    # then chain, then row), so the result does not depend on `chunk_size`.
    for row in axes(dest, 3), chain in axes(dest, 2), draw in axes(dest, 1)
        dest[draw, chain, row] += sigma[draw, chain] * randn(rng, T)
    end
    # The offsets are added last, to the outcome of the ensemble.
    return _add_prediction_offsets!(dest, offsets)
end

"""
    posterior_predictive(fit::BARTFit, Xnew; rng = Random.default_rng(),
                         chunk_size = 1024, offset = nothing)

Draw new outcomes at the rows of `Xnew` from the posterior predictive
distribution, in the original units of the response. The result has size
`(nsave, nchains, nrows)`: for each retained draw `(f, σ)` of the regression
function and the noise standard deviation, one outcome `f(x) + σ z` with an
independent standard normal `z` per element. These are noisy outcomes, not
draws of the mean function ([`predict`](@ref predict(::BARTFit, ::Any)) with
`draws = true`).

The call is unseeded unless `rng` is given. The normal variates are consumed
in the storage order of the result. The fit must have retained trees.
`offset` is that of [`predict`](@ref predict(::BARTFit, ::Any)): required for
a fit made with offsets, and added to every outcome.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees, Random

julia> X = reshape(collect(0.0:0.05:1.95), 40, 1);

julia> fit = bart(X, sin.(3 .* vec(X)); ntrees = 10, nburn = 20, nsave = 20, seed = 3);

julia> outcomes = posterior_predictive(fit, X[1:2, :]; rng = Xoshiro(1));

julia> size(outcomes)
(20, 1, 2)

julia> outcomes != predict(fit, X[1:2, :]; draws = true)
true
```
"""
function posterior_predictive(
        fit::BARTFit{T}, Xnew; rng::AbstractRNG = default_rng(),
        chunk_size = 1024, offset = nothing
    ) where {T}
    Xnew = _model_matrix(fit.data, Xnew)
    nrows = _check_new_matrix(fit, Xnew)
    _forests(fit)
    dest = Array{T, 3}(undef, fit.transition.nsave, fit.transition.nchains, nrows)
    return _posterior_predictive!(
        dest, fit, Xnew; rng = rng, chunk_size = chunk_size,
        offset = offset
    )
end

"""
    sigma(fit::BARTFit) -> Matrix

Return the posterior draws of the noise standard deviation in the original
units of the response, as an `nsave × nchains` matrix (a copy). The sampler
draws the noise *variance* on the transformed scale; each entry is
`s * sqrt(v)` for the response scale `s`.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> X = reshape(collect(0.0:0.05:1.95), 40, 1);

julia> fit = bart(X, sin.(3 .* vec(X)); ntrees = 10, nburn = 20, nsave = 20, nchains = 2,
           seed = 3);

julia> size(sigma(fit)), all(>(0), sigma(fit))
((20, 2), true)
```
"""
function sigma(fit::BARTFit)
    fit.model isa _BinaryConfig && throw(
        ArgumentError(
            "a $(_link_name(fit.model)) model " *
                "has no noise standard deviation"
        )
    )
    return copy(fit.sigma)
end

# ─── Intervals ──────────────────────────────────────────────────────────────

function _check_level(level)
    x = _check_finite("level", level)
    0 < x < 1 || throw(ArgumentError("level must satisfy 0 < level < 1, got $(repr(level))"))
    return x
end

# The quantile of sorted values at probability `p` by linear interpolation
# between order statistics, with `(n - 1) p` as the fractional index (the
# definition that R and Julia's Statistics call type 7).
function _sorted_quantile(sorted::AbstractVector{T}, p::Float64) where {T}
    n = length(sorted)
    position = (n - 1) * p
    lower = floor(Int, position)
    lower >= n - 1 && return sorted[n]
    weight = T(position - lower)
    return sorted[lower + 1] + weight * (sorted[lower + 2] - sorted[lower + 1])
end

function _interval(
        fit::BARTFit{T}, Xnew, level, chunk_size, noise_rng,
        offset = nothing
    ) where {T}
    Xnew = _model_matrix(fit.data, Xnew)
    nrows = _check_new_matrix(fit, Xnew)
    offsets = _prediction_offsets(fit, offset, nrows)
    probability = _check_level(level)
    chunk = _check_chunk_size(chunk_size)
    forests = _forests(fit)
    nsave, nchains = fit.transition.nsave, fit.transition.nchains
    lower = Vector{T}(undef, nrows)
    upper = Vector{T}(undef, nrows)
    buffer = Array{T, 3}(undef, nsave, nchains, min(chunk, nrows))
    column = Vector{T}(undef, nsave * nchains)
    acc = Vector{T}(undef, min(chunk, nrows))
    tail = (1 - probability) / 2
    for first_row in 1:chunk:nrows
        rows = first_row:min(first_row + chunk - 1, nrows)
        bins = bin_predictors(fit.data, view(Xnew, rows, :))
        _predict_draws_chunk!(buffer, fit, forests, bins, 1, acc)
        for (local_row, row) in enumerate(rows)
            index = 0
            for chain in 1:nchains, draw in 1:nsave
                index += 1
                value = buffer[draw, chain, local_row]
                if noise_rng !== nothing
                    value += fit.sigma[draw, chain] * randn(noise_rng, T)
                end
                offsets === nothing || (value += offsets[row])
                column[index] = value
            end
            sort!(column)
            lower[row] = _sorted_quantile(column, tail)
            upper[row] = _sorted_quantile(column, 1 - tail)
        end
    end
    return (lower = lower, upper = upper)
end

"""
    credible_interval(fit::BARTFit, Xnew; level = 0.95, chunk_size = 1024,
                      offset = nothing) -> (; lower, upper)

Return the equal-tailed posterior credible interval of the *regression
function* `f` at each row of `Xnew`: the `(1 - level) / 2` and
`(1 + level) / 2` quantiles of the retained draws of `f`, pooled over chains,
in the original units of the response. It describes uncertainty about the
mean function and does not include observation noise; for an interval meant
to contain a new outcome see [`predictive_interval`](@ref).

Quantiles interpolate linearly between order statistics. The fit must have
retained trees. `offset` is that of
[`predict`](@ref predict(::BARTFit, ::Any)), added to every draw.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> X = reshape(collect(0.0:0.05:1.95), 40, 1);

julia> fit = bart(X, sin.(3 .* vec(X)); ntrees = 10, nburn = 50, nsave = 100, seed = 3);

julia> interval = credible_interval(fit, X[1:3, :]; level = 0.9);

julia> length(interval.lower), all(interval.lower .<= interval.upper)
(3, true)
```
"""
credible_interval(fit::BARTFit, Xnew; level = 0.95, chunk_size = 1024, offset = nothing) =
    _interval(fit, Xnew, level, chunk_size, nothing, offset)

"""
    predictive_interval(fit::BARTFit, Xnew; level = 0.95, rng = Random.default_rng(),
                        chunk_size = 1024, offset = nothing) -> (; lower, upper)

Return the equal-tailed posterior *predictive* interval for a new outcome at
each row of `Xnew`: the `(1 - level) / 2` and `(1 + level) / 2` quantiles of
posterior predictive draws `f(x) + σ z`, one per retained draw, pooled over
chains, in the original units of the response. It includes observation noise
and is therefore wider than [`credible_interval`](@ref), which concerns the
mean function only (up to the Monte Carlo error of the endpoints).

The noise variates come from `rng`, so the endpoints carry Monte Carlo error
and the call is unseeded unless `rng` is given. They are consumed row by row,
chain by chain within a row. The fit must have retained trees. `offset` is
that of [`predict`](@ref predict(::BARTFit, ::Any)).

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees, Random

julia> X = reshape(collect(0.0:0.05:1.95), 40, 1);

julia> fit = bart(X, sin.(3 .* vec(X)); ntrees = 10, nburn = 50, nsave = 100, seed = 3);

julia> noisy = predictive_interval(fit, X[1:3, :]; rng = Xoshiro(1));

julia> smooth = credible_interval(fit, X[1:3, :]);

julia> sum(noisy.upper .- noisy.lower) > sum(smooth.upper .- smooth.lower)
true
```
"""
function predictive_interval(
        fit::BARTFit, Xnew; level = 0.95,
        rng::AbstractRNG = default_rng(), chunk_size = 1024, offset = nothing
    )
    fit.model isa _BinaryConfig && throw(
        ArgumentError(
            "a predictive interval of a 0/1 outcome is not informative; use " *
                "class_probabilities or credible_interval of the probability"
        )
    )
    return _interval(fit, Xnew, level, chunk_size, rng, offset)
end
