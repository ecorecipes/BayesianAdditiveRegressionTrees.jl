# Outcome-specific prediction and the summaries of the split prior. The
# value of one draw of the ensemble `f` on the scale the outcome reports:
# original units for a Gaussian model, the probability `Phi(offset + f)` for
# probit (outcomes.jl). predict.jl calls these hooks.

@inline _draw_value(fit::BARTFit{T}, f) where {T} =
    fit.model isa _BinaryConfig ? T(_binary_cdf(fit.model, fit.model.offset + Float64(f))) :
    mean_to_original(fit.data.transform, f)

# The term a posterior mean accumulates per draw, and the mean from the
# average of the terms. Gaussian: the mean on the transformed scale, mapped
# back once. Probit: the mean of the probabilities.
@inline _mean_term(fit::BARTFit, f) =
    fit.model isa _BinaryConfig ? _binary_cdf(fit.model, fit.model.offset + Float64(f)) :
    Float64(f)
@inline _mean_value(fit::BARTFit{T}, average::Float64) where {T} =
    fit.model isa _BinaryConfig ? T(average) : mean_to_original(fit.data.transform, average)

# Replace probabilities by Bernoulli draws, one uniform per element in the
# storage order of `dest`.
function _bernoulli_draws!(dest::AbstractArray{T}, rng::AbstractRNG) where {T}
    for index in eachindex(dest)
        dest[index] = rand(rng) < dest[index] ? one(T) : zero(T)
    end
    return dest
end

function _require_probit(fit::BARTFit, name)
    fit.model isa _BinaryConfig || throw(
        ArgumentError(
            "$name needs a binary fit (ProbitOutcome() or LogitOutcome()), got a fit of a " *
                "$(nameof(typeof(fit.model)))"
        )
    )
    return nothing
end

"""
    predict_latent(fit::BARTFit, Xnew; draws = false)

For a probit fit, return the latent mean `o + f(x)` at the rows of `Xnew`: the
posterior mean (a vector) or, with `draws = true`, the `nsave × nchains ×
nrows` draws. The probability is `Φ(o + f(x))`, which is what
[`predict`](@ref predict(::BARTFit, ::Any)) returns; the two are distinct
quantities, and the mean of the probability is not `Φ` of the mean latent.
The fit must have retained trees.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> X = reshape(collect(0.0:0.05:1.95), 40, 1);

julia> y = Int.(vec(X) .> 1.0);

julia> fit = bart(X, y; outcome = ProbitOutcome(), ntrees = 10, nburn = 20, nsave = 20,
           seed = 1);

julia> latent = predict_latent(fit, X[1:2, :]; draws = true);

julia> probability = predict(fit, X[1:2, :]; draws = true);

julia> size(latent), probability ≈ BayesianAdditiveRegressionTrees._normal_cdf.(latent)
((20, 1, 2), true)
```
"""
function predict_latent(fit::BARTFit{T}, Xnew; draws::Bool = false) where {T}
    _require_probit(fit, "predict_latent")
    matrix = _model_matrix(fit.data, Xnew)
    nrows = _check_new_matrix(fit, matrix)
    forests = _forests(fit)
    bins = bin_predictors(fit.data, matrix)
    nsave = fit.transition.nsave
    offset = fit.model.offset
    out = Array{T, 3}(undef, nsave, length(forests), nrows)
    acc = Vector{T}(undef, nrows)
    for (chain, forest) in enumerate(forests), draw in 1:nsave
        _retained_fits!(acc, forest, draw, bins)
        for i in 1:nrows
            out[draw, chain, i] = T(offset + Float64(acc[i]))
        end
    end
    draws && return out
    return T[sum(Float64, view(out, :, :, i)) / (nsave * length(forests)) for i in 1:nrows]
end

"""
    class_probabilities(fit::BARTFit, Xnew; level = 0.95) -> (; probability, lower, upper)

For a probit fit, summarize the posterior of the class probability
`P(y = 1 | x) = Φ(o + f(x))` at each row of `Xnew`: its posterior mean and
the equal-tailed `level` credible interval from the retained draws, pooled
over chains (quantiles interpolated linearly between order statistics). The
probability of class 0 is `1 .- probability`.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> X = reshape(collect(0.0:0.05:1.95), 40, 1);

julia> fit = bart(X, Int.(vec(X) .> 1.0); outcome = ProbitOutcome(), ntrees = 10,
           nburn = 50, nsave = 50, seed = 1);

julia> summary = class_probabilities(fit, [0.2; 1.8;;]);

julia> all(0 .<= summary.lower .<= summary.probability .<= summary.upper .<= 1)
true
```
"""
function class_probabilities(fit::BARTFit{T}, Xnew; level = 0.95) where {T}
    _require_probit(fit, "class_probabilities")
    probability = _check_level(level)
    draws = predict(fit, Xnew; draws = true)
    nrows = size(draws, 3)
    mean = Vector{T}(undef, nrows)
    lower = Vector{T}(undef, nrows)
    upper = Vector{T}(undef, nrows)
    tail = (1 - probability) / 2
    for i in 1:nrows
        column = sort!(vec(draws[:, :, i]))
        mean[i] = T(sum(Float64, column) / length(column))
        lower[i] = _sorted_quantile(column, tail)
        upper[i] = _sorted_quantile(column, 1 - tail)
    end
    return (probability = mean, lower = lower, upper = upper)
end

"""
    split_probabilities(fit::BARTFit) -> Array{Float64,3}

Return the retained draws of the group probabilities `s` of a
[`DirichletSplitPrior`](@ref), an `nsave × nchains × G` array (a copy); the
concentration draws are `fit.concentration`. A fit with another split prior
raises an `ArgumentError`.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> X = hcat(collect(0.0:0.05:1.95), ones(40));

julia> fit = bart(X, sin.(3 .* X[:, 1]); ntrees = 10, nburn = 20, nsave = 20, seed = 1,
           split_prior = DirichletSplitPrior());

julia> size(split_probabilities(fit))
(20, 1, 2)
```
"""
function split_probabilities(fit::BARTFit)
    fit.split_probabilities === nothing && throw(
        ArgumentError(
            "split_probabilities needs a fit with a DirichletSplitPrior, got split_prior = " *
                "$(repr(fit.model.split_prior))"
        )
    )
    return copy(fit.split_probabilities)
end

"""
    posterior_inclusion_probabilities(fit::BARTFit; groups = nothing) -> Vector{Float64}

Return, for each predictor, the posterior probability that at least one
split rule of the ensemble uses it, estimated by the fraction of retained
draws (pooled over chains) in which its split count ([`varcount`](@ref)) is
positive. With `groups` (one group index per predictor, as for
[`DirichletSplitPrior`](@ref)) the result has one entry per group: the
probability that some predictor of the group is used.

Inclusion depends on the number of trees and on the split prior; it is most
informative under the sparse [`DirichletSplitPrior`](@ref), with which
irrelevant predictors are left out of the ensemble.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> x = collect(0.0:0.05:1.95);

julia> X = hcat(x, ones(40));     # the second predictor is constant

julia> fit = bart(X, sin.(3 .* x); ntrees = 10, nburn = 20, nsave = 50, seed = 3);

julia> posterior_inclusion_probabilities(fit)
2-element Vector{Float64}:
 1.0
 0.0
```
"""
function posterior_inclusion_probabilities(fit::BARTFit; groups = nothing)
    counts = fit.varcounts
    nsave, nchains, p = size(counts)
    group = groups === nothing ? collect(1:p) : _check_groups(groups)
    length(group) == p || throw(
        ArgumentError(
            "groups must have one entry per predictor ($p), got $(length(group))"
        )
    )
    G = maximum(group; init = 0)
    included = zeros(G)
    used = falses(G)
    for chain in 1:nchains, draw in 1:nsave
        fill!(used, false)
        for v in 1:p
            counts[draw, chain, v] > 0 && (used[group[v]] = true)
        end
        included .+= used
    end
    return included ./ (nsave * nchains)
end
