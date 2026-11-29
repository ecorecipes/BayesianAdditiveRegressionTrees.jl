# Heteroskedastic BART with a learned variance forest (milestone M7, part 3):
# the native model.
#
# Written for this package from the log-linear variance forest of Murray
# (2021), "Log-linear Bayesian additive regression trees for multinomial
# logistic and count regression models", J. Amer. Statist. Assoc. 116(534),
# 756-769, and Pratola, Chipman, George and McCulloch (2020), "Heteroscedastic
# BART via multiplicative regression trees", J. Comput. Graph. Statist.
# 29(2), 405-417: the conditional variance is `sigma2 * exp(g(x))`, `g` a sum
# of trees whose leaves `mu` have `exp(mu) ~ InvGamma(a, b)`, which is
# conjugate to a normal likelihood with that variance. The model is the one
# StochTree 0.4.5 fits with `variance_forest_params` (its default calibration
# of `a` and `b` is used). The provenance record is
# lab/wiki/provenance/native-heteroskedastic.md.
#
# On the transformed scale, with `f` the mean ensemble and `g` the variance
# ensemble,
#
#     y*_i = f(x_i) + e_i,   e_i ~ N(0, sigma2 exp(g(x_i))).
#
# A sweep: the mean ensemble and `sigma2` by a sweep of an ordinary
# `BARTSampler` with precision weights `exp(-g(x_i))` (`set_weights!`), then
# every tree of `g` in turn. For tree `t` of `g` with the others fixed, let
# `s_i = r_i^2 exp(-g_{-t}(x_i)) / sigma2` with `r = y* - f`. A leaf with rows
# `S`, `n` of them, has `theta = exp(mu)` and likelihood
# `prod_S N(r_i; 0, sigma2 exp(g_{-t}) theta)`, so `theta | . ~ InvGamma(a + n/2,
# b + sum_S s_i / 2)` and, up to factors that do not depend on the partition,
# the integrated likelihood is
#
#     a log b - lgamma(a) + lgamma(a + n/2) - (a + n/2) log(b + sum_S s_i / 2).
#
# The structure of tree `t` is updated by the package's grow and prune
# Metropolis-Hastings step with that likelihood, then its leaves drawn.

# The variance ensemble: trees over the mean sampler's binned predictors.
mutable struct _VarianceEnsemble
    const data::BARTData{Float64}
    const prior::TreePrior
    const proposal::GrowPruneProposal
    const trees::Vector{TreeState{Float64}}
    const workspace::ProposalWorkspace{Float64}
    const zero_residual::Vector{Float64}
    const shape::Float64
    const scale::Float64
    const g::Vector{Float64}
    const s::Vector{Float64}
end

function _VarianceEnsemble(data::BARTData{Float64}, prior::TreePrior, ntrees::Int,
    shape::Float64, scale::Float64)
    n = length(data.y)
    zero_residual = zeros(n)
    trees = [TreeState(data, prior) for _ in 1:ntrees]
    foreach(t -> refresh_leaf_stats!(t, zero_residual), trees)
    return _VarianceEnsemble(data, prior, GrowPruneProposal(), trees,
        ProposalWorkspace(data), zero_residual, shape, scale, zeros(n), zeros(n))
end

#     _variance_leaf_log_marginal(ve, rows)
#
# `a log b - lgamma(a) + lgamma(a + n/2) - (a + n/2) log(b + S/2)` with
# `S = sum(ve.s[rows])`: the integrated likelihood of a leaf of the variance
# ensemble, up to factors that cancel between partitions of the same rows.
function _variance_leaf_log_marginal(ve::_VarianceEnsemble, rows)
    a, b = ve.shape, ve.scale
    n = 0
    S = 0.0
    for i in rows
        n += 1
        S += ve.s[i]
    end
    return a * log(b) - loggamma(a) + loggamma(a + n / 2) - (a + n / 2) * log(b + S / 2)
end

# Add (sign = +1) or subtract (sign = -1) tree t's values to g.
function _variance_apply!(ve::_VarianceEnsemble, t::Int, sign::Float64)
    state = ve.trees[t]
    for leaf in leaves(state.tree)
        mu = state.tree.value[leaf]
        for i in _node_rows(state, leaf)
            ve.g[i] += sign * mu
        end
    end
    return nothing
end

function _variance_structure_step!(rng::AbstractRNG, ve::_VarianceEnsemble, t::Int)
    state = ve.trees[t]
    ws = ve.workspace
    trace = propose!(rng, state, ws, ve.data, ve.prior, ve.proposal, ve.zero_residual, 1.0,
        1.0)
    trace.move === :none && return false
    node = trace.node
    if trace.move === :grow
        count = Int(state.count[node])
        nleft = ws.nleft
        from = _variance_leaf_log_marginal(ve, _node_rows(state, node))
        to = _variance_leaf_log_marginal(ve, view(ws.scratch, 1:nleft)) +
             _variance_leaf_log_marginal(ve, view(ws.scratch, nleft+1:count))
    else
        tree = state.tree
        from = _variance_leaf_log_marginal(ve, _node_rows(state, tree.left[node])) +
               _variance_leaf_log_marginal(ve, _node_rows(state, tree.right[node]))
        to = _variance_leaf_log_marginal(ve, _node_rows(state, node))
    end
    log_accept = (to - from) + trace.log_prior_ratio + trace.log_q_reverse - trace.log_q_forward
    isnan(log_accept) && throw(NumericalStateError(
        "the log acceptance ratio of a $(trace.move) of the variance ensemble is NaN"))
    accepted = log(rand(rng)) < min(0.0, log_accept)
    accepted ? commit!(state, ws) : rollback!(state, ws)
    return accepted
end

# Draw every leaf of tree t: theta ~ InvGamma(a + n/2, b + S/2), mu = log(theta).
function _variance_draw_leaves!(rng::AbstractRNG, ve::_VarianceEnsemble, t::Int)
    state = ve.trees[t]
    for leaf in leaves(state.tree)
        n = 0
        S = 0.0
        for i in _node_rows(state, leaf)
            n += 1
            S += ve.s[i]
        end
        rate = ve.scale + S / 2
        state.tree.value[leaf] = log(rate) - log(_rand_gamma(rng, ve.shape + n / 2))
    end
    return nothing
end

#     _variance_sweep!(rng, ve, r, sigma2)
#
# One sweep of the variance ensemble given the mean residual `r` and `sigma2`
# (transformed scale): for every tree, remove it from `g`, set
# `s_i = r_i^2 exp(-g_i) / sigma2`, update its structure and leaves, add it back.
function _variance_sweep!(rng::AbstractRNG, ve::_VarianceEnsemble, r::AbstractVector,
    sigma2::Real)
    for t in eachindex(ve.trees)
        _variance_apply!(ve, t, -1.0)
        for i in eachindex(ve.s)
            ve.s[i] = Float64(r[i])^2 * exp(-ve.g[i]) / sigma2
        end
        _variance_structure_step!(rng, ve, t)
        _variance_draw_leaves!(rng, ve, t)
        _variance_apply!(ve, t, 1.0)
    end
    return ve
end

"""
    HeteroskedasticFit

The result of [`bart_heteroskedastic`](@ref): posterior draws of the mean
ensemble, of the variance ensemble and of the scale `sigma2`.

- `data`: the [`BARTData`](@ref) both ensembles were fitted on.
- `trees`, `variance_trees`: one vector of trees per kept draw (the
  variance trees' leaf values are on the log scale).
- `sigma2`: `sigma2` per draw, in squared original units.
- `shape`, `scale`: the prior of `exp(mu)` for a leaf of the variance
  ensemble.
- `seed`, `nsave`, `nburn`, `nthin`.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> X = reshape(collect(0.01:0.02:0.99), 50, 1);

julia> fit = bart_heteroskedastic(X, vec(X); ntrees = 5, ntrees_variance = 3, nsave = 10,
           nburn = 10, seed = 6);

julia> fit isa HeteroskedasticFit, length(fit.sigma2), length(fit.variance_trees[1])
(true, 10, 3)
```
"""
struct HeteroskedasticFit
    data::BARTData{Float64}
    trees::Vector{Vector{Tree{Float64}}}
    variance_trees::Vector{Vector{Tree{Float64}}}
    sigma2::Vector{Float64}
    shape::Float64
    scale::Float64
    seed::Union{Nothing,UInt64}
    nsave::Int
    nburn::Int
    nthin::Int
end

function Base.show(io::IO, fit::HeteroskedasticFit)
    print(io, "HeteroskedasticFit(", fit.nsave, " draws, ", length(first(fit.trees)),
        " mean trees, ", length(first(fit.variance_trees)), " variance trees)")
    return nothing
end

const _HETERO_REFUSED = (:weights, :weight_convention, :prior_only, :outcome, :float_type)

"""
    bart_heteroskedastic(X, y; ntrees = 200, ntrees_variance = 50, nsave = 1000,
                         nburn = 1000, nthin = 1, variance_calibration = 1.5,
                         variance_shape = nothing, variance_scale = nothing,
                         variance_alpha = 0.95, variance_beta = 2.0,
                         variance_min_leaf_n = 5, variance_max_depth = nothing,
                         kwargs...) -> HeteroskedasticFit

Fit BART with a learned conditional variance:

    y_i = c + s f(x_i) + e_i,   e_i ~ N(0, s^2 sigma2 exp(g(x_i))),

where `f` is the mean ensemble of [`bart`](@ref) (`ntrees` trees, its prior
and keywords, `c` and `s` the response transform) and `g` a second ensemble
of `ntrees_variance` trees whose leaves `mu` have
`exp(mu) ~ InvGamma(shape, scale)`, by default `shape = m/c^2 + 1/2` and
`scale = m/c^2` with `m = ntrees_variance` and `c = variance_calibration`
(StochTree's calibration). The variance trees have their own tree prior
(`variance_alpha`, `variance_beta`, `variance_min_leaf_n`,
`variance_max_depth`) on the same cutpoint grid. `sigma2` has the noise
prior of `bart` and is sampled.

A sweep is a sweep of a [`BARTSampler`](@ref) with precision weights
`exp(-g(x_i))`, then every tree of `g` by the package's grow and prune step
with its leaves integrated, then its leaves from their inverse-gamma
conditionals. Observation weights, a binary outcome, `prior_only` and single
precision are not supported. `nburn` sweeps are discarded and `nsave` kept,
one every `nthin`. Without `seed` or `rng` the run is unseeded and the drawn
seed recorded.

Read the fit with `predict(fit, X)` (the posterior mean of the mean function),
[`conditional_variance`](@ref) (draws of the variance at given rows) and
`fitted(fit)`.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> X = reshape(collect(0.005:0.01:0.995), 100, 1);

julia> y = sin.(6 .* vec(X)) .+ (0.05 .+ vec(X)) .* cos.(97 .* (1:100));   # noise grows with x

julia> fit = bart_heteroskedastic(X, y; ntrees = 20, ntrees_variance = 10, nsave = 200,
           nburn = 200, seed = 1)
HeteroskedasticFit(200 draws, 20 mean trees, 10 variance trees)

julia> v = vec(sum(conditional_variance(fit, [0.1; 0.9;;]); dims = 2)) ./ 200;

julia> v[2] > 4 * v[1]
true
```
"""
function bart_heteroskedastic(X::AbstractMatrix, y::AbstractVector; ntrees = 200,
    ntrees_variance = 50, nsave = 1000, nburn = 1000, nthin = 1,
    variance_calibration::Real = 1.5, variance_shape = nothing, variance_scale = nothing,
    variance_alpha::Real = 0.95, variance_beta::Real = 2.0, variance_min_leaf_n = 5,
    variance_max_depth = nothing, kwargs...)
    draws = _check_integer("nsave", nsave; min = 1)
    warmup = _check_integer("nburn", nburn; min = 0)
    step = _check_integer("nthin", nthin; min = 1)
    m = _check_integer("ntrees_variance", ntrees_variance; min = 1)
    for key in _HETERO_REFUSED
        haskey(kwargs, key) && throw(NotImplementedError(String(key), repr(kwargs[key]),
            "no $(key) with a variance ensemble (Gaussian outcome, Float64, no weights)"))
    end
    (isfinite(variance_calibration) && variance_calibration > 0) || throw(ArgumentError(
        "variance_calibration must be positive and finite, got $variance_calibration"))
    a = variance_shape === nothing ? m / variance_calibration^2 + 0.5 :
        _check_positive("variance_shape", variance_shape)
    b = variance_scale === nothing ? m / variance_calibration^2 :
        _check_positive("variance_scale", variance_scale)
    sampler = BARTSampler(X, y; ntrees = ntrees, kwargs...)
    vprior = TreePrior(; alpha = variance_alpha, beta = variance_beta,
        min_leaf_n = variance_min_leaf_n, max_depth = variance_max_depth)
    ve = _VarianceEnsemble(sampler.data, vprior, m, Float64(a), Float64(b))
    weights = ones(length(ve.g))
    function sweep!()
        for i in eachindex(weights)
            weights[i] = exp(-ve.g[i])
        end
        set_weights!(sampler, weights; weight_convention = :precision)
        sample!(sampler, 1)
        _variance_sweep!(sampler.rng, ve, sampler.residual, sampler.sigma2)
        return nothing
    end
    for _ in 1:warmup
        sweep!()
    end
    scale2 = Float64(sampler.data.transform.scale)^2
    trees = Vector{Vector{Tree{Float64}}}(undef, draws)
    vtrees = Vector{Vector{Tree{Float64}}}(undef, draws)
    sigma2 = Vector{Float64}(undef, draws)
    for d in 1:draws
        for _ in 1:step
            sweep!()
        end
        trees[d] = [deepcopy(t.tree) for t in sampler.trees]
        vtrees[d] = [deepcopy(t.tree) for t in ve.trees]
        sigma2[d] = Float64(sampler.sigma2) * scale2
    end
    return HeteroskedasticFit(sampler.data, trees, vtrees, sigma2, Float64(a), Float64(b),
        sampler.seed, draws, warmup, step)
end

function _hetero_sum(trees::Vector{Tree{Float64}}, bins::AbstractMatrix, i::Int)
    total = 0.0
    for tree in trees
        total += tree.value[leaf_node(tree, bins, i)]
    end
    return total
end

"""
    conditional_variance(fit::HeteroskedasticFit, X) -> Matrix{Float64}

The draws of the conditional variance `s^2 sigma2 exp(g(x))` at the rows of
`X`, in squared original units, one column per draw.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> X = reshape(collect(0.01:0.02:0.99), 50, 1);

julia> fit = bart_heteroskedastic(X, vec(X); ntrees = 5, ntrees_variance = 3, nsave = 10,
           nburn = 10, seed = 2);

julia> size(conditional_variance(fit, X)), all(>(0), conditional_variance(fit, X))
((50, 10), true)
```
"""
function conditional_variance(fit::HeteroskedasticFit, X::AbstractMatrix)
    bins = bin_predictors(fit.data, X)
    out = Matrix{Float64}(undef, size(bins, 1), fit.nsave)
    for d in 1:fit.nsave, i in axes(bins, 1)
        out[i, d] = fit.sigma2[d] * exp(_hetero_sum(fit.variance_trees[d], bins, i))
    end
    return out
end

"""
    predict(fit::HeteroskedasticFit, X)

The posterior mean of the mean function `c + s f(x)` at the rows of `X`, in
original units.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> X = reshape(collect(0.01:0.02:0.99), 50, 1);

julia> fit = bart_heteroskedastic(X, vec(X); ntrees = 5, ntrees_variance = 3, nsave = 10,
           nburn = 10, seed = 3);

julia> length(predict(fit, X[1:4, :]))
4
```
"""
predict(fit::HeteroskedasticFit, X::AbstractMatrix) =
    _hetero_mean(fit, bin_predictors(fit.data, X))

function _hetero_mean(fit::HeteroskedasticFit, bins::AbstractMatrix)
    out = zeros(size(bins, 1))
    for d in 1:fit.nsave, i in axes(bins, 1)
        out[i] += mean_to_original(fit.data.transform, _hetero_sum(fit.trees[d], bins, i)) /
                  fit.nsave
    end
    return out
end

"""
    fitted(fit::HeteroskedasticFit)

The posterior mean of the mean function at the training rows, in original
units.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> X = reshape(collect(0.01:0.02:0.99), 50, 1);

julia> fit = bart_heteroskedastic(X, vec(X); ntrees = 5, ntrees_variance = 3, nsave = 10,
           nburn = 10, seed = 4);

julia> length(fitted(fit))
50
```
"""
fitted(fit::HeteroskedasticFit) = _hetero_mean(fit, fit.data.bins)

"""
    posterior_predictive(fit::HeteroskedasticFit, X; rng = default_rng()) -> Matrix{Float64}

Draws from the posterior predictive distribution at the rows of `X`, in
original units, of size `(nrows, nsave)` (rows first, draws last, as
[`conditional_variance`](@ref)): for every kept draw, the mean
`c + s f(x)` plus a normal error with that draw's variance
`s^2 sigma2 exp(g(x))`. The normal errors come from `rng`.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees, Random

julia> X = reshape(collect(0.01:0.02:0.99), 50, 1);

julia> fit = bart_heteroskedastic(X, vec(X); ntrees = 5, ntrees_variance = 3, nsave = 10,
           nburn = 10, seed = 5);

julia> size(posterior_predictive(fit, X[1:3, :]; rng = Xoshiro(1)))
(3, 10)
```
"""
function posterior_predictive(fit::HeteroskedasticFit, X::AbstractMatrix;
    rng::AbstractRNG = default_rng())
    bins = bin_predictors(fit.data, X)
    out = Matrix{Float64}(undef, size(bins, 1), fit.nsave)
    transform = fit.data.transform
    for d in 1:fit.nsave, i in axes(bins, 1)
        mean = mean_to_original(transform, _hetero_sum(fit.trees[d], bins, i))
        variance = fit.sigma2[d] * exp(_hetero_sum(fit.variance_trees[d], bins, i))
        out[i, d] = mean + sqrt(variance) * randn(rng)
    end
    return out
end
