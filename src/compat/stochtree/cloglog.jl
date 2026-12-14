# StochTree 0.4.5's complementary log-log model for binary and ordinal
# outcomes (`bart(..., outcome_model = OutcomeModel(link = "cloglog"))`) in
# the StochTree profile.
#
# PORTED FILE. Translated from
#
#   StochTree, https://github.com/StochasticTree/stochtree
#   tag v0.4.5, commit 1c289728d3410b6c97f2991a9c8e3a4b6ae3325b
#   files include/stochtree/leaf_model.h (CloglogOrdinalSuffStat),
#   src/leaf_model.cpp (CloglogOrdinalLeafModel), include/stochtree/
#   ordinal_sampler.h and src/ordinal_sampler.cpp (truncated exponential,
#   latent and cutpoint updates, cumulative sums), include/stochtree/
#   gamma_sampler.h, include/stochtree/tree_sampler.h
#   (UpdateCLogLogModelTree and its place in MCMCSampleOneIter and
#   GFRSampleOneIter), src/forest.cpp (initialization for the cloglog leaf
#   model) and R/bart.R (the cloglog branch: label remapping, priors,
#   auxiliary data, the Gibbs steps after each forest sweep, the reset before
#   the chain and the returned y_hat_train and cutpoint samples)
#   Copyright (c) 2023-2025 stochtree authors, MIT License
#
# The upstream notice is reproduced in THIRD_PARTY_NOTICES.md and the
# provenance record is design note provenance/stochtree-cloglog-port.

# log1p and expm1 through a math provider. A ReplayMath records log, pow and
# exp only.
@inline strict_log1p(::JuliaMath, x::Float64) = log1p(x)
@inline strict_log1p(::SystemLibm, x::Float64) =
    ccall(:log1p, Float64, (Float64,), x)
strict_log1p(::ReplayMath, ::Float64) = throw(
    ArgumentError(
        "a ReplayMath records log, pow and exp; the cloglog model also calls log1p"
    )
)
@inline strict_expm1(::JuliaMath, x::Float64) = expm1(x)
@inline strict_expm1(::SystemLibm, x::Float64) =
    ccall(:expm1, Float64, (Float64,), x)
strict_expm1(::ReplayMath, ::Float64) = throw(
    ArgumentError(
        "a ReplayMath records log, pow and exp; the cloglog model also calls expm1"
    )
)

"""
    StochTreeCloglogLeaf

The leaf model of the cloglog forest (`CloglogOrdinalLeafModel`): the leaves'
log-gamma prior (`exp(leaf) ~ Gamma(a, rate b)`) and the engine's auxiliary
data, which its sufficient statistics read: the zero-based `labels`, the
latent variables `Z`, the forest prediction without the tree being updated
`lambda_minus`, the log cutpoint increments `gamma` (`K - 1` of them) and
their cumulative exponential sums `seg` (`K` of them, `seg[1] = 0`).
"""
struct StochTreeCloglogLeaf <: StochTreeLeafModel
    a::Float64
    b::Float64
    math::MathProvider
    labels::Vector{Int}
    Z::Vector{Float64}
    lambda_minus::Vector{Float64}
    gamma::Vector{Float64}
    seg::Vector{Float64}
end

leaf_dimension(::StochTreeCloglogLeaf) = 1

"""
    StochTreeCloglogStat

The engine's `CloglogOrdinalSuffStat` of a node: the count `n`, the number
of observations below the last category `sum_y_less_K`, and `other_sum`, the
sum of `exp(lambda_minus) * (Z exp(gamma[y]) + seg[y])` (without the first
term for the last category), accumulated in the order of the observations.
"""
struct StochTreeCloglogStat
    n::Int
    sum_y_less_K::Float64
    other_sum::Float64
end

@inline function _cloglog_increment(
        model::StochTreeCloglogLeaf, stat::StochTreeCloglogStat,
        i::Integer
    )
    math = model.math
    y = model.labels[i]
    K = length(model.gamma) + 1
    e = strict_exp(math, model.lambda_minus[i])
    if y == K - 1
        return StochTreeCloglogStat(
            stat.n + 1, stat.sum_y_less_K,
            stat.other_sum + e * model.seg[y + 1]
        )
    end
    term = model.Z[i] * strict_exp(math, model.gamma[y + 1]) + model.seg[y + 1]
    return StochTreeCloglogStat(stat.n + 1, stat.sum_y_less_K + 1.0, stat.other_sum + e * term)
end

function stochtree_node_stats(
        model::StochTreeCloglogLeaf, ::AbstractVector{Float64},
        indices::AbstractVector{<:Integer}, range::AbstractUnitRange{<:Integer}
    )
    stat = StochTreeCloglogStat(0, 0.0, 0.0)
    for position in range
        stat = _cloglog_increment(model, stat, indices[position])
    end
    return stat
end

function stochtree_split_stats(
        model::StochTreeCloglogLeaf, ::AbstractVector{Float64},
        X::AbstractMatrix{Float64}, indices::AbstractVector{<:Integer},
        range::AbstractUnitRange{<:Integer}, variable::Integer, threshold::Float64
    )
    node = left = right = StochTreeCloglogStat(0, 0.0, 0.0)
    for position in range
        i = indices[position]
        node = _cloglog_increment(model, node, i)
        if X[i, variable] <= threshold
            left = _cloglog_increment(model, left, i)
        else
            right = _cloglog_increment(model, right, i)
        end
    end
    return (node, left, right)
end

_stochtree_empty_stat(::StochTreeCloglogLeaf) = StochTreeCloglogStat(0, 0.0, 0.0)
@inline _stochtree_accumulate(
    model::StochTreeCloglogLeaf, stat::StochTreeCloglogStat,
    ::AbstractVector{Float64}, i::Integer
) = _cloglog_increment(model, stat, i)
_stochtree_subtract(a::StochTreeCloglogStat, b::StochTreeCloglogStat) =
    StochTreeCloglogStat(a.n - b.n, a.sum_y_less_K - b.sum_y_less_K, a.other_sum - b.other_sum)

"""
    stochtree_log_marginal(profile, model::StochTreeCloglogLeaf, tau, stat, sigma2)

The engine's log marginal likelihood of a node of the cloglog forest:
`a log b - lgamma(a) + lgamma(a + s) - (a + s) log(b + o)` with `s =
sum_y_less_K` and `o = other_sum`. `lgamma` is Julia's, not Boost's; it
enters only the acceptance comparison (divergence `cloglog_lgamma`).
"""
function stochtree_log_marginal(
        profile::StochTree, model::StochTreeCloglogLeaf, ::Float64,
        stat::StochTreeCloglogStat, ::Float64
    )
    a, b = model.a, model.b
    prior_terms = a * strict_log(profile.math, b) - _parent_loggamma(a)
    a_term = a + stat.sum_y_less_K
    b_term = b + stat.other_sum
    log_b_term = strict_log(profile.math, b_term)
    lgamma_a_term = _parent_loggamma(a_term)
    resid_term = a_term * log_b_term
    return prior_terms + lgamma_a_term - resid_term
end

function _stochtree_draw_leaves!(
        t::StochTreeTree, model::StochTreeCloglogLeaf,
        ::Vector{Float64}, ::Float64, ::Float64, source::VariateSource
    )
    for leaf in t.leaves
        stat = stochtree_node_stats(model, Float64[], t.indices, _node_range(t, leaf))
        shape = model.a + stat.sum_y_less_K
        rate = model.b + stat.other_sum
        t.tree.value[leaf] = strict_log(model.math, draw_gamma(source, shape, 1.0 / rate))
    end
    return t
end

@inline _stochtree_leaf_prediction(t::StochTreeTree, ::StochTreeCloglogLeaf, leaf, i) =
    t.tree.value[leaf]

# UpdateCLogLogModelTree before a tree is sampled: the forest prediction
# without tree j.
function _cloglog_before!(state::StochTreeState, j::Integer)
    model = state.model::StochTreeCloglogLeaf
    for i in eachindex(model.lambda_minus)
        model.lambda_minus[i] = state.forest_prediction[i] - state.tree_prediction[i, j]
    end
    return nothing
end

# UpdateCLogLogModelTree after: in the order of the observations, store the
# new prediction, add its change to the forest prediction, and set the
# auxiliary prediction to the forest without the tree.
function _cloglog_after!(state::StochTreeState, t::StochTreeTree, j::Integer)
    model = state.model::StochTreeCloglogLeaf
    n = length(model.lambda_minus)
    leaf_of = Vector{Int}(undef, n)
    for leaf in t.leaves, position in _node_range(t, leaf)
        leaf_of[t.indices[position]] = leaf
    end
    for i in 1:n
        value = t.tree.value[leaf_of[i]]
        delta = value - state.tree_prediction[i, j]
        state.tree_prediction[i, j] = value
        state.forest_prediction[i] = state.forest_prediction[i] + delta
        model.lambda_minus[i] = state.forest_prediction[i] - value
    end
    return nothing
end

"""
    stochtree_cloglog_tree_update!(profile, config, state, j, source)

One MCMC update of tree `j` of the cloglog forest, as `MCMCSampleOneIter`
makes it with the cloglog leaf model: the auxiliary prediction becomes the
forest without the tree, the grow or prune step and the leaf draws use the
statistics of [`StochTreeCloglogStat`](@ref) (leaf `log(g)` with `g` a gamma
variate of shape `a + s` and scale `1 / (b + o)`), and the tracker takes the
new predictions. The labels in `state.residual` are not changed.
"""
function stochtree_cloglog_tree_update!(
        profile::StochTree, config::StochTreeConfig,
        state::StochTreeState, j::Integer, source::VariateSource
    )
    t = state.trees[j]
    model = state.model
    _cloglog_before!(state, j)
    grow_possible = any(leaf -> t.count[leaf] > 2 * config.min_samples_leaf, t.leaves)
    prune_possible = length(t.leaves) > 1
    (grow_possible || prune_possible) || throw(
        StochTreeInvalidState(
            "neither grow nor prune is possible in a tree of the cloglog forest"
        )
    )
    prob_grow = grow_possible ? (prune_possible ? 0.5 : 1.0) : 0.0
    step = _stochtree_discrete(source, [prob_grow, 1.0 - prob_grow])
    trace = step == 0 ?
        _stochtree_grow!(
            profile, config, t, state.X, state.residual, state.weights, 1.0,
            NaN, prob_grow, source, model
        ) :
        _stochtree_prune!(
            profile, config, t, state.X, state.residual, 1.0, NaN, prob_grow,
            source, model
        )
    _stochtree_draw_leaves!(t, model, state.residual, NaN, 1.0, source)
    _cloglog_after!(state, t, j)
    return trace
end

# One grow-from-root update of tree j: a new tree grown from the root by the
# node visit of the profile's grow-from-root sampler, then the leaf draws.
function _stochtree_cloglog_gfr_tree_update!(
        profile::StochTree, config::StochTreeConfig,
        gfr::StochTreeGFRConfig, state::StochTreeState, presort::StochTreePresort, j::Integer,
        source::VariateSource
    )
    model = state.model
    _cloglog_before!(state, j)
    t = StochTreeTree(length(state.residual))
    sorted = copy(presort.order)
    queue = Int32[ROOT_NODE]
    while !isempty(queue)
        node = popfirst!(queue)
        stochtree_gfr_node!(
            profile, config, gfr, t, sorted, state.X, state.residual,
            state.weights, 1.0, NaN, source, queue, node, model
        )
    end
    _stochtree_draw_leaves!(t, model, state.residual, NaN, 1.0, source)
    state.trees[j] = t
    _cloglog_after!(state, t, j)
    return t
end

"""
    stochtree_truncated_exponential(math, u, rate)

The engine's draw from an exponential distribution with `rate` truncated to
`(0, 1)` by inversion of the uniform `u`: `-log1p(u * expm1(-rate)) / rate`.
"""
@inline stochtree_truncated_exponential(math::MathProvider, u::Float64, rate::Float64) =
    -strict_log1p(math, u * strict_expm1(math, -1.0 * rate)) / rate

"""
    stochtree_cloglog_latents!(math, model, lambda_hat, source)

`UpdateLatentVariables`: in the order of the observations, `Z = 1` for the
last category and otherwise a truncated exponential with rate
`exp(gamma[y] + lambda_hat)`, one uniform each.
"""
function stochtree_cloglog_latents!(
        math::MathProvider, model::StochTreeCloglogLeaf,
        lambda_hat::Vector{Float64}, source::VariateSource
    )
    K = length(model.gamma) + 1
    for i in eachindex(model.Z)
        y = model.labels[i]
        if y == K - 1
            model.Z[i] = 1.0
        else
            rate = strict_exp(math, model.gamma[y + 1] + lambda_hat[i])
            model.Z[i] = stochtree_truncated_exponential(math, draw_uniform(source), rate)
        end
    end
    return model
end

"""
    stochtree_cloglog_cutpoints!(math, model, lambda_hat, alpha, beta, gamma_0, source)

`UpdateGammaParams`: the counts `A[k]` of label `k` and the rates `B[k]`
(`Z exp(lambda_hat)` for label `k`, `exp(lambda_hat)` for every label above
`k`), then for every `k` a gamma variate of shape `A[k] + alpha` and scale
`1 / (B[k] + beta)` whose log is `gamma[k]`; the first is then set to
`gamma_0`, so its draw is spent and discarded. Returns `(A, B)`.
"""
function stochtree_cloglog_cutpoints!(
        math::MathProvider, model::StochTreeCloglogLeaf,
        lambda_hat::Vector{Float64}, alpha::Float64, beta::Float64, gamma_0::Float64,
        source::VariateSource
    )
    K = length(model.gamma) + 1
    A = zeros(K - 1)
    B = zeros(K - 1)
    for i in eachindex(model.labels)
        y = model.labels[i]
        if y < K - 1
            A[y + 1] += 1.0
            B[y + 1] += model.Z[i] * strict_exp(math, lambda_hat[i])
        end
        for k in 0:(y - 1)
            B[k + 1] += strict_exp(math, lambda_hat[i])
        end
    end
    for k in 1:(K - 1)
        shape = A[k] + alpha
        rate = B[k] + beta
        model.gamma[k] = strict_log(math, draw_gamma(source, shape, 1.0 / rate))
    end
    model.gamma[1] = gamma_0
    return (A, B)
end

# UpdateCumulativeExpSums.
function _cloglog_seg!(math::MathProvider, model::StochTreeCloglogLeaf)
    for j in eachindex(model.seg)
        model.seg[j] = j == 1 ? 0.0 : model.seg[j - 1] + strict_exp(math, model.gamma[j - 1])
    end
    return model
end

"""
    StochTreeCloglogChain

The result of [`sample_cloglog`](@ref): the final [`StochTreeState`](@ref)
(its leaf model a [`StochTreeCloglogLeaf`](@ref), its `residual` the
zero-based labels), `num_gfr`, `num_categories`, `min_label` (the label
mapped to zero), and per sweep, as `bart(..., keep_gfr = TRUE)` returns
them, `y_hat` (the forest's linear predictor, `n` by sweeps) and `cutpoints`
(the log cutpoint increments, `K - 1` by sweeps, the first always zero).
"""
struct StochTreeCloglogChain
    state::StochTreeState
    num_gfr::Int
    num_categories::Int
    min_label::Int
    y_hat::Matrix{Float64}
    cutpoints::Matrix{Float64}
end

"""
    Compat.sample_cloglog(profile::StochTree, X, y; num_mcmc, source,
                          config = StochTreeConfig(sample_sigma2_global = false,
                                                   sample_sigma2_leaf = false),
                          num_gfr = 0, gfr = StochTreeGFRConfig(), callback = nothing)

Run StochTree 0.4.5's complementary log-log model for a binary or ordinal
outcome from the engine's starting state and return a
[`StochTreeCloglogChain`](@ref): `bart(X_train = X, y_train = y, num_gfr,
num_burnin = 0, num_mcmc, general_params = list(outcome_model =
OutcomeModel(outcome, link = "cloglog")))` for one chain with `keep_gfr =
TRUE`. The model is `P(Y <= k | x) = 1 - exp(-exp(log c_k + lambda(x)))` with
`c_k` the cumulative sum of `exp(gamma_j)` for `j <= k`, `gamma_0 = 0`, and
`lambda` a forest whose leaves have `exp(leaf) ~ Gamma(2, rate 2)`; the
cutpoint increments have the same gamma prior. The engine fixes both priors
at 2 and 2 and ignores its `cloglog_leaf_prior_shape` and `_scale` options
(divergence `cloglog_leaf_prior_ignored`).

`y` holds integer labels whose smallest value is 0 or 1 and whose distinct
values are consecutive; they are shifted to start at zero. `config` gives the
tree prior (`num_trees`, `alpha`, `beta`, `min_samples_leaf`, `max_depth`);
`sample_sigma2_global` and `sample_sigma2_leaf` must be `false` (the engine
switches them off with a warning). A sweep is the forest's sweep (MCMC, or
grow-from-root for the first `num_gfr`), then the latent variables, the
cutpoints and their cumulative sums. Before the MCMC chain the latent
variables are reset to zero and, after grow-from-root sweeps, the forest is
reset from the last of them. `callback(sweep, state)`, if given, is called
after every sweep.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> const C = BayesianAdditiveRegressionTrees.Compat;

julia> X = reshape(collect(0.0:0.025:0.975), 20, 2); y = Float64.(X[:, 1] .> 0.25) .+ (X[:, 2] .> 0.7);

julia> chain = C.sample_cloglog(C.StochTree(v"0.4.5"), X, y; num_mcmc = 3,
           source = C.StochTreeGenerator(7),
           config = C.StochTreeConfig(num_trees = 3, sample_sigma2_global = false,
                                      sample_sigma2_leaf = false));

julia> chain.num_categories, size(chain.cutpoints)
(3, (2, 3))
```
"""
function sample_cloglog(
        profile::StochTree, X::AbstractMatrix{<:Real}, y::AbstractVector{<:Real};
        num_mcmc::Integer, source::VariateSource,
        config::StochTreeConfig = StochTreeConfig(
            sample_sigma2_global = false,
            sample_sigma2_leaf = false
        ),
        num_gfr::Integer = 0, gfr::StochTreeGFRConfig = StochTreeGFRConfig(), callback = nothing
    )
    num_mcmc >= 0 || throw(ArgumentError("num_mcmc must be nonnegative, got $num_mcmc"))
    num_gfr >= 0 || throw(ArgumentError("num_gfr must be nonnegative, got $num_gfr"))
    (config.sample_sigma2_global || config.sample_sigma2_leaf) && throw(
        ArgumentError(
            "the engine samples neither the global variance nor the leaf scale with a cloglog " *
                "link (it warns and switches them off); set sample_sigma2_global = false and " *
                "sample_sigma2_leaf = false"
        )
    )
    n, p = size(X)
    all(isfinite, X) || throw(ArgumentError("X must be finite"))
    length(y) == n || throw(ArgumentError("y has $(length(y)) elements for $n rows"))
    all(v -> isfinite(v) && isinteger(v), y) || throw(
        ArgumentError(
            "a cloglog outcome must hold integer labels"
        )
    )
    values = sort!(unique(Float64.(y)))
    first(values) in (0.0, 1.0) || throw(
        ArgumentError(
            "the smallest label of a cloglog outcome must be 0 or 1, got $(first(values))"
        )
    )
    all(==(1.0), diff(values)) || throw(
        ArgumentError(
            "the labels of a cloglog outcome must be consecutive integers, got $values"
        )
    )
    min_label = Int(first(values))
    labels = Int[Int(v) - min_label for v in y]
    K = maximum(labels) + 1
    K >= 2 || throw(ArgumentError("a cloglog outcome needs at least two categories"))
    math = profile.math
    shape = rate = 2.0
    model = StochTreeCloglogLeaf(
        shape, rate, math, labels, zeros(n), zeros(n), zeros(K - 1),
        zeros(K)
    )
    _cloglog_seg!(math, model)
    m = config.num_trees
    weights = config.variable_weights === nothing ? fill(1 / p, p) : copy(config.variable_weights)
    trees = StochTreeTree[StochTreeTree(n) for _ in 1:m]
    foreach(t -> t.tree.value[ROOT_NODE] = 0.0 / m, trees)
    state = StochTreeState(
        collect(Float64, X), Float64.(labels), trees, zeros(n, m), zeros(n),
        weights, 1.0, NaN, model
    )
    total = num_gfr + num_mcmc
    y_hat = Matrix{Float64}(undef, n, total)
    cutpoints = Matrix{Float64}(undef, K - 1, total)
    function gibbs!(sweep)
        lambda_hat = copy(state.forest_prediction)
        copyto!(model.lambda_minus, lambda_hat)
        stochtree_cloglog_latents!(math, model, lambda_hat, source)
        stochtree_cloglog_cutpoints!(math, model, lambda_hat, shape, rate, 0.0, source)
        _cloglog_seg!(math, model)
        for i in 1:n
            y_hat[i, sweep] = state.forest_prediction[i] * 1.0 + 0.0
        end
        cutpoints[:, sweep] = model.gamma
        return callback === nothing || callback(sweep, state)
    end
    if num_gfr > 0
        presort = StochTreePresort(state.X)
        for sweep in 1:num_gfr
            begin_block!(source)
            for j in 1:m
                _stochtree_cloglog_gfr_tree_update!(
                    profile, config, gfr, state, presort, j,
                    source
                )
            end
            gibbs!(sweep)
        end
        if num_mcmc > 0
            stochtree_warm_start!(state)
            state.residual .= labels
            fill!(model.Z, 0.0)
            copyto!(model.lambda_minus, state.forest_prediction)
            _cloglog_seg!(math, model)
        end
    end
    for sweep in 1:num_mcmc
        begin_block!(source)
        for j in 1:m
            stochtree_cloglog_tree_update!(profile, config, state, j, source)
        end
        gibbs!(num_gfr + sweep)
    end
    return StochTreeCloglogChain(state, num_gfr, K, min_label, y_hat, cutpoints)
end
