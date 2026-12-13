# StochTree 0.4.5's learned variance forest (heteroskedastic BART) in the
# StochTree profile.
#
# PORTED FILE. Translated from
#
#   StochTree, https://github.com/StochasticTree/stochtree
#   tag v0.4.5, commit 1c289728d3410b6c97f2991a9c8e3a4b6ae3325b
#   files include/stochtree/leaf_model.h (LogLinearVarianceSuffStat,
#   GaussianConstantSuffStat with variance weights), src/leaf_model.cpp
#   (LogLinearVarianceLeafModel), include/stochtree/tree_sampler.h
#   (UpdateVarModelTree, AdjustStateBeforeTreeSampling,
#   AdjustStateAfterTreeSampling, MCMCSampleOneIter), src/forest.cpp
#   (initialize_forest_model_active_forest_cpp for the log-linear model),
#   src/partition_tracker.cpp (UpdateSampleTrackersResidualInternalNoBasis
#   for a variance model), include/stochtree/data.h (variance weights) and
#   R/bart.R (the variance-forest defaults, calibration, reset and outputs)
#   Copyright (c) 2023-2025 stochtree authors, MIT License
#
# The upstream notice is reproduced in THIRD_PARTY_NOTICES.md and the
# provenance record is design note provenance/stochtree-variance-forest-port.

"""
    StochTreeVarianceForestConfig(num_trees; alpha = 0.95, beta = 2.0,
        min_samples_leaf = 5, max_depth = 10, leaf_prior_calibration = 1.5,
        shape = nothing, scale = nothing)

The variance forest of `bart(..., variance_forest_params = list(num_trees =
num_trees, ...))`: the log of the conditional variance is a sum of
`num_trees` trees whose leaves have a log-inverse-gamma prior with `shape`
and `scale`, by default calibrated as `num_trees / c^2 + 0.5` and
`num_trees / c^2` with `c = leaf_prior_calibration`. The forest starts with
every leaf at `log(v) / num_trees`, `v` the variance of the standardized
response.
"""
struct StochTreeVarianceForestConfig
    num_trees::Int
    alpha::Float64
    beta::Float64
    min_samples_leaf::Int
    max_depth::Int
    shape::Float64
    scale::Float64
end

function StochTreeVarianceForestConfig(
        num_trees::Integer; alpha::Real = 0.95,
        beta::Real = 2.0, min_samples_leaf::Integer = 5, max_depth::Integer = 10,
        leaf_prior_calibration::Real = 1.5, shape = nothing, scale = nothing
    )
    num_trees >= 1 || throw(ArgumentError("num_trees must be at least 1, got $num_trees"))
    a0 = Float64(leaf_prior_calibration)
    a = shape === nothing ? num_trees / (a0^2) + 0.5 : Float64(shape)
    b = scale === nothing ? num_trees / (a0^2) : Float64(scale)
    (a > 0 && b > 0) || throw(ArgumentError("the leaf prior's shape and scale must be positive"))
    return StochTreeVarianceForestConfig(
        num_trees, alpha, beta, min_samples_leaf, max_depth,
        a, b
    )
end

_variance_tree_config(c::StochTreeVarianceForestConfig) = StochTreeConfig(
    num_trees = c.num_trees, alpha = c.alpha, beta = c.beta,
    min_samples_leaf = c.min_samples_leaf, max_depth = c.max_depth,
    sample_sigma2_global = false, sample_sigma2_leaf = false
)

"""
    StochTreeWeightedLeaf(var_weights)

Constant leaves of the mean forest when a variance forest is present: the
engine's `GaussianConstantSuffStat` with variance weights, whose statistics
are `sum(1 / w)` and `sum(r / w)` over a node, `w` the observation's current
variance weight (the exponential of the variance forest's prediction, held
in `var_weights` and updated in place by the variance forest).
"""
struct StochTreeWeightedLeaf <: StochTreeLeafModel
    var_weights::Vector{Float64}
end

leaf_dimension(::StochTreeWeightedLeaf) = 1

@inline function _stochtree_add(model::StochTreeWeightedLeaf, n, w, s, y, i)
    v = model.var_weights[i]
    return (n + 1, w + 1 / v, s + y / v)
end

function stochtree_node_stats(
        model::StochTreeWeightedLeaf,
        residual::AbstractVector{Float64}, indices::AbstractVector{<:Integer},
        range::AbstractUnitRange{<:Integer}
    )
    n = 0
    w = 0.0
    s = 0.0
    for position in range
        i = indices[position]
        n, w, s = _stochtree_add(model, n, w, s, residual[i], i)
    end
    return StochTreeSuffStat(n, w, s)
end

function stochtree_split_stats(
        model::StochTreeWeightedLeaf,
        residual::AbstractVector{Float64}, X::AbstractMatrix{Float64},
        indices::AbstractVector{<:Integer}, range::AbstractUnitRange{<:Integer},
        variable::Integer, threshold::Float64
    )
    n = nl = nr = 0
    w = wl = wr = 0.0
    s = sl = sr = 0.0
    for position in range
        i = indices[position]
        y = residual[i]
        n, w, s = _stochtree_add(model, n, w, s, y, i)
        if X[i, variable] <= threshold
            nl, wl, sl = _stochtree_add(model, nl, wl, sl, y, i)
        else
            nr, wr, sr = _stochtree_add(model, nr, wr, sr, y, i)
        end
    end
    return (
        StochTreeSuffStat(n, w, s), StochTreeSuffStat(nl, wl, sl),
        StochTreeSuffStat(nr, wr, sr),
    )
end

stochtree_log_marginal(
    profile::StochTree, ::StochTreeWeightedLeaf, tau::Float64,
    stat::StochTreeSuffStat, sigma2::Float64
) =
    stochtree_log_marginal(profile, tau, stat, sigma2)

function _stochtree_draw_leaves!(
        t::StochTreeTree, model::StochTreeWeightedLeaf,
        residual::Vector{Float64}, tau::Float64, sigma2::Float64, source::VariateSource
    )
    for leaf in t.leaves
        stat = stochtree_node_stats(model, residual, t.indices, _node_range(t, leaf))
        mean, variance = stochtree_leaf_posterior(tau, stat, sigma2)
        t.tree.value[leaf] = stochtree_leaf_draw(mean, variance, draw_standard_normal(source))
    end
    return t
end

@inline _stochtree_leaf_prediction(t::StochTreeTree, ::StochTreeWeightedLeaf, leaf, i) =
    t.tree.value[leaf]

"""
    StochTreeVarianceStat

The engine's `LogLinearVarianceSuffStat` of a node: the count `n` and
`sum_ei`, the sum over the node of `exp(log(r^2) - g + g_t)`, with `r` the
mean model's residual, `g` the variance forest's prediction and `g_t` the
updated tree's, accumulated in the order of the observations.
"""
struct StochTreeVarianceStat
    n::Int
    sum_ei::Float64
end

"""
    StochTreeVarianceLeaf

The leaf model of the variance forest (`LogLinearVarianceLeafModel`): shape
`a` and scale `b` of the leaves' prior, and the forest's tracker (its
prediction, the per-tree predictions and the index of the tree being
updated), which the sufficient statistics read.
"""
mutable struct StochTreeVarianceLeaf <: StochTreeLeafModel
    const a::Float64
    const b::Float64
    const math::MathProvider
    const forest_prediction::Vector{Float64}
    const tree_prediction::Matrix{Float64}
    tree::Int
end

leaf_dimension(::StochTreeVarianceLeaf) = 1

@inline _variance_term(model::StochTreeVarianceLeaf, residual, i) =
    strict_exp(
    model.math, strict_log(model.math, residual[i] * residual[i]) -
        model.forest_prediction[i] + model.tree_prediction[i, model.tree]
)

function stochtree_node_stats(
        model::StochTreeVarianceLeaf,
        residual::AbstractVector{Float64}, indices::AbstractVector{<:Integer},
        range::AbstractUnitRange{<:Integer}
    )
    n = 0
    s = 0.0
    for position in range
        n += 1
        s += _variance_term(model, residual, indices[position])
    end
    return StochTreeVarianceStat(n, s)
end

function stochtree_split_stats(
        model::StochTreeVarianceLeaf,
        residual::AbstractVector{Float64}, X::AbstractMatrix{Float64},
        indices::AbstractVector{<:Integer}, range::AbstractUnitRange{<:Integer},
        variable::Integer, threshold::Float64
    )
    n = nl = nr = 0
    s = sl = sr = 0.0
    for position in range
        i = indices[position]
        e = _variance_term(model, residual, i)
        n += 1
        s += e
        if X[i, variable] <= threshold
            nl += 1
            sl += e
        else
            nr += 1
            sr += e
        end
    end
    return (
        StochTreeVarianceStat(n, s), StochTreeVarianceStat(nl, sl),
        StochTreeVarianceStat(nr, sr),
    )
end

"""
    stochtree_log_marginal(profile, model::StochTreeVarianceLeaf, tau, stat, sigma2)

The engine's log marginal likelihood of a node of the variance forest:
`a log b - lgamma(a) + lgamma(a + n/2) - (a + n/2) log(b + (sum_ei / 2) / sigma2)`.
`lgamma` is Julia's (`SpecialFunctions.loggamma`), not Boost's; it enters
only the acceptance comparison (divergence `variance_forest_lgamma`).
"""
function stochtree_log_marginal(
        profile::StochTree, model::StochTreeVarianceLeaf, ::Float64,
        stat::StochTreeVarianceStat, sigma2::Float64
    )
    a, b = model.a, model.b
    prior_terms = a * strict_log(profile.math, b) - _parent_loggamma(a)
    a_term = a + 0.5 * stat.n
    b_term = b + ((0.5 * stat.sum_ei) / sigma2)
    log_b_term = strict_log(profile.math, b_term)
    lgamma_a_term = _parent_loggamma(a_term)
    resid_term = a_term * log_b_term
    return prior_terms + lgamma_a_term - resid_term
end

_parent_loggamma(x::Float64) = Float64(_loggamma(x))

function _stochtree_draw_leaves!(
        t::StochTreeTree, model::StochTreeVarianceLeaf,
        residual::Vector{Float64}, ::Float64, sigma2::Float64, source::VariateSource
    )
    for leaf in t.leaves
        stat = stochtree_node_stats(model, residual, t.indices, _node_range(t, leaf))
        shape = model.a + 0.5 * stat.n
        rate = model.b + (0.5 * stat.sum_ei) / sigma2
        t.tree.value[leaf] = -strict_log(model.math, draw_gamma(source, shape, 1.0) / rate)
    end
    return t
end

"""
    StochTreeVarianceForest

The variance forest's state: its `trees`, per-tree and summed predictions
(the engine's tracker, on the log scale), the leaf `model`, the forest's
tree-prior configuration, its variable weights, and the variance weights
`var_weights` (the exponential of the prediction, as the engine keeps them,
shared with the mean forest's [`StochTreeWeightedLeaf`](@ref)). `init` is the
starting variance.
"""
struct StochTreeVarianceForest
    trees::Vector{StochTreeTree}
    tree_prediction::Matrix{Float64}
    forest_prediction::Vector{Float64}
    var_weights::Vector{Float64}
    model::StochTreeVarianceLeaf
    config::StochTreeConfig
    weights::Vector{Float64}
    init::Float64
end

"""
    stochtree_variance_forest(profile, vconfig, calibration, n, p)

The variance forest after the engine's initialization: every tree a root
with value `log(v) / m` (`v = calibration.sigma2_init`, the engine's
`variance_forest_init`), the tracker's predictions from those roots, and
every variance weight equal to `v` itself.
"""
function stochtree_variance_forest(
        profile::StochTree, vconfig::StochTreeVarianceForestConfig,
        calibration::StochTreeCalibration, n::Integer, p::Integer
    )
    m = vconfig.num_trees
    init = calibration.sigma2_init
    leaf_value = strict_log(profile.math, init) / Float64(m)
    trees = StochTreeTree[StochTreeTree(n) for _ in 1:m]
    foreach(t -> t.tree.value[ROOT_NODE] = leaf_value, trees)
    tree_prediction = fill(leaf_value, n, m)
    forest_prediction = Vector{Float64}(undef, n)
    for i in 1:n
        total = 0.0
        for _ in 1:m
            total += leaf_value
        end
        forest_prediction[i] = total
    end
    var_weights = fill(init, n)
    model = StochTreeVarianceLeaf(
        vconfig.shape, vconfig.scale, profile.math,
        forest_prediction, tree_prediction, 1
    )
    return StochTreeVarianceForest(
        trees, tree_prediction, forest_prediction, var_weights,
        model, _variance_tree_config(vconfig), fill(1 / p, p), init
    )
end

"""
    stochtree_variance_root_reset!(profile, forest)

What `bart()` does to the variance forest before an MCMC chain without
grow-from-root sweeps: the roots are set to `log(v) / m` again and the
tracker is rebuilt, which for every observation and tree in turn replaces the
variance weight `w` by `exp(log(w) + new - old)`.
"""
function stochtree_variance_root_reset!(profile::StochTree, forest::StochTreeVarianceForest)
    m = length(forest.trees)
    leaf_value = strict_log(profile.math, forest.init) / Float64(m)
    foreach(t -> t.tree.value[ROOT_NODE] = leaf_value, forest.trees)
    math = profile.math
    for i in eachindex(forest.var_weights)
        total = 0.0
        for j in 1:m
            old = forest.tree_prediction[i, j]
            new = forest.trees[j].tree.value[ROOT_NODE]
            forest.var_weights[i] = strict_exp(
                math,
                strict_log(math, forest.var_weights[i]) + new - old
            )
            forest.tree_prediction[i, j] = new
            total += new
        end
        forest.forest_prediction[i] = total
    end
    return forest
end

"""
    stochtree_variance_tree_update!(profile, forest, j, X, residual, sigma2, source)

One update of tree `j` of the variance forest, as `MCMCSampleOneIter` makes
it with a log-linear leaf model: every variance weight `w` loses the tree's
prediction (`exp(log(w) - g_t)`), the grow or prune step and the leaf draws
use the node statistics of [`StochTreeVarianceStat`](@ref), and then, in the
order of the observations, the tracker takes the new prediction and the
weight becomes `exp(log(w) + g_t)`. The residual is not changed.
"""
function stochtree_variance_tree_update!(
        profile::StochTree, forest::StochTreeVarianceForest,
        j::Integer, X::Matrix{Float64}, residual::Vector{Float64}, sigma2::Float64,
        source::VariateSource
    )
    math = profile.math
    t = forest.trees[j]
    config = forest.config
    model = forest.model
    model.tree = j
    w = forest.var_weights
    for i in eachindex(w)
        w[i] = strict_exp(math, strict_log(math, w[i]) - forest.tree_prediction[i, j])
    end
    grow_possible = any(leaf -> t.count[leaf] > 2 * config.min_samples_leaf, t.leaves)
    prune_possible = length(t.leaves) > 1
    (grow_possible || prune_possible) || throw(
        StochTreeInvalidState(
            "neither grow nor prune is possible in a tree of the variance forest"
        )
    )
    prob_grow = grow_possible ? (prune_possible ? 0.5 : 1.0) : 0.0
    step = _stochtree_discrete(source, [prob_grow, 1.0 - prob_grow])
    trace = step == 0 ?
        _stochtree_grow!(
            profile, config, t, X, residual, forest.weights, sigma2, NaN,
            prob_grow, source, model
        ) :
        _stochtree_prune!(
            profile, config, t, X, residual, sigma2, NaN, prob_grow, source,
            model
        )
    _stochtree_draw_leaves!(t, model, residual, NaN, sigma2, source)
    leaf_of = Vector{Int}(undef, length(w))
    for leaf in t.leaves, position in _node_range(t, leaf)
        leaf_of[t.indices[position]] = leaf
    end
    for i in eachindex(w)
        value = t.tree.value[leaf_of[i]]
        previous_tree = forest.tree_prediction[i, j]
        previous = forest.forest_prediction[i]
        delta = value - previous_tree
        forest.tree_prediction[i, j] = value
        forest.forest_prediction[i] = previous + delta
        w[i] = strict_exp(math, strict_log(math, w[i]) + value)
    end
    return trace
end

"""
    stochtree_variance_sweep!(profile, forest, X, residual, sigma2, source)

One sweep of the variance forest: a new leaf model (an empty normal cache),
then [`stochtree_variance_tree_update!`](@ref) for every tree in turn.
Returns the tree traces.
"""
function stochtree_variance_sweep!(
        profile::StochTree, forest::StochTreeVarianceForest,
        X::Matrix{Float64}, residual::Vector{Float64}, sigma2::Float64, source::VariateSource
    )
    begin_block!(source)
    return StochTreeTreeTrace[
        stochtree_variance_tree_update!(
            profile, forest, j, X, residual,
            sigma2, source
        ) for j in eachindex(forest.trees)
    ]
end
