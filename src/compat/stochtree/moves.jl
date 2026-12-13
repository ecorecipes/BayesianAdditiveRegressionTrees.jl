# The grow and prune moves of StochTree 0.4.5's MCMC tree sampler and the
# update of one tree.
#
# PORTED FILE. Translated from
#
#   StochTree, https://github.com/StochasticTree/stochtree
#   tag v0.4.5, commit 1c289728d3410b6c97f2991a9c8e3a4b6ae3325b
#   files include/stochtree/tree_sampler.h (`MCMCSampleTreeOneIter`,
#   `MCMCGrowTreeOneIter`, `MCMCPruneTreeOneIter`, `UpdateMeanModelTree` and
#   the body of the loop of `MCMCSampleOneIter`) and src/leaf_model.cpp
#   (`GaussianConstantLeafModel::SampleLeafParameters`); the leaf models of
#   milestone M7 enter through leaf_models.jl
#   Copyright (c) 2023-2025 stochtree authors, MIT License
#
# The upstream notice is reproduced in THIRD_PARTY_NOTICES.md and the
# provenance record is design note provenance/stochtree-gaussian-mcmc-port.
#
# The order of the statements below is the order in which the engine draws
# random variates and calls `log` and `pow`. Do not reorder them: the parity
# tests replay the engine's variates one by one.

"Outcomes of one tree update, as recorded in a [`StochTreeTreeTrace`](@ref)."
const STOCHTREE_OUTCOMES = (
    :grow_max_depth, :grow_constant_feature, :grow_min_leaf,
    :grow_rejected, :grow_accepted, :prune_rejected, :prune_accepted,
)

"""
    StochTreeTreeTrace

What one tree update did. `outcome` indexes [`STOCHTREE_OUTCOMES`](@ref):

1. `grow_max_depth`: the chosen leaf is at the depth limit. No further
   variate is drawn.
2. `grow_constant_feature`: the interval for the threshold is empty. The
   engine returns at once.
3. `grow_min_leaf`: a child would be smaller than `min_samples_leaf`. No
   acceptance variate is drawn.
4. `grow_rejected`, 5. `grow_accepted`, 6. `prune_rejected`,
7. `prune_accepted`: a Metropolis-Hastings decision was made.

`node` is the engine's number of the chosen leaf or leaf parent; `variable`
is zero-based as in the engine, `-1` where none was drawn; `left_n` and
`right_n` are the child counts. Fields that a path does not reach are `NaN`
or `-1`. `log_mh` is the log acceptance ratio after it is capped at zero and
`log_u` the log of the acceptance uniform.
"""
struct StochTreeTreeTrace
    outcome::Int8
    prob_grow::Float64
    node::Int32
    depth::Int32
    variable::Int32
    var_min::Float64
    var_max::Float64
    split_value::Float64
    left_n::Int32
    right_n::Int32
    split_log_ml::Float64
    no_split_log_ml::Float64
    log_mh::Float64
    log_u::Float64
    accepted::Bool
end

@inline _grow_trace(
    outcome, prob_grow, node, depth; variable = -1, var_min = NaN,
    var_max = NaN, split_value = NaN, left_n = -1, right_n = -1, split_log_ml = NaN,
    no_split_log_ml = NaN, log_mh = NaN, log_u = NaN, accepted = false
) =
    StochTreeTreeTrace(
    Int8(outcome), prob_grow, Int32(node), Int32(depth), Int32(variable),
    var_min, var_max, split_value, Int32(left_n), Int32(right_n), split_log_ml,
    no_split_log_ml, log_mh, log_u, accepted
)

# The engine's depth prior: the probability that a node at `depth` splits.
@inline _split_probability(profile::StochTree, config::StochTreeConfig, depth_plus_one::Int) =
    config.alpha * strict_pow(profile.math, Float64(depth_plus_one), -config.beta)

function _stochtree_grow!(
        profile::StochTree, config::StochTreeConfig, t::StochTreeTree,
        X::Matrix{Float64}, residual::Vector{Float64}, weights::Vector{Float64},
        sigma2::Float64, tau::Float64, prob_grow_old::Float64, source::VariateSource,
        model::StochTreeLeafModel
    )
    num_leaves = length(t.leaves)
    leaf = t.leaves[_stochtree_discrete(source, fill(1.0 / num_leaves, num_leaves)) + 1]
    leaf_depth = Int(t.tree.depth[leaf])
    engine_leaf = t.engine_id[leaf]
    if leaf_depth >= config.max_depth && config.max_depth != -1
        return _grow_trace(1, prob_grow_old, engine_leaf, leaf_depth)
    end

    variable = _stochtree_discrete(source, weights) + 1
    range = _node_range(t, leaf)
    var_min, var_max = stochtree_split_range(X, t.indices, range, variable)
    if var_max <= var_min
        return _grow_trace(
            2, prob_grow_old, engine_leaf, leaf_depth;
            variable = variable - 1, var_min, var_max
        )
    end
    split_value = stochtree_split_point(draw_uniform(source), var_min, var_max)

    node_stat, left_stat, right_stat =
        stochtree_split_stats(model, residual, X, t.indices, range, variable, split_value)
    left_log_ml = stochtree_log_marginal(profile, model, tau, left_stat, sigma2)
    right_log_ml = stochtree_log_marginal(profile, model, tau, right_stat, sigma2)
    split_log_ml = left_log_ml + right_log_ml
    no_split_log_ml = stochtree_log_marginal(profile, model, tau, node_stat, sigma2)
    left_n, right_n = left_stat.n, right_stat.n

    if !(left_n >= config.min_samples_leaf && right_n >= config.min_samples_leaf)
        return _grow_trace(
            3, prob_grow_old, engine_leaf, leaf_depth;
            variable = variable - 1, var_min, var_max, split_value, left_n, right_n,
            split_log_ml, no_split_log_ml
        )
    end

    pg = _split_probability(profile, config, 1 + leaf_depth)
    pgl = _split_probability(profile, config, 1 + leaf_depth + 1)
    pgr = _split_probability(profile, config, 1 + leaf_depth + 1)

    non_constant =
        stochtree_children_nonconstant(X, t.indices, range, variable, split_value)
    left_check = left_n >= 2 * config.min_samples_leaf
    right_check = right_n >= 2 * config.min_samples_leaf
    prob_prune_new = (non_constant && (left_check || right_check)) ? 0.5 : 1.0

    num_leaf_parents = length(t.leaf_parents)
    p_leaf = 1 / Float64(num_leaves)
    p_leaf_parent = 1 / Float64(num_leaf_parents + 1)

    math = profile.math
    log_mh = strict_log(math, pg) + strict_log(math, 1 - pgl) + strict_log(math, 1 - pgr) -
        strict_log(math, 1 - pg) + strict_log(math, prob_prune_new) +
        strict_log(math, p_leaf_parent) - strict_log(math, prob_grow_old) -
        strict_log(math, p_leaf) - no_split_log_ml + split_log_ml
    log_mh > 0 && (log_mh = 0.0)

    log_u = strict_log(math, draw_uniform(source))
    accepted = log_u <= log_mh
    accepted && stochtree_expand!(t, leaf, variable, split_value, X)
    return _grow_trace(
        accepted ? 5 : 4, prob_grow_old, engine_leaf, leaf_depth;
        variable = variable - 1, var_min, var_max, split_value, left_n, right_n,
        split_log_ml, no_split_log_ml, log_mh, log_u, accepted
    )
end

function _stochtree_prune!(
        profile::StochTree, config::StochTreeConfig, t::StochTreeTree,
        X::Matrix{Float64}, residual::Vector{Float64}, sigma2::Float64, tau::Float64,
        prob_grow_old::Float64, source::VariateSource, model::StochTreeLeafModel
    )
    num_leaves = length(t.leaves)
    num_leaf_parents = length(t.leaf_parents)
    node = t.leaf_parents[
        _stochtree_discrete(
            source,
            fill(1.0 / num_leaf_parents, num_leaf_parents)
        ) + 1,
    ]
    depth = Int(t.tree.depth[node])
    left, right = t.tree.left[node], t.tree.right[node]

    left_stat = stochtree_node_stats(model, residual, t.indices, _node_range(t, left))
    right_stat = stochtree_node_stats(model, residual, t.indices, _node_range(t, right))
    node_stat = stochtree_node_stats(model, residual, t.indices, _node_range(t, node))
    left_log_ml = stochtree_log_marginal(profile, model, tau, left_stat, sigma2)
    right_log_ml = stochtree_log_marginal(profile, model, tau, right_stat, sigma2)
    split_log_ml = left_log_ml + right_log_ml
    no_split_log_ml = stochtree_log_marginal(profile, model, tau, node_stat, sigma2)

    pg = _split_probability(profile, config, 1 + depth)
    pgl = _split_probability(profile, config, 1 + depth + 1)
    pgr = _split_probability(profile, config, 1 + depth + 1)

    # The engine asks whether it has ever allocated more than one node slot,
    # which is always so for a tree that can be pruned; it does not ask
    # whether the tree left after the prune can be pruned again.
    prob_grow_new = _engine_slots(t) > 1 ? 0.5 : 1.0

    non_constant_left = stochtree_node_nonconstant(X, t.indices, _node_range(t, left))
    non_constant_right = stochtree_node_nonconstant(X, t.indices, _node_range(t, right))
    prob_prune_old = (non_constant_left && non_constant_right) ? 0.5 : 1.0

    p_leaf = 1 / Float64(num_leaves - 1)
    p_leaf_parent = 1 / Float64(num_leaf_parents)

    math = profile.math
    log_mh = strict_log(math, 1 - pg) - strict_log(math, pg) - strict_log(math, 1 - pgl) -
        strict_log(math, 1 - pgr) + strict_log(math, prob_prune_old) +
        strict_log(math, p_leaf) - strict_log(math, prob_grow_new) -
        strict_log(math, p_leaf_parent) + no_split_log_ml - split_log_ml
    log_mh > 0 && (log_mh = 0.0)

    log_u = strict_log(math, draw_uniform(source))
    accepted = log_u <= log_mh
    trace = StochTreeTreeTrace(
        Int8(accepted ? 7 : 6), prob_grow_old, t.engine_id[node],
        Int32(depth), Int32(t.tree.variable[node] - 1), NaN, NaN, t.threshold[node],
        Int32(left_stat.n), Int32(right_stat.n), split_log_ml, no_split_log_ml, log_mh, log_u,
        accepted
    )
    accepted && stochtree_collapse!(t, node)
    return trace
end

"""
    StochTreeInvalidState(message)

Thrown where the engine would stop with a fatal error: a tree that can
neither grow nor be pruned.
"""
struct StochTreeInvalidState <: Exception
    message::String
end
Base.showerror(io::IO, err::StochTreeInvalidState) =
    print(io, "StochTreeInvalidState: ", err.message)

"""
    stochtree_tree_update!(profile, config, t, X, residual, tree_prediction,
                           forest_prediction, weights, sigma2, tau, source;
                           model = StochTreeConstantLeaf())

One update of one tree, as the engine performs it, returning a
[`StochTreeTreeTrace`](@ref):

1. add the tree's stored predictions back to `residual`;
2. choose grow or prune (one uniform, even when only one is possible) and
   attempt it;
3. draw a value for every leaf, in the order of the leaf list;
4. store the new predictions, add their change to `forest_prediction`, and
   subtract them from `residual`.

A grow is possible when some leaf holds more than `2 * min_samples_leaf`
observations and a prune when the tree is not a single node. `tree_prediction`
is that tree's prediction per observation. `model` is the
[`StochTreeLeafModel`](@ref); for multivariate leaf regression `tau` is not
used (the prior covariance is the model's).
"""
function stochtree_tree_update!(
        profile::StochTree, config::StochTreeConfig,
        t::StochTreeTree, X::Matrix{Float64}, residual::Vector{Float64},
        tree_prediction::AbstractVector{Float64}, forest_prediction::Vector{Float64},
        weights::Vector{Float64}, sigma2::Float64, tau::Float64, source::VariateSource;
        model::StochTreeLeafModel = StochTreeConstantLeaf()
    )
    for i in eachindex(residual)
        residual[i] = residual[i] + tree_prediction[i]
    end

    grow_possible = false
    for leaf in t.leaves
        if t.count[leaf] > 2 * config.min_samples_leaf
            grow_possible = true
            break
        end
    end
    prune_possible = length(t.leaves) > 1
    (grow_possible || prune_possible) || throw(
        StochTreeInvalidState(
            "neither grow nor prune is possible: the tree is a single node holding " *
                "$(t.count[ROOT_NODE]) observations and min_samples_leaf is $(config.min_samples_leaf)"
        )
    )
    prob_grow = grow_possible ? (prune_possible ? 0.5 : 1.0) : 0.0
    step = _stochtree_discrete(source, [prob_grow, 1.0 - prob_grow])
    trace = step == 0 ?
        _stochtree_grow!(
            profile, config, t, X, residual, weights, sigma2, tau, prob_grow,
            source, model
        ) :
        _stochtree_prune!(
            profile, config, t, X, residual, sigma2, tau, prob_grow, source,
            model
        )

    _stochtree_draw_leaves!(t, model, residual, tau, sigma2, source)
    _stochtree_update_predictions!(t, model, residual, tree_prediction, forest_prediction)
    return trace
end
