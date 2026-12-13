# The grow-from-root (GFR, "XBART") tree sampler of StochTree 0.4.5 for the
# Gaussian constant-leaf model, and the warm start of its MCMC sampler from
# the last grow-from-root forest.
#
# PORTED FILE. The sampler logic below is translated from
#
#   StochTree, https://github.com/StochasticTree/stochtree
#   tag v0.4.5, commit 1c289728d3410b6c97f2991a9c8e3a4b6ae3325b
#   files include/stochtree/tree_sampler.h (`SampleSplitRule`,
#   `GFRSampleTreeOneIter`, `GFRSampleOneIter`), src/cutpoint_candidates.cpp
#   (`FeatureCutpointGrid::CalculateStridesNumeric`,
#   `EnumerateNumericCutpointsDeduplication`, `ScanNumericCutpoints`),
#   include/stochtree/distributions.h (`sample_discrete_stateless`),
#   include/stochtree/leaf_model.h (`AccumulateCutpointBinSuffStat`,
#   `GaussianConstantSuffStat::SubtractSuffStat`) and R/bart.R (the
#   grow-from-root loop of `bart` and the reset of the forest before its MCMC
#   chain)
#   Copyright (c) 2023-2025 stochtree authors, MIT License
#
# The upstream notice is reproduced in THIRD_PARTY_NOTICES.md and the
# provenance record is design note provenance/stochtree-gfr-port.
#
# WRITTEN INDEPENDENTLY, as decision 0014 requires: the presorted index
# structure (`StochTreePresort` and the per-tree copy partitioned at every
# split) is not a translation of include/stochtree/partition_tracker.h, which
# is one of the headers derived from Apache-2.0 projects. What the profile
# needs from it are three behaviours, established by reading that header for
# semantics and confirmed against the instrumented engine's records: each
# predictor's observations are sorted once by a stable sort on `<`; a split
# partitions every predictor's sorted range of the node stably (left, then
# right) at the node's own position; and the reset of the forest before the
# MCMC chain rebuilds each tree's observation order from scratch, which gives
# the order the grow-from-root sweep left (see `stochtree_warm_start!`).
#
# The order of the statements is the order in which the engine draws random
# variates and calls log, pow and exp. Do not reorder them.

"""
    STOCHTREE_KEPSILON

The engine's `kEpsilon`, declared as the `float` literal `1e-15f` and so
equal to `Float64(1f-15)`, not to `1e-15`. It is the tolerance below which
two predictor values count as equal and a variable weight as zero.
"""
const STOCHTREE_KEPSILON = Float64(1.0f-15)

"""
    StochTreeGFRConfig(; cutpoint_grid_size = 100, num_features_subsample = nothing)

The options of StochTree's `bart()` that only the grow-from-root sampler
reads, with the engine's defaults. `cutpoint_grid_size` caps the number of
candidate cutpoints per predictor in a node (see
[`stochtree_cutpoint_strides`](@ref)). `num_features_subsample` must be
`nothing` (the engine's default, every predictor): the subsampling of
predictors per tree is not covered by the profile and any other value is an
error.
"""
struct StochTreeGFRConfig
    cutpoint_grid_size::Int
    function StochTreeGFRConfig(;
            cutpoint_grid_size::Integer = 100,
            num_features_subsample = nothing
        )
        cutpoint_grid_size >= 1 || throw(
            ArgumentError(
                "cutpoint_grid_size must be at least 1, got $cutpoint_grid_size"
            )
        )
        num_features_subsample === nothing || throw(
            ArgumentError(
                "the StochTree profile covers num_features_subsample = NULL (every predictor) " *
                    "only, got $(repr(num_features_subsample))"
            )
        )
        return new(Int(cutpoint_grid_size))
    end
end

"""
    StochTreePresort(X)

For every predictor, the observations (one-based) in increasing order of
that predictor, sorted once by a stable sort that compares with `<`. Ties
keep the order of the observations, and `-0.0` and `+0.0` count as equal.
"""
struct StochTreePresort
    order::Matrix{Int32}
end

function StochTreePresort(X::AbstractMatrix{Float64})
    n, p = size(X)
    order = Matrix{Int32}(undef, n, p)
    for j in 1:p
        column = view(X, :, j)
        order[:, j] = sortperm(
            collect(Int32(1):Int32(n)); alg = Base.Sort.MergeSort,
            by = i -> column[i], lt = <
        )
    end
    return StochTreePresort(order)
end

"""
    stochtree_cutpoint_strides(X, sorted, range, variable, cutpoint_grid_size)

The candidate cutpoints of a numeric predictor in one node: the node's
observations in increasing order of `variable` are `sorted[range]`, and they
are cut into consecutive bins. Returns `(begins, lengths, values)`: the first
position (in `sorted`, one-based) and length of each bin, and the largest
value of the predictor in it. A split at bin `k` sends bins `1:k` left.

With at most `cutpoint_grid_size` observations a bin is a run of values
that differ by at most [`STOCHTREE_KEPSILON`](@ref) from their neighbour.
With more, the engine thins: a bin ends after exactly
`div(node size, cutpoint_grid_size)` observations, computed in integer
arithmetic, and only where the next value differs. Once a bin has passed
that length without such a place it never ends, and the rest of the node is
one bin (see the divergence register). A node of one observation, or whose
values span less than `STOCHTREE_KEPSILON`, is one bin.
"""
function stochtree_cutpoint_strides(
        X::AbstractMatrix{Float64}, sorted::AbstractVector{<:Integer},
        range::AbstractUnitRange{<:Integer}, variable::Integer, cutpoint_grid_size::Integer
    )
    begins = Int[]
    lengths = Int[]
    values = Float64[]
    node_begin = first(range)
    node_end = last(range) + 1
    node_size = length(range)
    value_at(position) = X[sorted[position], variable]
    if node_size == 1
        push!(begins, node_begin)
        push!(lengths, 1)
        push!(values, value_at(node_begin))
        return (begins, lengths, values)
    end
    first_value = value_at(node_begin)
    last_value = value_at(node_end - 1)
    if abs(last_value - first_value) < STOCHTREE_KEPSILON
        push!(begins, node_begin)
        push!(lengths, node_size)
        push!(values, first_value)
        return (begins, lengths, values)
    end
    thin = node_size > cutpoint_grid_size
    # `node_size / cutpoint_grid_size_` of two integers in the engine.
    step_size = Float64(div(node_size, cutpoint_grid_size))
    stride_begin = node_begin
    stride_length = 0
    for position in node_begin:(node_end - 1)
        current = value_at(position)
        stride_length += 1
        if position == node_end - 1
            push!(begins, stride_begin)
            push!(lengths, stride_length)
            push!(values, current)
        else
            next = value_at(position + 1)
            complete = abs(next - current) > STOCHTREE_KEPSILON
            if thin
                complete = (stride_length <= step_size) && (stride_length + 1 > step_size) &&
                    complete
            end
            if complete
                push!(begins, stride_begin)
                push!(lengths, stride_length)
                push!(values, current)
                stride_begin += stride_length
                stride_length = 0
            end
        end
    end
    return (begins, lengths, values)
end

"""
    stochtree_discrete_stateless(source, weights, total = sequential sum)

The engine's draw from unnormalized `weights` by inversion: one uniform `u`,
then the first zero-based index at which the running sum of the weights
exceeds `u * total`, or the last index if none does.
"""
function stochtree_discrete_stateless(
        source::VariateSource, weights::AbstractVector{Float64},
        total::Float64 = strict_sum(weights)
    )
    u = draw_uniform(source) * total
    running = 0.0
    for i in eachindex(weights)
        running += weights[i]
        running > u && return i - 1
    end
    return length(weights) - 1
end

# `std::max(a, b)`.
@inline _cxx_max(a::Float64, b::Float64) = (a < b) ? b : a

"Outcomes of one grow-from-root node visit, as recorded in a [`StochTreeGFRNodeTrace`](@ref)."
const STOCHTREE_GFR_OUTCOMES = (:depth_limit, :no_split, :split)

"""
    StochTreeGFRNodeTrace

What the grow-from-root sampler did at one node. `outcome` is zero-based in
[`STOCHTREE_GFR_OUTCOMES`](@ref): 0, the node is at the depth limit and no
variate is drawn; 1, "no split" was drawn; 2, a split was drawn. `node` is the
engine's node number, `feature` is zero-based with `p` meaning "no split",
`cutpoint` is the zero-based position of the chosen candidate among those of
the feature, and `node_begin`, `node_end` are the zero-based range of the
node's observations. Fields a path does not reach are `NaN` or `-1`.
"""
struct StochTreeGFRNodeTrace
    node::Int32
    depth::Int32
    outcome::Int8
    valid_cutpoints::Int
    no_split_log_ml::Float64
    prior_adjustment::Float64
    largest_log_weight::Float64
    feature::Int32
    cutpoint::Int32
    split_value::Float64
    left_n::Int32
    node_begin::Int32
    node_end::Int32
end

# Stable partition of `sorted[range]` by the rule: the rows that go left, in
# their order, then the others.
function _stochtree_partition_sorted!(
        sorted::AbstractVector{Int32}, scratch::Vector{Int32},
        range::AbstractUnitRange{<:Integer}, X::AbstractMatrix{Float64}, variable::Integer,
        threshold::Float64
    )
    filled = 0
    for position in range
        i = sorted[position]
        if X[i, variable] <= threshold
            filled += 1
            scratch[filled] = i
        end
    end
    nleft = filled
    for position in range
        i = sorted[position]
        if !(X[i, variable] <= threshold)
            filled += 1
            scratch[filled] = i
        end
    end
    copyto!(sorted, first(range), scratch, 1, length(range))
    return nleft
end

"""
    stochtree_gfr_node!(profile, config, gfr, t, sorted, X, residual, weights,
                        sigma2, tau, source, queue)

One visit of the grow-from-root sampler to the leaf at the front of `queue`
(already removed from it): the engine's `SampleSplitRule`. Unless the leaf is
at the depth limit, every predictor with weight above
[`STOCHTREE_KEPSILON`](@ref) is scanned over its candidate cutpoints
([`stochtree_cutpoint_strides`](@ref)), the left statistics accumulated bin by
bin in sorted order and the right ones obtained by subtraction from the
node's; a candidate counts when both children hold at least
`min_samples_leaf` observations. "No split" gets the node's log marginal
likelihood plus `log((1 + depth)^beta / alpha - 1)` and, when there are `C > 0`
candidates, `log(C)`. All weights are exponentiated relative to the largest;
a predictor is drawn in proportion to its total (the last option being "no
split") and then a candidate within it. A split is applied to the tree, to
its observation order and to every column of `sorted`, and the two children
are put at the front of `queue`, left first.

Returns a [`StochTreeGFRNodeTrace`](@ref).
"""
function stochtree_gfr_node!(
        profile::StochTree, config::StochTreeConfig,
        gfr::StochTreeGFRConfig, t::StochTreeTree, sorted::Matrix{Int32}, X::Matrix{Float64},
        residual::Vector{Float64}, weights::Vector{Float64}, sigma2::Float64, tau::Float64,
        source::VariateSource, queue::Vector{Int32}, node::Int32,
        model::StochTreeLeafModel = StochTreeConstantLeaf()
    )
    depth = Int(t.tree.depth[node])
    range = _node_range(t, node)
    engine_node = t.engine_id[node]
    node_begin = Int32(first(range) - 1)
    node_end = Int32(last(range))
    if !(config.max_depth == -1 || depth < config.max_depth)
        return StochTreeGFRNodeTrace(
            engine_node, depth, 0, -1, NaN, NaN, NaN, -1, -1, NaN, -1,
            node_begin, node_end
        )
    end
    math = profile.math
    p = size(X, 2)
    node_stat = stochtree_node_stats(model, residual, t.indices, range)
    no_split_log_ml = stochtree_log_marginal(profile, model, tau, node_stat, sigma2)
    msl = config.min_samples_leaf

    log_evaluations = [Float64[] for _ in 1:(p + 1)]
    candidate_bins = [Int[] for _ in 1:(p + 1)]
    split_values = [Float64[] for _ in 1:p]
    valid = 0
    for j in 1:p
        abs(weights[j]) > STOCHTREE_KEPSILON || continue
        column = view(sorted, :, j)
        begins, lengths, values = stochtree_cutpoint_strides(
            X, column, range, j,
            gfr.cutpoint_grid_size
        )
        split_values[j] = values
        left = _stochtree_empty_stat(model)
        for bin in 1:(length(begins) - 1)
            for position in begins[bin]:(begins[bin + 1] - 1)
                left = _stochtree_accumulate(model, left, residual, column[position])
            end
            right = _stochtree_subtract(node_stat, left)
            if left.n >= msl && right.n >= msl
                valid += 1
                push!(candidate_bins[j], bin)
                push!(
                    log_evaluations[j],
                    stochtree_log_marginal(profile, model, tau, left, sigma2) +
                        stochtree_log_marginal(profile, model, tau, right, sigma2)
                )
            end
        end
    end

    push!(log_evaluations[p + 1], no_split_log_ml)
    prior_adjustment = strict_log(
        math,
        (strict_pow(math, Float64(1 + depth), config.beta) / config.alpha) - 1.0
    )
    if valid != 0
        prior_adjustment += strict_log(math, Float64(valid))
    end
    log_evaluations[p + 1][1] += prior_adjustment

    largest = -Inf
    for j in 1:(p + 1)
        values = log_evaluations[j]
        isempty(values) && continue
        feature_max = values[1]
        for k in 2:length(values)
            feature_max < values[k] && (feature_max = values[k])
        end
        largest = _cxx_max(largest, feature_max)
    end
    evaluations = Vector{Vector{Float64}}(undef, p + 1)
    totals = zeros(p + 1)
    for j in 1:(p + 1)
        values = log_evaluations[j]
        evaluations[j] = Float64[strict_exp(math, value - largest) for value in values]
        totals[j] = isempty(values) ? 0.0 : strict_sum(evaluations[j])
    end

    feature = stochtree_discrete_stateless(source, totals)
    cutpoint = stochtree_discrete_stateless(source, evaluations[feature + 1], totals[feature + 1])
    if feature == p
        return StochTreeGFRNodeTrace(
            engine_node, depth, 1, valid, no_split_log_ml,
            prior_adjustment, largest, feature, cutpoint, NaN, -1, node_begin, node_end
        )
    end

    variable = feature + 1
    split_value = split_values[variable][candidate_bins[variable][cutpoint + 1]]
    left_child, right_child = stochtree_expand!(t, node, variable, split_value, X)
    scratch = t.scratch
    left_n = 0
    for j in 1:p
        left_n = _stochtree_partition_sorted!(
            view(sorted, :, j), scratch, range, X, variable,
            split_value
        )
    end
    pushfirst!(queue, right_child)
    pushfirst!(queue, left_child)
    return StochTreeGFRNodeTrace(
        engine_node, depth, 2, valid, no_split_log_ml,
        prior_adjustment, largest, feature, cutpoint, split_value, left_n, node_begin, node_end
    )
end

"""
    StochTreeGFRTreeTrace

What one grow-from-root tree update did: the [`StochTreeGFRNodeTrace`](@ref)
of every node visited, in the order of visit.
"""
struct StochTreeGFRTreeTrace
    nodes::Vector{StochTreeGFRNodeTrace}
end

"""
    stochtree_gfr_tree_update!(profile, config, gfr, X, presort, residual,
                               tree_prediction, forest_prediction, weights,
                               sigma2, tau, source; model = StochTreeConstantLeaf())
        -> (tree, trace)

One grow-from-root update of one tree, as the engine performs it:

1. add the tree's stored predictions back to `residual`;
2. discard the tree and grow a new one from a root holding every
   observation in natural order, visiting nodes depth first, left before
   right ([`stochtree_gfr_node!`](@ref));
3. draw a value for every leaf, in the order of the leaf list;
4. store the new predictions, add their change to `forest_prediction`, and
   subtract them from `residual`.

Returns the new [`StochTreeTree`](@ref) and a [`StochTreeGFRTreeTrace`](@ref).
"""
function stochtree_gfr_tree_update!(
        profile::StochTree, config::StochTreeConfig,
        gfr::StochTreeGFRConfig, X::Matrix{Float64}, presort::StochTreePresort,
        residual::Vector{Float64}, tree_prediction::AbstractVector{Float64},
        forest_prediction::Vector{Float64}, weights::Vector{Float64}, sigma2::Float64,
        tau::Float64, source::VariateSource; model::StochTreeLeafModel = StochTreeConstantLeaf()
    )
    for i in eachindex(residual)
        residual[i] = residual[i] + tree_prediction[i]
    end

    t = StochTreeTree(length(residual); leaf_dimension = leaf_dimension(model))
    _stochtree_set_root!(t, model, 0.0)
    sorted = copy(presort.order)
    queue = Int32[ROOT_NODE]
    nodes = StochTreeGFRNodeTrace[]
    while !isempty(queue)
        node = popfirst!(queue)
        push!(
            nodes, stochtree_gfr_node!(
                profile, config, gfr, t, sorted, X, residual, weights,
                sigma2, tau, source, queue, node, model
            )
        )
    end

    # Steps 3 and 4 are those of the MCMC update (stochtree_tree_update!).
    _stochtree_draw_leaves!(t, model, residual, tau, sigma2, source)
    _stochtree_update_predictions!(t, model, residual, tree_prediction, forest_prediction)
    return (t, StochTreeGFRTreeTrace(nodes))
end

"""
    StochTreeGFRSweepTrace

What one grow-from-root sweep did: the [`StochTreeGFRTreeTrace`](@ref) of
every tree and the shapes and scales of the two inverse-gamma conditionals
(`NaN` for one that is not sampled).
"""
struct StochTreeGFRSweepTrace
    trees::Vector{StochTreeGFRTreeTrace}
    sigma2_shape::Float64
    sigma2_scale::Float64
    tau_shape::Float64
    tau_scale::Float64
end
