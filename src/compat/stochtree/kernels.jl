# The deterministic kernels of StochTree 0.4.5's Gaussian constant-leaf model
# and of its two variance updates.
#
# PORTED FILE. Translated from
#
#   StochTree, https://github.com/StochasticTree/stochtree
#   tag v0.4.5, commit 1c289728d3410b6c97f2991a9c8e3a4b6ae3325b
#   files src/leaf_model.cpp (`GaussianConstantLeafModel`),
#   include/stochtree/leaf_model.h (`GaussianConstantSuffStat` and the three
#   `AccumulateSuffStat...` functions), include/stochtree/variance_model.h,
#   include/stochtree/ig_sampler.h and include/stochtree/tree_sampler.h
#   (`VarSplitRange`, `NodesNonConstantAfterSplit`, `NodeNonConstant`)
#   Copyright (c) 2023-2025 stochtree authors, MIT License
#
# The upstream notice is reproduced in THIRD_PARTY_NOTICES.md and the
# provenance record is design note provenance/stochtree-gaussian-mcmc-port.
#
# Every expression keeps the engine's operation order. Sums run in the order
# of the node's observations in the partition, which is the order the engine
# visits them in.

"""
    StochTreeSuffStat

The engine's sufficient statistics of a node for the Gaussian constant-leaf
model without case weights: the count `n`, `sum_w` (the count again, built by
adding 1.0 per observation) and `sum_yw`, the sum of the partial residuals.
"""
struct StochTreeSuffStat
    n::Int
    sum_w::Float64
    sum_yw::Float64
end

"""
    stochtree_node_stats(residual, indices, range)

Sufficient statistics of the observations `indices[range]`, accumulated in
that order from zero.
"""
function stochtree_node_stats(
        residual::AbstractVector{Float64},
        indices::AbstractVector{<:Integer}, range::AbstractUnitRange{<:Integer}
    )
    n = 0
    sum_w = 0.0
    sum_yw = 0.0
    for position in range
        n += 1
        sum_w += 1.0
        sum_yw += residual[indices[position]]
    end
    return StochTreeSuffStat(n, sum_w, sum_yw)
end

"""
    stochtree_split_stats(residual, X, indices, range, variable, threshold)

Sufficient statistics of a node and of the two children a proposed split
`X[i, variable] <= threshold` would give it, as `(node, left, right)`, in one
pass over `indices[range]`.
"""
function stochtree_split_stats(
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
        n += 1
        w += 1.0
        s += y
        if X[i, variable] <= threshold
            nl += 1
            wl += 1.0
            sl += y
        else
            nr += 1
            wr += 1.0
            sr += y
        end
    end
    return (
        StochTreeSuffStat(n, w, s), StochTreeSuffStat(nl, wl, sl),
        StochTreeSuffStat(nr, wr, sr),
    )
end

"""
    stochtree_log_marginal(profile, tau, stat, sigma2)

The engine's log marginal likelihood of a node up to the terms that cancel
in a ratio: `-log(1 + tau * (sum_w / sigma2)) / 2 +
tau * sum_yw^2 / (2 sigma2 (tau * sum_w + sigma2))`. One `log` call.
"""
@inline function stochtree_log_marginal(
        profile::StochTree, tau::Float64,
        stat::StochTreeSuffStat, sigma2::Float64
    )
    return -0.5 * strict_log(profile.math, 1 + tau * (stat.sum_w / sigma2)) +
        ((tau * stat.sum_yw * stat.sum_yw) / (2.0 * sigma2 * (tau * stat.sum_w + sigma2)))
end

"""
    stochtree_leaf_posterior(tau, stat, sigma2)

Mean and variance of the conditional distribution of a leaf value:
`tau * sum_yw / (sum_w * tau + sigma2)` and
`tau * sigma2 / (sum_w * tau + sigma2)`. No transcendental function.
"""
@inline function stochtree_leaf_posterior(
        tau::Float64, stat::StochTreeSuffStat,
        sigma2::Float64
    )
    mean = (tau * stat.sum_yw) / (stat.sum_w * tau + sigma2)
    variance = (tau * sigma2) / (stat.sum_w * tau + sigma2)
    return (mean, variance)
end

"""
    stochtree_leaf_draw(mean, variance, z)

The leaf value the engine makes of a standard normal `z`:
`mean + sqrt(variance) * z`.
"""
@inline stochtree_leaf_draw(mean::Float64, variance::Float64, z::Float64) =
    mean + sqrt(variance) * z

"""
    stochtree_split_range(X, indices, range, variable)

The interval `(var_min, var_max)` from which the engine draws a threshold
for a node. It is **not** the minimum and maximum of the node's values. The
running maximum starts at the smallest positive normal double, not at the
most negative one, and a value is tested against it only when it does not
lower the running minimum. So the result depends on the order of the
observations: values in decreasing order leave `var_max` at about 2.2e-308,
and a node whose values are all negative gets an interval that reaches up to
that number. The profile reproduces this; see the divergence register.
"""
function stochtree_split_range(
        X::AbstractMatrix{Float64}, indices::AbstractVector{<:Integer},
        range::AbstractUnitRange{<:Integer}, variable::Integer
    )
    var_min = floatmax(Float64)
    var_max = floatmin(Float64)
    for position in range
        value = X[indices[position], variable]
        if value < var_min
            var_min = value
        elseif value > var_max
            var_max = value
        end
    end
    return (var_min, var_max)
end

"""
    stochtree_split_point(u, var_min, var_max)

The threshold the engine makes of a uniform `u`:
`u * (var_max - var_min) + var_min`.
"""
@inline stochtree_split_point(u::Float64, var_min::Float64, var_max::Float64) =
    u * (var_max - var_min) + var_min

# The engine's test for "some predictor takes more than one value" over a set
# of observations. Like `stochtree_split_range` it starts the running maximum
# at the smallest positive normal double and updates the minimum only when
# the maximum is not raised, so it is not that test: a single observation
# with a nonpositive value already passes it.
@inline function _nonconstant_step(var_max::Float64, var_min::Float64, value::Float64)
    if var_max < value
        var_max = value
    elseif var_min > value
        var_min = value
    end
    return (var_max, var_min)
end

"""
    stochtree_node_nonconstant(X, indices, range)

The engine's test of whether a node could be split again, used in the
reverse probability of a prune.
"""
function stochtree_node_nonconstant(
        X::AbstractMatrix{Float64},
        indices::AbstractVector{<:Integer}, range::AbstractUnitRange{<:Integer}
    )
    for j in axes(X, 2)
        var_max = floatmin(Float64)
        var_min = floatmax(Float64)
        for position in range
            var_max, var_min = _nonconstant_step(var_max, var_min, X[indices[position], j])
        end
        var_max > var_min && return true
    end
    return false
end

"""
    stochtree_children_nonconstant(X, indices, range, variable, threshold)

The engine's test of whether both children of a proposed split could be
split again on one and the same predictor, used in the reverse probability of
a grow.
"""
function stochtree_children_nonconstant(
        X::AbstractMatrix{Float64},
        indices::AbstractVector{<:Integer}, range::AbstractUnitRange{<:Integer},
        variable::Integer, threshold::Float64
    )
    for j in axes(X, 2)
        max_left = floatmin(Float64)
        min_left = floatmax(Float64)
        max_right = floatmin(Float64)
        min_right = floatmax(Float64)
        for position in range
            i = indices[position]
            value = X[i, j]
            if X[i, variable] <= threshold
                max_left, min_left = _nonconstant_step(max_left, min_left, value)
            else
                max_right, min_right = _nonconstant_step(max_right, min_right, value)
            end
        end
        (max_left > min_left) && (max_right > min_right) && return true
    end
    return false
end

"""
    stochtree_global_variance_parameters(residual, a, b)

Shape and scale of the inverse-gamma conditional of the error variance:
`a + n / 2` and `b + sum(residual .^ 2) / 2`, the sum taken left to right.
"""
function stochtree_global_variance_parameters(
        residual::AbstractVector{Float64}, a::Float64,
        b::Float64
    )
    shape = a + (0.5 * length(residual))
    scale = b + (0.5 * strict_sum_squares(residual))
    return (shape, scale)
end

"""
    stochtree_leaf_scale_parameters(leaf_values, a, b)

Shape and scale of the inverse-gamma conditional of the leaf scale:
`a / 2 + L / 2` and `b / 2 + S / 2`, where `L` is the number of leaves of the
forest and `S` the sum of their squared values. `leaf_values` holds one
vector per tree, in the order of that tree's leaf list; the squares are
summed within each tree and the tree totals are then summed over the trees.
Returns `(shape, scale, L, S)`.
"""
function stochtree_leaf_scale_parameters(leaf_values, a::Float64, b::Float64)
    num_leaves = 0
    sum_squares = 0.0
    for values in leaf_values
        tree_sum = 0.0
        for value in values
            # The engine writes pow(value, 2.0), which C++ compilers turn
            # into this product.
            tree_sum += value * value
        end
        sum_squares += tree_sum
        num_leaves += length(values)
    end
    shape = (a / 2.0) + (num_leaves / 2.0)
    scale = (b / 2.0) + (sum_squares / 2.0)
    return (shape, scale, num_leaves, sum_squares)
end

# The leaf values of one tree in the order of its leaf list, without copying.
@inline _leaf_values(t::StochTreeTree) = (t.tree.value[leaf] for leaf in t.leaves)

"""
    stochtree_inverse_gamma(source, shape, scale)

An inverse-gamma variate as the engine draws it: the reciprocal of a gamma
variate with that shape and scale `1 / scale`.
"""
@inline stochtree_inverse_gamma(source::VariateSource, shape::Float64, scale::Float64) =
    1 / draw_gamma(source, shape, 1.0 / scale)
