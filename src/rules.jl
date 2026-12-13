# Hard routing of observations through a tree.
#
# Written from the review's AGENTS.md, "MVP contract": `x[v] <= c`
# goes left, otherwise right, and equality, repeated extrema, values outside
# the training range and rows never seen in training follow the same rule.
# The fast path compares bin indices (`x <= c[k]` exactly when `bin < k`, see
# `_bin_index` in data.jl); the reference path compares the raw values.

# A rule must name a predictor of the data and a cutpoint of its grid. A tree
# cannot check this itself because it does not hold the grids.
function _check_tree_rules(tree::Tree, cutpoints::Vector{<:AbstractVector})
    p = length(cutpoints)
    for node in internal_nodes(tree)
        v, k = tree.variable[node], tree.cutpoint[node]
        (1 <= v <= p) || throw(
            ArgumentError(
                "the rule of node $node names variable $v, but the data have $p predictors"
            )
        )
        (1 <= k <= length(cutpoints[v])) || throw(
            ArgumentError(
                "the rule of node $node names cutpoint $k of variable $v, which has " *
                    "$(length(cutpoints[v])) cutpoints"
            )
        )
    end
    return nothing
end

"""
    leaf_node(tree::Tree, bins::AbstractMatrix, i) -> Int32

Return the id of the leaf of `tree` that row `i` of the bin matrix `bins`
falls in. `bins` is `data.bins` for training rows or the result of
[`bin_predictors`](@ref) for new rows. At an internal node with rule
`(variable, cutpoint)` the row goes left exactly when
`bins[i, variable] < cutpoint`, which is `x[variable] <= c[cutpoint]` on the
original values. A tree that is a single leaf returns the root, 1.

The function allocates nothing. It does not check that the rules of `tree`
exist in the grids `bins` was made from; [`leaf_nodes`](@ref) does.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> data = BARTData(reshape([0.0, 1.0, 2.0, 3.0], 4, 1), [1.0, 2.0, 4.0, 5.0]);

julia> tree = Tree();

julia> grow!(tree, 1, 1, 2);     # x1 <= 1.5 goes left

julia> leaf_node(tree, data.bins, 2), leaf_node(tree, data.bins, 3)
(2, 3)
```
"""
@inline function leaf_node(tree::Tree, bins::AbstractMatrix{<:Unsigned}, i::Integer)
    node = ROOT_NODE
    while !_is_leaf(tree, node)
        node = _routes_left(bins[i, tree.variable[node]], tree.cutpoint[node]) ?
            tree.left[node] : tree.right[node]
    end
    return node
end

"""
    leaf_nodes(tree::Tree, data::BARTData) -> Vector{Int32}
    leaf_nodes(tree::Tree, data::BARTData, X) -> Vector{Int32}

Return the leaf id of every training row of `data`, or of every row of a new
predictor matrix `X`, which is binned on the frozen grids of `data` by
[`bin_predictors`](@ref) first. New rows change neither the grids nor the
tree, and a value outside the training range is routed by the same rule as
any other. A rule of `tree` that names a predictor or cutpoint the data do
not have is an `ArgumentError`.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> data = BARTData(reshape([0.0, 1.0, 2.0, 3.0], 4, 1), [1.0, 2.0, 4.0, 5.0]);

julia> tree = Tree();

julia> grow!(tree, 1, 1, 2);     # x1 <= 1.5 goes left

julia> print(leaf_nodes(tree, data))
Int32[2, 2, 3, 3]

julia> print(leaf_nodes(tree, data, reshape([-7.0, 1.5, 1.6, 99.0], 4, 1)))
Int32[2, 2, 3, 3]
```
"""
function leaf_nodes(tree::Tree, data::BARTData)
    _check_tree_rules(tree, data.cutpoints)
    return Int32[leaf_node(tree, data.bins, i) for i in axes(data.bins, 1)]
end

function leaf_nodes(tree::Tree, data::BARTData, X)
    _check_tree_rules(tree, data.cutpoints)
    bins = bin_predictors(data, X)
    return Int32[leaf_node(tree, bins, i) for i in axes(bins, 1)]
end

"""
    leaf_node_reference(tree::Tree, data::BARTData, x::AbstractVector) -> Int32

Slow reference routing of one observation given by its raw predictor values
`x`, one per predictor of `data`. At each internal node the value
`x[variable]` is compared with the cutpoint itself: `x[variable] <= c` goes
left, anything else right. The values are converted to the float type of
`data` first, as [`bin_predictors`](@ref) does. Use it to check
[`leaf_node`](@ref); it validates its arguments on every call.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> data = BARTData(reshape([0.0, 1.0, 2.0, 3.0], 4, 1), [1.0, 2.0, 4.0, 5.0]);

julia> tree = Tree();

julia> grow!(tree, 1, 1, 2);     # x1 <= 1.5 goes left

julia> leaf_node_reference(tree, data, [1.5]), leaf_node_reference(tree, data, [1.6])
(2, 3)
```
"""
function leaf_node_reference(tree::Tree, data::BARTData{T}, x::AbstractVector) where {T}
    _check_tree_rules(tree, data.cutpoints)
    p = length(data.cutpoints)
    length(x) == p || throw(
        ArgumentError(
            "x must have one value per predictor ($p), got length $(length(x))"
        )
    )
    values = _materialize_vector(T, "x", x)
    node = ROOT_NODE
    while !_is_leaf(tree, node)
        variable = tree.variable[node]
        threshold = data.cutpoints[variable][tree.cutpoint[node]]
        node = values[variable] <= threshold ? tree.left[node] : tree.right[node]
    end
    return node
end
