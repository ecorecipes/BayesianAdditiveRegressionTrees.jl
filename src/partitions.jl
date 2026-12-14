# A tree together with the partition of the training observations it induces,
# and the enumeration of the legal rules of a node.
#
# Written from the review's AGENTS.md, sections "Tree prior, rule
# measure and legal support" (the set `A_u`, `V_u`, `K_uv`), "Grow/prune
# Metropolis-Hastings" (last paragraph: partition the indices once, agree
# with a slow full routing, restore exactly on rejection) and "Architecture"
# (`Partitions.jl`).
#
# Layout. `indices` is a permutation of the training rows `1:n`. Every node
# owns a contiguous range of it; an internal node's range is its left child's
# followed by its right child's. Within a *leaf* the rows are in increasing
# order. The buffer is therefore a function of the tree alone (leaves from
# left to right, each ascending), whatever sequence of moves produced the
# tree. Two consequences are used by the tests: the cached sufficient
# statistics of a leaf, which are sums taken in buffer order, are
# bit-identical to a fresh computation over the rows a full routing sends to
# that leaf; and a grow followed by the prune of the same node restores the
# buffer exactly. A grow is a stable partition of one leaf's range and a
# prune is a merge of two sorted runs, both written to a scratch buffer and
# copied in only when the move is accepted (proposals.jl).

"""
    TreeState(data::BARTData, prior::TreePrior; capacity = nothing)
    TreeState(tree::Tree, data::BARTData, prior::TreePrior)

A [`Tree`](@ref) together with the partition of the training rows of `data`
that it induces and the per-node quantities a sampler caches. The first
method starts from the root-only tree; the second copies `tree`, routes every
training row through it and checks that each rule exists in the grids of
`data`.

# Fields

- `tree`: the tree. Change it only through the proposal functions
  ([`propose!`](@ref), [`commit!`](@ref), [`structure_step!`](@ref)).
- `indices`: a permutation of the training rows. Node `u` owns
  `indices[first[u] : first[u] + count[u] - 1]`; an internal node owns its
  left child's rows followed by its right child's, and the rows of a leaf are
  in increasing order.
- `first`, `count`: the range of each node, indexed by node id.
- `stats`: for each leaf, the [`LeafSufficientStats`](@ref) of the residuals
  last passed to [`refresh_leaf_stats!`](@ref). A new state holds empty
  statistics until that function is called, and the statistics go stale
  whenever the residual vector changes.
- `splittable`: for each node, whether it has at least one legal rule under
  `prior` (which includes the depth limit). It depends on the node's rows and
  depth only, so it is computed once when the node is created. Under
  `constraint_policy = :globally_conditioned_prior` it is whether the node
  has an eligible rule of that policy, which depends on the rules of its
  ancestors and its depth.
- `ngrowable`: the number of leaves that are splittable, `|G(T)|` of the
  grow move. The number of prunable nodes is `tree.ncherries`.

The cached values are valid for the `data` and `prior` the state was built
with; pass the same two to every later call. `capacity` is the number of
nodes reserved; the default is the largest tree the data and the depth limit
allow, capped at 63. `sizehint!(state, capacity)` reserves more, after which
moves up to that size allocate nothing. [`validate_state`](@ref) checks all
of this against a full recomputation.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> data = BARTData(reshape([0.0, 1.0, 2.0, 3.0], 4, 1), [1.0, 2.0, 4.0, 5.0]);

julia> state = TreeState(data, TreePrior());

julia> state.ngrowable, state.count[1]
(1, 4)

julia> tree = Tree();

julia> grow!(tree, 1, 1, 1);     # x1 <= 0.5 goes left

julia> state = TreeState(tree, data, TreePrior());

julia> print(state.indices, " ", state.count[2], " ", state.count[3])
Int32[1, 2, 3, 4] 1 3

julia> state.splittable[2], state.splittable[3], state.ngrowable
(false, true, 1)
```
"""
mutable struct TreeState{T <: AbstractFloat}
    tree::Tree{T}
    indices::Vector{Int32}
    first::Vector{Int32}
    count::Vector{Int32}
    stats::Vector{LeafSufficientStats{T}}
    splittable::Vector{Bool}
    ngrowable::Int

    global function _tree_state_unchecked(tree::Tree{T}, n::Int) where {T <: AbstractFloat}
        cap = _capacity(tree)
        return new{T}(
            tree, collect(Int32(1):Int32(n)), zeros(Int32, cap), zeros(Int32, cap),
            fill(_empty_leaf_stats(T), cap), fill(false, cap), 0
        )
    end
end

@inline _empty_leaf_stats(::Type{T}) where {T <: AbstractFloat} =
    _leaf_stats_unchecked(0, zero(T), zero(T), zero(T), zero(T))

# A binary tree whose leaves each hold at least one of `n` rows has at most
# `2n - 1` nodes, and one of depth at most `D` has at most `2^(D+1) - 1`.
function _default_capacity(n::Int, prior::TreePrior)
    bound = 2 * min(n, 32) - 1
    max_depth = prior.max_depth
    if max_depth !== nothing && max_depth < 6
        bound = min(bound, 2^(max_depth + 1) - 1)
    end
    return bound
end

function _check_state_inputs(data::BARTData, prior::TreePrior)
    n, p = size(data.bins)
    n <= typemax(Int32) || throw(
        ArgumentError(
            "the number of training rows must be at most $(typemax(Int32)), got $n"
        )
    )
    _check_prior_weights(prior, p)
    return n
end

function TreeState(data::BARTData{T}, prior::TreePrior; capacity = nothing) where {T}
    n = _check_state_inputs(data, prior)
    cap = capacity === nothing ? _default_capacity(n, prior) : capacity
    state = _tree_state_unchecked(Tree{T}(; capacity = cap), n)
    _build_partition!(state, data, prior)
    return state
end

function TreeState(tree::Tree{T}, data::BARTData, prior::TreePrior) where {T}
    # One method with an explicit check: a second, more general method for
    # the mismatch would be preferred by dispatch over a diagonal signature.
    data isa BARTData{T} || throw(
        ArgumentError(
            "the tree and the data must have the same float type, got $(typeof(tree)) and " *
                "$(typeof(data))"
        )
    )
    n = _check_state_inputs(data, prior)
    _check_tree_rules(tree, data.cutpoints)
    state = _tree_state_unchecked(copy(tree), n)
    _build_partition!(state, data, prior)
    return state
end

function Base.show(io::IO, state::TreeState{T}) where {T}
    print(
        io, "TreeState{", T, "}(", length(state.indices), " observations, ",
        state.tree.nleaves, " leaves, ", state.ngrowable, " growable, ",
        state.tree.ncherries, " prunable, ", tree_key(state.tree), ")"
    )
    return nothing
end

function _sync_capacity!(state::TreeState{T}) where {T}
    cap = _capacity(state.tree)
    old = length(state.first)
    cap > old || return state
    resize!(state.first, cap)
    state.first[(old + 1):cap] .= 0
    resize!(state.count, cap)
    state.count[(old + 1):cap] .= 0
    resize!(state.stats, cap)
    state.stats[(old + 1):cap] .= Ref(_empty_leaf_stats(T))
    resize!(state.splittable, cap)
    state.splittable[(old + 1):cap] .= false
    return state
end

function Base.sizehint!(state::TreeState, capacity::Integer)
    sizehint!(state.tree, capacity)
    return _sync_capacity!(state)
end

@inline function _node_rows(state::TreeState, node::Integer)
    first = Int(state.first[node])
    return view(state.indices, first:(first + Int(state.count[node]) - 1))
end

# ─── Legal rules ────────────────────────────────────────────────────────────
# AGENTS.md: `A_u` holds the labelled (variable, cutpoint) rules "compatible
# with its ancestor region and leaving at least `min_leaf_n` training
# observations in both children". With `min_leaf_n >= 1` the second condition
# implies the first: a cutpoint outside the ancestor region sends every row of
# the node to one side. So the legal cutpoints of variable `v` at a node are
# decided by the bins of the node's rows alone.
#
# A row with bin `b` goes left at cutpoint index `k` when `b < k`. Let `lo` be
# the `m`-th smallest bin of the node's rows and `hi` the `m`-th largest, for
# `m = min_leaf_n`. Then
#
#     #(b < k)  >= m   if and only if   k >= lo + 1,
#     #(b >= k) >= m   if and only if   k <= hi,
#
# so the legal indices are the contiguous range `lo+1 : hi`, with
# `K = max(0, hi - lo)` of them. Every index in the range is a separate
# labelled rule even where consecutive ones split the rows of this node
# identically (no row of the node has a bin between them); AGENTS.md asks for
# exactly that count, without deduplication.

# First legal cutpoint index and number of legal cutpoints of variable `v`
# for the rows `rows`. `hist` is scratch of length (largest grid + 1).
function _legal_cut_range(
        bins::AbstractMatrix, v::Integer, rows, m::Int,
        hist::Vector{Int32}
    )
    length(rows) >= 2 * m || return (0, 0)
    lo = typemax(Int)
    hi = -1
    for i in rows
        b = Int(bins[i, v])
        lo = min(lo, b)
        hi = max(hi, b)
    end
    hi > lo || return (0, 0)
    # With one row required on each side the order statistics are the extremes.
    m == 1 && return (lo + 1, hi - lo)
    for b in lo:hi
        hist[b + 1] = 0
    end
    for i in rows
        hist[Int(bins[i, v]) + 1] += Int32(1)
    end
    # At least `2m` rows lie in `lo:hi`, so both scans stop inside it.
    below = 0
    while true
        below += hist[lo + 1]
        below >= m && break
        lo += 1
    end
    above = 0
    while true
        above += hist[hi + 1]
        above >= m && break
        hi -= 1
    end
    return hi > lo ? (lo + 1, hi - lo) : (0, 0)
end

# The legal range of variable `v` under the policies of `prior`: the rows'
# count `min_leaf_n` and, with an arm-count rule (XBCF-GP's `Nmin`, design
# note specs/xbcf-gp), the count of each arm as well.
@inline function _legal_cut_range(
        bins::AbstractMatrix, v::Integer, rows, prior::TreePrior,
        hist::Vector{Int32}
    )
    rule = prior.arm_rule
    rule === nothing && return _legal_cut_range(bins, v, rows, prior.min_leaf_n, hist)
    return _arm_cut_range(bins, v, rows, prior.min_leaf_n, rule, hist)
end

# The order statistics of the bins of variable `v` over the rows `i` of
# `rows` with `keep(i)`: the `m`-th smallest and the `m`-th largest, or
# `(1, 0)` (an empty range) when fewer than `2m` rows are kept. As in
# `_legal_cut_range`, at least `m` of the kept rows go left at cutpoint `k`
# exactly when `k >= lo + 1`, and at least `m` go right exactly when `k <= hi`.
function _kept_order_bins(
        keep, bins::AbstractMatrix, v::Integer, rows, m::Int,
        hist::Vector{Int32}
    )
    lo = typemax(Int)
    hi = -1
    count = 0
    for i in rows
        keep(i) || continue
        b = Int(bins[i, v])
        lo = min(lo, b)
        hi = max(hi, b)
        count += 1
    end
    count >= 2 * m || return (1, 0)
    hi > lo || return (1, 0)
    for b in lo:hi
        hist[b + 1] = 0
    end
    for i in rows
        keep(i) && (hist[Int(bins[i, v]) + 1] += Int32(1))
    end
    below = 0
    while true
        below += hist[lo + 1]
        below >= m && break
        lo += 1
    end
    above = 0
    while true
        above += hist[hi + 1]
        above >= m && break
        hi -= 1
    end
    return (lo, hi)
end

# The legal range with the arm-count rule: every child keeps at least `m`
# rows and at least `rule.min_n` rows of each arm. Each condition is a
# contiguous range of cutpoint indices (the counts on the left only grow with
# the index), so the legal set is their intersection, again contiguous.
function _arm_cut_range(
        bins::AbstractMatrix, v::Integer, rows, m::Int, rule::_ArmRule,
        hist::Vector{Int32}
    )
    treated = rule.treated
    lo, hi = _kept_order_bins(Returns(true), bins, v, rows, m, hist)
    hi > lo || return (0, 0)
    lo1, hi1 = _kept_order_bins(i -> treated[i], bins, v, rows, rule.min_n, hist)
    lo = max(lo, lo1)
    hi = min(hi, hi1)
    hi > lo || return (0, 0)
    lo0, hi0 = _kept_order_bins(i -> !treated[i], bins, v, rows, rule.min_n, hist)
    lo = max(lo, lo0)
    hi = min(hi, hi0)
    return hi > lo ? (lo + 1, hi - lo) : (0, 0)
end

# Whether the node with rows `rows` at `depth` has any legal rule: `A_u` is
# nonempty. Stops at the first variable that has one.
function _has_legal_rule(
        bins::AbstractMatrix, rows, prior::TreePrior, depth::Integer,
        hist::Vector{Int32}
    )
    _depth_permits(prior, depth) || return false
    m = prior.min_leaf_n
    length(rows) >= 2 * m || return false
    for v in axes(bins, 2)
        _has_weight(prior, v) || continue
        if prior.arm_rule !== nothing
            _legal_cut_range(bins, v, rows, prior, hist)[2] > 0 && return true
        elseif m == 1
            # The legal range `lo+1 : hi` is nonempty when two rows differ.
            _two_distinct(bins, v, rows) && return true
        else
            _legal_cut_range(bins, v, rows, m, hist)[2] > 0 && return true
        end
    end
    return false
end

# Whether two of `rows` (at least one) have different bins of variable `v`;
# stops at the first that differs from the first row (milestone M6).
@inline function _two_distinct(bins::AbstractMatrix, v::Integer, rows)
    b0 = bins[rows[1], v]
    for i in rows
        bins[i, v] != b0 && return true
    end
    return false
end

# The total weight of the variables with `legal_count[v] > 0`, as the
# enumerations return it. With equal weights it is their number as a float
# (the sum of ones, exactly). With unequal weights it is the *logarithm* of
# the sum of their weights, formed by subtracting the largest log weight
# first, so that weights below the smallest float neither vanish nor make
# the sum zero. `-Inf` when no variable qualifies.
function _weight_total(prior::TreePrior, legal_count::Vector{Int32}, nvariables::Int)
    lw = prior.log_weights
    lw === nothing && return Float64(nvariables)
    return _log_sum_weights(lw, legal_count)
end

function _log_sum_weights(lw::Vector{Float64}, mask)
    top = -Inf
    for v in eachindex(lw)
        mask[v] > 0 && (top = max(top, lw[v]))
    end
    top == -Inf && return -Inf
    total = 0.0
    for v in eachindex(lw)
        mask[v] > 0 && (total += exp(lw[v] - top))
    end
    return top + log(total)
end

# Fill `legal_first[v]` and `legal_count[v]` for every variable and return
# the number of variables in `V_u` and their total weight (`_weight_total`).
# A variable of weight zero is excluded explicitly (AGENTS.md), with count
# zero.
function _enumerate_legal!(
        legal_first::Vector{Int32}, legal_count::Vector{Int32},
        hist::Vector{Int32}, bins::AbstractMatrix, rows, prior::TreePrior, depth::Integer
    )
    m = prior.min_leaf_n
    open = _depth_permits(prior, depth) && length(rows) >= 2 * m
    nvariables = 0
    for v in axes(bins, 2)
        first, count = 0, 0
        if open && _has_weight(prior, v)
            first, count = _legal_cut_range(bins, v, rows, prior, hist)
            count > 0 && (nvariables += 1)
        end
        legal_first[v] = first
        legal_count[v] = count
    end
    return (nvariables, _weight_total(prior, legal_count, nvariables))
end

# ─── Lazy enumeration (milestone M6) ────────────────────────────────────────
# A proposal needs the full legal range of one or two variables only (the
# variable drawn, or the variable of an existing rule), and of every other
# variable only whether it has a legal rule, which decides the count and the
# total weight of `V_u`. Under `min_leaf_n = 1` that is whether two rows of
# the node differ in the variable, which a scan can usually decide after a few
# rows. `_enumerate_legal_lazy!` therefore marks each variable with a legal
# rule by `legal_first[v] = 0, legal_count[v] = 1` ("legal, range not yet
# computed") and returns the same count and total weight as
# `_enumerate_legal!`, which depend only on which counts are positive;
# `_resolve_legal!` computes the exact range of one variable when it is
# needed. A computed range always has `legal_first >= 1`. Every integer a
# proposal reads is the one the full enumeration gives, and the random draws
# are the same, so the sampler's output is unchanged. Under `min_leaf_n > 1`
# and the globally conditioned prior the full enumeration is used.

function _enumerate_legal_lazy!(
        legal_first::Vector{Int32}, legal_count::Vector{Int32},
        hist::Vector{Int32}, bins::AbstractMatrix, rows, prior::TreePrior, depth::Integer
    )
    (prior.min_leaf_n == 1 && prior.arm_rule === nothing) ||
        return _enumerate_legal!(legal_first, legal_count, hist, bins, rows, prior, depth)
    open = _depth_permits(prior, depth) && length(rows) >= 2
    nvariables = 0
    for v in axes(bins, 2)
        legal = open && _has_weight(prior, v) && _two_distinct(bins, v, rows)
        legal_first[v] = 0
        legal_count[v] = legal
        nvariables += legal
    end
    return (nvariables, _weight_total(prior, legal_count, nvariables))
end

# Compute the range of variable `v` if `_enumerate_legal_lazy!` left it
# unresolved; otherwise nothing changes.
@inline function _resolve_legal!(
        legal_first::Vector{Int32}, legal_count::Vector{Int32},
        hist::Vector{Int32}, bins::AbstractMatrix, rows, prior::TreePrior, v::Integer
    )
    (legal_count[v] > 0 && legal_first[v] == 0) || return nothing
    first, count = _legal_cut_range(bins, v, rows, prior, hist)
    legal_first[v] = first
    legal_count[v] = count
    return nothing
end

# `_enumerate_node!` with the lazy enumeration under the default policy.
@inline function _enumerate_node_lazy!(
        legal_first::Vector{Int32},
        legal_count::Vector{Int32}, hist::Vector{Int32}, bins::AbstractMatrix,
        ncuts::Vector{Int32}, tree::Tree, node::Integer, rows, prior::TreePrior
    )
    prior.grid && return _enumerate_grid!(legal_first, legal_count, ncuts, tree, node, prior)
    return _enumerate_legal_lazy!(
        legal_first, legal_count, hist, bins, rows, prior,
        tree.depth[node]
    )
end

_histogram_scratch(data::BARTData) = zeros(Int32, maximum(length, data.cutpoints; init = 0) + 1)

# ─── Eligible rules under the globally conditioned prior ────────────────────
# `constraint_policy = :globally_conditioned_prior` (see `TreePrior`): the
# eligible cutpoints of variable `v` at node `u` are those of the grid of `v`
# that the ancestors of `u` leave available, whatever the training rows. An
# ancestor with rule `(v, k)` sends bins below `k` left, so in its left
# subtree the indices `1:k-1` remain and in its right subtree `k+1:end`. The
# eligible set is therefore the contiguous range between the tightest such
# bounds, found by walking from the node to the root.
#
# Written from the definitions of the grid-available cut set and the
# grid-available variables in design note specs/dbarts-gaussian, section
# "Notation" (the same definitions are in the two other classic
# specifications).

# The number of cutpoints of every variable.
_grid_sizes(data::BARTData) = Int32[length(c) for c in data.cutpoints]

# Fill `legal_first[v]` and `legal_count[v]` with the eligible range of every
# variable at `node` and return the number of variables that have one and the
# sum of their weights, as `_enumerate_legal!` does for the default policy.
_enumerate_grid!(
    legal_first::Vector{Int32}, legal_count::Vector{Int32},
    ncuts::Vector{Int32}, tree::Tree, node::Integer, prior::TreePrior
) =
    _enumerate_grid_rules!(
    legal_first, legal_count, ncuts, tree, tree.variable,
    tree.cutpoint, node, prior
)

# The same with the rules of the tree read from `variable` and `cutpoint`
# (indexed by node id) instead of the tree's own arrays: the change and swap
# proposals evaluate the eligible rules of a tree that differs from the
# current one in the rules of some nodes but not in its shape.
function _enumerate_grid_rules!(
        legal_first::Vector{Int32}, legal_count::Vector{Int32},
        ncuts::Vector{Int32}, tree::Tree, variable::Vector{Int32}, cutpoint::Vector{Int32},
        node::Integer, prior::TreePrior
    )
    # `legal_count` holds the last eligible index until the final loop.
    for v in eachindex(ncuts)
        legal_first[v] = 1
        legal_count[v] = ncuts[v]
    end
    child = Int32(node)
    parent = tree.parent[child]
    while parent != NO_NODE
        v = variable[parent]
        k = cutpoint[parent]
        if tree.left[parent] == child
            legal_count[v] = min(legal_count[v], k - Int32(1))
        else
            legal_first[v] = max(legal_first[v], k + Int32(1))
        end
        child = parent
        parent = tree.parent[child]
    end
    open = _depth_permits(prior, tree.depth[node])
    nvariables = 0
    for v in eachindex(ncuts)
        count = Int(legal_count[v]) - Int(legal_first[v]) + 1
        if open && _has_weight(prior, v) && count > 0
            legal_count[v] = count
            nvariables += 1
        else
            legal_first[v] = 0
            legal_count[v] = 0
        end
    end
    return (nvariables, _weight_total(prior, legal_count, nvariables))
end

# The rules that are eligible at `node` under the policy of `prior`. `rows`
# are the training rows of the node, which only the default policy reads.
@inline function _enumerate_node!(
        legal_first::Vector{Int32}, legal_count::Vector{Int32},
        hist::Vector{Int32}, bins::AbstractMatrix, ncuts::Vector{Int32}, tree::Tree,
        node::Integer, rows, prior::TreePrior
    )
    prior.grid && return _enumerate_grid!(legal_first, legal_count, ncuts, tree, node, prior)
    return _enumerate_legal!(
        legal_first, legal_count, hist, bins, rows, prior,
        tree.depth[node]
    )
end

# Whether the two children that the rule `(variable, cutpoint)` would give a
# node have an eligible rule, under the globally conditioned prior, from the
# enumeration of the node itself in `legal_first` and `legal_count`. A child
# keeps every other variable's range and one side of the split variable's.
function _grid_children_splittable(
        legal_first::Vector{Int32}, legal_count::Vector{Int32},
        prior::TreePrior, child_depth::Integer, variable::Integer, cutpoint::Integer
    )
    _depth_permits(prior, child_depth) || return (false, false)
    other = false
    for v in eachindex(legal_count)
        if v != variable && legal_count[v] > 0
            other = true
            break
        end
    end
    first = Int(legal_first[variable])
    last = first + Int(legal_count[variable]) - 1
    return (other || cutpoint > first, other || cutpoint < last)
end

# The denominator of the variable mass in the prior, in the form of
# `_weight_total`. Under `variable_mass = :uniform_all_variables` it is the
# weight of every variable that has a cutpoint in its grid, at every node;
# otherwise it is the weight of the variables eligible at the node,
# `eligible_sum`.
@inline function _prior_weight_sum(
        prior::TreePrior, ncuts::Vector{Int32},
        eligible_sum::Float64
    )
    prior.all_variables || return eligible_sum
    lw = prior.log_weights
    lw === nothing || return _log_sum_weights(lw, ncuts)
    total = 0.0
    for v in eachindex(ncuts)
        ncuts[v] > 0 && (total += 1.0)
    end
    return total
end

# The support of the globally conditioned prior: the root-only tree, and
# every tree whose leaves each hold at least `min_leaf_n` training rows.
function _in_support(state::TreeState, prior::TreePrior)
    prior.grid || return true
    tree = state.tree
    tree.nleaves == 1 && return true
    for node in _node_ids(tree)
        (tree.used[node] && _is_leaf(tree, node)) || continue
        state.count[node] >= prior.min_leaf_n || return false
    end
    return true
end

@noinline _throw_state_node(node) = throw(
    ArgumentError(
        "node must be the id of a node in use in the tree of the state, got $(repr(node))"
    )
)

"""
    legal_rules(state::TreeState, data::BARTData, prior::TreePrior, node)

Return the legal rules of `node` as a vector with one entry
`(variable = v, cutpoints = first:last)` for each variable that has at least
one, in increasing order of `v`. The cutpoints are one-based indices into
`data.cutpoints[v]`; the legal ones of a variable are always a contiguous
range. The variables listed are the set `V_u` of the prior and the lengths of
the ranges are the counts `K_uv` (see [`TreePrior`](@ref)).

A rule is legal when it leaves at least `prior.min_leaf_n` training rows of
the node in each child, its variable has positive weight and the depth of
the node is below `prior.max_depth`. Every cutpoint index in a range is
counted as its own labelled rule, including indices that split the rows of
this node identically. The result is empty for a node that is forced
terminal. `node` may be a leaf or an internal node.

Under `constraint_policy = :globally_conditioned_prior` the rules returned are
the eligible ones of that policy instead: for each variable of positive
weight, the cutpoints of its grid that the ancestors of the node leave
available, whatever the training rows ([`TreePrior`](@ref)).

The function reads the bins of the node's rows once per variable. It is
checked against [`legal_rules_reference`](@ref) in the test suite.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> X = [0.0 5.0 1.0; 1.0 5.0 1.0; 2.0 5.0 3.0; 3.0 5.0 3.0];

julia> data = BARTData(X, [1.0, 2.0, 4.0, 5.0]);

julia> state = TreeState(data, TreePrior());

julia> legal_rules(state, data, TreePrior(), 1)
2-element Vector{@NamedTuple{variable::Int64, cutpoints::UnitRange{Int64}}}:
 (variable = 1, cutpoints = 1:3)
 (variable = 3, cutpoints = 1:1)

julia> legal_rules(state, data, TreePrior(; min_leaf_n = 2), 1)
2-element Vector{@NamedTuple{variable::Int64, cutpoints::UnitRange{Int64}}}:
 (variable = 1, cutpoints = 2:2)
 (variable = 3, cutpoints = 1:1)

julia> isempty(legal_rules(state, data, TreePrior(; max_depth = 0), 1))
true
```
"""
function legal_rules(state::TreeState, data::BARTData, prior::TreePrior, node::Integer)
    _in_use(state.tree, node) || _throw_state_node(node)
    p = size(data.bins, 2)
    _check_prior_weights(prior, p)
    legal_first = zeros(Int32, p)
    legal_count = zeros(Int32, p)
    _enumerate_node!(
        legal_first, legal_count, _histogram_scratch(data), data.bins,
        _grid_sizes(data), state.tree, node, _node_rows(state, node), prior
    )
    rules = @NamedTuple{variable::Int, cutpoints::UnitRange{Int}}[]
    for v in 1:p
        legal_count[v] > 0 || continue
        first = Int(legal_first[v])
        push!(rules, (variable = v, cutpoints = first:(first + Int(legal_count[v]) - 1)))
    end
    return rules
end

# Whether full routing of row `i` passes through `node`.
function _passes_through(tree::Tree, bins::AbstractMatrix, i::Integer, node::Integer)
    current = ROOT_NODE
    while true
        current == node && return true
        _is_leaf(tree, current) && return false
        current = _routes_left(bins[i, tree.variable[current]], tree.cutpoint[current]) ?
            tree.left[current] : tree.right[current]
    end
    return
end

"""
    legal_rules_reference(tree::Tree, data::BARTData, prior::TreePrior, node)

Slow reference enumeration of the legal rules of `node`: every variable and
every cutpoint of its grid is tried, every training row is routed from the
root to find the rows of `node`, and the two children are counted. Returns a
vector with one entry `(variable = v, cutpoints = [k, ...])` per variable
that has a legal rule, the cutpoints being the legal one-based indices in
increasing order.

It uses no partition and no shortcut, and exists to check
[`legal_rules`](@ref), whose ranges must list the same indices. Under
`constraint_policy = :globally_conditioned_prior` it lists the eligible rules
of that policy, by descending from the root to `node` and testing every
cutpoint of every grid against every rule on the way.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> X = [0.0 5.0 1.0; 1.0 5.0 1.0; 2.0 5.0 3.0; 3.0 5.0 3.0];

julia> data = BARTData(X, [1.0, 2.0, 4.0, 5.0]);

julia> legal_rules_reference(Tree(), data, TreePrior(), 1)
2-element Vector{@NamedTuple{variable::Int64, cutpoints::Vector{Int64}}}:
 (variable = 1, cutpoints = [1, 2, 3])
 (variable = 3, cutpoints = [1])
```
"""
function legal_rules_reference(tree::Tree, data::BARTData, prior::TreePrior, node::Integer)
    _in_use(tree, node) || _throw_not_in_use(node)
    _check_tree_rules(tree, data.cutpoints)
    n, p = size(data.bins)
    _check_prior_weights(prior, p)
    rules = @NamedTuple{variable::Int, cutpoints::Vector{Int}}[]
    _depth_permits(prior, tree.depth[node]) || return rules
    if prior.grid
        # The path from the root: (variable, cutpoint, went left) per step.
        steps = Tuple{Int, Int, Bool}[]
        child = Int32(node)
        while tree.parent[child] != NO_NODE
            parent = tree.parent[child]
            pushfirst!(
                steps, (
                    Int(tree.variable[parent]), Int(tree.cutpoint[parent]),
                    tree.left[parent] == child,
                )
            )
            child = parent
        end
        for v in 1:p
            _has_weight(prior, v) || continue
            eligible = [
                k for k in eachindex(data.cutpoints[v]) if all(
                        step -> step[1] != v || (step[3] ? k < step[2] : k > step[2]), steps
                    )
            ]
            isempty(eligible) || push!(rules, (variable = v, cutpoints = eligible))
        end
        return rules
    end
    rows = [i for i in 1:n if _passes_through(tree, data.bins, i, node)]
    rule = prior.arm_rule
    for v in 1:p
        _has_weight(prior, v) || continue
        legal = Int[]
        for k in eachindex(data.cutpoints[v])
            nleft = count(i -> _routes_left(data.bins[i, v], k), rows)
            nright = length(rows) - nleft
            ok = nleft >= prior.min_leaf_n && nright >= prior.min_leaf_n
            if ok && rule !== nothing
                # Each arm's rows in each child.
                for arm in (false, true)
                    left = count(
                        i -> rule.treated[i] == arm &&
                            _routes_left(data.bins[i, v], k), rows
                    )
                    right = count(i -> rule.treated[i] == arm, rows) - left
                    ok &= left >= rule.min_n && right >= rule.min_n
                end
            end
            ok && push!(legal, k)
        end
        isempty(legal) || push!(rules, (variable = v, cutpoints = legal))
    end
    return rules
end

# ─── Splitting and merging a range ──────────────────────────────────────────

# Stable partition of `indices[first : first+count-1]` by the rule into
# `scratch[1:count]`: the rows that go left, in their existing order, then the
# rows that go right. Returns the number that go left. The rows are
# partitioned once; the two passes read the same rule.
#
# One pass without branches on the data (milestone M6): every row is written
# both to the next left slot, counted from the front, and to the next right
# slot, counted from the back, and only the cursor of its side advances. A
# write to the other side's slot lands where a later row of that side, or the
# row itself at the meeting point, overwrites it. The right rows end up in
# reverse order and are reversed in place. The result is the same as that of
# two branching passes.
function _split_into!(
        scratch::Vector{Int32}, indices::Vector{Int32}, first::Int, count::Int,
        bins::AbstractMatrix, variable::Integer, cutpoint::Integer
    )
    nleft = 0
    nright = 0
    for position in first:(first + count - 1)
        i = indices[position]
        left = _routes_left(bins[i, variable], cutpoint)
        scratch[nleft + 1] = i
        scratch[count - nright] = i
        nleft += left
        nright += !left
    end
    a, b = nleft + 1, count
    while a < b
        scratch[a], scratch[b] = scratch[b], scratch[a]
        a += 1
        b -= 1
    end
    return nleft
end

# Merge two ascending runs of `indices` into `scratch[1 : count_a + count_b]`,
# ascending. (M6 measured a branch-free form and kept this one: the
# branch-free loop is bound by the latency of its dependent loads and took
# twice as long on Apple M3.)
function _merge_into!(
        scratch::Vector{Int32}, indices::Vector{Int32},
        first_a::Int, count_a::Int, first_b::Int, count_b::Int
    )
    a, b = first_a, first_b
    end_a, end_b = first_a + count_a, first_b + count_b
    filled = 0
    while a < end_a && b < end_b
        filled += 1
        if indices[a] < indices[b]
            scratch[filled] = indices[a]
            a += 1
        else
            scratch[filled] = indices[b]
            b += 1
        end
    end
    while a < end_a
        filled += 1
        scratch[filled] = indices[a]
        a += 1
    end
    while b < end_b
        filled += 1
        scratch[filled] = indices[b]
        b += 1
    end
    return filled
end

# Make the leaf `node` internal. `scratch[1:count[node]]` holds its rows as
# `_split_into!` leaves them. Used by `commit!` and by prior simulation.
function _apply_grow!(
        state::TreeState{T}, node::Int32, variable::Integer, cutpoint::Integer,
        scratch::Vector{Int32}, nleft::Int, left_splittable::Bool, right_splittable::Bool,
        left_stats::LeafSufficientStats{T}, right_stats::LeafSufficientStats{T}
    ) where {T}
    first = Int(state.first[node])
    count = Int(state.count[node])
    copyto!(state.indices, first, scratch, 1, count)
    l, r = grow!(state.tree, node, variable, cutpoint)
    _sync_capacity!(state)
    state.first[l] = first
    state.count[l] = nleft
    state.first[r] = first + nleft
    state.count[r] = count - nleft
    state.stats[l] = left_stats
    state.stats[r] = right_stats
    state.stats[node] = _empty_leaf_stats(T)
    state.splittable[l] = left_splittable
    state.splittable[r] = right_splittable
    state.ngrowable += left_splittable + right_splittable - state.splittable[node]
    return (l, r)
end

# Make the cherry `node` a leaf. `scratch` holds its rows merged in
# increasing order.
function _apply_prune!(
        state::TreeState{T}, node::Int32, scratch::Vector{Int32},
        node_stats::LeafSufficientStats{T}
    ) where {T}
    tree = state.tree
    l, r = tree.left[node], tree.right[node]
    first = Int(state.first[l])
    count = Int(state.count[l]) + Int(state.count[r])
    state.ngrowable += state.splittable[node] - state.splittable[l] - state.splittable[r]
    copyto!(state.indices, first, scratch, 1, count)
    prune!(tree, node)
    for child in (l, r)
        state.first[child] = 0
        state.count[child] = 0
        state.stats[child] = _empty_leaf_stats(T)
        state.splittable[child] = false
    end
    state.stats[node] = node_stats
    return state
end

# Route every training row through the tree of a new state.
function _build_partition!(state::TreeState{T}, data::BARTData, prior::TreePrior) where {T}
    tree = state.tree
    bins = data.bins
    n = length(state.indices)
    hist = _histogram_scratch(data)
    scratch = Vector{Int32}(undef, n)
    ncuts = _grid_sizes(data)
    grid_first = zeros(Int32, length(ncuts))
    grid_count = zeros(Int32, length(ncuts))
    state.first[ROOT_NODE] = 1
    state.count[ROOT_NODE] = n
    state.ngrowable = 0
    stack = Int32[ROOT_NODE]
    while !isempty(stack)
        node = pop!(stack)
        # The rows of `node` are ascending here: its range has not been
        # partitioned yet.
        state.splittable[node] = prior.grid ?
            _enumerate_grid!(
                grid_first, grid_count, ncuts, tree, node,
                prior
            )[1] > 0 :
            _has_legal_rule(
                bins, _node_rows(state, node), prior,
                tree.depth[node], hist
            )
        if _is_leaf(tree, node)
            state.ngrowable += state.splittable[node]
            continue
        end
        first = Int(state.first[node])
        count = Int(state.count[node])
        nleft = _split_into!(
            scratch, state.indices, first, count, bins,
            tree.variable[node], tree.cutpoint[node]
        )
        copyto!(state.indices, first, scratch, 1, count)
        l, r = tree.left[node], tree.right[node]
        state.first[l] = first
        state.count[l] = nleft
        state.first[r] = first + nleft
        state.count[r] = count - nleft
        push!(stack, r)
        push!(stack, l)
    end
    return state
end

# ─── Sufficient statistics ──────────────────────────────────────────────────

@noinline _throw_residual_length(n, received) = throw(
    ArgumentError(
        "the residual vector must have one element per training row ($n), got length $received"
    )
)

"""
    refresh_leaf_stats!(state::TreeState, r::AbstractVector, weights = nothing) -> state

Recompute the cached [`LeafSufficientStats`](@ref) of every leaf of `state`
from the residuals `r`, one per training row, with the precision weights
`weights` when given (one per row; an empty vector means none). Call it whenever the residual
vector has changed, before proposing a move: the proposal functions read the
statistics of existing leaves from the cache and compute only those of the
leaves a move would create. Nothing is allocated.

The sums of a leaf are taken over its rows in increasing order, so they are
bit-identical to `leaf_sufficient_stats(r, rows)` for the sorted rows a full
routing sends to that leaf.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> data = BARTData(reshape([0.0, 1.0, 2.0, 3.0], 4, 1), [1.0, 2.0, 4.0, 5.0]);

julia> tree = Tree();

julia> grow!(tree, 1, 1, 2);     # x1 <= 1.5 goes left

julia> state = TreeState(tree, data, TreePrior());

julia> refresh_leaf_stats!(state, [-1.0, -0.5, 0.5, 1.0]);

julia> state.stats[2].n, state.stats[2].sum, state.stats[3].sum
(2, -1.5, 1.5)
```
"""
function refresh_leaf_stats!(
        state::TreeState{T}, r::AbstractVector{T},
        weights::Union{Nothing, AbstractVector{T}} = nothing
    ) where {T}
    length(r) == length(state.indices) ||
        _throw_residual_length(length(state.indices), length(r))
    (weights === nothing || isempty(weights) || length(weights) == length(r)) ||
        _throw_residual_length(length(state.indices), length(weights))
    tree = state.tree
    for node in _node_ids(tree)
        (tree.used[node] && _is_leaf(tree, node)) || continue
        state.stats[node] = _stats_of(r, weights, _node_rows(state, node))
    end
    return state
end

# ─── Invariants ─────────────────────────────────────────────────────────────

"""
    validate_state(state::TreeState, data::BARTData, prior::TreePrior) -> true
    validate_state(state::TreeState, data::BARTData, prior::TreePrior, r, weights = nothing)
        -> true

Check `state` against a slow full recomputation and return `true`, or raise
an error that names the first disagreement. Every training row is routed
from the root by [`leaf_node`](@ref), and the following are compared:

- the tree invariants ([`validate_tree`](@ref)) and that every rule exists in
  the grids of `data`;
- `indices` is a permutation of the rows, each leaf owns exactly the rows
  routed to it, in increasing order, and each internal node owns its
  children's ranges in sequence;
- `splittable` of every node equals whether
  [`legal_rules_reference`](@ref) finds a rule, and `ngrowable` is the number
  of splittable leaves;
- with a residual vector `r`: the cached statistics of every leaf are
  bit-identical to [`leaf_sufficient_stats`](@ref) over the routed rows,
  with the precision `weights` when they are given.

The cost is far above that of a move; use it in tests and for periodic
checks.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> data = BARTData(reshape([0.0, 1.0, 2.0, 3.0], 4, 1), [1.0, 2.0, 4.0, 5.0]);

julia> state = TreeState(data, TreePrior());

julia> validate_state(state, data, TreePrior())
true

julia> state.count[1] = 3;

julia> validate_state(state, data, TreePrior())
ERROR: node 1 owns 3 rows but 4 are routed to it
[...]
```
"""
function validate_state(
        state::TreeState{T}, data::BARTData{T}, prior::TreePrior,
        r::Union{Nothing, AbstractVector} = nothing,
        weights::Union{Nothing, AbstractVector} = nothing
    ) where {T}
    unit = weights === nothing || isempty(weights)
    tree = state.tree
    validate_tree(tree)
    _check_tree_rules(tree, data.cutpoints)
    n = size(data.bins, 1)
    cap = _capacity(tree)
    length(state.indices) == n || error("indices has length $(length(state.indices)), not $n")
    for array in (state.first, state.count, state.stats, state.splittable)
        length(array) >= cap || error("a per-node array is shorter than the tree capacity")
    end
    sort(state.indices) == 1:n || error("indices is not a permutation of 1:$n")
    r === nothing || length(r) == n || _throw_residual_length(n, length(r))

    routed = [Int32[] for _ in 1:cap]
    for i in 1:n
        push!(routed[leaf_node(tree, data.bins, i)], i)
    end
    ngrowable = 0
    for node in _node_ids(tree)
        tree.used[node] || continue
        legal = !isempty(legal_rules_reference(tree, data, prior, node))
        state.splittable[node] == legal ||
            error("splittable[$node] is $(state.splittable[node]) but the reference says $legal")
        if _is_leaf(tree, node)
            rows = routed[node]
            state.count[node] == length(rows) || error(
                "node $node owns $(state.count[node]) rows but $(length(rows)) are routed to it"
            )
            (state.count[node] == 0 || 1 <= state.first[node] <= n - state.count[node] + 1) ||
                error("node $node has the range start $(state.first[node])")
            _node_rows(state, node) == rows ||
                error("the rows of leaf $node are not the routed rows in increasing order")
            ngrowable += legal
            if r !== nothing
                expected = unit ? leaf_sufficient_stats(r, rows) :
                    leaf_sufficient_stats(r, rows; weights = weights)
                state.stats[node] === expected || error(
                    "the cached statistics of leaf $node are $(state.stats[node]), " *
                        "recomputed $expected"
                )
            end
        else
            l, rgt = tree.left[node], tree.right[node]
            (
                state.first[node] == state.first[l] &&
                    state.first[rgt] == state.first[l] + state.count[l] &&
                    state.count[node] == state.count[l] + state.count[rgt]
            ) ||
                error("the range of node $node is not its children's ranges in sequence")
        end
    end
    state.first[ROOT_NODE] == 1 || n == 0 || error("the root range does not start at 1")
    state.count[ROOT_NODE] == n || error("the root owns $(state.count[ROOT_NODE]) rows, not $n")
    state.ngrowable == ngrowable ||
        error("ngrowable is $(state.ngrowable) but $ngrowable leaves are splittable")
    return true
end
